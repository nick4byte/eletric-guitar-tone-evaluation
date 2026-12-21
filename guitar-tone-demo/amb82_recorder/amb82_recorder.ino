/*
 * amb82_recorder.ino — AMB82-mini 板端：錄音 + 上傳雲端分析
 *
 * 架構（依官方 SDK 實際能力修正後）：
 *   吉他 -> 效果器 line out -> [I2S ADC 模組(如 PCM1808) 或 衰減後進板上mic]
 *     -> AMB82-mini 錄音 -> WiFi HTTP POST 到雲端 server
 *     -> 雲端做 STFT/CQT/MFCC + LLM API -> 回傳評分與建議
 *
 * 注意（經官方文件查證）：
 *  1. 板上「沒有」3.5mm line-in 插孔。音訊輸入只有 (a) 板上類比麥克風
 *     (b) I2S 數位輸入（官方範例用 INMP441；接 line-level 訊號需用
 *     PCM1808 這類 line-in ADC 模組）。3.5mm 轉接頭直接接 GPIO 是不行的。
 *  2. SDK 原生錄音輸出是 MP4 容器(AAC 音軌)，不是 WAV。
 *     「原曲片段」建議直接放雲端（或放 SD 卡、開機時上傳一次即可），
 *     板子不需要解碼它。
 *  3. NPU(0.4 TOPS) 是 INT8/INT16 CNN 推論引擎（跑 YOLO 這類視覺模型），
 *     不能拿來算 STFT。STFT 若要在板端做，是在 KM4 CPU 上用軟體 FFT；
 *     但 demo 實測 2.5 秒音訊的頻譜壓縮後(39KB)只比原始 PCM(78KB) 省一半，
 *     直接上傳 AAC(~20KB) 更省 —— 所以建議板端只錄音+上傳，特徵全在雲端算。
 *
 * 本檔為依官方 API 寫的參考實作，需在實機上測試調整。
 */
#include <WiFi.h>
#include "StreamIO.h"
#include "AudioStream.h"
#include "AudioEncoder.h"
#include "MP4Recording.h"
#include "AmebaFatFS.h"

char ssid[] = "YOUR_SSID";
char pass[] = "YOUR_PASS";
const char* SERVER = "192.168.1.100";   // 雲端/電腦 server IP
const int   PORT   = 5050;   // macOS 的 5000 被 AirPlay 占用

AudioSetting configA(16000, 1, USE_AUDIO_AMIC);  // 16kHz 單聲道, 板上類比mic
// I2S 外部輸入時改用 USE_AUDIO_I2S 相關設定（參考官方 I2S Audio 範例）
Audio audio;
AAC aac;
MP4Recording mp4;
StreamIO audioStreamer1(1, 1);
StreamIO audioStreamer2(1, 1);
AmebaFatFS fs;

const int RECORD_SECONDS = 8;   // 錄 8 秒使用者演奏
const char* FILENAME = "guitar_take";

void setup() {
    Serial.begin(115200);
    WiFi.begin(ssid, pass);
    while (WiFi.status() != WL_CONNECTED) { delay(500); Serial.print("."); }
    Serial.println("\nWiFi OK");

    // 錄音鏈: Audio -> AAC -> MP4(SD卡)
    audio.configAudio(configA);  audio.begin();
    aac.configAudio(configA);    aac.begin();
    mp4.configAudio(configA, CODEC_AAC);
    mp4.setRecordingDuration(RECORD_SECONDS);
    mp4.setRecordingFileName(FILENAME);
    mp4.setRecordingDataType(STORAGE_AUDIO);   // 只錄音訊

    audioStreamer1.registerInput(audio);
    audioStreamer1.registerOutput(aac);
    audioStreamer1.begin();
    audioStreamer2.registerInput(aac);
    audioStreamer2.registerOutput(mp4);
    audioStreamer2.begin();

    Serial.println("開始錄音 8 秒，請演奏要比對的段落...");
    mp4.begin();
    delay((RECORD_SECONDS + 2) * 1000);
    Serial.println("錄音完成，上傳中...");

    uploadAndGetAdvice();
}

void uploadAndGetAdvice() {
    fs.begin();
    String path = String(fs.getRootPath()) + FILENAME + ".mp4";
    File f = fs.open(path);
    if (!f) { Serial.println("開檔失敗"); return; }
    uint32_t len = f.size();

    WiFiClient client;
    if (!client.connect(SERVER, PORT)) { Serial.println("連不上 server"); return; }
    client.printf("POST /analyze HTTP/1.1\r\nHost: %s\r\n"
                  "Content-Type: audio/mp4\r\nContent-Length: %lu\r\n"
                  "Connection: close\r\n\r\n", SERVER, (unsigned long)len);
    uint8_t buf[1024];
    while (len > 0) {
        uint32_t want = len < (uint32_t)sizeof(buf) ? len : (uint32_t)sizeof(buf);
        int n = f.read(buf, want);
        if (n <= 0) break;
        client.write(buf, n);
        len -= n;
    }
    f.close(); fs.end();

    // 讀回評分與建議（JSON），印到序列埠（之後可改接 OLED/LED/App）
    Serial.println("---- 雲端回覆 ----");
    unsigned long t0 = millis();
    while (client.connected() && millis() - t0 < 30000) {
        while (client.available()) Serial.write(client.read());
    }
    client.stop();
}

void loop() { delay(1000); }
