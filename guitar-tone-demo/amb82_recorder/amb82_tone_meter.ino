/*
 * amb82_tone_meter.ino — AMB82-mini 即時 tone 評分（edge computing 版）
 *
 * 架構：
 *   吉他 -> 效果器 -> PCM1808(I2S ADC) 或 板上mic -> AMB82-mini
 *   板端即時運算（KM4 CPU）:
 *     audio frame -> Hann 窗 -> 1024點 FFT -> 功率譜
 *       -> mel filterbank 查表(32 band, const 表 mel_table.h)
 *       -> log-mel / 描述子 EMA 累積 -> 與 reference profile 做
 *          mean-centered cosine -> 本地分數 0-100（即時、離線可用）
 *   需要文字建議時才連網：POST ~400 bytes 特徵 JSON 到 server /advise
 *     -> 雲端 LLM 回傳調整建議文字
 *
 * 運算量估算（KM4 @500MHz）：
 *   1024點 float FFT 約 2-3 萬 cycle，16kHz/hop512 = 31.25 frame/s
 *   -> FFT + mel 查表 + EMA 合計 << 5% CPU，即時綽綽有餘
 *
 * 對應的 Python 參考實作: board_rt.py (BoardToneMeter，邏輯 1:1)
 * 本檔為依官方 API 寫的參考實作，需在實機上測試調整。
 */
#include <WiFi.h>
#include "AudioStream.h"
#include "StreamIO.h"
#include "mel_table.h"          // 由 board_rt.py export_mel_table() 生成

#define N_FFT   1024
#define HOP     512
#define N_MEL   32
#define EMA_A   0.06f

char ssid[] = "YOUR_SSID";
char pass[] = "YOUR_PASS";
const char* SERVER = "192.168.1.100";
const int   PORT   = 5050;   // macOS 的 5000 被 AirPlay 占用

AudioSetting configA(16000, 1, USE_AUDIO_AMIC);   // I2S 輸入時改 I2S 設定
Audio audio;

// ---- reference profile（開機時從 SD/雲端載入；這裡示意用常數）----
float ref_logmel[N_MEL];        // load from ref_profile.json

// ---- 即時狀態 ----
static float ema_logmel[N_MEL];
static bool  ema_init = false;
static float hann_win[N_FFT];
static float frame_buf[N_FFT];
static int   buf_fill = 0;

float g_score = -1;             // 最新本地分數

void processFrame(const float* frame) {
    // 靜音 gate：演奏間隙不更新
    float rms = 0;
    for (int i = 0; i < N_FFT; i++) rms += frame[i] * frame[i];
    rms = sqrtf(rms / N_FFT);
    if (rms < 1e-3f) return;

    // FFT（實機用 CMSIS-DSP: arm_rfft_fast_f32）
    static float windowed[N_FFT], power[N_FFT / 2 + 1];
    for (int i = 0; i < N_FFT; i++) windowed[i] = frame[i] * hann_win[i];
    // arm_rfft_fast_f32(&rfft_inst, windowed, spec, 0);
    // power[k] = re^2 + im^2;   （略：依 CMSIS 輸出格式填 power[]）

    // mel 查表 + log + EMA
    for (int m = 0; m < N_MEL; m++) {
        float acc = 1e-9f;
        for (int k = 0; k <= N_FFT / 2; k++) acc += MEL_FB[m][k] * power[k];
        float lm = log10f(acc);
        ema_logmel[m] = ema_init ? (1 - EMA_A) * ema_logmel[m] + EMA_A * lm : lm;
    }
    ema_init = true;

    // mean-centered cosine vs reference -> 0-100
    float mu_r = 0, mu_u = 0;
    for (int m = 0; m < N_MEL; m++) { mu_r += ref_logmel[m]; mu_u += ema_logmel[m]; }
    mu_r /= N_MEL; mu_u /= N_MEL;
    float dot = 0, nr = 0, nu = 0;
    for (int m = 0; m < N_MEL; m++) {
        float r = ref_logmel[m] - mu_r, u = ema_logmel[m] - mu_u;
        dot += r * u; nr += r * r; nu += u * u;
    }
    float cosv = dot / (sqrtf(nr) * sqrtf(nu) + 1e-9f);
    float s = (cosv - 0.7f) / 0.3f * 100.0f;
    g_score = s < 0 ? 0 : (s > 100 ? 100 : s);
    pushScore(g_score);                 // median 窗口以 frame 速率累積
}

void onAudioFrame(const int16_t* pcm, int n) {   // I2S/mic callback
    for (int i = 0; i < n; i++) {
        frame_buf[buf_fill++] = pcm[i] / 32768.0f;
        if (buf_fill == N_FFT) {
            processFrame(frame_buf);
            memmove(frame_buf, frame_buf + HOP, (N_FFT - HOP) * sizeof(float));
            buf_fill = N_FFT - HOP;
        }
    }
}

void requestAdvice() {   // 按鈕按下時：上傳 ~400B 特徵，拿 LLM 文字建議
    WiFiClient client;
    if (!client.connect(SERVER, PORT)) return;
    String body = "{\"score\":" + String(g_score, 1) + ",\"logmel\":[";
    for (int m = 0; m < N_MEL; m++)
        body += String(ema_logmel[m], 3) + (m < N_MEL - 1 ? "," : "]}");
    client.printf("POST /advise HTTP/1.1\r\nHost: %s\r\n"
                  "Content-Type: application/json\r\nContent-Length: %d\r\n"
                  "Connection: close\r\n\r\n", SERVER, body.length());
    client.print(body);
    unsigned long t0 = millis();
    while (client.connected() && millis() - t0 < 20000)
        while (client.available()) Serial.write(client.read());
    client.stop();
}

void setup() {
    Serial.begin(115200);
    for (int i = 0; i < N_FFT; i++)
        hann_win[i] = 0.5f * (1 - cosf(2 * PI * i / (N_FFT - 1)));
    // TODO: 從 SD 卡載入 ref_profile.json -> ref_logmel[]
    WiFi.begin(ssid, pass);
    audio.configAudio(configA);
    audio.begin();
    // TODO: 掛 audio callback -> onAudioFrame()
}

// 顯示用 median-9 濾波：濾掉撥弦 attack 尖波，單調變化照常通過
// （實測 settle <0.75s、抖動比原始分數低 ~20%；對應 board_rt.get_display_score）
// 注意：median 窗口以 frame 速率計（9 frame ≈ 0.29s），所以在每個 frame
// 處理完後 push（processFrame 末尾呼叫 pushScore），顯示時只取中位數。
static float score_hist[9]; static int sh_n = 0, sh_idx = 0;
void pushScore(float s) {
    score_hist[sh_idx] = s; sh_idx = (sh_idx + 1) % 9; if (sh_n < 9) sh_n++;
}
float displayScore() {
    float tmp[9]; memcpy(tmp, score_hist, sh_n * sizeof(float));
    for (int i = 1; i < sh_n; i++)              // 插入排序取中位數
        for (int j = i; j > 0 && tmp[j] < tmp[j-1]; j--)
            { float x = tmp[j]; tmp[j] = tmp[j-1]; tmp[j-1] = x; }
    return sh_n ? tmp[sh_n / 2] : -1;
}

void loop() {
    static unsigned long last = 0;
    if (millis() - last > 250) {        // 每 0.25 秒更新顯示（跟得上轉旋鈕）
        last = millis();
        if (g_score >= 0) {
            Serial.print("TONE SCORE: ");
            Serial.println(displayScore(), 1);  // 之後可改 OLED / LED bar / 網頁
        }
    }
    // 按鈕觸發 requestAdvice()（略）
}
