/*
 * M1：確認板子收得到音訊，並且是 16 kHz。
 *
 * 音訊路徑：I2S（或板子的類比 mic）-> StreamIO -> pcm_tap（自訂 sink）-> loop()
 * 官方 I2SAudio 範例只會把 mic 直接送到耳機，sketch 拿不到 PCM，
 * 所以這裡自己寫一個 sink module 把樣本接出來（之後 tone meter 也用這個）。
 *
 * 序列埠 115200，每秒印一行：
 *   rate   每秒收到幾個樣本（要接近 16000）
 *   rms    正規化到 ±1.0 的 RMS（board_rt 的靜音閘是 1e-3）
 *   peak   最大絕對值（接近 1.0 代表削波）
 *   dc     平均值（直流偏移）
 *   min/max 原始 int16 範圍
 *   items/drop/size/type 除錯用
 *
 * 需要 AMB82-mini 板子套件 4.1.1 early 版以上（有 I2S.h）。
 */
#include "StreamIO.h"
#include "AudioStream.h"
#include "I2S.h"
#include "pcm_tap.h"

// 1 = 外接 I2S（INMP441 / PCM1808），0 = 類比 mic（AMIC）
#define USE_I2S 1
// 1 = 輸出給 Serial Plotter 看波形（每 16 個樣本印一個），0 = 每秒統計
#define PLOT_MODE 0

// 官方 I2S::begin() 在 2026-12-03 前的版本有雜音問題（TRX_BOTH），
// 這裡用子類別自己下參數，跟哪一版套件都無關。之後接 PCM1808 也在這裡改。
class I2SRx : public I2S {
public:
    void beginRx16k(void)
    {
        if (_p_mmf_context == NULL) {
            Serial.println("[ERR] i2s module open failed");
            return;
        }
        i2s_params_t prm;
        mm_module_ctrl(_p_mmf_context, CMD_I2S_GET_PARAMS, (int)&prm);
        prm.sample_rate = SR_16KHZ;
        prm.i2s_direction = I2S_RX_ONLY;
        prm.i2s_role = I2S_MASTER;       // 板子出 SCK/WS
        prm.i2s_format = FORMAT_I2S;
        prm.i2s_word_length = 32;        // 每聲道 32 個 SCK
        prm.rx_word_length = 16;         // 取高 16 bit
        prm.rx_channel = I2S_LEFT_CHANNEL;
        mm_module_ctrl(_p_mmf_context, CMD_I2S_SET_PARAMS, (int)&prm);
        mm_module_ctrl(_p_mmf_context, MM_CMD_SET_QUEUE_LEN, 120);
        mm_module_ctrl(_p_mmf_context, MM_CMD_INIT_QUEUE_ITEMS, MMQI_FLAG_STATIC);
        mm_module_ctrl(_p_mmf_context, CMD_I2S_APPLY, 0);
    }
};

class PcmTap : public MMFModule {
public:
    bool begin(void)
    {
        _p_mmf_context = mm_module_open(&pcm_tap_module);
        return _p_mmf_context != NULL;
    }
};

#if USE_I2S
I2SRx src;
#else
AudioSetting configA(16000, 1, USE_AUDIO_AMIC);
Audio src;
#endif
PcmTap tap;
StreamIO link(1, 1);

void setup()
{
    Serial.begin(115200);
    delay(1000);
    Serial.println("=== M1 audio probe ===");

#if USE_I2S
    src.beginRx16k();
    Serial.println("source: I2S  SCK=GPIOD_14 WS=GPIOD_17 SD=GPIOD_18");
#else
    src.configAudio(configA);
    src.begin();
    Serial.println("source: AMIC");
#endif

    if (!tap.begin()) {
        Serial.println("[ERR] pcm_tap open failed");
        while (1) delay(1000);
    }
    link.registerInput(src);
    link.registerOutput(tap);
    if (link.begin() != 0) {
        Serial.println("[ERR] StreamIO link failed");
        while (1) delay(1000);
    }
    Serial.println("streaming...");
}

static int16_t buf[1024];
static uint32_t win_n = 0;
static double win_sum = 0, win_sq = 0;
static int16_t win_min = 32767, win_max = -32768;
static unsigned long win_t0 = 0;

void loop()
{
    uint32_t n;
    while ((n = pcm_tap_read(buf, 1024)) > 0) {
        for (uint32_t i = 0; i < n; i++) {
            int16_t v = buf[i];
#if PLOT_MODE
            static uint32_t k = 0;
            if ((k++ & 15) == 0) Serial.println(v);
#endif
            win_sum += v;
            win_sq += (double)v * v;
            if (v < win_min) win_min = v;
            if (v > win_max) win_max = v;
        }
        win_n += n;
    }

#if !PLOT_MODE
    unsigned long now = millis();
    if (win_t0 == 0) win_t0 = now;
    if (now - win_t0 >= 1000) {
        float sec = (now - win_t0) / 1000.0f;
        float rms = 0, dc = 0, peak = 0;
        if (win_n) {
            dc = win_sum / win_n / 32768.0;
            rms = sqrt(win_sq / win_n) / 32768.0;
            peak = max(abs((int)win_min), abs((int)win_max)) / 32768.0f;
        }
        pcm_tap_stats_t st;
        pcm_tap_get_stats(&st);
        // printf 的 %f 在某些 newlib 設定下不支援，所以用 Serial.print(float, 位數)
        Serial.print("rate=");  Serial.print(win_n / sec, 0);
        Serial.print(" rms=");  Serial.print(rms, 5);
        Serial.print(" peak="); Serial.print(peak, 3);
        Serial.print(" dc=");   Serial.print(dc, 4);
        Serial.print(" min=");  Serial.print(win_min);
        Serial.print(" max=");  Serial.print(win_max);
        Serial.print(" | items="); Serial.print(st.items);
        Serial.print(" drop="); Serial.print(st.dropped);
        Serial.print(" size="); Serial.print(st.last_size);
        Serial.print(" type="); Serial.println(st.last_type);
        win_n = 0; win_sum = 0; win_sq = 0;
        win_min = 32767; win_max = -32768;
        win_t0 = now;
    }
#endif
    delay(5);
}
