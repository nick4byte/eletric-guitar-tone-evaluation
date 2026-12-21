/*
 * M3–M5：板端即時評分（輸入是 virtual_pedal.py 用 UDP 送來的音訊）
 *
 * 開機先跑兩個自我測試，結果印在序列埠：
 *   M3  1 kHz 正弦 -> 功率峰值要在 bin 64
 *   M4  test_vector.h 的 2 秒 PCM -> logmel / 分數 / crest 要和 Python（board_rt.py）一致
 *   M5  順便量每個 frame 的處理時間（要遠小於 32 ms）
 * 然後連 WiFi、收 UDP，每 0.25 秒印一行即時分數。
 *
 * 序列埠輸入 p + Enter：印出這一段的平均特徵（之後給 AI 教練用的那份），並重新開始累加。
 *
 * 評分程式在 tone_meter.c（board_rt.py 的一對一移植，已在電腦上和 Python 逐 frame 比對過）。
 * 目標音色在 ref_profile.h，換目標後要在電腦跑 python tools/gen_board_headers.py 再重新燒錄。
 * WiFi 名稱密碼在 wifi_secrets.h。
 */
#include <WiFi.h>
#include <WiFiUdp.h>
#include "tone_meter.h"
#include "ref_profile.h"
#include "test_vector.h"
#include "wifi_secrets.h"

const uint16_t UDP_PORT = 5005;
const int N_SAMP = 512;
const int PKT_BYTES = 4 + N_SAMP * 2;

WiFiUDP udp;
static uint8_t pkt[PKT_BYTES + 16];
static tm_state live;     // 即時評分狀態
static tm_state test;     // 自我測試用

// 統計
static uint32_t pkts_win = 0, total_lost = 0;
static bool have_seq = false;
static uint32_t last_seq = 0;
static uint32_t frame_us_sum = 0, frame_us_max = 0, frame_n = 0;
static unsigned long t_print = 0, t_win = 0, t_last_pkt = 0;

// ---------------------------------------------------------------------------
static bool selfTest(void)
{
    Serial.println("---- 自我測試 ----");
    bool ok = true;

    // M3：1 kHz 正弦
    static float fr[TM_NFFT], pw[TM_NBIN];
    for (int i = 0; i < TM_NFFT; i++) fr[i] = 0.5f * sinf(2.0f * PI * 1000.0f * i / 16000.0f);
    tm_prepare();                 // 先建查表，不算進 FFT 耗時
    unsigned long t0 = micros();
    tm_power_spectrum(fr, pw);
    unsigned long dt = micros() - t0;
    int pk = 0;
    for (int k = 0; k < TM_NBIN; k++) if (pw[k] > pw[pk]) pk = k;
    Serial.print("M3 1kHz 峰值 bin = "); Serial.print(pk);
    Serial.print("（要是 64） FFT 耗時 "); Serial.print(dt); Serial.println(" us");
    ok &= (pk == 64);

    // M4：測試向量和 Python 比對，M5：量耗時
    tm_init(&test, TV_ALPHA);
    tm_set_ref(&test, REF_LOGMEL, REF_CREST, REF_F0);
    uint32_t us_max = 0, us_sum = 0, nf = 0;
    for (int i = 0; i < TV_N; i += N_SAMP) {
        int n = TV_N - i < N_SAMP ? TV_N - i : N_SAMP;
        unsigned long a = micros();
        int v = tm_push(&test, TV_PCM + i, n);
        unsigned long d = micros() - a;
        if (v) { us_sum += d; nf++; if (d > us_max) us_max = d; }
    }
    float md = 0;
    for (int m = 0; m < TM_NMEL; m++) {
        float d = fabsf(test.ema_logmel[m] - TV_EXP_LOGMEL[m]);
        if (d > md) md = d;
    }
    float crest;
    tm_current_crest(&test, &crest);
    float sc = tm_score(&test);
    Serial.print("M4 logmel 最大誤差 "); Serial.println(md, 6);
    Serial.print("M4 分數 板子 "); Serial.print(sc, 1);
    Serial.print(" / Python "); Serial.println(TV_EXP_SCORE, 1);
    Serial.print("M4 顯示分數 板子 "); Serial.print(test.display, 1);
    Serial.print(" / Python "); Serial.println(TV_EXP_DISPLAY, 1);
    Serial.print("M4 crest 板子 "); Serial.print(crest, 4);
    Serial.print(" / Python "); Serial.println(TV_EXP_CREST, 4);
    Serial.print("M4 有聲 frame 數 板子 "); Serial.print(test.n_voiced);
    Serial.print(" / Python "); Serial.println(TV_EXP_VOICED);
    bool m4 = md < 1e-3f && fabsf(sc - TV_EXP_SCORE) <= 0.2f &&
              fabsf(crest - TV_EXP_CREST) < 0.01f && (int)test.n_voiced == TV_EXP_VOICED;
    ok &= m4;
    Serial.print("M5 每個 frame 平均 "); Serial.print(nf ? us_sum / nf : 0);
    Serial.print(" us，最多 "); Serial.print(us_max); Serial.println(" us（一個 frame 有 32000 us）");
    ok &= us_max < 32000;
    Serial.println(ok ? "自我測試：PASS" : "自我測試：FAIL");
    Serial.println("------------------");
    return ok;
}

static void connectWiFi(void)
{
    int status = WL_IDLE_STATUS;
    while (status != WL_CONNECTED) {
        Serial.print("連線到 WiFi: ");
        Serial.println(WIFI_SSID);
        status = WiFi.begin((char *)WIFI_SSID, WIFI_PASS);
        if (status != WL_CONNECTED) delay(5000);
    }
}

static void printIP(void)
{
    Serial.print(">>> 板子 IP: ");
    Serial.print(WiFi.localIP());
    Serial.print("   Mac 端執行: python virtual_pedal.py --udp ");
    Serial.println(WiFi.localIP());
}

static void printSegment(void)
{
    tm_profile p;
    if (!tm_segment_profile(&live, &p)) {
        Serial.println("這一段還沒有資料");
        return;
    }
    // 和 /coach 要的格式一樣
    Serial.print("{\"score\": "); Serial.print(p.score, 1);
    Serial.print(", \"profile\": {\"logmel\": [");
    for (int m = 0; m < TM_NMEL; m++) {
        Serial.print(p.logmel[m], 3);
        Serial.print(m < TM_NMEL - 1 ? ", " : "]");
    }
    const char *bn[5] = {"low", "mid", "high_mid", "treble", "presence"};
    Serial.print(", \"band_ratio\": {");
    for (int b = 0; b < 5; b++) {
        Serial.print("\""); Serial.print(bn[b]); Serial.print("\": ");
        Serial.print(p.band_ratio[b], 4);
        Serial.print(b < 4 ? ", " : "}");
    }
    Serial.print(", \"centroid_hz\": "); Serial.print(p.centroid_hz, 1);
    Serial.print(", \"flatness\": "); Serial.print(p.flatness, 6);
    Serial.print(", \"crest_factor\": "); Serial.print(p.crest_factor, 2);
    Serial.print("}}  // "); Serial.print(p.n); Serial.println(" frames");
    tm_segment_reset(&live);
}

// ---------------------------------------------------------------------------
void setup()
{
    Serial.begin(115200);
    delay(1000);
    Serial.println("=== M3 board score ===");
    selfTest();

    tm_init(&live, TV_ALPHA);
    tm_set_ref(&live, REF_LOGMEL, REF_CREST, REF_F0);

    connectWiFi();
    udp.begin(UDP_PORT);
    udp.setRecvTimeout(10);
    printIP();
    t_print = t_win = millis();
}

static void handlePacket(int n)
{
    if (n != PKT_BYTES) return;
    uint32_t seq = (uint32_t)pkt[0] | ((uint32_t)pkt[1] << 8) |
                   ((uint32_t)pkt[2] << 16) | ((uint32_t)pkt[3] << 24);
    if (have_seq && seq > last_seq + 1) total_lost += seq - last_seq - 1;
    have_seq = true;
    last_seq = seq;
    pkts_win++;
    t_last_pkt = millis();

    unsigned long a = micros();
    int v = tm_push(&live, (const int16_t *)(pkt + 4), N_SAMP);
    unsigned long d = micros() - a;
    if (v) {
        frame_us_sum += d;
        frame_n++;
        if (d > frame_us_max) frame_us_max = d;
    }
}

void loop()
{
    int n = udp.read(pkt, sizeof(pkt));
    if (n > 0) handlePacket(n);

    while (Serial.available()) {
        int c = Serial.read();
        if (c == 'p' || c == 'P') printSegment();
    }

    unsigned long now = millis();
    if (now - t_print >= 250) {
        t_print = now;
        if (now - t_last_pkt > 1000) {
            static unsigned long t_hint = 0;
            if (now - t_hint > 3000) {
                t_hint = now;
                Serial.print("還沒收到音訊。");
                printIP();
            }
        } else {
            float off = 0;
            int has_off = tm_register_offset(&live, &off);
            Serial.print("分數 ");
            if (live.display < 0) Serial.print("--");
            else Serial.print(live.display, 1);
            Serial.print("  (原始 "); Serial.print(live.last_score, 1); Serial.print(")");
            if (tm_register_warning(&live)) Serial.print("  [請在原曲把位附近彈]");
            if (now - t_win >= 1000) {
                float sec = (now - t_win) / 1000.0f;
                Serial.print("  | pkts/s "); Serial.print(pkts_win / sec, 1);
                Serial.print(" lost "); Serial.print(total_lost);
                Serial.print(" frame "); Serial.print(frame_n ? frame_us_sum / frame_n : 0);
                Serial.print("/"); Serial.print(frame_us_max); Serial.print(" us");
                if (has_off) { Serial.print(" reg "); Serial.print(off, 2); }
                pkts_win = 0; frame_us_sum = 0; frame_us_max = 0; frame_n = 0;
                t_win = now;
            }
            Serial.println();
        }
    }
}
