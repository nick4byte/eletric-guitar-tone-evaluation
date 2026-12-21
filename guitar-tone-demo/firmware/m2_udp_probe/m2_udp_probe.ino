/*
 * M2（UDP 版）：確認板子收得到 virtual_pedal.py 用 UDP 送來的音訊。
 *
 *   Mac: python virtual_pedal.py --udp <板子IP>
 *   封包格式：4 bytes 序號（uint32, little-endian）+ 512 個 int16 樣本（16 kHz mono）
 *
 * 序列埠 115200，每秒印一行：
 *   pkts   這一秒收到幾包（要接近 31.25）
 *   rate   每秒收到幾個樣本（要接近 16000）
 *   lost   序號跳號累計（掉包）
 *   rms / peak  正規化到 ±1.0，virtual_pedal 有在播時 rms 應該明顯大於 0.001
 *
 * 使用前：把下面的 WIFI_SSID / WIFI_PASS 改成手機熱點的名稱和密碼。
 * Mac 和板子要連同一個熱點。
 */
#include <WiFi.h>
#include <WiFiUdp.h>

char WIFI_SSID[] = "Galaxy A52s 5G";
char WIFI_PASS[] = "dhxq7992";
const uint16_t UDP_PORT = 5005;

const int N_SAMP = 512;
const int PKT_BYTES = 4 + N_SAMP * 2;

WiFiUDP udp;
static uint8_t pkt[PKT_BYTES + 16];

// 每秒統計
static uint32_t win_pkts = 0, win_samps = 0;
static double win_sq = 0;
static int32_t win_peak = 0;
static unsigned long win_t0 = 0;
// 累計
static uint32_t total_pkts = 0, total_lost = 0, bad_size = 0;
static bool have_seq = false;
static uint32_t last_seq = 0;

void connectWiFi()
{
    int status = WL_IDLE_STATUS;
    while (status != WL_CONNECTED) {
        Serial.print("連線到 WiFi: ");
        Serial.println(WIFI_SSID);
        status = WiFi.begin(WIFI_SSID, WIFI_PASS);
        if (status != WL_CONNECTED) {
            delay(5000);
        }
    }
    Serial.println("WiFi 已連線");
}

void printIP()
{
    IPAddress ip = WiFi.localIP();
    Serial.print(">>> 板子 IP: ");
    Serial.print(ip);
    Serial.print("   Mac 端執行: python virtual_pedal.py --udp ");
    Serial.println(ip);
}

void setup()
{
    Serial.begin(115200);
    delay(1000);
    Serial.println("=== M2 UDP audio probe ===");
    connectWiFi();
    udp.begin(UDP_PORT);
    udp.setRecvTimeout(20);   // read() 最多等 20 ms，loop 才能定時印統計
    printIP();
}

void handlePacket(int n)
{
    if (n != PKT_BYTES) {
        bad_size++;
        return;
    }
    uint32_t seq = (uint32_t)pkt[0] | ((uint32_t)pkt[1] << 8) |
                   ((uint32_t)pkt[2] << 16) | ((uint32_t)pkt[3] << 24);
    if (have_seq) {
        if (seq > last_seq + 1) {
            total_lost += seq - last_seq - 1;
        } else if (seq <= last_seq) {
            // virtual_pedal 重開，序號從 0 開始
            Serial.println("(序號重新開始)");
        }
    }
    have_seq = true;
    last_seq = seq;
    total_pkts++;
    win_pkts++;

    const int16_t *s = (const int16_t *)(pkt + 4);   // ARM 是 little-endian，直接用
    for (int i = 0; i < N_SAMP; i++) {
        int32_t v = s[i];
        win_sq += (double)v * v;
        int32_t a = v < 0 ? -v : v;
        if (a > win_peak) win_peak = a;
    }
    win_samps += N_SAMP;
}

void loop()
{
    int n = udp.read(pkt, sizeof(pkt));
    if (n > 0) {
        handlePacket(n);
    }

    unsigned long now = millis();
    if (win_t0 == 0) win_t0 = now;
    if (now - win_t0 >= 1000) {
        float sec = (now - win_t0) / 1000.0f;
        if (win_pkts == 0) {
            Serial.print("還沒收到音訊。");
            printIP();
        } else {
            float rms = sqrt(win_sq / win_samps) / 32768.0;
            Serial.print("pkts=");  Serial.print(win_pkts / sec, 1);
            Serial.print(" rate="); Serial.print(win_samps / sec, 0);
            Serial.print(" lost="); Serial.print(total_lost);
            Serial.print(" rms=");  Serial.print(rms, 4);
            Serial.print(" peak="); Serial.print(win_peak / 32768.0, 3);
            Serial.print(" | total="); Serial.print(total_pkts);
            Serial.print(" bad="); Serial.println(bad_size);
        }
        win_pkts = 0; win_samps = 0; win_sq = 0; win_peak = 0;
        win_t0 = now;
    }
}
