/*
 * M7–M8：板端即時評分 + 手機網頁 + LCD + AI 教練轉發
 *
 *   Mac  virtual_pedal.py --udp <板子IP>   --UDP 5005-->  板子（音訊 task 算分數）
 *   手機瀏覽器開 http://<板子IP>/          <--HTTP 80-->   板子（http task）
 *   LCD 和序列埠狀態在 loop 更新
 *   手機按「問 AI 教練」 -> 板子把這一段的平均特徵 POST 到 Mac 的 server.py:5050/coach
 *                       -> 建議傳回手機，LCD 也顯示一行
 *
 * Mac 的 IP 不用設定：板子直接用送 UDP 音訊過來的那台電腦。
 *
 * LCD：2.4 吋 SPI TFT（ILI9341），接法照官方 LCD_Screen_ILI9341_TFT 範例：
 *   CS -> SPI_SS (D12)   DC -> D4   RESET -> D5   MOSI -> D13   SCK -> D15
 *   MISO -> D14（可不接）  LED/BL -> 3V3   VCC -> 3V3   GND -> GND
 * DC / RESET 接在別的腳位的話，改下面 TFT_DC / TFT_RESET。沒接 LCD 就把 USE_LCD 改成 0。
 *
 * 序列埠：每秒一行狀態；輸入 p + Enter 印出段落特徵。
 */
#include <ctype.h>
#include <FreeRTOS.h>
#include <task.h>
#include <semphr.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <WiFiServer.h>
#include <WiFiClient.h>
#include "tone_meter.h"
#include "ref_profile.h"
#include "ui_html.h"
#include "wifi_secrets.h"

#define USE_LCD    1
#define TFT_DC     4
#define TFT_RESET  5
#define TFT_CS     SPI_SS

#if USE_LCD
#include "SPI.h"
#include "AmebaILI9341.h"
AmebaILI9341 tft = AmebaILI9341(TFT_CS, TFT_DC, TFT_RESET);
#endif

#define LIVE_ALPHA      0.04f       // 和 virtual_pedal.LIVE_ALPHA 一致
const uint16_t UDP_PORT   = 5005;
const uint16_t COACH_PORT = 5050;   // Mac 上 server.py 的 port
const int N_SAMP = 512;
const int PKT_BYTES = 4 + N_SAMP * 2;

// 阻塞模式，放在自己的 task 裡等連線。非阻塞模式在沒有連線時，官方函式庫每次檢查都會印
// "[ERROR] get_available Accept connection failed"，會把序列埠洗掉
WiFiServer web(80, TCP_MODE, BLOCKING_MODE);
static tm_state live;
static SemaphoreHandle_t mtx;

// 音訊 task 寫、loop 讀
static volatile uint32_t pkts_total = 0, lost_total = 0;
static volatile unsigned long last_pkt_ms = 0;
static volatile uint8_t mac_ip[4] = {0, 0, 0, 0};
static volatile uint32_t frame_us_max = 0;

static char advice_line[48] = "";   // LCD 上顯示的最近一次建議

// ---------------------------------------------------------------------------
// 小工具：不依賴 printf 的 %f（有些 newlib 設定不支援）
static char *fmtf(char *p, float v, int dec)
{
    if (v < 0) { *p++ = '-'; v = -v; }
    long scale = 1;
    for (int i = 0; i < dec; i++) scale *= 10;
    long x = (long)(v * scale + 0.5f);
    long ip = x / scale, fp = x % scale;
    p += sprintf(p, "%ld", ip);
    if (dec > 0) {
        *p++ = '.';
        for (long s = scale / 10; s > 0; s /= 10) { *p++ = '0' + (fp / s) % 10; }
    }
    *p = 0;
    return p;
}

// ---------------------------------------------------------------------------
// 音訊 task：收 UDP、算分數
static void audioTask(void *arg)
{
    (void)arg;
    static uint8_t pkt[PKT_BYTES + 16];
    WiFiUDP udp;
    udp.begin(UDP_PORT);
    udp.setRecvTimeout(50);
    bool have_seq = false;
    uint32_t last_seq = 0;
    for (;;) {
        int n = udp.read(pkt, sizeof(pkt));
        if (n != PKT_BYTES) continue;
        uint32_t seq = (uint32_t)pkt[0] | ((uint32_t)pkt[1] << 8) |
                       ((uint32_t)pkt[2] << 16) | ((uint32_t)pkt[3] << 24);
        if (have_seq && seq > last_seq + 1) lost_total += seq - last_seq - 1;
        have_seq = true;
        last_seq = seq;
        pkts_total++;
        last_pkt_ms = millis();
        IPAddress rip = udp.remoteIP();
        for (int i = 0; i < 4; i++) mac_ip[i] = rip[i];

        unsigned long a = micros();
        xSemaphoreTake(mtx, portMAX_DELAY);
        tm_push(&live, (const int16_t *)(pkt + 4), N_SAMP);
        xSemaphoreGive(mtx);
        unsigned long d = micros() - a;
        if (d > frame_us_max) frame_us_max = d;
    }
}

static bool audioActive(void)
{
    return pkts_total > 0 && millis() - last_pkt_ms < 1000;
}

// ---------------------------------------------------------------------------
// LCD
#if USE_LCD
static const int LW = 320, LH = 240;    // 橫放
static int lcd_last_score = -2;
static int lcd_last_bar = -1;
static int lcd_last_warn = -1;
static char lcd_last_advice[48] = "?";
static char lcd_last_status[48] = "?";

static uint16_t scoreColor(float s)
{
    if (s >= 90) return ILI9341_GREEN;
    if (s >= 75) return ILI9341_YELLOW;
    return ILI9341_RED;
}

static void lcdText(int x, int y, const char *s, uint16_t fg, int size)
{
    tft.setCursor(x, y);
    tft.setForeground(fg);
    tft.setBackground(ILI9341_BLACK);
    tft.setFontSize(size);
    tft.print(s);
}

static void lcdLine(int y, const char *s, uint16_t fg, int size, int width_chars)
{
    char buf[60];
    int n = strlen(s);
    if (n > width_chars) n = width_chars;
    memcpy(buf, s, n);
    while (n < width_chars) buf[n++] = ' ';     // 用空白蓋掉舊字
    buf[n] = 0;
    lcdText(4, y, buf, fg, size);
}

static void lcdInit(void)
{
    SPI.setDefaultFrequency(20000000);
    tft.begin();
    tft.setRotation(1);
    tft.fillScreen(ILI9341_BLACK);
    lcdText(4, 4, "TONE METER", ILI9341_LIGHTGREY, 2);
    lcdText(4, 40, "connecting WiFi...", ILI9341_WHITE, 2);
}

static void lcdUpdate(void)
{
    float disp = live.display;
    bool active = audioActive();
    int s = (active && disp >= 0) ? (int)(disp + 0.5f) : -1;

    // 大分數：3 個字 x 72px = 216px，置中
    if (s != lcd_last_score) {
        char buf[4];
        if (s < 0) strcpy(buf, " --");
        else sprintf(buf, "%3d", s);
        lcdText((LW - 216) / 2, 34, buf, s < 0 ? ILI9341_DARKGREY : scoreColor(s), 12);
        lcd_last_score = s;
    }
    // 分數條
    int bw = s < 0 ? 0 : (LW - 8) * s / 100;
    if (bw != lcd_last_bar) {
        uint16_t c = s < 0 ? ILI9341_DARKGREY : scoreColor(s);
        tft.fillRectangle(4, 136, bw, 12, c);
        tft.fillRectangle(4 + bw, 136, (LW - 8) - bw, 12, 0x2104);
        lcd_last_bar = bw;
    }
    // 換把位警告
    int warn = active && tm_register_warning(&live);
    if (warn != lcd_last_warn) {
        lcdLine(156, warn ? "! Play near the original position" : "", ILI9341_ORANGE, 1, 52);
        lcd_last_warn = warn;
    }
    // AI 建議
    if (strcmp(advice_line, lcd_last_advice) != 0) {
        lcdLine(176, advice_line, ILI9341_CYAN, 2, 26);
        strcpy(lcd_last_advice, advice_line);
    }
    // 狀態列
    char st[48];
    IPAddress ip = WiFi.localIP();
    sprintf(st, "%d.%d.%d.%d  %s", ip[0], ip[1], ip[2], ip[3], active ? "audio OK" : "no audio");
    if (strcmp(st, lcd_last_status) != 0) {
        lcdLine(222, st, active ? ILI9341_DARKGREY : ILI9341_ORANGE, 1, 52);
        strcpy(lcd_last_status, st);
    }
}
#endif

// ---------------------------------------------------------------------------
// HTTP
static void sendResp(WiFiClient &c, int code, const char *ctype, const char *body, size_t len)
{
    char h[200];
    sprintf(h, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %u\r\n"
               "Cache-Control: no-cache\r\nConnection: close\r\n\r\n",
            code, code == 200 ? "OK" : "Not Found", ctype, (unsigned)len);
    c.write((const uint8_t *)h, strlen(h));
    size_t off = 0;
    while (off < len) {
        size_t k = len - off > 1024 ? 1024 : len - off;
        size_t w = c.write((const uint8_t *)body + off, k);
        if (w == 0) break;
        off += w;
    }
}

static int buildCoachBody(char *out)
{
    tm_profile p;
    xSemaphoreTake(mtx, portMAX_DELAY);
    int ok = tm_segment_profile(&live, &p);
    if (ok) tm_segment_reset(&live);
    xSemaphoreGive(mtx);
    if (!ok) return 0;
    char *q = out;
    q += sprintf(q, "{\"score\": ");
    q = fmtf(q, p.score, 1);
    q += sprintf(q, ", \"profile\": {\"logmel\": [");
    for (int m = 0; m < TM_NMEL; m++) {
        q = fmtf(q, p.logmel[m], 3);
        if (m < TM_NMEL - 1) { *q++ = ','; *q++ = ' '; }
    }
    const char *bn[5] = {"low", "mid", "high_mid", "treble", "presence"};
    q += sprintf(q, "], \"band_ratio\": {");
    for (int b = 0; b < 5; b++) {
        q += sprintf(q, "\"%s\": ", bn[b]);
        q = fmtf(q, p.band_ratio[b], 4);
        if (b < 4) { *q++ = ','; *q++ = ' '; }
    }
    q += sprintf(q, "}, \"centroid_hz\": ");
    q = fmtf(q, p.centroid_hz, 1);
    q += sprintf(q, ", \"flatness\": ");
    q = fmtf(q, p.flatness, 6);
    q += sprintf(q, ", \"crest_factor\": ");
    q = fmtf(q, p.crest_factor, 2);
    q += sprintf(q, "}}");
    return q - out;
}

// 從 server 回傳的 JSON 撈出旋鈕建議，給 LCD 一行字（例："GAIN+ TREBLE+"）
static void summarizeAdvice(const char *json)
{
    char out[48] = "";
    const char *p = json;
    int n = 0;
    while ((p = strstr(p, "\"control\"")) != NULL && n < 3) {
        const char *q = strchr(p + 9, '"');
        if (!q) break;
        q++;
        const char *e = strchr(q, '"');
        if (!e) break;
        char name[12] = {0};
        int len = e - q < 11 ? e - q : 11;
        for (int i = 0; i < len; i++) name[i] = toupper(q[i]);
        const char *d = strstr(e, "\"direction\"");
        char dir = '?';
        if (d) {
            const char *dq = strchr(d + 11, '"');
            if (dq) dir = dq[1];
        }
        if (strlen(out) + len + 3 < sizeof(out)) {
            strcat(out, name);
            int l = strlen(out);
            out[l] = dir; out[l + 1] = ' '; out[l + 2] = 0;
        }
        n++;
        p = e;
    }
    if (n == 0) {
        if (strstr(json, "\"done\": true") || strstr(json, "\"done\":true")) strcpy(out, "AI: close enough!");
        else strcpy(out, "AI: no change");
    }
    strncpy(advice_line, out, sizeof(advice_line) - 1);
}

static void handleCoach(WiFiClient &client)
{
    static char body[1400];
    static char resp[4096];
    int blen = buildCoachBody(body);
    if (blen == 0) {
        const char *e = "{\"advice\": {\"analysis\": \"還沒收到足夠的音訊，先播幾秒\", \"adjustments\": []}, \"source\": \"board\", \"round\": 0}";
        sendResp(client, 200, "application/json; charset=utf-8", e, strlen(e));
        return;
    }
    IPAddress mac(mac_ip[0], mac_ip[1], mac_ip[2], mac_ip[3]);
    strcpy(advice_line, "AI thinking...");     // LCD 由 loop 更新
    WiFiClient c;
    int rlen = 0;
    if (mac_ip[0] != 0 && c.connect(mac, COACH_PORT)) {
        char h[200];
        sprintf(h, "POST /coach HTTP/1.1\r\nHost: %d.%d.%d.%d\r\nContent-Type: application/json\r\n"
                   "Content-Length: %d\r\nConnection: close\r\n\r\n",
                mac_ip[0], mac_ip[1], mac_ip[2], mac_ip[3], blen);
        c.write((const uint8_t *)h, strlen(h));
        c.write((const uint8_t *)body, blen);
        unsigned long t0 = millis();
        while (millis() - t0 < 20000 && rlen < (int)sizeof(resp) - 1) {
            int a = c.available();
            if (a > 0) {
                int k = c.read((uint8_t *)resp + rlen, min(a, (int)sizeof(resp) - 1 - rlen));
                if (k > 0) rlen += k;
            } else if (!c.connected()) {
                break;
            } else {
                delay(5);
            }
        }
        c.stop();
    }
    resp[rlen] = 0;
    char *jb = strstr(resp, "\r\n\r\n");
    if (rlen == 0 || !jb) {
        const char *e = "{\"advice\": {\"analysis\": \"連不到 Mac 上的 server.py（port 5050），先在 Mac 執行 python server.py\", \"adjustments\": []}, \"source\": \"board\", \"round\": 0}";
        strcpy(advice_line, "AI: server not reachable");
        sendResp(client, 200, "application/json; charset=utf-8", e, strlen(e));
        return;
    }
    jb += 4;
    summarizeAdvice(jb);
    Serial.print("coach: ");
    Serial.println(jb);
    sendResp(client, 200, "application/json; charset=utf-8", jb, strlen(jb));
}

static void handleHttp(void)
{
    WiFiClient client = web.available();     // 阻塞，等到有連線
    if (!client) {
        vTaskDelay(10 / portTICK_PERIOD_MS);
        return;
    }
    char req[512];
    int n = 0;
    unsigned long t0 = millis();
    while (client.connected() && millis() - t0 < 1000 && n < (int)sizeof(req) - 1) {
        if (client.available()) {
            char ch = client.read();
            req[n++] = ch;
            if (n >= 4 && memcmp(req + n - 4, "\r\n\r\n", 4) == 0) break;
        } else {
            delay(1);
        }
    }
    req[n] = 0;
    char method[8] = {0}, path[64] = {0};
    sscanf(req, "%7s %63s", method, path);

    if (strcmp(path, "/score") == 0) {
        char b[160], *q = b;
        float d = live.display;
        q += sprintf(q, "{\"score\": ");
        if (audioActive() && d >= 0) q = fmtf(q, d, 1);
        else q += sprintf(q, "null");
        q += sprintf(q, ", \"register_warning\": %s, \"audio\": %s}",
                     (audioActive() && tm_register_warning(&live)) ? "true" : "false",
                     audioActive() ? "true" : "false");
        sendResp(client, 200, "application/json", b, q - b);
    } else if (strcmp(path, "/coach_demo") == 0 || strcmp(path, "/coach") == 0) {
        handleCoach(client);
    } else if (strcmp(path, "/") == 0 || strcmp(path, "/ui") == 0 || strcmp(path, "/index.html") == 0) {
        sendResp(client, 200, "text/html; charset=utf-8", UI_HTML, UI_HTML_LEN);
    } else {
        sendResp(client, 404, "text/plain", "not found", 9);
    }
    delay(1);
    client.stop();
}

static void httpTask(void *arg)
{
    (void)arg;
    for (;;) handleHttp();
}

// ---------------------------------------------------------------------------
static void printSegment(void)
{
    static char body[1400];
    int n = buildCoachBody(body);
    Serial.println(n ? body : "這一段還沒有資料");
}

void setup()
{
    Serial.begin(115200);
    delay(500);
    Serial.println("=== M7 board web ===");
#if USE_LCD
    lcdInit();
#endif
    mtx = xSemaphoreCreateMutex();
    tm_init(&live, LIVE_ALPHA);
    tm_set_ref(&live, REF_LOGMEL, REF_CREST, REF_F0);

    int status = WL_IDLE_STATUS;
    while (status != WL_CONNECTED) {
        Serial.print("連線到 WiFi: ");
        Serial.println(WIFI_SSID);
        status = WiFi.begin((char *)WIFI_SSID, WIFI_PASS);
        if (status != WL_CONNECTED) delay(5000);
    }
    web.begin();
    xTaskCreate(audioTask, "audio", 8 * 1024, NULL, 2, NULL);
    xTaskCreate(httpTask, "http", 8 * 1024, NULL, 1, NULL);

    IPAddress ip = WiFi.localIP();
    Serial.print(">>> 手機開 http://"); Serial.print(ip); Serial.println("/");
    Serial.print(">>> Mac 執行 python virtual_pedal.py --udp "); Serial.println(ip);
#if USE_LCD
    tft.fillScreen(ILI9341_BLACK);
    lcdText(4, 4, "TONE METER", ILI9341_LIGHTGREY, 2);
    lcd_last_score = -2; lcd_last_bar = -1; lcd_last_warn = -1;
    lcd_last_advice[0] = '?'; lcd_last_status[0] = '?';
#endif
}

void loop()
{
    while (Serial.available()) {
        int c = Serial.read();
        if (c == 'p' || c == 'P') printSegment();
    }

    static unsigned long t_lcd = 0, t_ser = 0;
    static uint32_t last_pkts = 0;
    unsigned long now = millis();
#if USE_LCD
    if (now - t_lcd >= 250) {
        t_lcd = now;
        lcdUpdate();
    }
#endif
    if (now - t_ser >= 1000) {
        t_ser = now;
        uint32_t p = pkts_total;
        if (!audioActive()) {
            Serial.print("還沒收到音訊。手機開 http://");
            Serial.print(WiFi.localIP());
            Serial.println("/");
        } else {
            Serial.print("分數 "); Serial.print(live.display, 1);
            Serial.print("  pkts/s "); Serial.print(p - last_pkts);
            Serial.print(" lost "); Serial.print(lost_total);
            Serial.print(" max frame "); Serial.print(frame_us_max); Serial.print(" us");
            Serial.print("  Mac "); Serial.print(mac_ip[0]); Serial.print(".");
            Serial.print(mac_ip[1]); Serial.print("."); Serial.print(mac_ip[2]);
            Serial.print("."); Serial.println(mac_ip[3]);
            frame_us_max = 0;
        }
        last_pkts = p;
    }
    delay(2);
}
