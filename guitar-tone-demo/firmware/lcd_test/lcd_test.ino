/*
 * LCD 接線測試（2.4 吋 SPI TFT，ILI9341）
 * 只測 LCD，不連 WiFi。畫面會輪流變紅、綠、藍，然後顯示文字。
 *
 * 接線（和官方 LCD_Screen_ILI9341_TFT 範例一樣）：
 *   LCD CS          -> D12 (SPI_SS)
 *   LCD DC (或 RS)  -> D4
 *   LCD RESET (RST) -> D5
 *   LCD SDI (MOSI)  -> D13
 *   LCD SCK         -> D15
 *   LCD SDO (MISO)  -> D14（可不接）
 *   LCD LED, VCC    -> 3V3
 *   LCD GND         -> GND
 * 接在別的腳位的話，改下面三行。
 */
#include "SPI.h"
#include "AmebaILI9341.h"

#define TFT_DC     4
#define TFT_RESET  5
#define TFT_CS     SPI_SS

AmebaILI9341 tft = AmebaILI9341(TFT_CS, TFT_DC, TFT_RESET);

void setup()
{
    Serial.begin(115200);
    delay(500);
    Serial.println("=== LCD test ===");
    Serial.print("CS="); Serial.print(TFT_CS);
    Serial.print(" DC="); Serial.print(TFT_DC);
    Serial.print(" RESET="); Serial.println(TFT_RESET);

    SPI.setDefaultFrequency(10000000);   // 先用 10 MHz，比較不挑線
    tft.begin();
    tft.setRotation(1);
    Serial.println("tft.begin() 完成");
}

void loop()
{
    const uint16_t colors[3] = {ILI9341_RED, ILI9341_GREEN, ILI9341_BLUE};
    const char *names[3] = {"紅", "綠", "藍"};
    for (int i = 0; i < 3; i++) {
        tft.fillScreen(colors[i]);
        Serial.print("畫面應該是");
        Serial.println(names[i]);
        delay(1000);
    }
    tft.fillScreen(ILI9341_BLACK);
    tft.setCursor(10, 10);
    tft.setForeground(ILI9341_WHITE);
    tft.setBackground(ILI9341_BLACK);
    tft.setFontSize(3);
    tft.print("LCD OK");
    tft.setCursor(10, 60);
    tft.setFontSize(6);
    tft.setForeground(ILI9341_GREEN);
    tft.print("87");
    Serial.println("畫面應該是黑底，寫著 LCD OK 和 87");
    delay(3000);
}
