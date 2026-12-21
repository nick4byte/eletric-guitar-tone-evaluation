# 電吉他 Tone 評分與 AI 調音教練（AMB82-mini）

把吉他手正在彈的音色和目標音色比較，AMB82-mini 板上即時算出 0–100 分；AI 教練根據每一段彈奏的頻譜，告訴你下一步要轉哪顆旋鈕、往哪個方向、轉多少。目標可以是自己錄的一段，也可以是吉他 cover 影片裡的一段。

## 系統架構

```
電吉他 → BOSS ME-90（實體旋鈕）→ USB-C → Mac：me90_live.py
                                            │  48 kHz → 16 kHz，每包 512 樣本
                                            ├─ UDP 5005 ─→ AMB82-mini：即時評分（每 32 ms）
                                            │                ├─ LCD（2.4 吋 ILI9341）：分數、建議
                                            │                └─ HTTP 80：手機網頁 ui.html、/score
                                            │
                                            └─ 彈一段、停下來 → 這一段的頻譜特徵（約 440 bytes）
                                                 → server.py /coach（AI 教練）→ 旋鈕建議
                                                 → 語音唸出來（macOS say）
```

- **快迴圈（板上，不需要網路）**：1024 點 FFT、32 band log-mel、EMA（α = 0.04）、和目標比 mean-centered cosine，再扣 crest（破音量）懲罰，median-9 顯示。純 C，Cortex-M33 上每 frame 平均約 1 ms（預算 32 ms）。
- **慢迴圈（AI 教練）**：每一段彈奏的平均頻譜送到 `server.py`。有 `ANTHROPIC_API_KEY` 時用 Claude API，沒有時用規則版（`agent.ME90Policy`），斷網也能用。
- **聲音進板子的方式**：AMB82-mini 沒有 line-in，原本規劃用 PCM1808 轉 I2S；目前改成 Mac 透過 WiFi（UDP）送 PCM，評分一樣在板上算。

## 實驗結果

### BOSS ME-90 實測（2026-12-21）

目標是 EQ 三顆置中、OD/DS 開，彈 Em 和弦＋E 小調五聲音階（固定 4 秒循環）。起點把 EQ TREBLE 轉到最大、MIDDLE 轉到最小，照規則版教練調：14 → 42 → 84 → 97 → 100，第 7 輪教練說接近目標。

![ME-90 實測](docs/figures/me90_rounds.png)

右圖是每一輪三個頻段和目標差幾 dB。第 4 輪分數已經 97，但高頻還多 2 dB、中頻少 2 dB；分數對小的 EQ 差異不敏感，所以教練用三區差異決定要不要繼續調，不看分數。單顆旋鈕轉到底時（BASS / MIDDLE / TREBLE 的 ± 方向，DRIVE 偏小），教練都能選對旋鈕。

### 真實錄音：September 吉他 cover

拿 cover 的 0–20 秒當目標，同一個音色彈別段是 91 分（內容不同造成的誤差底線），音色真的不同時要低於這條線。

![真實歌曲](docs/figures/song_ladder.png)

### 評分的鑑別度（合成音）

一樣 100、接近 96.9、差很多 71.4。

![鑑別度](docs/figures/validation.png)

### 板上演算法和完整版評分一致

左：板上的簡化版（FFT + 32 band log-mel EMA）和完整版（CQT + MFCC）分數相關係數 0.999。右：模擬一邊轉旋鈕一邊彈，分數往目標爬升。

![一致性](docs/figures/validation_rt.png)

### 分數跟得上旋鈕

左：音色突然改變後，原始分數 0.64 秒、顯示分數（median-9）0.77 秒到位。右：旋鈕轉動的 5 秒裡，分數一路跟著上升。

![追蹤](docs/figures/tracking.png)

### AI 教練收斂（模擬）

模擬使用者照建議轉旋鈕（幅度有 ±30% 誤差）。LLM 第 1 輪就把分數從 73.6 拉到 86.2，規則版是 79.6；兩者都在 4–5 輪到 95 以上。

![教練收斂](docs/figures/agent_loop.png)

## 需要的東西

- AMB82-mini（V2）＋ 2.4 吋 ILI9341 SPI LCD（接線：CS→D12、DC→D4、RESET→D5、MOSI→D13、SCK→D15、LED/VCC→3V3）
- BOSS ME-90，Mac 要裝 BOSS 官網的 ME-90 Driver for macOS（裝完重開機）
- Mac：Python 3、`brew install arduino-cli`（板子套件用 early 版，`./firmware/ard.sh setup` 會裝）
- 手機開熱點，板子和 Mac 連同一個熱點；macOS 防火牆要允許 Python 連入，板子才連得到 `server.py`

第一次用之前：
- 複製 `firmware/m7_board_web/wifi_secrets.h.example` 成 `wifi_secrets.h`，填熱點名稱和密碼（`m3_board_score` 也一樣）
- ME-90 的 USB 輸入有 4 個聲道，程式會全部打開、用前兩個（效果處理後的聲音）。只開 2 個聲道時 ME-90 會變小聲、變暗
- 測試時不要動吉他的音量鈕和 ME-90 的總音量，教練要靠各頻段的音量判斷是哪顆 EQ 的問題

## 怎麼跑

```bash
pip install -r requirements.txt

# 1. 錄目標（ME-90 調好目標音色，照固定的段落彈 15 秒）
python me90_live.py --record-ref 15
#    或從吉他影片挑一段當目標
python make_ref_from_media.py 影片.mp4 --scan
python make_ref_from_media.py 影片.mp4 --start 0:55 --length 15

# 2. 燒錄板子（目標寫在 header 裡；WiFi 帳密：複製 wifi_secrets.h.example 成 wifi_secrets.h）
./firmware/ard.sh upload firmware/m7_board_web

# 3. AI 教練
TONE_RIG=me90 python server.py            # 要用 Claude API 就先 export ANTHROPIC_API_KEY=...

# 4. 現場（加 --session 會錄下 Demo，--camera 同時錄攝影機）
python me90_live.py --udp 板子IP --session demo1 --camera 0

# 5. 做成影片（分數、教練建議、頻譜、字幕、鏡頭畫面、吉他聲和教練語音）
python make_demo_video.py out/sessions/demo1 [--intro out/target_clip.mp4]
```

操作只有：**彈一段 → 停下來 → 聽教練 → 轉旋鈕 → 再彈一段**。停下來超過 1.5 秒（一段至少 4 秒），程式就自動用這一段問教練，不用碰電腦。

沒有 ME-90 時可以用虛擬吉他＋虛擬效果器：`python virtual_pedal.py --udp 板子IP`。

測試（46 項，約 3 秒）：`python -m unittest tests.test_all tests.test_me90`

`out/` 是程式產生的檔案（目標、錄音、Demo 紀錄），不放在 repo 裡；錄目標、跑測試或實驗時會自動建立。README 用到的實驗圖放在 `docs/figures/`。

## 檔案

```
me90_live.py          ME-90 現場：送 UDP 給板子、自動問教練、語音、錄 Demo（聲音／分數／建議／攝影機）
make_demo_video.py    把 Demo 紀錄做成影片
make_ref_from_media.py  從吉他影片或音檔挑一段當目標（--scan 找穩定的段落）
virtual_pedal.py      虛擬吉他＋虛擬效果器（Gain / Treble / Mid / Presence），沒有實體效果器時用
server.py             Flask：/coach（AI 教練）、/coach/reset、/coach/config，以及 demo 模式 /ui
agent.py              ToneCoachAgent：Claude API 或規則版（ME90Policy / RulePolicy）
board_rt.py           板上演算法的 Python 版本（C 程式照它移植，數值逐 frame 比對過）
ui.html               手機網頁（板子 serve）
firmware/
  m7_board_web/       ★板上主程式：UDP 收音、評分、HTTP、LCD、轉發教練
  m3_board_score/     開機自我測試（FFT、分數對 Python、耗時）
  m1_i2s_probe/ m2_udp_probe/ lcd_test/   各硬體步驟的測試程式
  ard.sh              arduino-cli 編譯／燒錄／序列埠（燒錄時手動：按住 UART_DOWNLOAD、按 RESET、放開、按 Enter）
tools/gen_board_headers.py   產生板子用的 header（mel 表、目標、ui.html）
tests/test_all.py     演算法測試（36 項）
tests/test_me90.py    ME-90 流程測試（教練規則、自動問教練、語音、字幕、影片目標）
analyze.py            完整版評分（CQT + MFCC），當驗證基準
synth.py、song_test.py、validate*.py、exp_*.py   合成音、真實歌曲測試、實驗
amb82_recorder/       早期版本（錄音上傳），已被 firmware/m7_board_web 取代
server/               早期版本的上傳評分 server
docs/figures/         README 用的實驗圖
```

## 設計重點

| 狀況 | 問題 | 做法 |
|---|---|---|
| 停下來轉旋鈕 | 靜音會汙染特徵 | 靜音閘；教練用「上次停頓之後」整段彈奏，開頭 1 秒不算 |
| 撥弦瞬間 | 分數跳動 | 顯示用 median-9 |
| 彈的內容不同 | 頻譜會跟著變 | 比的是整段平均頻譜形狀；目標和測試都彈同一段固定的段落 |
| 破音量 | 純頻譜形狀幾乎分不出破音多寡 | 加 crest factor 懲罰；教練用 crest 判斷 DRIVE |
| 「MIDDLE 少」和「BASS、TREBLE 都多」形狀一樣 | 教練容易選錯旋鈕 | 一次只建議一顆 EQ，選單獨轉它能消掉最多差異的那顆 |
| 「MIDDLE、TREBLE 都少」和「BASS 多」形狀一樣 | 同上 | 再比各區的絕對音量（測試時不要動總音量） |
| 分數對小的 EQ 差異不敏感（兩顆各差 6 dB 仍有 98 分） | 看到 90 分就停，旋鈕其實還沒回去 | 教練看三區差異，不看分數決定完成 |
| 彈錯把位 | 會被誤會成音色不對 | F0 音域守衛，顯示換把位警告 |
| 斷網 | LLM 連不到 | 評分本來就在板上；教練退回規則版 |

## 已知限制

- 只看頻譜形狀和 crest，chorus / delay 這類時變效果還沒進評分（`exp_timefx.py` 有實驗）。
- 目標如果是整個樂團的錄音，鼓、bass、人聲會混進頻譜；要先做音源分離。Guitar Only 的 cover 影片可以直接用。
- ME-90 的 DRIVE 超過一半就飽和，再往上轉特徵幾乎不變。
- 高增益時手離開琴弦的底噪（約 −53 dBFS）比板子的靜音閘（−60 dBFS）高，沒在彈時板子上的分數會亂跳（影片裡已經濾掉）。
- PCM1808 直接接 I2S 的路線還沒做，目前聲音由 Mac 經 WiFi 送進板子。
