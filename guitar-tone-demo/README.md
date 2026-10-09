# 電吉他 Tone 評分與 AI 調音教練（AMB82-mini）

對照原曲片段，即時評分使用者的電吉他音色，並由 LLM agent 給出效果器／音箱的
具體調整建議。評分在 AMB82-mini 板端即時完成（離線可用），AI 建議走雲端。

## 系統架構（雙迴圈）

```
吉他 → 效果器 → PCM1808 (line-in→I2S ADC) → AMB82-mini
                                              │
        ┌─────── 快迴圈（板端，不連網）────────┤
        │ frame(1024點,hop512,16kHz)          │
        │  → Hann 窗 → FFT → 功率譜            │
        │  → mel filterbank 查表(32 band)      │
        │  → log-mel EMA(α=0.06)              │
        │  → 與 reference profile 做           │
        │    mean-centered cosine → 0-100 分   │
        │  → median-9 顯示濾波                 │
        │  （F0 音域守衛並行）                  │
        └──→ 手機網頁每 0.25s 更新分數          │
                                              │
        ┌─────── 慢迴圈（LLM agent）───────────┘
        │ 手機頁按「問 AI 教練」
        │  → 板子 POST ~400B 特徵 JSON 到 server /coach
        │  → LLM 讀(reference特徵, 本輪特徵, 歷屆建議與分數變化)
        │  → 回結構化旋鈕指令 {analysis, adjustments[], done}
        │  → 使用者照做再彈，下一輪 agent 依結果修正策略
        └─ 無 API key 時自動退回規則建議（demo 不怕斷網）
```

- 顯示介面：手機瀏覽器開板子 IP（板子 serve `ui.html`），不用裝 app。
  板子沒有螢幕，而且實機會和效果器一起放地板，手機是合理的顯示位置。
- Demo 網路拓撲：手機開熱點當路由器，板子（station）與跑 server 的筆電
  連同一熱點。不要用板子開 AP（AP+STA 併行連外網在此晶片上未確認）。

## 為什麼是這個架構（官方規格查證結論）

1. **AMB82-mini 沒有 3.5mm line-in**：輸入只有板上類比 mic 和 I2S。
   效果器 line out 需經 PCM1808 這類 line-in ADC 模組轉 I2S 進板。
2. **SDK 原生錄音是 MP4(AAC) 不是 WAV**：但本架構板子不需要錄檔——
   原曲片段用同一條特徵 pipeline 轉成 reference profile（~407 bytes JSON）
   存板上即可，板子從頭到尾不用解碼音檔。
3. **NPU（0.4 TOPS）是 INT8/INT16 CNN 推論引擎，做不了 STFT**：
   FFT 在 KM4 CPU 跑（CMSIS-DSP），估算 <5% CPU。NPU 保留給未來的
   INT8 tone 分類模型（延伸項）。

## 功能清單

| 功能 | 所在 | 狀態 |
|---|---|---|
| 即時 tone 評分（0-100，對照 reference） | 板端 | 已驗證（模擬） |
| 分數顯示濾波（median-9，0.25s 刷新） | 板端 | 已驗證 |
| 音域守衛（F0 偏移 >0.65 八度 → 換把位警告） | 板端 | 已驗證 |
| 多輪 LLM 調音教練 agent（結構化旋鈕指令） | 雲端 | 已驗證 |
| 離線規則建議 fallback | 雲端 | 已驗證 |
| 手機儀表板（分數／警告／問教練） | 板端 serve | 已驗證（Flask 模擬） |
| 時變效果特徵（fine_flux / env_DR / cepstrum） | 實驗完成 | 未整合進評分 |

## 訊號處理：預想場景與對策

| 場景 | 問題 | 對策 | 驗證數字 |
|---|---|---|---|
| 演奏間隙、停下來調旋鈕 | 靜音汙染特徵 | 靜音閘（RMS<門檻的 frame 不更新 EMA），分數凍結在最後值 | — |
| 撥弦 attack 瞬間 | 分數單點尖波 | 顯示端 median-9 濾波（突波進 p95 不進中位數） | 抖動 -20% |
| 邊轉旋鈕邊看分數 | 反應要快又要穩 | 固定 EMA(α=0.06)+median；實測不需自適應窗 | settle 0.4~0.75s |
| 使用者彈不準／彈不同內容 | 分數會不會失真 | 評分無時間對齊、比平均頻譜形狀，內容天然不敏感 | 換樂句仍 98.2 |
| 彈錯把位（高八度） | 分數下滑被誤讀成 tone 問題 | F0 音域守衛（F0 與 tone 解耦）→ 顯示換把位警告 | 高八度 0.73⚠、爛tone 0.26 不誤報 |
| chorus/flanger 等調變效果 | 時間平均頻譜看不到（盲區） | fine_flux 中位數（細結構連續漂移 vs 換音符稀疏跳變） | 分離度 7.4/7.6 |
| compressor | 同上盲區 | env_DR（包絡 p95/p20） | 分離度 5.1 |
| delay | 同上盲區＋想知道延遲時間 | cepstrum 峰（16384 點 FFT 每秒一次） | 280/150ms 誤差 0ms |
| 使用者亂調、agent 建議推過頭 | 分數下降卻重複同樣建議 | agent 帶歷史：上輪建議 vs 實際變化比對，會反向修正 | 5 輪收斂 73.6→95.5 |
| Demo 現場斷網 | LLM 叫不到 | 評分本來就在板端；建議退回規則引擎 | — |
| reference 段落較長（真實歌曲 5~20 秒） | 單條 EMA 會偏重段落尾端、描述子與 live 統計量不一致 | 兩種統計量分工：瞬時 EMA 給即時顯示（會隨段內內容 ±數分波動，屬設計行為）；`run_segment()`「EMA 快照全段平均」給 reference 建立與 agent 每輪量測（整段等權重、同統計量可直接比） | 段落 API 自比=100、agent 恢復 5 輪收斂 |

設計原則：每個對策都有對應實驗（exp_*.py），失敗的路徑也保留在註解裡
（例如：自適應 EMA 無法區分換音符與轉旋鈕、能量重心音域守衛被 tone 汙染、
MFCC 自相似度與 onset ACF 偵測 delay 漏報的原因）。

## 檔案導覽

```
synth.py            測試音訊合成（Karplus-Strong + 破音 + tone EQ + cab）
board_rt.py         ★板端參考實作 BoardToneMeter（C++ 移植的 1:1 藍本）
                    含 mel 表輸出成 C header（out/mel_table.h）
agent.py            ★ToneCoachAgent 多輪調音教練（LLM/規則雙 policy）
analyze.py          雲端完整評分（CQT+MFCC，當板端的驗證基準）
server.py           Flask：/coach /advise /analyze + 手機頁 /ui /score
ui.html             手機儀表板（移植時整份塞進 .ino 字串）
board_sim.py        早期板端 STFT 上傳模擬（已被 board_rt 取代，留作紀錄）
validate.py         雲端評分鑑別度驗證
validate_rt.py      板端 vs 雲端一致性（r=0.999）+ 即時爬升驗證
exp_tracking.py     追蹤延遲實驗（步階/連續旋鈕）
exp_timedomain.py   時域 vs 頻域旋鈕偵測（crest 對 gain sep=3.7）
exp_timefx.py       時變效果盲區 + fine_flux/env_DR
exp_xcorr.py        delay 偵測三法比較（cepstrum 勝出）
exp_register.py     內容敏感度 + F0 音域守衛
tests/test_all.py   全套 unit tests（35 項）
amb82_recorder/
  amb82_tone_meter.ino   ★板端即時版（主線，待實機測試）
  amb82_recorder.ino     錄音上傳版（備用方案）
out/                生成的音檔、圖、profile、mel_table.h
```

## 怎麼跑

```bash
pip install numpy scipy librosa soundfile matplotlib flask
python3 synth.py          # 生成測試音檔
python3 board_rt.py       # 板端評分模擬
python3 agent.py          # agent 閉環調音模擬
python3 -m unittest tests.test_all -v    # 全套測試
python3 server.py         # 起 server 後手機/瀏覽器開 http://<ip>:5000/ui
# LLM 建議：export ANTHROPIC_API_KEY=... 後 /coach 走 Claude API
```

## 關於「要不要改寫成 C++」

**板子本來就不跑 Python——該是 C++ 的部分已經是 C++。** 分工如下：

- **板端（必須 C++）**：`amb82_tone_meter.ino` 就是板端實作，依官方 Arduino
  SDK API 撰寫。`board_rt.py` 的角色是它的「可驗證藍本」：兩者邏輯 1:1，
  所有演算法決策（α、門檻、median 窗口）先在 Python 裡用實驗定好，
  C++ 照抄常數即可。mel filterbank 由 Python 預先算好輸出成
  `mel_table.h` 常數表，板上不需要任何浮點超越函式以外的複雜運算。
  待實機完成的只有三處：audio callback 掛法、CMSIS-DSP rfft 的輸出格式
  對齊、ref_profile 從 SD 卡載入。
- **雲端 server（留 Python 即可）**：跑在筆電/雲端主機上，瓶頸是 LLM API
  的 1~3 秒網路延遲，不是 Python 本身；/coach 只做 JSON 組裝，耗時 <1ms。
  改寫 C++ 沒有收益。
- **速度疑慮的量化**：板端運算量為 1024 點 FFT × 31.25 次/秒 + 32×513
  查表乘加，在 500MHz Cortex-M33 上估 <5% CPU；Python 模擬在 PC 上
  即時率約數十倍於實時。實機上第一件事就是用 micros() 量 processFrame()
  耗時確認 <<32ms（已列待辦）。

## 已知限制

- 時變效果三特徵已實驗驗證，但尚未整合進板端 profile 與評分公式。
- 音域守衛門檻（0.65 八度）用合成音校定，餘裕偏窄，實機須用真吉他重校。
- 效果模擬（chorus/delay/comp）為簡化實作，僅供特徵驗證。
- /analyze 收 MP4/AAC 需系統有 ffmpeg；收 WAV 不需要。
- 多樂器情境需在 server 端前接音源分離（規劃中，未實作）。
- reference 段落建議 5~20 秒、tone 一致的樂句：pipeline 是串流式、長度本身
  無上限，但一段裡混了不同 tone（主歌+副歌）會讓 profile 失去意義。
  短於 ~1 秒會因 EMA 暖機取樣不足而被 run_segment 拒絕。
