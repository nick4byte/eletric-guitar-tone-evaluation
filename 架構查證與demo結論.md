# 電吉他 tone 評分系統 — AMB82-mini 規格查證與 demo 結論（2026-10-09）

## 官方規格查證結果（會影響原本構想的三點）

1. **沒有 3.5mm line-in**：AMB82-mini 音訊輸入只有 (a) 板上類比麥克風 (b) I2S 數位輸入（官方範例用 INMP441 I2S 麥克風，pins: SCK=GPIOD_14, WS=GPIOD_17, SD=GPIOD_18）。效果器 line out 要進板子，需要 **line-in ADC 模組（如 PCM1808，I2S 輸出）**，不是 3.5mm 轉接頭。
2. **錄音格式是 MP4(AAC)，不是 WAV**：Arduino SDK 的錄音鏈是 Audio → AAC → MP4Recording 存 SD 卡。原曲參考片段不需要板子解碼——用板端 pipeline 轉成 reference profile（~440 bytes JSON）存板上。
3. **NPU 做不了 STFT**：0.4 TOPS NPU 是 INT8/INT16 CNN 推論引擎。STFT 在 KM4 CPU（CMSIS-DSP），估 <5% CPU。

## 最終架構（雙迴圈：edge 即時評分 + LLM 調音教練 agent）

**評分公式（經真實音訊校正）**：`score = shape − crest_penalty`
- shape = log-mel(32) mean-centered cosine，stretch (cos−0.7)/0.3 → 0-100
- crest_penalty = 16 × max(0, |log2(crest_u/crest_r)| − 0.3)——真實音訊測試發現純形狀分數對破音量近乎失明（clean 加重破音仍 95 分），crest 項把它拉到 65.7；deadband 0.3 容忍正常演奏力度差。板端/段落 API/雲端三處一致。

**兩種統計量分工**：瞬時 EMA(α=0.06) → 即時顯示（settle <0.75s，±數分波動屬設計）；`run_segment()` EMA 快照全段平均 → reference 建立與 agent 每輪量測（整段等權重、同統計量；修掉單條 EMA 偏重尾端＋描述子統計不一致導致 agent 卡 85 分的 bug）。reference 段落建議 5~20 秒 tone 一致樂句。

**快迴圈（板端）**：frame(1024,hop512,16k) → Hann → FFT → mel 查表(32) → log-mel EMA → score → median-9 顯示，0.25s 刷新；靜音閘；F0 音域守衛（>0.65 八度 → 換把位警告）。
**慢迴圈（agent）**：手機頁按鈕 → POST ~440B run_segment 特徵到 /coach → LLM 讀歷史 → 結構化旋鈕指令 JSON。
**顯示**：手機開板子 IP（ui.html）；demo 拓撲＝手機熱點當路由器。
**時間預算**：快迴圈 <0.75s；慢迴圈 2~4s vs 人一輪 ~15s；agent 5 輪收斂。

## 真實音訊測試（September 吉他 cover 0-20s，song_test.py）— 全部通過

- reference profile 正常建立（439B；centroid 713Hz、crest 9.53、F0 錨 193Hz）
- **內容雜訊底線＝91**：同 tone 彈 20-40s 得 91 分（合成音是 98——真歌段落間頻譜差異更大）。可分性判準：tone 錯誤必須低於此線
- 劣化階梯（修掉破音盲區後）：identical 100 / 彈別段 91 / lowpass2.5k 78 / **OD18dB 65.7**（修前 95.1，分不出）/ lowpass1.2k 50.5 ✓
- 規則建議方向正確：悶→調高 Treble；破音過重→降低 Gain ✓
- F0 守衛：同曲不同段偏移 −0.51 八度未誤報，但距門檻 0.65 餘裕小——真實和弦的 F0 中位數偏噪，實機須重校或降為提示性警告
- **新發現限制**：fine_flux 在密集刷弦素材上抓不到 chorus（合成稀疏 riff sep 7.4 → 真歌 ≈0；刷弦本身紋理變化率淹掉調變漂移）——時變效果偵測需長窗調變頻譜法，列延伸
- cepstrum：81ms 峰 x11.3（輕微空間殘響等級，無明顯 delay）

## 合成音驗證（全部在 crest 懲罰後回歸通過）

- 板端 vs 雲端一致性 r=0.999/ρ=1.000；追蹤延遲 settle <1s、停下後 0.75s 到位；agent 5 輪收斂（67.7→95.7）、推過頭自動反向；內容不敏感 98+、音域守衛不誤報；鑑別度 identical 100 / close 96.9 / far 71.4（crest 項令鑑別度更好）
- 旋鈕偵測：crest 對 gain sep=3.7（時域）；EQ 類時域不可偵測
- 時變效果（合成）：fine_flux 7.4/7.6、env_DR 5.1、cepstrum delay 時間估計誤差 0ms

## 品質

- `tests/test_all.py` 36 項全過（~2s）；py_compile + pyflakes 乾淨
- `README.md`：架構、功能清單、訊號場景對策表（12 場景附數字）、C++ 分工（板端本來就是 C++，Python 是藍本＋雲端）、已知限制
- `song_test.py` + `out/song/song_ladder.png`：真實音訊測試可重跑

## 可再延伸

- 時變效果偵測 v2（長窗調變頻譜，解決密集刷弦）；fine_flux/env_DR/cepstrum 整合進 payload；crest-gated 窗口；對話模式；自動觸發；NPU INT8 分類 CNN

## 待辦（實機）

- PCM1808 接 I2S、line level 校正；.ino 實機測試（callback、CMSIS rfft、SD 載 profile、HTTP server）
- micros() 量 processFrame()；F0 守衛門檻真吉他重校（真實和弦下餘裕小）；多樂器 source separation
