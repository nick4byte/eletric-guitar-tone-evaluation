# -*- coding: utf-8 -*-
"""
exp_xcorr.py — delay 偵測：相關族方法的比較（Nick 的交相關提案 -> cepstrum 成功）

嘗試過的三個相關族方法與結果：
  1. MFCC 序列自相似度 S(lag)=mean_t cos(mfcc_t, mfcc_{t+lag})：漏報。
     原因：frame 是「直達音+回聲」的混合，直達音主導音色，相關被稀釋。
  2. onset 包絡自相關（8ms 解析度）：漏報。
     原因：隨機樂句的平均音符間隔(~375ms)仍形成節奏底噪；
     且吉他 sustain 長，回聲 onset 被還在響的直達音遮蔽。
  3. 倒頻譜 cepstrum（本檔結論方法）：成功。
     回聲使 log 頻譜出現週期 1/delay 的漣漪，cepstrum 在 quefrency=delay 出峰。
     實測：280ms 估 280ms、150ms 估 150ms（誤差 0ms），
     峰突出度 x89/x122 vs 無 delay 底噪 x22~27。
     板端成本：16384 點 FFT（需覆蓋 >2x 最大延遲），每秒跑一次即可。

測試訊號用「不重複的隨機樂句」——先前 env-ACF 失敗的另一主因是
測試音訊為同一段 riff 循環，本身的週期性把回聲峰淹掉；真實演奏不會循環。
"""
import numpy as np
from scipy.fftpack import dct
from synth import karplus_strong, tone_chain, SR
from board_rt import mel_filterbank, N_FFT, HOP
from exp_timefx import fx_delay, fx_chorus, REF_SET

FB = mel_filterbank()
WIN = np.hanning(N_FFT).astype(np.float32)

def random_phrase(seed, dur=6.0):
    """E 小調五聲音階隨機樂句（不重複、不循環）"""
    rng = np.random.default_rng(seed)
    scale = [82.41, 98.0, 110.0, 123.47, 146.83, 164.81]  # E G A B D E
    parts, t = [], 0.0
    np.random.seed(seed)
    while t < dur:
        d = rng.uniform(0.25, 0.55)
        f = scale[rng.integers(len(scale))]
        parts.append(karplus_strong(f, d) + 0.6 * karplus_strong(f * 1.5, d))
        t += d
    y = np.concatenate(parts)[: int(dur * SR)]
    y = y / np.max(np.abs(y))
    return tone_chain(y, **REF_SET)

def mfcc_series(y):
    x = y.astype(np.float32)
    out = []
    for i in range(0, len(x) - N_FFT, HOP):
        fr = x[i:i + N_FFT]
        if np.sqrt(np.mean(fr ** 2)) < 1e-3:
            out.append(None); continue
        p = np.abs(np.fft.rfft(fr * WIN)) ** 2
        lm = np.log10(FB @ p + 1e-9)
        out.append(dct(lm, type=2, norm="ortho")[1:14])   # MFCC 13（去 c0）
    return out

def self_similarity(y, lag_min=0.08, lag_max=0.5):
    m = mfcc_series(y)
    lags = np.arange(int(lag_min * SR / HOP), int(lag_max * SR / HOP))
    S = np.zeros(len(lags))
    for j, L in enumerate(lags):
        vals = []
        for t in range(len(m) - L):
            a, b = m[t], m[t + L]
            if a is None or b is None:
                continue
            vals.append(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        S[j] = np.mean(vals) if vals else 0
    return lags * HOP / SR, S

def peak_info(lag_s, S):
    i = int(np.argmax(S))
    med = np.median(S)
    return lag_s[i], S[i], S[i] - med     # 峰位置、峰值、峰突出度

if __name__ == "__main__":   # import 時不跑實驗
    dry = random_phrase(seed=1)
    cases = {
        "dry（無delay）": dry,
        "另一句 dry": random_phrase(seed=2),
        "delay 280ms": fx_delay(dry, time_ms=280),
        "delay 150ms": fx_delay(dry, time_ms=150),
        "chorus（不該出峰）": fx_chorus(dry),
    }

    print(f"{'case':<20}{'峰位置(ms)':<12}{'峰突出度':<10}判定")
    print("-" * 56)
    base_prom = None
    for name, y in cases.items():
        lag_s, S = self_similarity(y)
        pos, val, prom = peak_info(lag_s, S)
        if "dry" in name and base_prom is None:
            base_prom = prom
        detected = prom > 2.5 * base_prom
        truth = "280" if "280" in name else ("150" if "150" in name else None)
        note = ""
        if detected and truth:
            err = abs(pos * 1000 - float(truth))
            note = f"偵測到 delay，估計 {pos*1000:.0f}ms（誤差 {err:.0f}ms）"
        elif detected:
            note = "誤報!"
        else:
            note = "無 delay（正確）" if not truth else "漏報!"
        print(f"{name:<20}{pos*1000:<12.0f}{prom:<10.3f}{note}")

# ---------------- 結論方法：cepstrum delay 偵測 ----------------
def cepstrum_peak(y, nfft=16384, hop=8192):
    """長窗平均倒頻譜：回傳 (峰位置秒, 峰值, quefrency 區中位數)"""
    cep_acc = None; cnt = 0
    for i in range(0, len(y) - nfft, hop):
        seg = y[i:i + nfft] * np.hanning(nfft)
        logspec = np.log(np.abs(np.fft.rfft(seg)) + 1e-9)
        cep = np.fft.irfft(logspec)
        cep_acc = cep if cep_acc is None else cep_acc + cep
        cnt += 1
    cep = cep_acc / cnt
    q = np.arange(len(cep)) / SR
    m = (q > 0.08) & (q < 0.5)
    i = np.argmax(np.abs(cep[m]))
    return q[m][i], abs(cep[m][i]), np.median(np.abs(cep[m]))

if __name__ == "__main__":
    print("\n=== 結論方法: cepstrum ===")
    print(f"{'case':<20}{'峰位置(ms)':<12}{'峰值':<10}突出度(峰/中位)")
    for name, y in cases.items():
        pos, pk, med = cepstrum_peak(y)
        print(f"{name:<20}{pos*1000:<12.0f}{pk:<10.4f}x{pk/med:.1f}")
