# -*- coding: utf-8 -*-
"""
exp_timedomain.py — 驗證假設：時域特徵能否區分「換音符」vs「轉旋鈕」？

背景：頻譜形狀分歧偵測失敗（換音符與轉旋鈕的變化量同量級 0.21 vs 0.20）。
假設（Nick）：時域特徵對音符變化較不敏感、對效果電路變化敏感，應能分開。

候選時域特徵（都是板端一個迴圈能算完的便宜運算）：
  - crest  = frame 峰值 / frame RMS（破音壓縮程度，gain 的代理）
  - zcr    = zero-crossing rate（高頻含量的代理，treble/cab 相關）

實驗方法：
  每個特徵走 EMA(α=0.1)，量兩個數：
    noise floor = 穩定演奏 6 秒內 EMA 的標準差（換音符造成的抖動）
    knob shift  = 旋鈕步階後 EMA 的位移量
  分離度 separation = |shift| / noise_floor，>3 即可用作偵測器。
  對照組：先前失敗的頻譜形狀分歧（logmel shape divergence）。
"""
import numpy as np
from synth import riff, tone_chain
from board_rt import mel_filterbank, N_FFT, HOP, SR

FAR = dict(gain_db=8, treble_db=-4, mid_db=2, cab_cutoff=3200)
STEPS = {
    "gain 8->24dB":    dict(FAR, gain_db=24),
    "treble -4->+5dB": dict(FAR, treble_db=5),
    "cab 3200->5500":  dict(FAR, cab_cutoff=5500),
    "mid +2->-2dB":    dict(FAR, mid_db=-2),
}

def render(settings, dur):
    np.random.seed(42)
    y = tone_chain(riff(), **settings)
    pcm = (y * 32767).astype(np.int16)
    reps = int(np.ceil(dur * SR / len(pcm)))
    return np.tile(pcm, reps)[: int(dur * SR)]

FB = mel_filterbank()
WIN = np.hanning(N_FFT).astype(np.float32)

def frame_features(pcm):
    """逐 frame 算時域特徵 + logmel（對照組）"""
    x = pcm.astype(np.float32) / 32768.0
    out = {"t": [], "crest": [], "zcr": [], "logmel": []}
    for i in range(0, len(x) - N_FFT, HOP):
        fr = x[i:i + N_FFT]
        rms = np.sqrt(np.mean(fr ** 2))
        if rms < 1e-3:
            continue
        out["t"].append((i + N_FFT) / SR)
        out["crest"].append(np.max(np.abs(fr)) / rms)
        out["zcr"].append(np.mean(np.abs(np.diff(np.signbit(fr)))))
        p = np.abs(np.fft.rfft(fr * WIN)) ** 2
        out["logmel"].append(np.log10(FB @ p + 1e-9))
    return {k: np.array(v) for k, v in out.items()}

def ema_series(v, a=0.1):
    out = np.empty_like(v, dtype=np.float64)
    acc = v[0]
    for i, x in enumerate(v):
        acc = (1 - a) * acc + a * x
        out[i] = acc
    return out

def shape_div_series(logmels, a_fast=0.3, a_slow=0.05):
    """對照組：先前失敗的雙 EMA 頻譜形狀分歧"""
    fast = logmels[0].copy(); slow = logmels[0].copy()
    out = []
    for lm in logmels:
        fast = (1 - a_fast) * fast + a_fast * lm
        slow = (1 - a_slow) * slow + a_slow * lm
        f = fast - fast.mean(); s = slow - slow.mean()
        out.append(np.mean(np.abs(f - s)))
    return ema_series(np.array(out), 0.15)

T_PRE, T_POST = 6.0, 4.0
pre = render(FAR, T_PRE)

print(f"{'knob step':<18}{'feature':<10}{'noise floor':<13}{'shift':<10}{'separation'}")
print("-" * 62)
best = {}
for knob, settings in STEPS.items():
    pcm = np.concatenate([pre, render(settings, T_POST)])
    f = frame_features(pcm)
    for feat in ["crest", "zcr"]:
        e = ema_series(f[feat])
        steady = e[(f["t"] > 2) & (f["t"] < T_PRE)]
        after = e[(f["t"] > T_PRE + 1.0)]
        floor = steady.std()
        shift = abs(after.mean() - steady.mean())
        sep = shift / (floor + 1e-12)
        best.setdefault(knob, {})[feat] = sep
        print(f"{knob:<18}{feat:<10}{floor:<13.4f}{shift:<10.4f}{sep:.1f}")
    # 對照組: 頻譜形狀分歧（同一訊號）
    dv = shape_div_series(f["logmel"])
    steady = dv[(f["t"] > 2) & (f["t"] < T_PRE)]
    after = dv[(f["t"] > T_PRE + 0.3) & (f["t"] < T_PRE + 1.3)]
    floor_lvl, after_lvl = steady.mean(), after.mean()
    sep = abs(after_lvl - floor_lvl) / (steady.std() + 1e-12)
    print(f"{'':<18}{'spec-div':<10}{floor_lvl:<13.4f}{after_lvl:<10.4f}{sep:.1f}  (對照)")
    print()

print("結論：")
for knob, feats in best.items():
    usable = [f"{k}(sep={v:.1f})" for k, v in feats.items() if v > 3]
    print(f"  {knob:<18} -> " + (", ".join(usable) if usable else "時域特徵分不開"))
