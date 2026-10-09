# -*- coding: utf-8 -*-
"""
exp_timefx.py — 驗證：現有評分對「時變類效果」是否為盲區？補什麼特徵能看見？

問題（Nick）：效果鏈不只 gain/EQ，還有 flanger、delay、modulation、compressor
這類時變/動態效果。現有特徵是「時間平均的頻譜形狀」(logmel EMA)——
flanger 的掃動梳狀濾波被平均抹掉、delay 的回聲結構在平均頻譜裡幾乎不見。

實驗：
  1) 盲區驗證：同一個 tone 加上 chorus/flanger/delay/compressor，
     用現有分數比對「無效果版」——若分數仍接近 100，證明盲區存在。
  2) 補救特徵（板端全部便宜）：
     - mod_depth[32] : 每個 mel band 的 log 能量在時間上的標準差
                       （flanger/chorus/phaser 的掃動會讓特定頻段起伏）
     - env_acf       : frame RMS 包絡的自相關（delay 的回聲時間會出峰）
     - env_dr        : 包絡動態範圍 p95/p20（compressor 壓縮它）
  3) 區分性驗證：這些特徵對「換音符」要穩定（同 tone 兩次演奏距離小），
     對「開效果」要敏感（距離大）——不然又是另一個分不開的偵測器。
"""
import numpy as np
from synth import riff, tone_chain
from board_rt import mel_filterbank, BoardToneMeter, build_reference_profile, N_FFT, HOP, SR

REF_SET = dict(gain_db=24, treble_db=5, mid_db=-2, cab_cutoff=5500)

# ---------------- 時變效果（demo 用的簡化實作） ----------------
def frac_delay(y, d_samples):
    """時變分數延遲（線性內插）"""
    n = np.arange(len(y))
    idx = n - d_samples
    i0 = np.clip(np.floor(idx).astype(int), 0, len(y) - 1)
    i1 = np.clip(i0 + 1, 0, len(y) - 1)
    w = idx - i0
    out = (1 - w) * y[i0] + w * y[i1]
    out[idx < 0] = 0
    return out

def fx_chorus(y, sr=SR, rate=0.8, depth_ms=2.5, base_ms=7.5, mix=0.6):
    t = np.arange(len(y)) / sr
    d = (base_ms + depth_ms * np.sin(2 * np.pi * rate * t)) * sr / 1000
    return (y + mix * frac_delay(y, d)) / (1 + mix)

def fx_flanger(y, sr=SR, rate=0.3, depth_ms=2.0, base_ms=3.0, fb=0.5, mix=0.7):
    t = np.arange(len(y)) / sr
    d = (base_ms + depth_ms * np.sin(2 * np.pi * rate * t)) * sr / 1000
    wet = frac_delay(y, d)
    wet = wet + fb * frac_delay(wet, d)      # 簡化 feedback
    return (y + mix * wet) / (1 + mix)

def fx_delay(y, sr=SR, time_ms=280, fb=0.45, mix=0.5):
    d = int(time_ms * sr / 1000)
    out = y.copy()
    buf = y.copy()
    for k in range(1, 4):
        buf = np.concatenate([np.zeros(d), buf[:-d]]) * fb
        out = out + mix * buf / fb * (fb ** k)
    return out / np.max(np.abs(out)) * np.max(np.abs(y))

def fx_compressor(y, sr=SR, thresh=0.25, ratio=4.0, atk_ms=10, rel_ms=120):
    a_atk = np.exp(-1 / (atk_ms * sr / 1000))
    a_rel = np.exp(-1 / (rel_ms * sr / 1000))
    env = 0.0; gains = np.empty_like(y)
    ax = np.abs(y)
    for i in range(len(y)):
        a = a_atk if ax[i] > env else a_rel
        env = a * env + (1 - a) * ax[i]
        if env > thresh:
            target = thresh * (env / thresh) ** (1 / ratio)
            gains[i] = target / (env + 1e-9)
        else:
            gains[i] = 1.0
    out = y * gains
    return out / np.max(np.abs(out)) * np.max(np.abs(y))

# ---------------- 特徵 ----------------
FB = mel_filterbank()
WIN = np.hanning(N_FFT).astype(np.float32)

def frame_series(pcm):
    x = pcm.astype(np.float32) / 32768.0
    logmels, rms = [], []
    for i in range(0, len(x) - N_FFT, HOP):
        fr = x[i:i + N_FFT]
        r = np.sqrt(np.mean(fr ** 2))
        if r < 1e-3:
            continue
        rms.append(r)
        p = np.abs(np.fft.rfft(fr * WIN)) ** 2
        logmels.append(np.log10(FB @ p + 1e-9))
    return np.array(logmels), np.array(rms)

def frame_series_lin(pcm):
    """513-bin 線性頻率 log 功率序列（chorus/flanger 的梳狀移動需要細解析度）"""
    x = pcm.astype(np.float32) / 32768.0
    specs, rms = [], []
    for i in range(0, len(x) - N_FFT, HOP):
        fr = x[i:i + N_FFT]
        r = np.sqrt(np.mean(fr ** 2))
        if r < 1e-3:
            continue
        rms.append(r)
        p = np.abs(np.fft.rfft(fr * WIN)) ** 2
        specs.append(np.log10(p + 1e-12))
    return np.array(specs), np.array(rms)

def temporal_features(pcm):
    from scipy.ndimage import uniform_filter1d
    lin, rms = frame_series_lin(pcm)
    lin_c = lin - lin.mean(axis=1, keepdims=True)
    # 1) 細結構 flux 中位數：去掉平滑包絡後的梳狀/諧波「紋理」逐 frame 變化量。
    #    chorus/flanger 讓紋理「連續漂移」-> 中位數升高；
    #    換音符是「稀疏跳變」-> 只影響 p95，不動中位數。
    fs = lin_c - uniform_filter1d(lin_c, size=15, axis=1)
    flux = np.mean(np.abs(np.diff(fs, axis=0)), axis=1)
    fine_flux = float(np.median(flux))
    # 2) 包絡動態範圍 p95/p20（compressor 壓它、delay 墊高谷底也動它）
    env_dr = float(np.percentile(rms, 95) / (np.percentile(rms, 20) + 1e-9))
    return fine_flux, env_dr

def mod_distance(f1, f2):
    """兩個通道的 log-ratio 距離（0=相同）"""
    return abs(np.log(f1[0] / f2[0])), abs(np.log(f1[1] / f2[1]))

def spec_score(ref_pcm, pcm, ref_prof):
    m = BoardToneMeter(ref_profile=ref_prof)
    m.push_samples(pcm)
    return m.get_score()

# ---------------- 實驗 ----------------
def render(seed=42, dur=6.0):
    np.random.seed(seed)
    y = tone_chain(riff(), **REF_SET)
    reps = int(np.ceil(dur * SR / (len(y))))
    return np.tile(y, reps)[: int(dur * SR)]

if __name__ == "__main__":   # 被 import 時只提供效果函式，不跑實驗
    ref_prof = build_reference_profile()
    dry = render(seed=42)
    dry_pcm = (dry * 32767).astype(np.int16)
    # 「換音符對照組」：同 tone、不同隨機種子的演奏（模擬彈不同內容）
    other_take = render(seed=7)
    cases = {
        "same tone, 另一次演奏": (other_take * 32767).astype(np.int16),
        "chorus":     (fx_chorus(dry) * 32767).astype(np.int16),
        "flanger":    (fx_flanger(dry) * 32767).astype(np.int16),
        "delay 280ms":(fx_delay(dry) * 32767).astype(np.int16),
        "compressor": (fx_compressor(dry) * 32767).astype(np.int16),
    }

    f_dry = temporal_features(dry_pcm)
    print(f"{'case':<22}{'現有分數':<10}{'fine_flux差':<12}{'env_DR差'}")
    print("-" * 54)
    base_score = spec_score(dry_pcm, dry_pcm, ref_prof)
    print(f"{'(自己 vs 自己)':<22}{base_score:<10}{'0.000':<12}0.000")
    rows = {}
    for name, pcm in cases.items():
        s = spec_score(dry_pcm, pcm, ref_prof)
        dff, ddr = mod_distance(f_dry, temporal_features(pcm))
        rows[name] = (s, dff, ddr)
        print(f"{name:<22}{s:<10}{dff:<12.3f}{ddr:.3f}")

    print("\n判讀（分離度 = 效果造成的距離 ÷ 換演奏的底噪距離，>2 可用）：")
    base = rows["same tone, 另一次演奏"]
    for name in ["chorus", "flanger", "delay 280ms", "compressor"]:
        s, dff, ddr = rows[name]
        blind = s >= 90
        seps = {"fine_flux": dff / (base[1] + 1e-9),
                "env_DR": ddr / (base[2] + 1e-9)}
        det = [f"{k}(sep={v:.1f})" for k, v in seps.items() if v > 2]
        print(f"  {name:<14} 現有分數{'看不到(' + str(s) + ')' if blind else '略有反應(' + str(s) + ')'}"
              f" -> 新特徵: {', '.join(det) if det else '也分不出'}")
