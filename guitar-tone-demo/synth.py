# -*- coding: utf-8 -*-
"""
synth.py — 產生 demo 用的兩段音訊（同一段 riff、不同 tone 設定）
  reference.wav : 「原曲」高 gain、亮一點的破音 tone
  user.wav      : 「使用者」低 gain、較悶的 tone
用 Karplus-Strong 撥弦合成 + waveshaping 破音 + tone EQ + cab 模擬低通。
取樣率 16 kHz、16-bit mono — 對齊 AMB82-mini 錄音常用設定。
"""
import numpy as np
import soundfile as sf
from scipy import signal

SR = 16000

def karplus_strong(freq, dur, sr=SR, damp=0.996):
    n = int(sr * dur)
    period = int(round(sr / freq))
    buf = np.random.uniform(-1, 1, period)
    out = np.zeros(n)
    for i in range(n):
        out[i] = buf[i % period]
        buf[i % period] = damp * 0.5 * (buf[i % period] + buf[(i + 1) % period])
    env = np.exp(-np.linspace(0, 3.0, n))
    return out * (0.3 + 0.7 * env)

def riff(sr=SR):
    # 簡單 power-chord riff: E3-G3-A3 (根音 + 五度)
    notes = [(82.41, 0.5), (82.41, 0.25), (98.0, 0.5), (110.0, 0.75), (82.41, 0.5)]
    parts = []
    for f, d in notes:
        root = karplus_strong(f, d)
        fifth = karplus_strong(f * 1.5, d) * 0.7
        parts.append(root + fifth)
    x = np.concatenate(parts)
    return x / np.max(np.abs(x))

def tone_chain(x, gain_db, treble_db, mid_db, cab_cutoff, sr=SR):
    """效果鏈：前級 gain -> tanh 破音 -> tone EQ -> cab 低通"""
    g = 10 ** (gain_db / 20)
    y = np.tanh(g * x) / np.tanh(g)          # waveshaping distortion
    # treble shelf (~3kHz) 與 mid peak (~800Hz) 用二階濾波近似
    for fc, db, kind in [(3000, treble_db, "high"), (800, mid_db, "peak")]:
        if abs(db) < 0.1:
            continue
        if kind == "high":
            b, a = signal.iirfilter(2, fc / (sr / 2), btype="highpass")
        else:
            b, a = signal.iirpeak(fc / (sr / 2), Q=1.0)
        shaped = signal.lfilter(b, a, y)
        y = y + (10 ** (db / 20) - 1) * shaped
    # cab sim: 低通
    b, a = signal.butter(4, cab_cutoff / (sr / 2), btype="lowpass")
    y = signal.lfilter(b, a, y)
    return y / np.max(np.abs(y)) * 0.9

def main():
    np.random.seed(42)
    x = riff()
    # 原曲 tone：高 gain、亮、cab 開闊
    ref = tone_chain(x, gain_db=24, treble_db=5, mid_db=-2, cab_cutoff=5500)
    # 使用者 tone：gain 不夠、悶、cab 窄
    np.random.seed(42)  # 同一段演奏
    usr = tone_chain(riff(), gain_db=8, treble_db=-4, mid_db=2, cab_cutoff=3200)
    sf.write("out/reference.wav", (ref * 32767).astype(np.int16), SR, subtype="PCM_16")
    sf.write("out/user.wav", (usr * 32767).astype(np.int16), SR, subtype="PCM_16")
    print("wrote out/reference.wav, out/user.wav  (16kHz / 16-bit PCM)")

if __name__ == "__main__":
    main()
