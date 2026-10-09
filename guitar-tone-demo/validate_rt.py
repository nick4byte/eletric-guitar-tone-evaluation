# -*- coding: utf-8 -*-
"""
validate_rt.py — 驗證板端即時評分
  1) 一致性：掃 11 組 tone 設定，板端分數 vs 雲端分數 的相關性
  2) 即時旋鈕情境：模擬使用者每 2.5 秒把旋鈕往原曲設定轉一步，
     分數時間線應一路爬升（Spearman 單調性檢查）
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr

from synth import riff, tone_chain
from analyze import score as cloud_score
from board_rt import BoardToneMeter, build_reference_profile, HOP

REF_SET = dict(gain_db=24, treble_db=5, mid_db=-2, cab_cutoff=5500)
USR_SET = dict(gain_db=8, treble_db=-4, mid_db=2, cab_cutoff=3200)

def make(settings):
    np.random.seed(42)
    y = tone_chain(riff(), **settings)
    return (y * 32767).astype(np.int16)

def lerp_settings(t):
    """t=0 使用者原設定, t=1 原曲設定"""
    return {k: USR_SET[k] + t * (REF_SET[k] - USR_SET[k]) for k in REF_SET}

ref_pcm = make(REF_SET)
prof = build_reference_profile()

# ---------- 1) 板端 vs 雲端 分數一致性 ----------
ts = np.linspace(0, 1, 11)
board_scores, cloud_scores = [], []
for t in ts:
    pcm = make(lerp_settings(t))
    m = BoardToneMeter(ref_profile=prof)
    m.push_samples(pcm)
    board_scores.append(m.get_score())
    s, _ = cloud_score(ref_pcm.astype(np.float32) / 32768,
                       pcm.astype(np.float32) / 32768)
    cloud_scores.append(s)

pr = pearsonr(board_scores, cloud_scores)[0]
sp = spearmanr(board_scores, cloud_scores)[0]
print("t(0=使用者,1=原曲)  板端分數  雲端分數")
for t, b, c in zip(ts, board_scores, cloud_scores):
    print(f"  {t:4.1f}          {b:6.1f}   {c:6.1f}")
print(f"\n板端 vs 雲端: Pearson r={pr:.3f}, Spearman ρ={sp:.3f}")
assert sp > 0.95, "板端與雲端分數排序不一致!"
print("✓ 一致性驗證通過（板端輕量評分可代表雲端完整分析）")

# ---------- 2) 即時旋鈕情境 ----------
# 使用者每彈一輪 riff(2.5s) 就把旋鈕轉近原曲一步，共 6 步
steps = np.linspace(0, 1, 6)
session = np.concatenate([make(lerp_settings(t)) for t in steps])
meter = BoardToneMeter(ref_profile=prof)
times, scores = [], []
for i in range(0, len(session) - HOP, HOP):
    meter.push_samples(session[i:i + HOP])
    s = meter.get_score()
    if s is not None:
        times.append((i + HOP) / 16000)
        scores.append(s)

# 每一步結束時刻的分數應遞增
seg = len(session) / len(steps) / 16000
step_end_scores = [scores[min(int((k + 1) * seg / (HOP / 16000)) - 2, len(scores) - 1)]
                   for k in range(len(steps))]
mono = spearmanr(range(len(steps)), step_end_scores)[0]
print(f"\n即時情境各步驟分數: {[round(s,1) for s in step_end_scores]}")
print(f"單調性 Spearman ρ={mono:.3f}")
assert mono > 0.9, "即時分數未隨旋鈕接近原曲而上升!"
print("✓ 即時模式驗證通過（旋鈕越接近原曲設定，分數即時爬升）")

# ---------- 圖 ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
axes[0].plot(cloud_scores, board_scores, "o-", color="#2a9d8f")
axes[0].plot([0, 100], [0, 100], "--", color="gray", lw=1)
axes[0].set_xlabel("Cloud score (full audio, CQT+MFCC)")
axes[0].set_ylabel("Board score (int16 FFT + log-mel EMA)")
axes[0].set_title(f"Board vs Cloud consistency (r={pr:.3f})")

axes[1].plot(times, scores, color="#e76f51", lw=1.5)
for k, t_edge in enumerate(np.arange(1, len(steps)) * seg):
    axes[1].axvline(t_edge, color="gray", ls=":", lw=0.8)
axes[1].set_xlabel("Time (s)   [dotted lines = knob adjustments]")
axes[1].set_ylabel("Real-time score")
axes[1].set_title("Live knob-tuning session: score climbs toward reference")
axes[1].set_ylim(0, 105)
plt.tight_layout()
plt.savefig("out/validation_rt.png", dpi=110)
print("wrote out/validation_rt.png")
