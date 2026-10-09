# -*- coding: utf-8 -*-
"""
exp_tracking.py — 快迴圈追蹤延遲實驗（結論版）

問題：使用者要「邊轉旋鈕邊看到分數跟著動」，settle 要 <1 秒。

結論（實測）：
  1. 慢窗 α=0.06 的「分數」步階 settle 實測 0.4~0.6s —— 遠快於特徵 EMA
     時間常數的直覺估算(≈2s)，因為 cosine 相似度在頻譜主形狀移過去後就
     快速到位，不需要等 EMA 完全收斂。
  2. 顯示端加 median-9 濾波（0.29s 窗）：settle 仍 <0.6s，穩態抖動再降 ~20%。
  3. 負面結果：曾嘗試「自適應 EMA」（偵測頻譜形狀變化加速窗口），
     實測正常演奏的形狀分歧底噪(0.213)與轉旋鈕後(0.204)無法區分——
     換音符本身的頻譜變化就跟轉旋鈕一樣大，此路不通，故採固定窗+median。

實驗：
  A) 步階到滿分 (far -> ref)        — 一般情境
  B) 步階到中間值 (far -> mid~90分) — 排除 100 分天花板效應的誠實量測
  C) 連續轉旋鈕 5 秒                — 分數應平滑跟隨、停下時已到位
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from synth import riff, tone_chain
from board_rt import BoardToneMeter, build_reference_profile, HOP, SR

REF_SET = dict(gain_db=24, treble_db=5, mid_db=-2, cab_cutoff=5500)
USR_SET = dict(gain_db=8, treble_db=-4, mid_db=2, cab_cutoff=3200)
MID_SET = {k: USR_SET[k] + 0.6 * (REF_SET[k] - USR_SET[k]) for k in REF_SET}

def render(settings, dur=4.0):
    np.random.seed(42)
    y = tone_chain(riff(), **settings)
    pcm = (y * 32767).astype(np.int16)
    reps = int(np.ceil(dur * SR / len(pcm)))
    return np.tile(pcm, reps)[: int(dur * SR)]

def run_meter(pcm, ref_prof, med=1, **kw):
    m = BoardToneMeter(ref_profile=ref_prof, **kw)
    times, scores = [], []
    for i in range(0, len(pcm) - HOP, HOP):
        m.push_samples(pcm[i:i + HOP])
        s = m.get_display_score(med=med) if med > 1 else m.get_score()
        if s is not None:
            times.append((i + HOP) / SR)
            scores.append(s)
    return np.array(times), np.array(scores)

def settle_time(times, scores, t_step, tol=3.0, hold=0.5):
    final = scores[times > times[-1] - 1.5].mean()
    after = times > t_step
    t_a, s_a = times[after], scores[after]
    need = int(hold / (HOP / SR))
    ok = np.abs(s_a - final) <= tol
    for i in range(len(ok) - need):
        if ok[i:i + need].all():
            return t_a[i] - t_step, final
    return np.inf, final

ref_prof = build_reference_profile()
T_STEP = 4.0

print(f"{'experiment':<28}{'settle(s)':<11}{'穩態抖動':<9}終值")
results = {}
for name, target, med in [("A far->ref  raw", REF_SET, 1),
                          ("A far->ref  median9", REF_SET, 9),
                          ("B far->mid  raw", MID_SET, 1),
                          ("B far->mid  median9", MID_SET, 9)]:
    pcm = np.concatenate([render(USR_SET, T_STEP), render(target, T_STEP)])
    t, s = run_meter(pcm, ref_prof, med=med)
    st, final = settle_time(t, s, T_STEP)
    jit = s[(t > 6) & (t < 7.8)].std()
    results[name] = (t, s, st, jit, final)
    print(f"{name:<28}{st:<11.2f}{jit:<9.2f}{final:.1f}")

ok = all(v[2] <= 1.0 for v in results.values())
assert ok, "有情境 settle > 1s!"
print("✓ 所有步階情境 settle <= 1.0s（含非飽和的中間值步階）")

# ---- C) 連續轉旋鈕 ----
BLOCK, SWEEP_T, HOLD_T = 0.25, 5.0, 2.0
BS = int(BLOCK * SR)
N_BLK = int(SWEEP_T / BLOCK)
blocks = []
for k in range(N_BLK + int(HOLD_T / BLOCK)):
    u = min(k / N_BLK, 1.0)
    st_ = {kk: USR_SET[kk] + u * (REF_SET[kk] - USR_SET[kk]) for kk in REF_SET}
    np.random.seed(42)
    y = tone_chain(riff(), **st_)
    full = np.tile((y * 32767).astype(np.int16), 10)
    blocks.append(full[k * BS:(k + 1) * BS])      # 連續演奏位置切片
pcm_sweep = np.concatenate(blocks)
t_sw, s_sw = run_meter(pcm_sweep, ref_prof, med=9)
final_sw = s_sw[t_sw > t_sw[-1] - 1.0].mean()
at_stop = s_sw[np.argmin(np.abs(t_sw - SWEEP_T))]
at_settle = s_sw[np.argmin(np.abs(t_sw - (SWEEP_T + 0.75)))]
print(f"\nC 連續轉旋鈕: 停下瞬間 {at_stop:.1f} / 停下後0.75s {at_settle:.1f} "
      f"/ 終值 {final_sw:.1f}")
assert abs(at_settle - final_sw) < 4, "旋鈕停下後 0.75s 分數仍未到位!"
print("✓ 邊轉邊跟：停下後 0.75s（即 settle 時間）內分數到達終值 ±4")

# ---- 圖 ----
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
t, s, st, jit, _ = results["B far->mid  raw"]
axes[0].plot(t, s, color="#ccc", lw=1, label=f"raw score (settle {st:.2f}s)")
t, s, st, jit, _ = results["B far->mid  median9"]
axes[0].plot(t, s, color="#2a9d8f", lw=1.6,
             label=f"median-9 display (settle {st:.2f}s, jitter {jit:.1f})")
axes[0].axvline(T_STEP, color="gray", ls="--", lw=1)
axes[0].text(T_STEP + 0.07, axes[0].get_ylim()[0] + 2, "tone switched", color="gray", fontsize=8)
axes[0].set_xlabel("Time (s)"); axes[0].set_ylabel("Score")
axes[0].set_title("Step response to mid-range target (no ceiling)")
axes[0].legend(fontsize=8, loc="lower right")

axes[1].plot(t_sw, s_sw, color="#e76f51", lw=1.6)
axes[1].axvspan(0, SWEEP_T, color="gray", alpha=0.08)
axes[1].text(1.6, axes[1].get_ylim()[0] + 2, "knob turning (5s sweep)", color="gray", fontsize=8)
axes[1].set_xlabel("Time (s)"); axes[1].set_ylabel("Score (median-9)")
axes[1].set_title("Score tracks WHILE knob is turning")
plt.tight_layout()
plt.savefig("out/tracking.png", dpi=110)
print("wrote out/tracking.png")
