# -*- coding: utf-8 -*-
"""
validate.py — 驗證評分系統的鑑別度 + 產生比較圖
測試三個 case：
  A) user = reference 本身        -> 應接近 100
  B) user = 只差一點的 tone        -> 應該高分
  C) user = 差很多的 tone (demo 用) -> 分數最低
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa, librosa.display
from synth import riff, tone_chain, SR
from analyze import score, descriptors

def make(gain, treble, mid, cab):
    np.random.seed(42)
    return tone_chain(riff(), gain_db=gain, treble_db=treble, mid_db=mid, cab_cutoff=cab)

ref = make(24, 5, -2, 5500)
close = make(20, 3, -1, 5000)   # 只差一點
far = make(8, -4, 2, 3200)      # demo 的 user tone

rows = []
for name, y in [("identical(自己比自己)", ref), ("close(只差一點)", close), ("far(差很多)", far)]:
    s, parts = score(ref, y)
    rows.append((name, s, parts))
    print(f"{name:<22} score={s:>6}  cqt={parts['cqt_sim']}  mfcc={parts['mfcc_sim']}")

assert rows[0][1] > rows[1][1] > rows[2][1], "評分鑑別度驗證失敗!"
print("\n✓ 鑑別度驗證通過: identical > close > far")

# ---- 圖: 頻譜對照 + 頻段能量 ----
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, (name, y) in zip(axes[0], [("Reference tone", ref), ("User tone", far)]):
    S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=1024, hop_length=256)), ref=np.max)
    img = librosa.display.specshow(S, sr=SR, hop_length=256, x_axis="time", y_axis="hz", ax=ax, cmap="magma")
    ax.set_title(name); ax.set_ylim(0, 8000)
fig.colorbar(img, ax=axes[0], format="%+2.0f dB")

d_ref, d_usr = descriptors(ref), descriptors(far)
bands = list(d_ref["band_ratio"].keys())
x = np.arange(len(bands)); w = 0.38
axes[1][0].bar(x - w/2, [d_ref["band_ratio"][b] for b in bands], w, label="Reference")
axes[1][0].bar(x + w/2, [d_usr["band_ratio"][b] for b in bands], w, label="User")
axes[1][0].set_xticks(x); axes[1][0].set_xticklabels(bands, rotation=20, fontsize=8)
axes[1][0].set_title("Band energy ratio"); axes[1][0].legend()

names = [r[0].split("(")[0] for r in rows]; scores = [r[1] for r in rows]
axes[1][1].bar(names, scores, color=["#2a9d8f", "#e9c46a", "#e76f51"])
axes[1][1].set_ylim(0, 105); axes[1][1].set_title("Score discrimination check")
for i, v in enumerate(scores):
    axes[1][1].text(i, v + 2, str(v), ha="center")
plt.tight_layout()
plt.savefig("out/validation.png", dpi=110)
print("wrote out/validation.png")
