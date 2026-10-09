# -*- coding: utf-8 -*-
"""
exp_register.py — 「彈不準/彈不同內容」對分數的影響 + 音域守衛驗證

問題（Nick）：使用者不可能每次都精準重彈 reference 那兩秒，尤其段落在
歌曲中間時。評分會不會因此失真？

實驗一（內容敏感度）：同一個 tone，換內容彈——
  同riff另彈一次 98.2 / 完全不同樂句 98.2 / 單音無和弦 98.0
  -> 評分比的是「平均頻譜形狀」，無時間對齊，彈錯彈漏完全沒差。
  但高一個八度 87.3、高兩個八度 30.9 -> 「音域」才是真正的干擾，
  且會與 tone 不對(73.6)混淆、誤導使用者。

實驗二（音域守衛）：音域偏移怎麼偵測？
  - 頻譜能量重心(棄用)：被 tone 汙染——爛 tone 偏移 2.38 vs 高八度僅 0.30
  - F0 中位數(採用)：EQ/gain 不改變音高，F0 與 tone 解耦。
    門檻 0.65 八度（合法內容實測最高 0.51、升八度實測 0.73，取中間；
    餘裕不大，實機上需用真實吉他重新校定）。
    實測：同音域各種內容 0.00~0.51 通過、高八度 0.73⚠、
    高兩個八度 1.87⚠、爛 tone 同音域 0.26 不誤報。
    （另試過 F0 的 p25 低錨點：被 power chord 根音/五度的逐 frame
    鎖頻抖動影響，比中位數更不穩，棄用。）
  板端成本：時域自相關，每 8 個 frame 算一次。
UX 結論：音域偏移超過半個八度時顯示「請在目標段落的把位附近彈」，
取代可能誤導的分數。
"""
import numpy as np
from synth import riff, tone_chain, karplus_strong, SR
from board_rt import BoardToneMeter, build_reference_profile

REF = dict(gain_db=24, treble_db=5, mid_db=-2, cab_cutoff=5500)
BAD = dict(gain_db=8, treble_db=-4, mid_db=2, cab_cutoff=3200)

def phrase(seed, octave=0, dur=6.0, chord=True):
    """E 小調五聲音階隨機樂句"""
    rng = np.random.default_rng(seed)
    scale = [82.41, 98.0, 110.0, 123.47, 146.83, 164.81]
    parts, t = [], 0.0
    np.random.seed(seed)
    while t < dur:
        d = rng.uniform(0.25, 0.55)
        f = scale[rng.integers(len(scale))] * (2 ** octave)
        p = karplus_strong(f, d)
        if chord:
            p = p + 0.6 * karplus_strong(f * 1.5, d)
        parts.append(p); t += d
    y = np.concatenate(parts)[: int(dur * SR)]
    return y / np.max(np.abs(y))

if __name__ == "__main__":
    prof = build_reference_profile()
    np.random.seed(99)
    cases = [("同riff另一次彈奏", riff(), REF),
             ("完全不同樂句(同音域)", phrase(11), REF),
             ("單音無和弦", phrase(12, chord=False), REF),
             ("高一個八度", phrase(13, octave=1), REF),
             ("高兩個八度", phrase(14, octave=2), REF),
             ("爛tone同音域(不該警告)", phrase(15), BAD)]
    print(f"{'case':<24}{'分數':<8}{'F0偏移(八度)':<13}警告")
    print("-" * 52)
    warn_expect = {"高一個八度": True, "高兩個八度": True}
    for name, y, st in cases:
        pcm = (tone_chain(y, **st) * 32767).astype(np.int16)
        m = BoardToneMeter(ref_profile=prof)
        m.push_samples(pcm)
        off = m.register_offset_octaves()
        warn = m.register_warning()
        assert warn == warn_expect.get(name, False), f"{name} 守衛判定錯誤!"
        print(f"{name:<24}{m.get_score():<8}{off:<13.2f}{'⚠ 換把位' if warn else '-'}")
    print("\n✓ 音域守衛驗證通過（該警告的警告、爛 tone 不誤報）")
