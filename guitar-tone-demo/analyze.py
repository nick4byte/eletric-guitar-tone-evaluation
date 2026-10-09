# -*- coding: utf-8 -*-
"""
analyze.py — 雲端分析：特徵抽取 + 比對評分 + 產生給 AI 的 prompt
輸入：板端上傳的壓縮頻譜（或直接 wav，雲端自己算也行）
輸出：score (0-100)、可解讀的特徵差異、給 LLM API 的 prompt JSON
"""
import json
import numpy as np
import librosa
import soundfile as sf

SR = 16000

# ---------- 特徵抽取 ----------
BANDS = {"low(<250Hz)": (0, 250), "mid(250-1k)": (250, 1000),
         "high-mid(1k-3k)": (1000, 3000), "treble(3k-6k)": (3000, 6000),
         "presence(>6k)": (6000, 8000)}

def descriptors(y: np.ndarray, sr=SR):
    """可解讀的 tone 描述子（給規則建議與 LLM prompt 用）"""
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=512))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    total = S.sum() + 1e-9
    band_ratio = {}
    for name, (lo, hi) in BANDS.items():
        idx = (freqs >= lo) & (freqs < hi)
        band_ratio[name] = float(S[idx].sum() / total)
    centroid = float(librosa.feature.spectral_centroid(S=S, sr=sr).mean())
    rolloff = float(librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.85).mean())
    flatness = float(librosa.feature.spectral_flatness(S=S).mean())
    crest = float(np.max(np.abs(y)) / (np.sqrt(np.mean(y ** 2)) + 1e-9))
    return {"band_ratio": band_ratio, "centroid_hz": centroid,
            "rolloff85_hz": rolloff, "flatness": flatness, "crest_factor": crest}

def similarity_features(y: np.ndarray, sr=SR):
    """評分用特徵：CQT + MFCC（時間平均，容忍演奏時間差）"""
    cqt = np.abs(librosa.cqt(y, sr=sr, fmin=librosa.note_to_hz("E2"),
                             n_bins=60, bins_per_octave=12))
    log_cqt = librosa.amplitude_to_db(cqt, ref=np.max).mean(axis=1)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20).mean(axis=1)
    return log_cqt, mfcc

def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

def score(ref_y, usr_y, sr=SR):
    rc, rm = similarity_features(ref_y, sr)
    uc, um = similarity_features(usr_y, sr)
    s_cqt = cosine(rc - rc.mean(), uc - uc.mean())   # 頻譜形狀（tone 顏色）
    s_mfcc = cosine(rm[1:], um[1:])                  # 音色包絡（去掉能量項）
    raw = 0.5 * s_cqt + 0.5 * s_mfcc                 # -1..1
    # 拉開鑑別度：0.7 以下視為 0 分、1.0 = 100 分（實務上可用資料集校正）
    stretched = (max(raw, 0.7) - 0.7) / 0.3 * 100
    # 動態(破音量)懲罰：與板端 board_rt.crest_penalty 一致
    from board_rt import crest_penalty
    def crest(y):
        return float(np.max(np.abs(y)) / (np.sqrt(np.mean(y ** 2)) + 1e-9))
    pen = crest_penalty(crest(usr_y), crest(ref_y))
    return round(max(stretched - pen, 0.0), 1), {"cqt_sim": round(s_cqt, 3),
                                                 "mfcc_sim": round(s_mfcc, 3)}

# ---------- 規則建議（離線 fallback，也是驗證 LLM 回覆的基準） ----------
def rule_based_advice(d_ref, d_usr):
    adv = []
    br_r, br_u = d_ref["band_ratio"], d_usr["band_ratio"]
    if d_usr["centroid_hz"] < d_ref["centroid_hz"] * 0.85:
        adv.append("音色偏悶：調高 amp 的 Treble/Presence，或把 tone 旋鈕開大")
    elif d_usr["centroid_hz"] > d_ref["centroid_hz"] * 1.15:
        adv.append("音色偏刺：調低 Treble/Presence")
    if d_usr["crest_factor"] > d_ref["crest_factor"] * 1.3:
        adv.append("破音量不足（動態太大）：增加 Gain/Drive 或加破音踏板")
    elif d_usr["crest_factor"] < d_ref["crest_factor"] * 0.7:
        adv.append("破音過重（過度壓縮）：降低 Gain/Drive")
    if d_usr["flatness"] < d_ref["flatness"] * 0.6:
        adv.append("諧波密度不足：增加 Gain 讓泛音更豐富")
    if br_u["mid(250-1k)"] > br_r["mid(250-1k)"] * 1.3:
        adv.append("中頻過多：把 Mid 往下調（原曲偏 scooped 的設定）")
    elif br_u["mid(250-1k)"] < br_r["mid(250-1k)"] * 0.7:
        adv.append("中頻不足：把 Mid 往上調")
    if br_u["presence(>6k)"] < br_r["presence(>6k)"] * 0.5:
        adv.append("高頻延伸不足：檢查 cab/音箱模擬的高頻滾降，或開 Bright switch")
    return adv or ["整體已相當接近原曲，可微調 EQ 細節"]

# ---------- 給 LLM API 的 prompt ----------
def build_llm_prompt(score_val, parts, d_ref, d_usr):
    payload = {
        "task": "electric_guitar_tone_matching",
        "score": score_val, "similarity": parts,
        "reference_tone": d_ref, "user_tone": d_usr,
    }
    prompt = (
        "你是電吉他音色工程師。以下 JSON 是「原曲片段」與「使用者目前音色」的"
        "頻譜特徵比對結果（centroid=亮度, crest_factor=動態/破音量反比, "
        "flatness=諧波密度, band_ratio=各頻段能量占比）。"
        "請用 3-5 點、各一句話，告訴使用者如何調整效果器/音箱設定"
        "（Gain、Treble、Mid、Bass、Presence、tone 旋鈕等）讓音色更接近原曲。"
        "用具體方向（調高/調低）而不是模糊描述。\n\n" + json.dumps(payload, ensure_ascii=False, indent=1)
    )
    return prompt

def main():
    ref_y, _ = sf.read("out/reference.wav", dtype="float32")
    usr_y, _ = sf.read("out/user.wav", dtype="float32")
    s, parts = score(ref_y, usr_y)
    d_ref, d_usr = descriptors(ref_y), descriptors(usr_y)
    advice = rule_based_advice(d_ref, d_usr)
    prompt = build_llm_prompt(s, parts, d_ref, d_usr)
    result = {"score": s, "similarity": parts, "ref": d_ref, "usr": d_usr,
              "rule_based_advice": advice, "llm_prompt": prompt}
    with open("out/result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(f"=== Tone Match Score: {s}/100  (cqt={parts['cqt_sim']}, mfcc={parts['mfcc_sim']}) ===")
    print(f"亮度 centroid: 原曲 {d_ref['centroid_hz']:.0f} Hz vs 使用者 {d_usr['centroid_hz']:.0f} Hz")
    print(f"crest factor : 原曲 {d_ref['crest_factor']:.2f} vs 使用者 {d_usr['crest_factor']:.2f}")
    print(f"flatness     : 原曲 {d_ref['flatness']:.4f} vs 使用者 {d_usr['flatness']:.4f}")
    print("\n--- 規則建議（離線 fallback） ---")
    for a in advice:
        print(" •", a)
    print("\n(完整特徵與 LLM prompt 已存 out/result.json)")

if __name__ == "__main__":
    main()
