# -*- coding: utf-8 -*-
"""
電吉他音色比對與評分核心（純 numpy/scipy，不依賴 librosa）

輸入：參考音檔 (reference) 與使用者音檔 (user take)
輸出：0-100 分數 + 各面向差異 + 規則式建議（可再丟給 LLM 潤飾）

分析面向（針對「調 tone」實際有意義的參數）：
  1. 頻段能量分布  -> 對應 amp/pedal 的 Bass / Mid / Treble / Presence 旋鈕
  2. 頻譜質心/滾降 -> 整體亮暗
  3. 破音程度代理  -> 波形 crest factor + 頻譜平坦度，對應 Gain/Drive
  4. 動態          -> RMS 起伏，對應 compressor / picking dynamics
"""

import subprocess
import tempfile
import os
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft, resample_poly

ANALYSIS_SR = 16000  # 與 AMB82-mini 預設 16kHz 錄音一致

# 頻段對應效果器/音箱旋鈕（Hz）
BANDS = [
    ("low",      "低頻 (Bass)",        80,   250),
    ("low_mid",  "中低頻 (Low-Mid)",   250,  800),
    ("mid",      "中頻 (Mid)",         800,  2500),
    ("high_mid", "中高頻 (High-Mid)",  2500, 5000),
    ("presence", "高頻 (Presence)",    5000, 7800),
]


def load_audio(path: str, target_sr: int = ANALYSIS_SR) -> np.ndarray:
    """讀任意格式音檔（wav 直接讀，mp4/aac/mp3 走 ffmpeg 解碼），回傳 mono float32。"""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".wav":
        sr, data = wavfile.read(path)
        if data.dtype.kind == "i":
            data = data.astype(np.float32) / np.iinfo(data.dtype).max
        elif data.dtype.kind == "u":
            data = (data.astype(np.float32) - 128.0) / 128.0
        else:
            data = data.astype(np.float32)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != target_sr:
            g = np.gcd(sr, target_sr)
            data = resample_poly(data, target_sr // g, sr // g)
        return data
    # 非 wav（例如 AMB82-mini 錄出的 .mp4 AAC）→ ffmpeg 轉成暫存 wav
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", path,
             "-ac", "1", "-ar", str(target_sr), tmp_path],
            check=True,
        )
        return load_audio(tmp_path, target_sr)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def trim_silence(x: np.ndarray, thresh_db: float = -45.0) -> np.ndarray:
    """去掉頭尾靜音，避免空白影響統計。"""
    frame = 512
    n = len(x) // frame
    if n == 0:
        return x
    frames = x[: n * frame].reshape(n, frame)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    db = 20 * np.log10(rms + 1e-12)
    active = np.where(db > thresh_db)[0]
    if len(active) == 0:
        return x
    return x[active[0] * frame : (active[-1] + 1) * frame]


def extract_features(x: np.ndarray, sr: int = ANALYSIS_SR) -> dict:
    x = trim_silence(x)
    if len(x) < sr // 2:
        raise ValueError("有效音訊太短（<0.5 秒），請重新錄製")
    x = x / (np.max(np.abs(x)) + 1e-9)  # 正規化，排除音量差異

    f, t, Z = stft(x, fs=sr, nperseg=1024, noverlap=512)
    mag = np.abs(Z)
    power = mag**2
    spec = power.mean(axis=1)          # 平均功率頻譜
    spec = spec / (spec.sum() + 1e-12)

    feats = {}

    # 1) 頻段能量（dB 相對值）
    total = spec.sum()
    for key, _, lo, hi in BANDS:
        sel = (f >= lo) & (f < hi)
        ratio = spec[sel].sum() / (total + 1e-12)
        feats[f"band_{key}"] = 10 * np.log10(ratio + 1e-9)

    # 2) 亮度
    feats["centroid"] = float((f * spec).sum())                       # 頻譜質心 Hz
    cum = np.cumsum(spec)
    feats["rolloff"] = float(f[np.searchsorted(cum, 0.85)])           # 85% 滾降點 Hz

    # 3) 破音/增益代理
    rms_all = np.sqrt(np.mean(x**2))
    feats["crest_db"] = float(20 * np.log10((np.max(np.abs(x)) + 1e-9) / (rms_all + 1e-9)))
    geo = np.exp(np.mean(np.log(spec + 1e-12)))
    feats["flatness_db"] = float(10 * np.log10(geo / (spec.mean() + 1e-12)))

    # 4) 動態起伏
    frame_rms = np.sqrt(power.sum(axis=0) + 1e-12)
    feats["dyn_range_db"] = float(
        20 * np.log10(np.percentile(frame_rms, 95) / (np.percentile(frame_rms, 20) + 1e-9))
    )
    return feats


# 各特徵的「可感知差異尺度」：diff / scale ≈ 1 代表明顯聽得出來
_SCALES = {
    **{f"band_{k}": 3.0 for k, *_ in BANDS},  # 3 dB
    "centroid": 400.0,     # Hz
    "rolloff": 800.0,      # Hz
    "crest_db": 3.0,       # dB
    "flatness_db": 3.0,    # dB
    "dyn_range_db": 4.0,   # dB
}

_WEIGHTS = {
    **{f"band_{k}": 1.0 for k, *_ in BANDS},
    "centroid": 1.2,
    "rolloff": 0.8,
    "crest_db": 1.2,
    "flatness_db": 1.0,
    "dyn_range_db": 0.6,
}


def compare(ref: dict, usr: dict) -> dict:
    diffs, penalty, wsum = {}, 0.0, 0.0
    for k, scale in _SCALES.items():
        d = usr[k] - ref[k]
        diffs[k] = round(float(d), 2)
        w = _WEIGHTS[k]
        penalty += w * min((abs(d) / scale) ** 2, 4.0)  # 單項封頂避免一項毀掉全部
        wsum += w
    score = 100.0 * float(np.exp(-0.5 * penalty / wsum))
    return {"score": round(score, 1), "diffs": diffs}


def suggest(diffs: dict) -> list:
    """把特徵差異翻成「怎麼轉旋鈕」的中文建議（規則式 AI 建議產生器）。"""
    sug = []
    knob = {
        "band_low": "音箱/效果器的 Bass",
        "band_low_mid": "Low-Mid（或 Bass 與 Mid 之間）",
        "band_mid": "Mid",
        "band_high_mid": "Treble",
        "band_presence": "Presence（或 Tone 鈕）",
    }
    for k, name in knob.items():
        d = diffs[k]
        if d <= -3.0:
            sug.append(f"{name} 偏少了約 {abs(d):.0f} dB，建議調高一些")
        elif d >= 3.0:
            sug.append(f"{name} 偏多了約 {d:.0f} dB，建議調低一些")

    bright = diffs["centroid"]
    if bright <= -400:
        sug.append("整體音色比參考曲暗，可調亮 Tone/Treble，或撥弦位置靠近琴橋")
    elif bright >= 400:
        sug.append("整體音色比參考曲亮（刺耳），可調暗 Tone，或撥弦位置靠近琴頸")

    # crest 低 + flatness 高 → 失真壓縮較重
    drive = (-diffs["crest_db"] / 3.0) + (diffs["flatness_db"] / 3.0)
    if drive >= 1.0:
        sug.append("破音量比參考曲重，建議把 Gain/Drive 調低，或改用較輕的 overdrive")
    elif drive <= -1.0:
        sug.append("破音量比參考曲輕，建議把 Gain/Drive 調高一點")

    if diffs["dyn_range_db"] <= -4:
        sug.append("動態被壓得比較平，若有 compressor 可調低壓縮比或 sustain")
    elif diffs["dyn_range_db"] >= 4:
        sug.append("動態起伏比參考曲大，可加一點 compressor 讓聲音更平均")

    if not sug:
        sug.append("音色已非常接近參考曲，維持目前設定即可")
    return sug


def analyze_pair(ref_path: str, usr_path: str) -> dict:
    ref = extract_features(load_audio(ref_path))
    usr = extract_features(load_audio(usr_path))
    result = compare(ref, usr)
    result["suggestions"] = suggest(result["diffs"])
    result["ref_features"] = {k: round(float(v), 2) for k, v in ref.items()}
    result["user_features"] = {k: round(float(v), 2) for k, v in usr.items()}
    return result


if __name__ == "__main__":
    import sys, json
    print(json.dumps(analyze_pair(sys.argv[1], sys.argv[2]), ensure_ascii=False, indent=2))
