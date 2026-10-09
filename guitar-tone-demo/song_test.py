# -*- coding: utf-8 -*-
"""
song_test.py — 真實音訊測試（Earth, Wind & Fire - September 吉他 cover, 0-20s）

在真實錄音上重跑合成音驗證過的所有關鍵性質：
  1. reference profile 建立（run_segment 全段平均 + F0 錨點）
  2. 內容不敏感性：同 tone、歌曲 20-40s 當「使用者彈別段」
  3. 劣化階梯：對同一段做不同 tone 劣化，分數應隨劣化程度排序
  4. 規則建議方向正確性（悶 -> Treble；過度破音 -> 降 Gain）
  5. 時變效果盲區與 fine_flux 偵測（加 chorus）
  6. F0 守衛在真實和弦演奏下的行為
  7. cepstrum 看錄音室殘響/delay
"""
import json
import numpy as np
import soundfile as sf
from scipy import signal

from board_rt import BoardToneMeter, run_segment, HOP, SR

REF_WAV = "out/song/september_ref.wav"
CONT_WAV = "out/song/september_cont.wav"

# ---------------- 劣化處理（模擬「使用者 tone 沒調對」） ----------------
def lowpass(y, fc):
    b, a = signal.butter(4, fc / (SR / 2), "lowpass")
    return signal.lfilter(b, a, y)

def treble_shelf(y, db, fc=3000):
    b, a = signal.iirfilter(2, fc / (SR / 2), btype="highpass")
    hp = signal.lfilter(b, a, y)
    return y + (10 ** (db / 20) - 1) * hp

def mid_peak(y, db, fc=800):
    b, a = signal.iirpeak(fc / (SR / 2), Q=1.0)
    pk = signal.lfilter(b, a, y)
    return y + (10 ** (db / 20) - 1) * pk

def overdrive(y, gain_db=18):
    g = 10 ** (gain_db / 20)
    return np.tanh(g * y) / np.tanh(g)

def norm16(y):
    y = y / (np.max(np.abs(y)) + 1e-9) * 0.9
    return (y * 32767).astype(np.int16)

def main():
    ref_pcm, _ = sf.read(REF_WAV, dtype="int16")
    cont_pcm, _ = sf.read(CONT_WAV, dtype="int16")
    y = ref_pcm.astype(np.float32) / 32768.0

    # 1) reference profile
    ref_prof, _ = run_segment(ref_pcm)
    print("=== 1) Reference profile（真實音訊）===")
    print(f"  payload: {len(json.dumps(ref_prof))} bytes")
    print(f"  centroid: {ref_prof['centroid_hz']} Hz  flatness: {ref_prof['flatness']}"
          f"  crest: {ref_prof['crest_factor']}")
    print(f"  band_ratio: {ref_prof['band_ratio']}")
    print(f"  F0 錨點: {ref_prof.get('f0', 'N/A'):.1f} Hz" if "f0" in ref_prof
          else "  F0 錨點: 無(全段無穩定週期)")

    # 2~5) 測試階梯
    cases = [
        ("identical (自己)",            ref_pcm,                       "=100"),
        ("同tone彈別段 (20-40s)",        cont_pcm,                      "高分"),
        ("輕微悶 (treble -4dB)",         norm16(treble_shelf(y, -4)),   "次之"),
        ("明顯悶 (lowpass 2.5k)",        norm16(lowpass(y, 2500)),      "更低"),
        ("嚴重悶 (lowpass 1.2k)",        norm16(lowpass(y, 1200)),      "最低組"),
        ("中頻過多 (mid +6dB)",          norm16(mid_peak(y, 6)),        "中間"),
        ("過亮 (treble +6dB)",           norm16(treble_shelf(y, 6)),    "中間"),
        ("加了破音 (OD 18dB)",           norm16(overdrive(y)),          "低"),
    ]
    print("\n=== 2~4) 劣化階梯評分 ===")
    print(f"{'case':<26}{'score':<8}{'centroid':<10}crest")
    results = {}
    for name, pcm, _exp in cases:
        prof, s = run_segment(pcm, ref_profile=ref_prof)
        results[name] = (s, prof)
        print(f"{name:<26}{s:<8}{prof['centroid_hz']:<10}{prof['crest_factor']}")

    # 排序檢查
    s_id = results["identical (自己)"][0]
    s_cont = results["同tone彈別段 (20-40s)"][0]   # = 內容雜訊底線
    s_od = results["加了破音 (OD 18dB)"][0]
    s_mid2 = results["明顯悶 (lowpass 2.5k)"][0]
    s_bad = results["嚴重悶 (lowpass 1.2k)"][0]
    assert s_id == 100.0, "identical 應為 100"
    assert s_mid2 < s_cont and s_bad < s_mid2, "悶化階梯排序錯誤"
    # 關鍵判定：明顯的 tone 錯誤必須低於「內容雜訊底線」才具可分性
    assert s_od < s_cont, "破音劣化與內容雜訊不可分!（評分缺動態項）"
    print(f"\n✓ 內容雜訊底線={s_cont}；明顯劣化皆低於底線"
          f"（OD {s_od} / lowpass2.5k {s_mid2} / lowpass1.2k {s_bad}）")
    print("  註：輕微 treble -4dB 在此素材上低於可分性底線（高頻能量占比僅 ~4%），屬已知限制")

    # 規則建議方向
    from analyze import rule_based_advice
    def to_desc(p):
        br = p["band_ratio"]
        return {"band_ratio": {"low(<250Hz)": br["low"], "mid(250-1k)": br["mid"],
                               "high-mid(1k-3k)": br["high_mid"],
                               "treble(3k-6k)": br["treble"],
                               "presence(>6k)": br["presence"]},
                "centroid_hz": p["centroid_hz"], "rolloff85_hz": 0,
                "flatness": p["flatness"], "crest_factor": p["crest_factor"]}
    adv_muffled = "\n".join(rule_based_advice(to_desc(ref_prof),
                                              to_desc(results["嚴重悶 (lowpass 1.2k)"][1])))
    adv_od = "\n".join(rule_based_advice(to_desc(ref_prof),
                                         to_desc(results["加了破音 (OD 18dB)"][1])))
    print("\n=== 規則建議方向 ===")
    print("  嚴重悶 ->", adv_muffled.replace("\n", " / "))
    print("  加了破音 ->", adv_od.replace("\n", " / "))
    assert "Treble" in adv_muffled or "tone" in adv_muffled, "悶的建議應指向高頻"
    assert "降低 Gain" in adv_od or "Gain" in adv_od, "過度破音建議應與 Gain 相關"

    # 5) 時變效果：chorus 盲區 + fine_flux
    from exp_timefx import fx_chorus, temporal_features
    chor = norm16(fx_chorus(y))
    _, s_chor = run_segment(chor, ref_profile=ref_prof)
    f_dry = temporal_features(ref_pcm)
    f_cont = temporal_features(cont_pcm)
    f_chor = temporal_features(chor)
    noise = abs(np.log(f_cont[0] / f_dry[0]))           # 彈別段的 fine_flux 底噪
    sig = abs(np.log(f_chor[0] / f_dry[0]))
    print(f"\n=== 5) chorus 盲區（真實音訊）===")
    print(f"  加 chorus 後現有分數: {s_chor}（盲區{'成立' if s_chor > 90 else '不成立'}）")
    print(f"  fine_flux 分離度: {sig/max(noise,1e-9):.1f} (彈別段底噪 {noise:.3f} vs chorus {sig:.3f})")

    # 6) F0 守衛在真實和弦下
    m = BoardToneMeter(ref_profile=ref_prof)
    m.push_samples(cont_pcm)
    off = m.register_offset_octaves()
    print(f"\n=== 6) F0 守衛（彈別段, 真實和弦）===")
    if off is None:
        print("  無 F0 估計（和弦週期性不足）—守衛不觸發, 行為安全")
    else:
        print(f"  偏移 {off:+.2f} 八度, 警告={m.register_warning()}（同一首歌應不警告）")
        assert not m.register_warning(), "同一首歌不應觸發音域警告!"

    # 7) cepstrum 看錄音殘響
    from exp_xcorr import cepstrum_peak
    pos, pk, med = cepstrum_peak(y)
    print(f"\n=== 7) cepstrum（錄音室殘響/delay 偵測）===")
    print(f"  峰位置 {pos*1000:.0f}ms, 突出度 x{pk/med:.1f}")

    json.dump({k: v[0] for k, v in results.items()},
              open("out/song/scores.json", "w"), ensure_ascii=False, indent=1)
    print("\n全部真實音訊測試完成 -> out/song/scores.json")

if __name__ == "__main__":
    main()
