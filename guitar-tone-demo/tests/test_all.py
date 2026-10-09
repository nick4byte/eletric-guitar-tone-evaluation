# -*- coding: utf-8 -*-
"""
test_all.py — 全專案 unit tests
執行：在專案根目錄 `python3 -m pytest tests/ -v` 或 `python3 -m unittest tests.test_all -v`
涵蓋：synth(合成) / board_rt(板端評分鏈) / analyze(雲端評分) /
      agent(調音教練) / 時變效果特徵 / cepstrum delay / Flask server 端點
"""
import json
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)                      # 專案內相對路徑 (out/...) 以根目錄為準

import synth                                   # noqa: E402
from synth import karplus_strong, riff, tone_chain, SR    # noqa: E402
import board_rt                                # noqa: E402
from board_rt import (BoardToneMeter, mel_filterbank, export_mel_table,
                      build_reference_profile, N_FFT, HOP, N_MEL)  # noqa: E402

REF_SET = dict(gain_db=24, treble_db=5, mid_db=-2, cab_cutoff=5500)
USR_SET = dict(gain_db=8, treble_db=-4, mid_db=2, cab_cutoff=3200)


def _ensure_wavs():
    if not (os.path.exists("out/reference.wav") and os.path.exists("out/user.wav")):
        os.makedirs("out", exist_ok=True)
        synth.main()


def _sine(freq, dur=2.0, amp=0.5):
    t = np.arange(int(SR * dur)) / SR
    return (amp * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)


def _render(settings, seed=42):
    np.random.seed(seed)
    return (tone_chain(riff(), **settings) * 32767).astype(np.int16)


def _centroid(y):
    p = np.abs(np.fft.rfft(y.astype(np.float64))) ** 2
    f = np.fft.rfftfreq(len(y), 1 / SR)
    return (f * p).sum() / p.sum()


# ---------------------------------------------------------------- synth
class TestSynth(unittest.TestCase):
    def test_karplus_length_and_bounds(self):
        y = karplus_strong(110, 0.5)
        self.assertEqual(len(y), int(SR * 0.5))
        self.assertLessEqual(np.max(np.abs(y)), 1.0 + 1e-6)
        self.assertGreater(np.std(y), 0.01)            # 不是靜音

    def test_riff_normalized(self):
        np.random.seed(0)
        y = riff()
        self.assertAlmostEqual(np.max(np.abs(y)), 1.0, places=5)

    def test_tone_chain_bounds_and_length(self):
        np.random.seed(0)
        x = riff()
        y = tone_chain(x, **REF_SET)
        self.assertEqual(len(y), len(x))
        self.assertLessEqual(np.max(np.abs(y)), 0.9 + 1e-6)

    def test_gain_reduces_crest(self):
        """破音越重 -> 壓縮越多 -> crest factor 越低"""
        def crest(y): return np.max(np.abs(y)) / np.sqrt(np.mean(y ** 2))
        np.random.seed(0); lo = tone_chain(riff(), **dict(REF_SET, gain_db=6))
        np.random.seed(0); hi = tone_chain(riff(), **dict(REF_SET, gain_db=26))
        self.assertGreater(crest(lo), crest(hi))

    def test_treble_raises_centroid(self):
        np.random.seed(0); dark = tone_chain(riff(), **dict(REF_SET, treble_db=-6))
        np.random.seed(0); brgt = tone_chain(riff(), **dict(REF_SET, treble_db=6))
        self.assertGreater(_centroid(brgt), _centroid(dark))


# ---------------------------------------------------------------- board_rt
class TestMelFilterbank(unittest.TestCase):
    def test_shape_and_nonneg(self):
        fb = mel_filterbank()
        self.assertEqual(fb.shape, (N_MEL, N_FFT // 2 + 1))
        self.assertTrue((fb >= 0).all())
        self.assertTrue((fb.sum(axis=1) > 0).all())     # 每個 filter 非空

    def test_export_header(self):
        path = export_mel_table("out/mel_table_test.h")
        txt = open(path).read()
        self.assertIn(f"const float MEL_FB[{N_MEL}]", txt)
        self.assertEqual(txt.count("{"), N_MEL + 1)     # N_MEL rows + 外層
        os.remove(path)


class TestBoardToneMeter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _ensure_wavs()
        cls.prof = build_reference_profile()

    def test_silence_gate(self):
        m = BoardToneMeter(ref_profile=self.prof)
        m.push_samples(np.zeros(SR, dtype=np.int16))
        self.assertIsNone(m.get_score())
        self.assertEqual(m.get_profile(), {})

    def test_frame_counting(self):
        m = BoardToneMeter()
        n = N_FFT + 5 * HOP
        m.push_samples(_sine(220, dur=n / SR))
        self.assertEqual(m.n_frames, 6)                 # 1 + 5 個 hop

    def test_identity_segment_score_100(self):
        """段落量測 API（agent/reference 用）：自己比自己 = 100"""
        import soundfile as sf
        from board_rt import run_segment
        pcm, _ = sf.read("out/reference.wav", dtype="int16")
        _, s = run_segment(pcm, ref_profile=self.prof)
        self.assertGreaterEqual(s, 99.9)

    def test_identity_live_meter_high(self):
        """瞬時儀表（顯示用）：正確音色下分數在高檔波動（±數分屬設計行為）"""
        import soundfile as sf
        pcm, _ = sf.read("out/reference.wav", dtype="int16")
        m = BoardToneMeter(ref_profile=self.prof)
        m.push_samples(pcm)
        self.assertGreaterEqual(m.get_score(), 90.0)

    def test_score_bounds(self):
        rng = np.random.default_rng(0)
        noise = (rng.uniform(-0.3, 0.3, SR * 2) * 32767).astype(np.int16)
        for sig in [noise, _sine(440), _sine(90)]:
            m = BoardToneMeter(ref_profile=self.prof)
            m.push_samples(sig)
            s = m.get_score()
            self.assertGreaterEqual(s, 0.0)
            self.assertLessEqual(s, 100.0)

    def test_profile_payload(self):
        m = BoardToneMeter(ref_profile=self.prof)
        m.push_samples(_render(USR_SET))
        p = m.get_profile()
        for k in ["logmel", "band_ratio", "centroid_hz", "flatness", "crest_factor"]:
            self.assertIn(k, p)
        self.assertEqual(len(p["logmel"]), N_MEL)
        self.assertLess(len(json.dumps(p)), 1024)       # <1KB
        self.assertLessEqual(sum(p["band_ratio"].values()), 1.0 + 1e-3)

    def test_worse_tone_scores_lower(self):
        scores = []
        for st in [REF_SET, USR_SET]:
            m = BoardToneMeter(ref_profile=self.prof)
            m.push_samples(_render(st))
            scores.append(m.get_score())
        self.assertGreater(scores[0], scores[1] + 10)   # 鑑別度

    def test_display_median_suppresses_spike(self):
        m = BoardToneMeter(ref_profile=self.prof)
        m.ema_logmel = np.array(self.prof["logmel"], dtype=np.float32)
        for _ in range(8):                              # 穩態累積 8 個好樣本
            base = m.get_display_score()
        m.ema_logmel = m.ema_logmel[::-1].copy()        # 突波：一個爛 frame
        spike_display = m.get_display_score()
        spike_raw = m.get_score()
        self.assertLess(spike_raw, 10)                  # raw 分數確實崩了
        self.assertAlmostEqual(spike_display, base, delta=1.0)  # median 擋住

    def test_f0_estimation(self):
        m = BoardToneMeter()
        f0 = m._estimate_f0(_sine(110, dur=N_FFT / SR, amp=0.5)
                            .astype(np.float32) / 32768.0)
        self.assertIsNotNone(f0)
        self.assertAlmostEqual(f0, 110, delta=4)

    def test_register_guard(self):
        ref = dict(self.prof)                           # f0 ≈ 82.5
        low = BoardToneMeter(ref_profile=ref)
        low.push_samples(_sine(83, dur=3))
        self.assertFalse(low.register_warning())
        high = BoardToneMeter(ref_profile=ref)
        high.push_samples(_sine(166, dur=3))            # 高一個八度
        self.assertTrue(high.register_warning())

    def test_reference_profile_has_f0(self):
        self.assertIn("f0", self.prof)
        self.assertAlmostEqual(self.prof["f0"], 82.4, delta=8)


# ---------------------------------------------------------------- analyze
class TestAnalyze(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _ensure_wavs()
        import analyze
        cls.A = analyze

    def test_identity_is_100(self):
        np.random.seed(0)
        y = tone_chain(riff(), **REF_SET).astype(np.float32)
        s, parts = self.A.score(y, y)
        self.assertEqual(s, 100.0)
        self.assertAlmostEqual(parts["cqt_sim"], 1.0, places=3)

    def test_score_orders_tones(self):
        np.random.seed(0); ref = tone_chain(riff(), **REF_SET).astype(np.float32)
        np.random.seed(0); mid = tone_chain(riff(), **dict(
            REF_SET, gain_db=18, treble_db=2)).astype(np.float32)
        np.random.seed(0); far = tone_chain(riff(), **USR_SET).astype(np.float32)
        s_mid, _ = self.A.score(ref, mid)
        s_far, _ = self.A.score(ref, far)
        self.assertGreater(s_mid, s_far)

    def test_rule_advice_directions(self):
        d_ref = {"band_ratio": {k: 0.2 for k in
                 ["low(<250Hz)", "mid(250-1k)", "high-mid(1k-3k)",
                  "treble(3k-6k)", "presence(>6k)"]},
                 "centroid_hz": 1400, "rolloff85_hz": 4000,
                 "flatness": 0.01, "crest_factor": 4.0}
        d_usr = dict(d_ref, centroid_hz=900, crest_factor=6.5, flatness=0.001)
        adv = "\n".join(self.A.rule_based_advice(d_ref, d_usr))
        self.assertIn("Treble", adv)                    # 偏悶 -> 調高 Treble
        self.assertIn("Gain", adv)                      # 動態大 -> 加 Gain

    def test_llm_prompt_contains_payload(self):
        p = self.A.build_llm_prompt(75.0, {"cqt_sim": 0.9, "mfcc_sim": 0.9},
                                    {"centroid_hz": 1}, {"centroid_hz": 2})
        self.assertIn("electric_guitar_tone_matching", p)
        self.assertIn("centroid", p)


# ---------------------------------------------------------------- agent
class TestAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _ensure_wavs()
        import agent
        cls.G = agent
        cls.prof = build_reference_profile()

    def _cur(self, **kw):
        base = {"logmel": self.prof["logmel"],
                "band_ratio": dict(self.prof["band_ratio"]),
                "centroid_hz": self.prof["centroid_hz"],
                "flatness": self.prof["flatness"],
                "crest_factor": self.prof["crest_factor"]}
        base.update(kw)
        return base

    def test_rule_policy_dark_tone(self):
        cur = self._cur(centroid_hz=self.prof["centroid_hz"] * 0.6)
        adv = self.G.RulePolicy().advise(self.prof, cur,
                                         [{"profile": cur, "score": 70, "advice": None}])
        controls = [a["control"] for a in adv["adjustments"]]
        self.assertTrue("treble" in controls or "presence" in controls)
        self.assertFalse(adv["done"])

    def test_rule_policy_low_gain(self):
        cur = self._cur(crest_factor=self.prof["crest_factor"] * 1.6)
        adv = self.G.RulePolicy().advise(self.prof, cur,
                                         [{"profile": cur, "score": 70, "advice": None}])
        gains = [a for a in adv["adjustments"] if a["control"] == "gain"]
        self.assertEqual(gains[0]["direction"], "+")

    def test_rule_policy_reverses_on_score_drop(self):
        cur = self._cur()                               # 粗規則都不觸發
        hist = [{"profile": cur, "score": 90,
                 "advice": {"adjustments": [
                     {"control": "presence", "direction": "+", "amount": "小"}]}},
                {"profile": cur, "score": 85, "advice": None}]   # 分數掉了
        adv = self.G.RulePolicy().advise(self.prof, cur, hist)
        a = adv["adjustments"][0]
        self.assertEqual((a["control"], a["direction"]), ("presence", "-"))

    def test_user_simulator_clamps(self):
        u = self.G.UserSimulator({"gain_db": 29, "treble_db": 7.5,
                                  "mid_db": 0, "cab_cutoff": 7400})
        for _ in range(5):
            u.apply({"adjustments": [
                {"control": "gain", "direction": "+", "amount": "大"},
                {"control": "presence", "direction": "+", "amount": "大"}]})
        self.assertLessEqual(u.s["gain_db"], 30)
        self.assertLessEqual(u.s["cab_cutoff"], 7500)

    def test_prompt_carries_history(self):
        a = self.G.ToneCoachAgent(self.prof)
        a.observe(self._cur(), 70)
        a.history[-1]["advice"] = {"adjustments": [], "done": False}
        a.observe(self._cur(), 80)
        p = self.G.build_round_prompt(self.prof, a.history)
        self.assertIn("第 0 輪", p)
        self.assertIn("第 1 輪", p)
        self.assertIn("分數: 80", p)

    def test_session_converges(self):
        scores, _ = self.G.run_session(verbose=False)
        self.assertGreaterEqual(scores[-1], 95)
        self.assertLessEqual(len(scores), 8)
        self.assertGreater(scores[-1], scores[0])


# ------------------------------------------------- 時變效果特徵 / cepstrum
class TestTimeFxFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _ensure_wavs()
        import exp_timefx
        cls.FX = exp_timefx
        np.random.seed(0)
        y = tone_chain(riff(), **REF_SET)
        cls.dry = np.tile(y, 2)

    def test_chorus_raises_fine_flux(self):
        d_dry = self.FX.temporal_features((self.dry * 32767).astype(np.int16))
        wet = self.FX.fx_chorus(self.dry)
        d_wet = self.FX.temporal_features((wet * 32767).astype(np.int16))
        self.assertGreater(d_wet[0], d_dry[0] * 1.15)   # fine_flux 升高

    def test_compressor_lowers_env_dr(self):
        d_dry = self.FX.temporal_features((self.dry * 32767).astype(np.int16))
        comp = self.FX.fx_compressor(self.dry)
        d_cmp = self.FX.temporal_features((comp * 32767).astype(np.int16))
        self.assertLess(d_cmp[1], d_dry[1])             # 動態範圍被壓

    def test_cepstrum_estimates_delay_time(self):
        from exp_xcorr import cepstrum_peak
        rng = np.random.default_rng(1)
        # 合成訊號：雜訊脈衝串 + 200ms 回聲
        y = rng.normal(0, 0.1, SR * 4)
        env = (np.sin(2 * np.pi * 1.3 * np.arange(len(y)) / SR) > 0.3)
        y = y * env
        d = int(0.2 * SR)
        y[d:] += 0.5 * y[:-d]
        pos, pk, med = cepstrum_peak(y)
        self.assertAlmostEqual(pos, 0.2, delta=0.01)    # 誤差 <10ms
        self.assertGreater(pk / med, 10)


# ---------------------------------------------------------------- server
class TestServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _ensure_wavs()
        import server
        server.app.testing = True
        cls.client = server.app.test_client()
        cls.server = server

    def test_ui_page(self):
        r = self.client.get("/ui")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"TONE METER", r.data)

    def test_score_endpoint(self):
        r = self.client.get("/score")
        d = r.get_json()
        self.assertIn("score", d)
        self.assertIn("register_warning", d)
        self.assertGreaterEqual(d["score"], 0)

    def test_coach_endpoint_schema(self):
        self.client.post("/coach/reset")
        prof = build_reference_profile()
        m = BoardToneMeter(ref_profile=prof)
        m.push_samples(_render(USR_SET))
        r = self.client.post("/coach", json={"profile": m.get_profile(),
                                             "score": m.get_score()})
        d = r.get_json()
        self.assertEqual(d["round"], 0)
        adv = d["advice"]
        self.assertIn("adjustments", adv)
        for a in adv["adjustments"]:
            self.assertIn(a["control"], ["gain", "treble", "mid", "presence"])
            self.assertIn(a["direction"], ["+", "-"])

    def test_advise_endpoint(self):
        prof = build_reference_profile()
        m = BoardToneMeter(ref_profile=prof)
        m.push_samples(_render(USR_SET))
        r = self.client.post("/advise", json={
            "score": m.get_score(), "logmel": m.get_profile()["logmel"]})
        d = r.get_json()
        self.assertIn("advice", d)
        self.assertIn(d["advice_source"], ["llm", "rules"])

    def test_analyze_endpoint_wav(self):
        wav = open("out/user.wav", "rb").read()
        r = self.client.post("/analyze", data=wav,
                             headers={"Content-Type": "audio/wav"})
        d = r.get_json()
        self.assertGreater(d["score"], 0)
        self.assertIn("advice", d)


if __name__ == "__main__":
    unittest.main(verbosity=2)
