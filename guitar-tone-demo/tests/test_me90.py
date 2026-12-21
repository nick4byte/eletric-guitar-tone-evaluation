# -*- coding: utf-8 -*-
"""ME-90 實機流程的測試：教練規則、自動問教練的時機、語音文字、字幕、影片目標工具

    python3 -m unittest tests.test_me90 -v
"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import agent                      # noqa: E402
import board_rt                   # noqa: E402
import me90_live as ml            # noqa: E402


def logmel_with(region_db):
    """平的 32-band logmel，指定區域加減幾 dB（log10 功率 = dB / 10）"""
    lm = np.zeros(32)
    for k, db in region_db.items():
        lm[agent.ME90_REGIONS[k]] += db / 10
    return {"logmel": lm.tolist(), "crest_factor": 2.0}


class TestCoachRules(unittest.TestCase):
    def test_parse_llm_json_with_fence(self):
        t = '好的\n```json\n{"analysis":"x","adjustments":[{"control":"middle","direction":"+","amount":"大"}],"done":false}\n```'
        adv = agent.parse_llm_json(t)
        self.assertEqual(adv["adjustments"][0]["control"], "middle")

    def test_parse_llm_json_rejects_text(self):
        with self.assertRaises(ValueError):
            agent.parse_llm_json("沒有 JSON")

    def test_level_resolves_bass_ambiguity(self):
        """MIDDLE、TREBLE 都少 6 dB：形狀上像 BASS 多，用絕對音量改選 MIDDLE 或 TREBLE"""
        ref = logmel_with({})
        cur = logmel_with({"middle": -6, "treble": -6})
        diff = agent.eq_shape_diff(ref, cur)
        pick = agent.pick_eq_knob(diff, ref=ref, cur=cur)
        fixed = agent.resolve_with_level(pick, ref, cur, ["bass", "middle", "treble"])
        self.assertIn(fixed[0], ("middle", "treble"))
        self.assertEqual(fixed[1], "+")

    def test_level_keeps_real_bass(self):
        ref = logmel_with({})
        cur = logmel_with({"bass": 6})
        diff = agent.eq_shape_diff(ref, cur)
        pick = agent.resolve_with_level(agent.pick_eq_knob(diff, ref=ref, cur=cur),
                                        ref, cur, ["bass", "middle", "treble"])
        self.assertEqual(pick[:2], ("bass", "-"))

    def test_policy_done_only_when_close(self):
        ref = logmel_with({})
        pol = agent.ME90Policy()
        self.assertTrue(pol.advise(ref, logmel_with({}), [])["done"])
        adv = pol.advise(ref, logmel_with({"treble": 8}), [])
        self.assertFalse(adv["done"])
        self.assertEqual(adv["adjustments"][0]["control"], "treble")


class TestSpeech(unittest.TestCase):
    def test_high_score_with_advice_is_not_done(self):
        resp = {"round": 3, "advice": {"adjustments": [{"role": "treble", "direction": "+", "amount": "中"}]}}
        t = ml.speech_text(resp, 98.4)
        self.assertIn("再微調", t)
        self.assertNotIn("已經很接近目標", t)

    def test_done(self):
        t = ml.speech_text({"round": 5, "advice": {"adjustments": [], "done": True}}, 97)
        self.assertIn("已經很接近目標音色了", t)


class TestAutoCoach(unittest.TestCase):
    def feed(self, rig, x48):
        for i in range(0, len(x48) - ml.BLOCK, ml.BLOCK):
            rig.feed(x48[i:i + ml.BLOCK])
            if (i // ml.BLOCK) % 3 == 0 and rig.auto_due():
                rig.stretch_asked = True
                self.asks.append((rig.now(), len(rig.stretch_pcm()) / board_rt.SR))

    def test_ask_after_stop_only_for_long_stretch(self):
        rng = np.random.default_rng(0)
        play = lambda sec: 0.05 * rng.standard_normal(int(sec * ml.INPUT_SR))   # noqa: E731
        quiet = lambda sec: np.zeros(int(sec * ml.INPUT_SR))                    # noqa: E731
        rig = ml.LiveRig({"logmel": [0.0] * 32})
        self.asks = []
        self.feed(rig, np.concatenate([play(3), quiet(3), play(10), quiet(3)]))
        self.assertEqual(len(self.asks), 1)                  # 3 秒那段不算
        t, used = self.asks[0]
        self.assertAlmostEqual(t, 3 + 3 + 10 + ml.PAUSE_SEC, delta=0.3)
        self.assertAlmostEqual(used, 10 - ml.AUTO_SKIP_SEC, delta=0.2)


class TestVideoTools(unittest.TestCase):
    def test_captions(self):
        import make_demo_video as mv
        adv = [{"t": 20, "round": 0, "score": 3.0, "say": "第0輪，3分。中音調高很多。",
                "adjustments": [{"role": "middle"}]},
               {"t": 40, "round": 1, "score": 98.0, "say": "第1輪，98分。已經很接近目標音色了。",
                "adjustments": []}]
        caps = mv.build_captions(adv, [10.0], 60.0, "TREBLE 最大、MIDDLE 最小", 90)
        texts = [c[2] for c in caps]
        self.assertTrue(texts[0].startswith("①"))
        self.assertTrue(texts[1].startswith("②"))
        self.assertTrue(texts[-1].startswith("④"))

    def test_media_helpers(self):
        import make_ref_from_media as mr
        self.assertEqual(mr.parse_time("1:23.5"), 83.5)
        y = 0.001 * np.sin(np.arange(board_rt.SR * 3) * 0.1)
        z = mr.level_norm(y)
        rms_db = 20 * np.log10(np.sqrt(np.mean(z ** 2)))
        self.assertAlmostEqual(rms_db, mr.TARGET_RMS_DB, delta=1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
