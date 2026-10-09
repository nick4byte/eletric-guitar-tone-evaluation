# -*- coding: utf-8 -*-
"""
agent.py — ToneCoach：多輪閉環調音 agent

AI 在系統中的角色升級：
  之前: 特徵 -> LLM -> 一段建議文字（one-shot，可有可無）
  現在: LLM 是調音迴圈的「控制器」——
        每輪看到 (板端特徵, 歷史建議, 分數變化)，輸出結構化旋鈕指令 JSON；
        下一輪根據「建議 vs 實際變化」自我修正（例如：上輪叫你加 Treble
        但 centroid 沒動，代表瓶頸在 cab 高頻滾降，改調 Presence）。
        這是 agent 行為：有狀態、有工具格式、有多輪決策。

迴圈：
  板端 BoardToneMeter 特徵 ─> ToneCoachAgent.advise() ─> 旋鈕指令 JSON
     ^                                                        |
     └── 使用者(不完美地)照做、再彈一段 <──────────────────────┘

LLM 介面：
  - 有 ANTHROPIC_API_KEY: 走 Claude API（prompt 見 build_round_prompt）
  - 沒有: RulePolicy（比例控制器）當離線 fallback，迴圈照樣能跑
  - --manual: 印出 prompt、從檔案讀 LLM 回覆 —— 用來驗證真實 LLM 輸出
             能直接插進迴圈（API 格式與此完全相同）
"""
import json
import os
import numpy as np

from synth import riff, tone_chain
from board_rt import BoardToneMeter, build_reference_profile

# 使用者可操作的旋鈕 -> 合成器參數（實機上就是效果器/amp 的實體旋鈕）
KNOBS = {"gain": "gain_db", "treble": "treble_db", "mid": "mid_db",
         "presence": "cab_cutoff"}
STEP = {"gain": {"小": 3, "中": 6, "大": 9},
        "treble": {"小": 2, "中": 4, "大": 6},
        "mid": {"小": 2, "中": 4, "大": 6},
        "presence": {"小": 400, "中": 800, "大": 1200}}

SYSTEM_PROMPT = """你是電吉他調音教練 agent。使用者在調效果器/音箱，目標是讓音色接近原曲。
你每輪會收到：reference 與使用者目前的頻譜特徵、你之前每輪的建議、以及每輪的分數變化。
特徵說明：centroid_hz=亮度, crest_factor=動態(與破音量成反比), flatness=諧波密度,
band_ratio=低/中/中高/高/極高頻能量占比, logmel=32-band 頻譜形狀(index小=低頻)。
可用旋鈕: gain, treble, mid, presence。
請先比對「上一輪建議」與「特徵實際變化」：若建議沒產生預期效果，要改變策略而不是重複同樣指令。
只輸出 JSON（不要其他文字）：
{"analysis": "一句話：這輪你觀察到什麼、策略是什麼",
 "adjustments": [{"control": "gain|treble|mid|presence", "direction": "+|-", "amount": "小|中|大"}],
 "done": false}
分數>=95 或已無明確改善方向時 "done": true 且 adjustments 為空。每輪最多調 2 顆旋鈕。"""


def build_round_prompt(ref_prof, history):
    """組多輪 prompt：reference + 每輪 (建議 -> 特徵/分數) 歷史"""
    lines = [SYSTEM_PROMPT, "", "=== reference tone 特徵 ===",
             json.dumps(ref_prof, ensure_ascii=False)]
    for i, h in enumerate(history):
        lines.append(f"\n=== 第 {i} 輪 ===")
        if h.get("advice"):
            lines.append("你當時的建議: " + json.dumps(h["advice"], ensure_ascii=False))
        lines.append(f"使用者特徵: {json.dumps(h['profile'], ensure_ascii=False)}")
        lines.append(f"分數: {h['score']}")
    lines.append("\n請輸出下一輪建議 JSON：")
    return "\n".join(lines)


# ---------------- LLM 介面 ----------------
def llm_advise(prompt):
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None
    try:
        import anthropic
        msg = anthropic.Anthropic().messages.create(
            model="claude-sonnet-5-5", max_tokens=400,
            messages=[{"role": "user", "content": prompt}])
        return json.loads(msg.content[0].text)
    except Exception as e:
        print("LLM API error:", e)
        return None


class RulePolicy:
    """離線 fallback：比例控制器（也是評估 LLM 建議品質的 baseline）"""

    def advise(self, ref, cur, history):
        adjs = []
        # 亮度: treble 與 presence 交替（模仿「上輪沒效就換策略」）
        c_ratio = cur["centroid_hz"] / ref["centroid_hz"]
        if c_ratio < 0.96:
            mag = "大" if c_ratio < 0.75 else ("中" if c_ratio < 0.88 else "小")
            last_controls = [a["control"] for h in history[-2:-1] if h.get("advice")
                            for a in h["advice"].get("adjustments", [])]
            ctrl = "presence" if "treble" in last_controls else "treble"
            adjs.append({"control": ctrl, "direction": "+", "amount": mag})
        elif c_ratio > 1.08:
            adjs.append({"control": "treble", "direction": "-", "amount": "小"})
        # 極高頻延伸不足 -> cab 滾降太早，presence 專責
        p_ratio = (cur["band_ratio"]["presence"] + 1e-6) / (ref["band_ratio"]["presence"] + 1e-6)
        if p_ratio < 0.6 and not any(a["control"] == "presence" for a in adjs):
            adjs.append({"control": "presence", "direction": "+",
                         "amount": "大" if p_ratio < 0.2 else "中"})
        # 破音量: crest 高 = 動態太大 = gain 不夠
        k_ratio = cur["crest_factor"] / ref["crest_factor"]
        if k_ratio > 1.1:
            mag = "大" if k_ratio > 1.45 else ("中" if k_ratio > 1.3 else "小")
            adjs.append({"control": "gain", "direction": "+", "amount": mag})
        elif k_ratio < 0.85:
            adjs.append({"control": "gain", "direction": "-", "amount": "小"})
        # 諧波密度: flatness 低 = 破音泛音不足 -> gain
        f_ratio = (cur["flatness"] + 1e-9) / (ref["flatness"] + 1e-9)
        if f_ratio < 0.6 and not any(a["control"] == "gain" for a in adjs):
            adjs.append({"control": "gain", "direction": "+",
                         "amount": "中" if f_ratio < 0.3 else "小"})
        # 中頻
        m_ratio = cur["band_ratio"]["mid"] / ref["band_ratio"]["mid"]
        if len(adjs) < 2:
            if m_ratio > 1.25:
                adjs.append({"control": "mid", "direction": "-", "amount": "小"})
            elif m_ratio < 0.75:
                adjs.append({"control": "mid", "direction": "+", "amount": "小"})
        # fallback: 分數不夠高但粗規則沒觸發 -> 用「歷史回饋」決策
        score = history[-1]["score"] if history and "score" in history[-1] else None
        if not adjs and score is not None and score < 92:
            prev = history[-2] if len(history) >= 2 else None
            prev_adj = (prev or {}).get("advice", {}).get("adjustments", []) if prev else []
            if prev and prev["score"] > score + 0.3 and prev_adj:
                # 上一步讓分數變差 -> 反轉上一步（agent 式回饋修正）
                a = prev_adj[-1]
                adjs.append({"control": a["control"],
                             "direction": "-" if a["direction"] == "+" else "+",
                             "amount": "小"})
            elif f_ratio < 0.85:
                adjs.append({"control": "gain", "direction": "+",
                             "amount": "中" if f_ratio < 0.5 else "小"})
            else:
                r = np.array(ref["logmel"]); u = np.array(cur["logmel"])
                d = (u - u.mean()) - (r - r.mean())
                hi, mid_d = d[20:].mean(), d[8:20].mean()
                if hi < -0.05:
                    adjs.append({"control": "presence", "direction": "+", "amount": "小"})
                elif mid_d > 0.05:
                    adjs.append({"control": "mid", "direction": "-", "amount": "小"})
                else:
                    adjs.append({"control": "gain", "direction": "+", "amount": "小"})
        done = len(adjs) == 0
        return {"analysis": "rule-policy 比例控制", "adjustments": adjs[:2], "done": done}


class ToneCoachAgent:
    def __init__(self, ref_prof, policy=None):
        self.ref = ref_prof
        self.history = []          # [{profile, score, advice}]
        self.policy = policy or RulePolicy()

    def observe(self, profile, score):
        self.history.append({"profile": profile, "score": score, "advice": None})

    def advise(self):
        prompt = build_round_prompt(self.ref, self.history)
        advice = llm_advise(prompt)
        src = "llm"
        if advice is None:
            advice = self.policy.advise(self.ref, self.history[-1]["profile"],
                                        self.history)
            src = "rules"
        self.history[-1]["advice"] = advice
        return advice, src, prompt


class UserSimulator:
    """模擬使用者：照建議轉旋鈕，但不完美（幅度誤差 ±30%）"""

    def __init__(self, settings, seed=7):
        self.s = dict(settings)
        self.rng = np.random.default_rng(seed)

    def apply(self, advice):
        for a in advice.get("adjustments", []):
            delta = STEP[a["control"]][a["amount"]] * (1 if a["direction"] == "+" else -1)
            delta *= self.rng.uniform(0.7, 1.3)     # 不完美執行
            self.s[KNOBS[a["control"]]] += delta
        # 實體範圍限制
        self.s["gain_db"] = float(np.clip(self.s["gain_db"], 0, 30))
        self.s["treble_db"] = float(np.clip(self.s["treble_db"], -8, 8))
        self.s["mid_db"] = float(np.clip(self.s["mid_db"], -8, 8))
        self.s["cab_cutoff"] = float(np.clip(self.s["cab_cutoff"], 2000, 7500))

    def play(self):
        np.random.seed(42)
        y = tone_chain(riff(), **self.s)
        return (y * 32767).astype(np.int16)


def measure(pcm, ref_prof):
    """每輪(take)量測：用全段平均快照（與 reference 同統計量），
    比瞬時 EMA 尾端快照穩定——agent 的輸入不該帶取樣雜訊"""
    from board_rt import run_segment
    return run_segment(pcm, ref_profile=ref_prof)


def run_session(max_rounds=8, verbose=True, manual_round0_file=None):
    ref_prof = build_reference_profile()
    user = UserSimulator({"gain_db": 8, "treble_db": -4, "mid_db": 2,
                          "cab_cutoff": 3200})
    agent = ToneCoachAgent(ref_prof)
    scores = []
    for r in range(max_rounds):
        prof, s = measure(user.play(), ref_prof)
        agent.observe(prof, s)
        scores.append(s)
        if r == 0 and manual_round0_file:
            # 驗證模式：第 0 輪用真實 LLM 的回覆（從檔案載入）
            advice = json.load(open(manual_round0_file))
            agent.history[-1]["advice"] = advice
            src = "llm(manual)"
        else:
            advice, src, _ = agent.advise()
        if verbose:
            adj = ", ".join(f"{a['control']}{a['direction']}{a['amount']}"
                            for a in advice.get("adjustments", [])) or "(無)"
            print(f"round {r}: score={s:5.1f}  [{src}] {adj}"
                  f"   | {advice.get('analysis','')[:40]}")
        if advice.get("done") or s >= 95:
            break
        user.apply(advice)
    return scores, agent


if __name__ == "__main__":
    import sys
    manual = sys.argv[sys.argv.index("--manual") + 1] if "--manual" in sys.argv else None
    if "--dump-prompt" in sys.argv:
        # 印出第 0 輪 prompt（拿去貼給 LLM，驗證真實輸出）
        ref_prof = build_reference_profile()
        user = UserSimulator({"gain_db": 8, "treble_db": -4, "mid_db": 2,
                              "cab_cutoff": 3200})
        prof, s = measure(user.play(), ref_prof)
        agent = ToneCoachAgent(ref_prof)
        agent.observe(prof, s)
        print(build_round_prompt(ref_prof, agent.history))
        sys.exit(0)
    scores, agent = run_session(manual_round0_file=manual)
    print(f"\n收斂軌跡: {[round(x,1) for x in scores]}")
    ok = scores[-1] >= 95
    print(("✓ agent 閉環收斂 (score>=95, %d 輪)" % len(scores)) if ok
          else "✗ 未收斂")
