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


# ---- 旋鈕組合：virtual（virtual_pedal.py 的 gain/treble/mid/presence）或 me90（BOSS ME-90 前級）----
# 用環境變數切換：TONE_RIG=me90 python server.py
RIG = os.environ.get("TONE_RIG", "virtual").lower()
ME90_CONTROLS = ["gain", "bass", "middle", "treble"]
# 規則版和 LLM 可能用到的名稱 -> ME-90 面板上的旋鈕（ME-90 前級沒有 presence，用 treble 代替）
ME90_MAP = {"gain": "gain", "drive": "gain", "bass": "bass", "low": "bass",
            "mid": "middle", "middle": "middle", "treble": "treble", "presence": "treble",
            "high": "treble", "tone": "tone", "brightness": "tone"}

# ---- ME-90 目前有開哪些區域（由 me90_live.py 透過 server 的 /coach/config 設定）----
# pre = PREAMP（GAIN/BASS/MIDDLE/TREBLE）、od = OD/DS（DRIVE/TONE）、eq = EQ/FX-2 選 EQ（BASS/MIDDLE/TREBLE）
ME90_SECTIONS = {x.strip() for x in os.environ.get("ME90_SECTIONS", "od,eq").split(",") if x.strip()}
ME90_ALL_SECTIONS = ("pre", "od", "eq")


def set_me90_sections(secs):
    global ME90_SECTIONS
    ME90_SECTIONS = {x for x in secs if x in ME90_ALL_SECTIONS}
    return ME90_SECTIONS


def me90_knobs():
    """角色 -> 面板上的旋鈕名稱（沒有對應的旋鈕就不列）。
    名稱最多 11 個字元，板子 LCD 一行才放得下。"""
    k = {}
    if "pre" in ME90_SECTIONS:
        k["gain"] = "PRE GAIN"
    elif "od" in ME90_SECTIONS:
        k["gain"] = "OD/DS DRIVE"
    for role, short in (("bass", "BASS"), ("middle", "MIDDLE"), ("treble", "TREBLE")):
        if "eq" in ME90_SECTIONS:
            k[role] = "EQ " + short
        elif "pre" in ME90_SECTIONS:
            k[role] = "PRE " + short
    if "treble" not in k and "od" in ME90_SECTIONS:
        k["tone"] = "OD/DS TONE"        # 只有 OD/DS 時，亮度只能靠 TONE
    return k


ROLE_DESC = {"gain": "破音量", "bass": "低頻", "middle": "中頻", "treble": "高頻",
             "tone": "整體亮暗（調高 = 比較亮）"}


def me90_system_prompt():
    knobs = me90_knobs()
    lines = "\n".join(f"  {r} = 面板上的 {name}（{ROLE_DESC[r]}）" for r, name in knobs.items())
    roles = "|".join(knobs) or "gain"
    return f"""你是電吉他調音教練 agent。使用者用 BOSS ME-90 在調音色，目標是讓音色接近 reference。
你每輪會收到：reference 與使用者目前的頻譜特徵、你之前每輪的建議、以及每輪的分數變化。
特徵說明：centroid_hz=亮度, crest_factor=動態(與破音量成反比), flatness=諧波密度,
band_ratio=低/中/中高/高/極高頻能量占比, logmel=32-band 頻譜形狀(index小=低頻)。
使用者目前有開的旋鈕（control 請填等號左邊的代號，刻度大約 0–99）：
{lines}
沒列出來的旋鈕不要建議（那些區域沒開）。
amount 的意思：小 = 轉約 5 格，中 = 約 10 格，大 = 約 20 格。
注意：特徵已經扣掉整體音量，只看頻譜形狀。所以「middle 太少」和「bass、treble 都太多」看起來幾乎一樣，
請用最少的旋鈕解釋差異：低頻和高頻往同一個方向偏、中頻往相反方向偏時，只調 middle；
不要同時叫使用者把 bass 和 treble 往同一個方向轉。一次只動一顆 EQ 旋鈕。
請先比對「上一輪建議」與「特徵實際變化」：若建議沒產生預期效果，要改變策略而不是重複同樣指令。
只輸出 JSON（不要其他文字）：
{{"analysis": "一句話：這輪你觀察到什麼、策略是什麼",
 "adjustments": [{{"control": "{roles}", "direction": "+|-", "amount": "小|中|大"}}],
 "done": false}}
分數對小的 EQ 差異不敏感（兩顆各差 6 dB 還有 98 分），所以分數高不代表完成：
只有 logmel 形狀和 reference 幾乎一樣、沒有明確改善方向時才 "done": true 且 adjustments 為空。每輪最多調 2 顆旋鈕。"""


# logmel 32 個 band 的中心頻率約 94 Hz ... 7.4 kHz；分成低 / 中 / 高三區對應 BASS / MIDDLE / TREBLE
ME90_REGIONS = {"bass": slice(0, 3),      # ~90–260 Hz
                "middle": slice(3, 17),   # ~300–2000 Hz
                "treble": slice(17, 32)}  # ~2–7.4 kHz


def eq_shape_diff(ref, cur):
    """各區「形狀」差（log10 功率，已扣掉整體音量）：正 = 使用者比目標多"""
    r = np.array(ref["logmel"]); u = np.array(cur["logmel"])
    d = (u - u.mean()) - (r - r.mean())
    return {k: float(d[sl].mean()) for k, sl in ME90_REGIONS.items()}


# BASS 區只有 3 個 band，同一段彈奏前後半互比時這一區的差異最大（2026-12-21：5 秒片段到 0.34），
# 而且「MIDDLE、TREBLE 都少」在形狀上等於「BASS 多」。所以 BASS 要有比較明顯的證據才選它。
PICK_WEIGHT = {"bass": 0.6, "middle": 1.0, "treble": 1.0}


def pick_eq_knob(diff, thr=0.12, allowed=("bass", "middle", "treble"), ref=None, cur=None):
    """用一顆旋鈕解釋最多的 EQ 差異。
    評分只看頻譜形狀（先扣掉整體音量），所以轉某一區的旋鈕，在形狀上等於「那一區變多、其他區一起變少」。
    對每顆旋鈕，把它的效果也做同樣的扣平均，看只轉它能把 32 個 band 的差異消掉多少，選消掉最多的那顆。
    例：中頻少、低頻和高頻多 -> MIDDLE 調高；低頻多很多、高頻少一點 -> BASS 調低。
    回傳 (control, direction, magnitude)，magnitude 是那一區要補的量（log10），或 None。"""
    if ref is None or cur is None:
        return None
    r = np.array(ref["logmel"]); u = np.array(cur["logmel"])
    d = (u - u.mean()) - (r - r.mean())
    best = None
    for k in allowed:
        b = np.zeros(len(d))
        b[ME90_REGIONS[k]] = 1.0
        b -= b.mean()
        g = float(d @ b / (b @ b))            # 這一區比目標多多少（log10）
        gain = (d @ b) ** 2 / (b @ b) * PICK_WEIGHT.get(k, 1.0)   # 只轉這顆能消掉的差異
        if best is None or gain > best[2]:
            best = (k, g, gain)
    if best is None or abs(best[1]) < thr:
        return None
    k, g, _ = best
    return k, ("-" if g > 0 else "+"), abs(g)


def abs_region_diff(ref, cur):
    """各區「絕對」差（log10，不扣整體音量）：正 = 使用者比目標大聲。
    會受彈奏力道、音量影響，只拿來在形狀分不出來時當參考。"""
    r = np.array(ref["logmel"]); u = np.array(cur["logmel"])
    return {k: float((u[s] - r[s]).mean()) for k, s in ME90_REGIONS.items()}


def resolve_with_level(pick, ref, cur, allowed, ok=0.1, need=0.2):
    """形狀只看相對差：「MIDDLE、TREBLE 都少」和「BASS 多」形狀一樣。
    同一段、同樣力道彈的時候，各區的絕對音量可以分辨：如果形狀選的那一區絕對音量其實沒變（< ok），
    而別的區明顯變小或變大（> need），就改選那一區。2026-12-21 模擬：TREBLE、MIDDLE 各 -6 dB 時
    形狀選 BASS-，絕對音量是 BASS 0、MIDDLE/TREBLE 約 -0.5，改成調 MIDDLE/TREBLE。"""
    if pick is None:
        return pick
    a = abs_region_diff(ref, cur)
    k, d, m = pick
    if abs(a[k]) >= ok:
        return pick
    others = [(abs(a[o]), o) for o in allowed if o != k and abs(a[o]) > need]
    if not others:
        return pick
    _, o = max(others)
    return (o, "-" if a[o] > 0 else "+", abs(a[o]))


class ME90Policy:
    """ME-90 用的規則版教練：破音量看 crest / flatness，EQ 用 pick_eq_knob 一次只動一顆"""

    def advise(self, ref, cur, history):
        adjs = []
        diff = eq_shape_diff(ref, cur)
        knobs = me90_knobs()
        allowed = [r for r in ("bass", "middle", "treble") if r in knobs]
        pick = pick_eq_knob(diff, allowed=allowed, ref=ref, cur=cur) if allowed else None
        if pick is not None:
            pick = resolve_with_level(pick, ref, cur, allowed)
        if pick is None and "tone" in knobs:
            # 只有 OD/DS：用高頻減低頻的「傾斜」決定 TONE
            tilt = diff["treble"] - diff["bass"]
            if abs(tilt) >= 0.12:
                pick = ("tone", "-" if tilt > 0 else "+", abs(tilt) / 2)
        # 破音量只看 crest（動態）：EQ 會改變 flatness，用它判斷 gain 會在只轉 EQ 時誤報。
        # 2026-12-19 ME-90 實測：旋鈕完全沒動，只因為彈奏差異，crest 比就會到 1.24，
        # 所以 1.4 以內當成誤差，不建議轉破音量。
        # DRIVE 轉到最小時 crest 比 2.10，同時 4 kHz 以上少 5–11 dB（破音的高頻泛音不見了）。
        # 這時高頻不足是破音不夠造成的，轉 TREBLE 補不回來，所以這一輪只建議破音量，不建議 TREBLE。
        k_ratio = cur["crest_factor"] / ref["crest_factor"]
        drive_dir = None
        if k_ratio > 1.4:
            drive_dir = "+"
            mag = "大" if k_ratio > 2.0 else ("中" if k_ratio > 1.65 else "小")
            adjs.append({"control": "gain", "direction": "+", "amount": mag})
        elif k_ratio < 0.72:
            drive_dir = "-"
            adjs.append({"control": "gain", "direction": "-", "amount": "小"})
        if pick and drive_dir is not None:
            c, d, _ = pick
            # 破音少 -> 看起來高頻少、中頻多；破音多 -> 相反。這些交給破音量處理
            explained = ((drive_dir == "+" and ((c in ("treble", "tone") and d == "+") or (c == "middle" and d == "-")))
                         or (drive_dir == "-" and ((c in ("treble", "tone") and d == "-") or (c == "middle" and d == "+"))))
            if explained:
                pick = None
            elif pick[2] > 0.4:
                # EQ 大量增減本身就會讓 crest 改變，不代表破音量有變。
                # 實測（2026-12-19，EQ 置中當目標，DRIVE 都沒動）：
                #   EQ BASS 最大 crest 比 2.05、EQ MIDDLE 最小 crest 比 1.87。
                # EQ 差很多又不是破音造成的，這輪先只修 EQ，下一輪再看破音量
                adjs = []
        if pick:
            c, d, m = pick
            amt = "大" if m > 0.4 else ("中" if m > 0.2 else "小")
            adjs.append({"control": c, "direction": d, "amount": amt})
        score = history[-1]["score"] if history else None
        done = not adjs or (score is not None and score >= 92 and len(adjs) == 0)
        detail = "，".join(f"{k} {v:+.2f}" for k, v in diff.items())
        return {"analysis": f"規則版：crest 比 {k_ratio:.2f}，形狀差（log10）{detail}",
                "adjustments": adjs[:2], "done": done}


def adapt_advice_me90(advice):
    """把建議換成 ME-90 目前有開的旋鈕（面板名稱）；同一顆只留第一個，沒開的區域丟掉。
    只開 OD/DS 時，treble / bass 的建議改成 OD/DS TONE（bass 太多 = 太暗 -> TONE 調高）。"""
    knobs = me90_knobs()
    out, seen = [], set()
    for a in advice.get("adjustments", []) or []:
        role = ME90_MAP.get(str(a.get("control", "")).lower())
        direction = a.get("direction", "+")
        if role in ("treble", "bass") and role not in knobs and "tone" in knobs:
            if role == "bass":
                direction = "-" if direction == "+" else "+"
            role = "tone"
        name = knobs.get(role)
        if name is None or name in seen:
            continue
        seen.add(name)
        out.append({"control": name, "direction": direction,
                    "amount": a.get("amount", "小"), "role": role})
    advice = dict(advice)
    advice["adjustments"] = out[:2]
    if not out:
        advice["done"] = True
    return advice


def build_round_prompt(ref_prof, history):
    """組多輪 prompt：reference + 每輪 (建議 -> 特徵/分數) 歷史"""
    sp = me90_system_prompt() if RIG == "me90" else SYSTEM_PROMPT
    lines = [sp, "", "=== reference tone 特徵 ===",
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
        return parse_llm_json(msg.content[0].text)
    except Exception as e:
        print("LLM API error:", e)
        return None


def parse_llm_json(text):
    """LLM 有時會用 ```json ... ``` 包起來或前後多一句話，抓出第一個 { 到最後一個 } 再解析"""
    t = text.strip()
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j <= i:
        raise ValueError(f"回覆裡沒有 JSON：{t[:80]}")
    adv = json.loads(t[i:j + 1])
    if not isinstance(adv.get("adjustments", []), list):
        raise ValueError("adjustments 不是 list")
    return adv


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
        # 低頻（只有 ME-90 有 bass 旋鈕）
        if RIG == "me90" and len(adjs) < 2:
            l_ratio = (cur["band_ratio"]["low"] + 1e-6) / (ref["band_ratio"]["low"] + 1e-6)
            if l_ratio > 1.35:
                adjs.append({"control": "bass", "direction": "-", "amount": "中" if l_ratio > 1.8 else "小"})
            elif l_ratio < 0.7:
                adjs.append({"control": "bass", "direction": "+", "amount": "中" if l_ratio < 0.5 else "小"})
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
        self.policy = policy or (ME90Policy() if RIG == "me90" else RulePolicy())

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
        if RIG == "me90":
            advice = adapt_advice_me90(advice)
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
