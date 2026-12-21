# -*- coding: utf-8 -*-
"""
server.py — 雲端分析 server（Flask）
接收 AMB82-mini 上傳的音檔 -> 特徵抽取比對 -> 呼叫 LLM API -> 回傳評分+建議

    pip install flask librosa soundfile anthropic
    export ANTHROPIC_API_KEY=sk-...
    python server.py          # 板子 POST /analyze

原曲參考片段 reference.wav 放在 server 這邊（開學期 demo 時先放好即可，
板子不需要處理它）。沒有 API key 時自動退回規則建議，demo 不會掛。
"""
import io, os, json, tempfile
from flask import Flask, request, jsonify
import soundfile as sf
import librosa
from analyze import score, descriptors, rule_based_advice, build_llm_prompt

app = Flask(__name__)
REF_PATH = "out/reference.wav"
SR = 16000

def load_audio(data: bytes, content_type: str):
    """mp4/aac 用 ffmpeg 解；wav 直接讀"""
    if "wav" in content_type:
        y, sr = sf.read(io.BytesIO(data), dtype="float32")
    else:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(data); tmp = f.name
        y, sr = librosa.load(tmp, sr=SR, mono=True)
        os.unlink(tmp)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y

def llm_advice(prompt: str):
    """呼叫 Claude API；沒有 key 就回 None 讓呼叫端用規則建議"""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None
    try:
        import anthropic
        client = anthropic.Anthropic()
        msg = client.messages.create(
            model="claude-sonnet-5-5", max_tokens=500,
            messages=[{"role": "user", "content": prompt}])
        return msg.content[0].text
    except Exception as e:
        print("LLM API error:", e)
        return None

## ---- 手機儀表板（demo 模式）----
# 實機上這頁由板子自己 serve（HTML 塞進 .ino 字串）：/score 回 g_score 與
# 音域守衛，/coach 由板子轉發到雲端。demo 模式用「模擬演奏 session」餵資料：
# 重播一段 17.5 秒的旋鈕調整過程（6 步逐漸調向原曲 tone），依牆鐘時間循環。
import time
_sim = {"timeline": None, "t0": None}

def _build_sim():
    import numpy as np
    from synth import riff, tone_chain
    from board_rt import BoardToneMeter, build_reference_profile, HOP, SR
    REF = dict(gain_db=24, treble_db=5, mid_db=-2, cab_cutoff=5500)
    USR = dict(gain_db=8, treble_db=-4, mid_db=2, cab_cutoff=3200)
    prof = build_reference_profile()
    steps = [i / 5 for i in range(6)]
    pcm = []
    for t in steps:
        st = {k: USR[k] + t * (REF[k] - USR[k]) for k in REF}
        np.random.seed(42)
        pcm.append((tone_chain(riff(), **st) * 32767).astype(np.int16))
    pcm = np.concatenate(pcm)
    m = BoardToneMeter(ref_profile=prof)
    timeline = []
    for i in range(0, len(pcm) - HOP, HOP):
        m.push_samples(pcm[i:i + HOP])
        s = m.get_display_score()
        if s is not None and i % (HOP * 8) == 0:          # 每 0.25s 取樣
            timeline.append({"t": (i + HOP) / SR, "score": s,
                             "profile": m.get_profile(),
                             "warn": bool(m.register_warning())})
    _sim["timeline"] = timeline
    _sim["t0"] = time.time()

def _sim_now():
    if _sim["timeline"] is None:
        _build_sim()
    tl = _sim["timeline"]
    t = (time.time() - _sim["t0"]) % tl[-1]["t"]
    return min(tl, key=lambda e: abs(e["t"] - t))

@app.route("/ui")
def ui():
    from flask import send_file
    import os
    return send_file(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "ui.html"))

@app.route("/score")
def score_now():
    e = _sim_now()
    return jsonify({"score": e["score"], "register_warning": e["warn"]})

@app.route("/coach_demo", methods=["POST"])
def coach_demo():
    """手機頁的「問 AI 教練」：拿模擬 session 當下的特徵走正式 /coach 流程"""
    if _coach["agent"] is None:
        coach_reset()
    e = _sim_now()
    agent = _coach["agent"]
    agent.observe(e["profile"], e["score"])
    advice, src, _ = agent.advise()
    return jsonify({"advice": advice, "source": src,
                    "round": len(agent.history) - 1})

## ---- 多輪調音教練 agent（board 每彈一輪 POST 一次，session 由 server 維護）----
_coach = {"agent": None}

@app.route("/coach/reset", methods=["POST"])
def coach_reset():
    from agent import ToneCoachAgent
    from board_rt import build_reference_profile
    import os.path
    ref_prof = (json.load(open("out/ref_profile.json"))
                if os.path.exists("out/ref_profile.json")
                else build_reference_profile())
    _coach["agent"] = ToneCoachAgent(ref_prof)
    return jsonify({"ok": True})

@app.route("/coach/config", methods=["GET", "POST"])
def coach_config():
    """ME-90 有開哪些區域：POST {"sections": ["od", "eq"]}（pre / od / eq），me90_live.py 會自動送"""
    import agent as A
    if request.method == "POST":
        A.set_me90_sections(request.get_json(force=True).get("sections", []))
    return jsonify({"rig": A.RIG, "sections": sorted(A.ME90_SECTIONS), "knobs": A.me90_knobs()})

@app.route("/coach", methods=["POST"])
def coach():
    """輸入: 板端一輪的 {profile, score}（~400B）
    輸出: agent 的結構化旋鈕指令（LLM 有 key 就走 API，否則 rule policy）"""
    if _coach["agent"] is None:
        coach_reset()
    data = request.get_json(force=True)
    agent = _coach["agent"]
    agent.observe(data["profile"], data["score"])
    advice, src, _ = agent.advise()
    return jsonify({"advice": advice, "source": src,
                    "round": len(agent.history) - 1})

@app.route("/advise", methods=["POST"])
def advise():
    """即時架構用：接收板端 ~400B 特徵 JSON（logmel + score），只做 LLM 建議。
    雲端不再碰音訊 —— 評分已在板端完成。"""
    import numpy as np
    from board_rt import build_reference_profile
    import os.path
    data = request.get_json(force=True)
    ref_prof = (json.load(open("out/ref_profile.json"))
                if os.path.exists("out/ref_profile.json")
                else build_reference_profile())
    prompt = (
        "你是電吉他音色工程師。使用者在調效果器，板端即時評分為 "
        f"{data.get('score')}/100。以下是 reference 與使用者目前的 32-band "
        "log-mel 頻譜（index 小=低頻）。請比較兩者形狀差異，用 3 點、各一句話"
        "給出 Gain/Treble/Mid/Presence 的具體調整方向。\n"
        f"reference: {ref_prof['logmel']}\nuser: {data.get('logmel')}"
    )
    ai = llm_advice(prompt)
    if not ai:
        # 離線 fallback：從 logmel 高低頻差給簡單方向
        r = np.array(ref_prof["logmel"]); u = np.array(data["logmel"])
        d = (u - u.mean()) - (r - r.mean())
        tips = []
        if d[20:].mean() < -0.15: tips.append("高頻不足：調高 Treble/Presence")
        if d[20:].mean() > 0.15: tips.append("高頻過多：調低 Treble")
        if d[8:20].mean() > 0.15: tips.append("中頻過多：調低 Mid")
        if d[8:20].mean() < -0.15: tips.append("中頻不足：調高 Mid")
        ai = "\n".join("• " + t for t in (tips or ["已接近原曲，微調即可"]))
        return jsonify({"advice": ai, "advice_source": "rules"})
    return jsonify({"advice": ai, "advice_source": "llm"})

@app.route("/analyze", methods=["POST"])
def analyze():
    usr_y = load_audio(request.get_data(), request.content_type or "")
    ref_y, _ = sf.read(REF_PATH, dtype="float32")
    s, parts = score(ref_y, usr_y)
    d_ref, d_usr = descriptors(ref_y), descriptors(usr_y)
    prompt = build_llm_prompt(s, parts, d_ref, d_usr)
    ai = llm_advice(prompt)
    advice = ai if ai else "\n".join("• " + a for a in rule_based_advice(d_ref, d_usr))
    return jsonify({"score": s, "similarity": parts,
                    "advice": advice, "advice_source": "llm" if ai else "rules"})

if __name__ == "__main__":
    # macOS 的 AirPlay 接收器占用 5000（連過去會回 403），所以用 5050
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5050)))
