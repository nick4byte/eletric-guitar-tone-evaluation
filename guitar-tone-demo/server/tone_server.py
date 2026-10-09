# -*- coding: utf-8 -*-
"""
音色評分伺服器：AMB82-mini 透過 WiFi 把錄音 POST 上來，回傳分數與建議。

端點：
  POST /upload/ref    上傳參考曲片段（SD 卡裡的原曲檔，任意格式：wav/mp3/mp4）
  POST /upload/take   上傳使用者錄音（AMB82-mini 錄的 .mp4 AAC），立即回傳評分 JSON
  GET  /result        取最近一次評分（給網頁或序列埠輪詢用）

啟動：python3 tone_server.py   （預設 0.0.0.0:5000）

AI 建議有兩層：
  1. tone_analysis.suggest() 規則式建議（離線可用，demo 預設）
  2. 若設定環境變數 ANTHROPIC_API_KEY，會再呼叫 LLM 把量測結果
     改寫成更自然的教學式建議（對話型 AI 的部分）。
"""

import os
import json
import time
from flask import Flask, request, jsonify
from tone_analysis import analyze_pair

UPLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

REF_PATH_FILE = os.path.join(UPLOAD_DIR, "_ref_path.txt")
LAST_RESULT = os.path.join(UPLOAD_DIR, "_last_result.json")

app = Flask(__name__)


def _save_body(req, name_prefix: str) -> str:
    """接受 multipart 的 file 欄位或 raw body（AMB82 直接 POST 位元組比較簡單）。"""
    ext = req.args.get("ext", "mp4")
    path = os.path.join(UPLOAD_DIR, f"{name_prefix}_{int(time.time())}.{ext}")
    if "file" in req.files:
        req.files["file"].save(path)
    else:
        with open(path, "wb") as f:
            f.write(req.get_data())
    if os.path.getsize(path) < 1000:
        os.remove(path)
        raise ValueError("收到的音檔太小，可能上傳失敗")
    return path


def llm_polish(measured: dict) -> str | None:
    """選配：把量測結果交給 LLM 產生自然語言建議（需要 ANTHROPIC_API_KEY）。"""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        msg = client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=400,
            messages=[{
                "role": "user",
                "content": (
                    "你是電吉他音色教練。以下是使用者音色與參考曲的量測差異(JSON)，"
                    "請用繁體中文、口語、三句以內，告訴他效果器/音箱旋鈕該怎麼調：\n"
                    + json.dumps(measured, ensure_ascii=False)
                ),
            }],
        )
        return msg.content[0].text
    except Exception as e:
        return f"(LLM 建議產生失敗：{e})"


@app.post("/upload/ref")
def upload_ref():
    try:
        path = _save_body(request, "ref")
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    with open(REF_PATH_FILE, "w") as f:
        f.write(path)
    return jsonify({"ok": True, "msg": "參考曲已更新", "path": os.path.basename(path)})


@app.post("/upload/take")
def upload_take():
    if not os.path.exists(REF_PATH_FILE):
        return jsonify({"ok": False, "error": "尚未上傳參考曲，請先 POST /upload/ref"}), 400
    ref_path = open(REF_PATH_FILE).read().strip()
    try:
        take_path = _save_body(request, "take")
        result = analyze_pair(ref_path, take_path)
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400

    llm_text = llm_polish({"score": result["score"], "diffs": result["diffs"]})
    if llm_text:
        result["llm_advice"] = llm_text

    out = {"ok": True, **result}
    with open(LAST_RESULT, "w") as f:
        json.dump(out, f, ensure_ascii=False)
    return jsonify(out)


@app.get("/result")
def result():
    if not os.path.exists(LAST_RESULT):
        return jsonify({"ok": False, "error": "還沒有評分結果"}), 404
    return jsonify(json.load(open(LAST_RESULT)))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
