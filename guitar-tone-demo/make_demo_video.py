# -*- coding: utf-8 -*-
"""
make_demo_video.py — 把 me90_live.py --session 錄下來的紀錄做成 Demo 影片

    python me90_live.py --udp 板子IP --session demo1 --camera 0   # 先錄（彈完關掉視窗就結束）
    python make_demo_video.py out/sessions/demo1                    # 產生 out/sessions/demo1/demo.mp4

畫面：
    有攝影機（camera.mp4）：左上鏡頭畫面，下面分數曲線和輸入波形；右邊分數和 AI 教練
    沒有攝影機：左邊分數和分數曲線，右邊 AI 教練，下面輸入波形
聲音：ME-90 進來的吉他聲（調整到適當音量），加上教練的語音（唸的時候吉他聲會稍微壓低）。
分數：有板子 /score 的紀錄就用板子的，否則用 Mac 端（同一套演算法）的。

需要：pip install pillow imageio-ffmpeg soundfile scipy（有攝影機時再加 opencv-python）
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
BG = (18, 20, 26)
PANEL = (30, 33, 42)
FG = (235, 235, 240)
DIM = (140, 145, 160)
GREEN, YELLOW, RED = (60, 200, 110), (240, 190, 60), (230, 80, 70)
ACCENT = (90, 160, 255)
CURVE_SEC = 60          # 分數曲線顯示最近幾秒
FLASH_SEC = 3.0         # 新建議出現後亮顯幾秒


def score_color(s):
    if s is None:
        return DIM
    return GREEN if s >= 90 else (YELLOW if s >= 75 else RED)


def find_font(user_font=None):
    cands = [user_font] if user_font else []
    cands += ["/System/Library/Fonts/PingFang.ttc",
              "/System/Library/Fonts/Hiragino Sans GB.ttc",
              "/System/Library/Fonts/STHeiti Medium.ttc",
              "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
              "/Library/Fonts/Arial Unicode.ttf",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"]
    for c in cands:
        if c and os.path.exists(c):
            return c
    try:                                   # 最後用 matplotlib 找一個有中文字的字型
        from matplotlib import font_manager
        for name in ("PingFang TC", "Heiti TC", "Arial Unicode MS", "Noto Sans CJK TC", "Noto Sans CJK JP"):
            try:
                return font_manager.findfont(name, fallback_to_default=False)
            except Exception:
                pass
    except ImportError:
        pass
    print("找不到中文字型，中文會顯示成方塊；可以用 --font 指定 .ttf / .ttc")
    return None


class Fonts:
    def __init__(self, path):
        def f(size):
            return ImageFont.truetype(path, size) if path else ImageFont.load_default()
        self.title, self.mid, self.small = f(30), f(26), f(20)
        self._path, self._cache = path, {}

    def size(self, n):
        if n not in self._cache:
            self._cache[n] = ImageFont.truetype(self._path, n) if self._path else ImageFont.load_default()
        return self._cache[n]


def load_session(d):
    ev = [json.loads(l) for l in open(os.path.join(d, "events.jsonl"), encoding="utf-8") if l.strip()]
    board = [(e["t"], e["score"], e.get("warn", False)) for e in ev if e["type"] == "board"]
    local = [(e["t"], e["score"], e.get("warn", False)) for e in ev if e["type"] == "score"]
    from_board = len(board) > 10
    scores = board if from_board else local
    advice = [e for e in ev if e["type"] == "advice"]
    resets = [e["t"] for e in ev if e["type"] == "reset"]
    start = next((e for e in ev if e["type"] == "start"), {})
    ref_lm = start.get("ref_logmel")
    if ref_lm is None and os.path.exists(os.path.join("out", "ref_profile.json")):
        ref_lm = json.load(open(os.path.join("out", "ref_profile.json")))["logmel"]
        print("紀錄裡沒有目標頻譜，用現在的 out/ref_profile.json")
    load_session.ref_logmel = ref_lm
    audio, sr = sf.read(os.path.join(d, "input.wav"), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return scores, from_board, advice, resets, audio, sr


def mix_audio(d, audio, sr, advice, out_path, speech_gain=0.9, duck=0.35):
    """吉他聲正規化到峰值 -3 dBFS，教練語音疊上去；唸的時候吉他聲壓到 duck 倍"""
    from scipy.signal import resample_poly
    g = audio / (np.max(np.abs(audio)) + 1e-9) * 10 ** (-3 / 20)
    voice = np.zeros_like(g)
    env = np.ones_like(g)
    for a in advice:
        if not a.get("speech"):
            continue
        p = os.path.join(d, a["speech"])
        if not os.path.exists(p):
            continue
        v, vsr = sf.read(p, dtype="float32")
        if v.ndim > 1:
            v = v.mean(axis=1)
        if vsr != sr:
            v = resample_poly(v, sr, vsr).astype(np.float32)
        i0 = int(a["t"] * sr)
        i1 = min(len(g), i0 + len(v))
        if i1 <= i0:
            continue
        voice[i0:i1] += v[:i1 - i0] * speech_gain
        r = int(0.2 * sr)                  # 壓低吉他聲，前後各 0.2 秒淡入淡出
        lo, hi = max(0, i0 - r), min(len(g), i1 + r)
        ramp = np.ones(hi - lo, np.float32) * duck
        k = i0 - lo
        ramp[:k] = np.linspace(1, duck, k)
        k2 = hi - i1
        if k2 > 0:
            ramp[-k2:] = np.linspace(duck, 1, k2)
        env[lo:hi] = np.minimum(env[lo:hi], ramp)
    y = np.clip(g * env + voice, -1, 1)
    sf.write(out_path, y, sr, subtype="PCM_16")


def wrap(text, font, width, draw):
    """依像素寬度斷行（中文一個字一個字算）"""
    lines, cur = [], ""
    for ch in text:
        if draw.textlength(cur + ch, font=font) > width:
            lines.append(cur); cur = ch
        else:
            cur += ch
    if cur:
        lines.append(cur)
    return lines


def live_spectrum(audio, sr, ref_lm, alpha=0.04):
    """用和板子一樣的演算法（48k -> 16k、EMA）把輸入算一遍，每 0.1 秒存一個 32-band logmel"""
    sys.path.insert(0, os.getcwd())
    import board_rt
    import virtual_pedal as vp
    m = board_rt.BoardToneMeter(ref_profile={"logmel": ref_lm} if ref_lm else None, alpha=alpha)
    dec = vp.Decimator()
    blk = 1536
    ts, lms = [], []
    for i in range(0, len(audio) - blk, blk):
        y = dec.process(audio[i:i + blk].astype(np.float64))
        m.push_samples(np.clip(y * 32767, -32768, 32767).astype(np.int16))
        if (i // blk) % 3 == 0 and m.ema_logmel is not None:
            ts.append((i + blk) / sr)
            lms.append(np.array(m.ema_logmel, float))
    fb = board_rt.mel_filterbank()
    freqs = np.arange(fb.shape[1]) * board_rt.SR / board_rt.N_FFT
    centers = (fb * freqs).sum(axis=1) / fb.sum(axis=1)
    return np.array(ts), (np.array(lms) if lms else np.zeros((0, 32))), centers


REGIONS = (("低頻 BASS", 0, 3), ("中頻 MIDDLE", 3, 17), ("高頻 TREBLE", 17, 32))


class Scene:
    """每一格要畫的狀態，和各區塊的畫法"""

    def __init__(self, F, scores, from_board, advice, resets, audio, sr, title):
        self.F, self.advice, self.resets, self.audio, self.sr, self.title = F, advice, resets, audio, sr, title
        self.st = np.array([s[0] for s in scores], float)
        self.sv = np.array([np.nan if s[1] is None else s[1] for s in scores], float)
        self.sw = np.array([bool(s[2]) for s in scores])
        self.from_board = from_board
        self.ref_lm = np.array(load_session.ref_logmel, float) if load_session.ref_logmel else None
        self.spec_t, self.spec_lm, self.centers = live_spectrum(audio, sr, load_session.ref_logmel)
        if self.ref_lm is not None:
            rc = self.ref_lm - self.ref_lm.mean()
            self.spec_lo, self.spec_hi = rc.min() - 0.7, rc.max() + 0.7
        self.apeak = float(np.max(np.abs(audio)) + 1e-9)
        # 每 0.1 秒有沒有在彈（RMS > -45 dBFS，和 me90_live 的判斷一樣）。
        # 沒在彈時底噪約 -53 dBFS，仍高於板子的靜音閘（-60），分數會亂跳，所以影片裡顯示 --
        hop = sr // 10
        n = len(audio) // hop
        rms = np.sqrt((audio[:n * hop].reshape(n, hop).astype(np.float64) ** 2).mean(axis=1))
        self.playing = rms > 10 ** (-45 / 20)

    def current(self, t):
        k = int(t * 10)
        if not self.playing[max(0, k - 5):k + 1].any():   # 最近 0.5 秒都沒在彈
            return None, False
        i = np.searchsorted(self.st, t, side="right") - 1
        warn = bool(self.sw[i]) if i >= 0 else False
        while i >= 0:
            if not np.isnan(self.sv[i]):
                return float(self.sv[i]), warn
            if self.st[i] < t - 1.0:       # 超過 1 秒沒有新分數（沒在彈）就顯示 --
                break
            i -= 1
        return None, warn

    def header(self, dr, t):
        dr.text((40, 22), self.title, font=self.F.title, fill=FG)
        mm, ss = divmod(int(t), 60)
        dr.text((W - 40, 26), f"{mm:02d}:{ss:02d}", font=self.F.mid, fill=DIM, anchor="ra")

    def score_panel(self, dr, box, t, big):
        x0, y0, x1, y1 = box
        dr.rounded_rectangle(box, 16, fill=PANEL)
        cur, warn = self.current(t)
        label = "即時分數（AMB82-mini 板上運算）" if self.from_board else "即時分數（Mac 端，與板上同一套演算法）"
        dr.text((x0 + 24, y0 + 16), label, font=self.F.small, fill=DIM)
        col = score_color(cur)
        cy = y0 + 40 + (y1 - y0 - 100) / 2
        dr.text(((x0 + x1) / 2, cy), "--" if cur is None else f"{cur:.0f}",
                font=self.F.size(big), fill=col, anchor="mm")
        by = y1 - 44
        dr.rounded_rectangle((x0 + 30, by, x1 - 30, by + 18), 9, fill=(55, 58, 70))
        if cur is not None:
            dr.rounded_rectangle((x0 + 30, by, x0 + 30 + (x1 - x0 - 60) * max(0, min(100, cur)) / 100, by + 18),
                                 9, fill=col)
        if warn:
            dr.text((x1 - 24, y0 + 16), "請在原曲把位附近彈", font=self.F.small, fill=RED, anchor="ra")

    def curve(self, dr, box, t, framed=True):
        x0, y0, x1, y1 = box
        if framed:
            dr.rounded_rectangle(box, 16, fill=PANEL)
        cx0, cy0, cx1, cy1 = x0 + 30, y0 + 14, x1 - 50, y1 - 34
        y90 = cy1 - (cy1 - cy0) * 0.9
        dr.line((cx0, y90, cx1, y90), fill=(70, 110, 80), width=1)
        dr.text((cx1 + 6, y90), "90", font=self.F.small, fill=(70, 140, 90), anchor="lm")
        m = (self.st > t - CURVE_SEC) & (self.st <= t) & ~np.isnan(self.sv)
        if m.sum() > 1:
            xs = cx0 + (self.st[m] - (t - CURVE_SEC)) / CURVE_SEC * (cx1 - cx0)
            ys = cy1 - np.clip(self.sv[m], 0, 100) / 100 * (cy1 - cy0)
            dr.line(list(zip(xs.tolist(), ys.tolist())), fill=ACCENT, width=3)
        for a in self.advice:              # 問教練的時間點畫一條虛線
            if t - CURVE_SEC < a["t"] <= t:
                x = cx0 + (a["t"] - (t - CURVE_SEC)) / CURVE_SEC * (cx1 - cx0)
                for yy in range(int(cy0), int(cy1), 8):
                    dr.line((x, yy, x, yy + 4), fill=(200, 200, 120), width=1)
        dr.text((cx0, cy1 + 6), f"分數變化（最近 {CURVE_SEC} 秒，虛線 = 問教練）", font=self.F.small, fill=DIM)

    def coach_panel(self, dr, box, t, big=34, n_hist=6, act_chars=16):
        x0, y0, x1, y1 = box
        dr.rounded_rectangle(box, 16, fill=PANEL)
        last_reset = max([r for r in self.resets if r <= t], default=-1)
        shown = [a for a in self.advice if last_reset < a["t"] <= t]
        src = {"llm": "Claude API", "rules": "離線規則"}.get(shown[-1].get("source"), "") if shown else ""
        dr.text((x0 + 24, y0 + 16), "AI 教練" + (f"（{src}）" if src else ""), font=self.F.small, fill=DIM)
        if not shown:
            dr.text((x0 + 30, y0 + 80), "彈一段，停下來，", font=self.F.mid, fill=DIM)
            dr.text((x0 + 30, y0 + 118), "教練會自動給建議", font=self.F.mid, fill=DIM)
            return
        a = shown[-1]
        flash = t - a["t"] < FLASH_SEC
        bx = (x0 + 18, y0 + 50, x1 - 18, y0 + 50 + 70 + big * 2 + 10)
        dr.rounded_rectangle(bx, 12, fill=(45, 60, 90) if flash else (38, 42, 54))
        head, _, body = a.get("say", "").partition("。")
        dr.text((bx[0] + 18, bx[1] + 14), head, font=self.F.mid, fill=FG)
        yy = bx[1] + 56
        fb = self.F.size(big)
        for line in wrap(body.strip().rstrip("。") or "—", fb, bx[2] - bx[0] - 36, dr)[:2]:
            dr.text((bx[0] + 18, yy), line, font=fb, fill=(255, 230, 120) if flash else FG)
            yy += big + 10
        yy = bx[3] + 16
        dr.text((x0 + 24, yy), "每一輪", font=self.F.small, fill=DIM)
        yy += 30
        fit = max(1, int((y1 - 8 - yy) // 28))           # 放得下幾行，就列最近的幾輪
        for h in shown[-min(n_hist, fit):]:
            sc = h.get("score")
            dr.text((x0 + 30, yy), f"第 {h.get('round')} 輪", font=self.F.small, fill=DIM)
            dr.text((x0 + 120, yy), "--" if sc is None else f"{sc:5.1f}", font=self.F.small, fill=score_color(sc))
            act = h.get("say", "").partition("。")[2].strip("。 ")
            act = act if len(act) <= act_chars else act[:act_chars - 1] + "…"
            dr.text((x0 + 195, yy), act, font=self.F.small, fill=FG)
            yy += 28

    def spectrum(self, dr, box, t):
        """目標 / 這一輪平均 / 現在 的頻譜形狀（扣掉整體音量，和評分看的一樣）"""
        x0, y0, x1, y1 = box
        dr.rounded_rectangle(box, 16, fill=PANEL)
        dr.text((x0 + 20, y0 + 10), "頻譜形狀（已扣掉整體音量，評分就是比這個）", font=self.F.small, fill=DIM)
        if self.ref_lm is None:
            dr.text((x0 + 20, y0 + 50), "沒有目標頻譜", font=self.F.small, fill=DIM)
            return
        bars_w = 360
        px0, px1, py0, py1 = x0 + 30, x1 - 30 - bars_w, y0 + 40, y1 - 30
        n = len(self.ref_lm)
        xs = [px0 + (px1 - px0) * (i + 0.5) / n for i in range(n)]
        # 三個區域的底色和名稱（對應 ME-90 EQ 的三顆旋鈕）
        for k, (name, a, b) in enumerate(REGIONS):
            xa = px0 + (px1 - px0) * a / n
            xb = px0 + (px1 - px0) * b / n
            dr.rectangle((xa, py0, xb, py1), fill=(36, 40, 50) if k % 2 == 0 else (32, 35, 44))
            dr.text(((xa + xb) / 2, py1 + 4), name, font=self.F.small, fill=DIM, anchor="ma")

        def ys(v):
            c = np.asarray(v, float) - np.mean(v)
            return [py1 - (py1 - py0) * (min(max(u, self.spec_lo), self.spec_hi) - self.spec_lo)
                    / (self.spec_hi - self.spec_lo) for u in c]

        legend = [("目標", (200, 200, 205))]
        bar_sets = []
        dr.line(list(zip(xs, ys(self.ref_lm))), fill=(200, 200, 205), width=5)
        last_reset = max([r for r in self.resets if r <= t], default=-1)
        rounds = [a for a in self.advice if last_reset < a["t"] <= t and a.get("logmel")]
        if rounds:
            a = rounds[-1]
            dr.line(list(zip(xs, ys(a["logmel"]))), fill=(255, 170, 60), width=4)
            legend.append((f"第 {a.get('round')} 輪平均", (255, 170, 60)))
            bar_sets.append((a["logmel"], (255, 170, 60)))
        cur, _ = self.current(t)
        j = np.searchsorted(self.spec_t, t, side="right") - 1
        if cur is not None and j >= 0:
            dr.line(list(zip(xs, ys(self.spec_lm[j]))), fill=ACCENT, width=2)
            legend.append(("現在", ACCENT))
            bar_sets.append((self.spec_lm[j], ACCENT))
        self.region_bars(dr, (x1 - bars_w, y0 + 40, x1 - 20, y1 - 30), bar_sets)
        lx = px1
        for name, col in reversed(legend):
            w = dr.textlength(name, font=self.F.small)
            dr.text((lx, y0 + 10), name, font=self.F.small, fill=col, anchor="ra")
            dr.line((lx - w - 30, y0 + 22, lx - w - 8, y0 + 22), fill=col, width=4)
            lx -= w + 50

    def region_bars(self, dr, box, sets, rng=8.0):
        """三區和目標差幾 dB（已扣整體音量）：往上 = 比目標多，往下 = 比目標少"""
        x0, y0, x1, y1 = box
        mid = (y0 + y1) / 2
        half = (y1 - y0) / 2 - 16                 # 上下留位置寫數字
        dr.line((x0, mid, x1, mid), fill=(90, 95, 110), width=1)
        dr.text((x0 + 10, y0 - 30), "三區和目標差幾 dB", font=self.F.small, fill=DIM)
        r = self.ref_lm - self.ref_lm.mean()
        gw = (x1 - x0) / 3
        for k, (name, a, b) in enumerate(REGIONS):
            gx = x0 + gw * k
            dr.text((gx + gw / 2, y1 + 4), name.split()[0], font=self.F.small, fill=DIM, anchor="ma")
            for m, (v, col) in enumerate(sets):
                v = np.asarray(v, float)
                db = float(((v - v.mean()) - r)[a:b].mean() * 10)
                h = max(-1, min(1, db / rng)) * half
                bx = gx + 14 + m * (gw - 28) / 2
                bw = (gw - 28) / 2 - 6
                c = (90, 190, 120) if abs(db) < 1.5 else col
                dr.rectangle((bx, min(mid, mid - h), bx + bw, max(mid, mid - h)), fill=c)
                lbl = "0" if round(db) == 0 else f"{db:+.0f}"
                dr.text((bx + bw / 2, mid - h - 2 if db >= 0 else mid - h + 2), lbl,
                        font=self.F.size(16), fill=FG, anchor="md" if db >= 0 else "ma")

    def wave(self, dr, box, t):
        x0, y0, x1, y1 = box
        dr.rounded_rectangle(box, 16, fill=PANEL)
        dr.text((x0 + 20, y0 + 10), "ME-90 輸入", font=self.F.small, fill=DIM)
        n = int(3 * self.sr)
        i1 = int(t * self.sr); i0 = max(0, i1 - n)
        seg = self.audio[i0:i1]
        if len(seg) == 0:
            return
        cols = x1 - x0 - 160
        k = max(1, len(seg) // cols)
        seg = seg[:len(seg) // k * k].reshape(-1, k)
        pk = np.abs(seg).max(axis=1) / self.apeak
        mid = (y0 + y1) / 2
        xs = x0 + 140 + (cols - len(pk))
        hh = (y1 - y0) / 2 - 10
        for j, p in enumerate(pk):
            dr.line((xs + j, mid - p * hh, xs + j, mid + p * hh), fill=(110, 130, 170))


def parse_time(x):
    """'1:23.5' 或 '83.5' -> 秒"""
    if ":" in x:
        m, sec = x.split(":", 1)
        return int(m) * 60 + float(sec)
    return float(x)


def build_captions(advice, resets, dur, bad_desc, done_score, subs_file=None):
    """自動字幕：目標 -> 調壞 -> 照教練轉 -> 回到 90 分以上。回傳 [(開始, 結束, 文字)]
    subs_file 每行「開始-結束 文字」（時間可寫 1:23 或 83），會蓋掉那段時間的自動字幕"""
    caps = []
    tr = resets[0] if resets else None
    if tr is None and advice:
        # 沒按「教練重來」：開頭彈目標那一段教練也評了一次（分數高），
        # 之後第一個分數掉下去的那一輪才是調壞的起點
        hi = [a.get("score") is not None and a["score"] >= done_score for a in advice]
        if hi[0] and not all(hi):
            i = hi.index(False)
            tr = advice[i - 1]["t"] + 0.5
    rounds = [a for a in advice if tr is None or a["t"] > tr]
    if tr is not None and tr > 2:
        caps.append((0.0, tr, "① 目標音色：這是要模仿的聲音"))
    t_bad = tr if tr is not None else 0.0
    t_first = rounds[0]["t"] if rounds else dur
    caps.append((t_bad, t_first, f"② 把音色調壞：{bad_desc}"))
    start_score = rounds[0].get("score") if rounds else None
    for i, a in enumerate(rounds):
        t_next = rounds[i + 1]["t"] if i + 1 < len(rounds) else dur
        sc = a.get("score")
        done = (not a.get("adjustments")) and "很接近目標" in a.get("say", "")
        if done or (sc is not None and sc >= done_score and "adjustments" not in a):
            txt = f"④ 回到 {sc:.0f} 分"
            if start_score is not None and i > 0:
                txt += f"：從 {start_score:.0f} 分開始，照 AI 教練調了 {i} 次"
            caps.append((a["t"], t_next, txt))
        else:
            caps.append((a["t"], t_next, f"③ 照 AI 教練的建議轉旋鈕，再彈一段（第 {a.get('round')} 輪 {sc:.0f} 分）"
                         if sc is not None else "③ 照 AI 教練的建議轉旋鈕，再彈一段"))
    if subs_file:
        manual = []
        for line in open(subs_file, encoding="utf-8"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            span, _, text = line.partition(" ")
            a, _, b = span.partition("-")
            manual.append((parse_time(a), parse_time(b), text.strip()))
        caps = [c for c in caps if not any(m[0] < c[1] and c[0] < m[1] for m in manual)] + manual
    return sorted(caps)


def draw_caption(img, text, box, F):
    """在 box 底部畫半透明字幕條"""
    if not text:
        return img
    x0, y0, x1, y1 = box
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(over)
    for size in (28, 25, 22):                # 先試著縮小字放進一行
        f = F.size(size)
        lines = wrap(text, f, x1 - x0 - 60, od)
        if len(lines) == 1:
            break
    lines = lines[:2]
    hgt = 20 + 40 * len(lines)
    od.rectangle((x0, y1 - hgt, x1, y1), fill=(0, 0, 0, 170))
    yy = y1 - hgt + 12
    for ln in lines:
        od.text(((x0 + x1) / 2, yy), ln, font=f, fill=(255, 255, 255, 255), anchor="ma")
        yy += 40
    return Image.alpha_composite(img.convert("RGBA"), over).convert("RGB")


def fit_frame(frame_rgb, w, h):
    """等比例縮放後置中放進 w x h（多出來的部分裁掉）"""
    img = Image.fromarray(frame_rgb)
    s = max(w / img.width, h / img.height)
    img = img.resize((int(img.width * s + 0.5), int(img.height * s + 0.5)))
    l, t = (img.width - w) // 2, (img.height - h) // 2
    return img.crop((l, t, l + w, t + h))


class CameraTrack:
    """camera.mp4 照 camera_ts.json 的時間取對應的那一格（時間只會往前走）"""

    def __init__(self, d, lag):
        import cv2
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(os.path.join(d, "camera.mp4"))
        self.ts = json.load(open(os.path.join(d, "camera_ts.json")))
        self.lag = lag
        self.i = 0
        self.frame = None

    def at(self, t):
        target = t + self.lag              # 攝影機畫面本身比聲音晚一點到
        while self.i < len(self.ts) and self.ts[self.i] <= target:
            ok, f = self.cap.read()
            self.i += 1
            if ok:
                self.frame = f
        if self.frame is None:
            return None
        return self.cv2.cvtColor(self.frame, self.cv2.COLOR_BGR2RGB)


def caption_at(caps, t):
    for a, b, txt in caps:
        if a <= t < b:
            return txt
    return ""


def render(scene, t, cam_rgb=None, has_cam=False, caps=()):
    img = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(img)
    scene.header(dr, t)
    if not has_cam:
        scene.score_panel(dr, (40, 72, 620, 300), t, big=130)
        scene.curve(dr, (40, 310, 620, 430), t)
        scene.coach_panel(dr, (650, 72, W - 40, 430), t, n_hist=4)
        scene.spectrum(dr, (40, 440, W - 40, H - 70), t)
        return draw_caption(img, caption_at(caps, t), (40, H - 66, W - 40, H - 10), scene.F)
    # 有攝影機：左上鏡頭、下面分數曲線；右邊分數 + 教練；最下面整排頻譜
    cam_box = (30, 72, 30 + 640, 72 + 360)
    if cam_rgb is not None:
        img.paste(fit_frame(cam_rgb, cam_box[2] - cam_box[0], cam_box[3] - cam_box[1]), cam_box[:2])
    else:
        dr.rectangle(cam_box, fill=PANEL)
    scene.curve(dr, (30, 442, 670, 552), t)
    scene.score_panel(dr, (686, 72, W - 30, 262), t, big=100)
    scene.coach_panel(dr, (686, 272, W - 30, 552), t, big=30, n_hist=3, act_chars=14)
    scene.spectrum(dr, (30, 562, W - 30, H - 12), t)
    return draw_caption(img, caption_at(caps, t), cam_box, scene.F)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="session 資料夾，例如 out/sessions/demo1")
    ap.add_argument("-o", "--out", help="輸出檔（預設 session 資料夾裡的 demo.mp4）")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--start", type=float, default=0.0, help="從第幾秒開始")
    ap.add_argument("--end", type=float, default=None, help="到第幾秒結束")
    ap.add_argument("--title", default="AMB82-mini 電吉他音色評分 × AI 教練")
    ap.add_argument("--font", help="中文字型檔（.ttf / .ttc）")
    ap.add_argument("--cam-lag", type=float, default=0.1,
                    help="攝影機畫面比聲音晚多少秒（預設 0.1；畫面和聲音對不上時調整）")
    ap.add_argument("--bad-desc", default="TREBLE 最大、MIDDLE 最小", help="字幕裡「調壞」那段的說明")
    ap.add_argument("--done-score", type=float, default=90,
                    help="舊紀錄沒有教練建議內容時，這一輪平均到幾分字幕就說回來了（新紀錄看教練有沒有說接近目標）")
    ap.add_argument("--subs", help="自己的字幕檔，每行「開始-結束 文字」，例：0:05-0:12 這是目標音色")
    ap.add_argument("--no-subs", action="store_true", help="不要字幕")
    ap.add_argument("--intro", help="接在影片最前面的片段，例如 out/target_clip.mp4（目標影片）")
    ap.add_argument("--no-camera", action="store_true", help="有錄攝影機也不要放進影片")
    args = ap.parse_args()

    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    d = args.session
    scores, from_board, advice, resets, audio, sr = load_session(d)
    print("分數來源：" + ("板子" if from_board else "Mac 端（沒有板子的紀錄）"))
    scene = Scene(Fonts(find_font(args.font)), scores, from_board, advice, resets, audio, sr, args.title)
    cam = None
    if not args.no_camera and os.path.exists(os.path.join(d, "camera_ts.json")):
        cam = CameraTrack(d, args.cam_lag)
        print(f"攝影機：{len(cam.ts)} 格")
    dur = len(audio) / sr
    t0, t1 = args.start, min(args.end or dur, dur)
    caps = [] if args.no_subs else build_captions(advice, resets, dur, args.bad_desc, args.done_score, args.subs)
    for a, b, txt in caps:
        print(f"  字幕 {a:6.1f}–{b:6.1f}  {txt}")

    import tempfile
    mix = os.path.join(tempfile.gettempdir(), f"_mix_{os.getpid()}.wav")   # 暫存檔放系統暫存區
    mix_audio(d, audio, sr, advice, mix)
    out = args.out or os.path.join(d, "demo.mp4")
    cmd = [ffmpeg, "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(args.fps), "-i", "-",
           "-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}", "-i", mix,
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20",
           "-c:a", "aac", "-b:a", "192k", "-shortest", out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = int((t1 - t0) * args.fps)
    for k in range(n):
        t = t0 + k / args.fps
        frame = cam.at(t) if cam else None
        p.stdin.write(render(scene, t, frame, has_cam=cam is not None, caps=caps).tobytes())
        if k % (args.fps * 10) == 0:
            print(f"\r{t - t0:6.1f} / {t1 - t0:.1f} 秒", end="", flush=True)
    p.stdin.close()
    p.wait()
    os.remove(mix)
    if args.intro:
        body = out + ".body.mp4"
        os.replace(out, body)
        r = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", args.intro, "-i", body, "-filter_complex",
                            f"[0:v]scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2,"
                            f"setsar=1,fps={args.fps}[v0];[0:a]aresample=48000,aformat=channel_layouts=mono[a0];"
                            f"[1:v]setsar=1,fps={args.fps}[v1];[1:a]aresample=48000,aformat=channel_layouts=mono[a1];"
                            "[v0][a0][v1][a1]concat=n=2:v=1:a=1[v][a]",
                            "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-preset", "veryfast", "-crf", "20", "-c:a", "aac", "-b:a", "192k", out],
                           capture_output=True, text=True)
        if r.returncode == 0:
            os.remove(body)
            print(f"開頭接上 {args.intro}")
        else:
            os.replace(body, out)
            print(f"接開頭片段失敗（影片沒有接）：{r.stderr.strip()[:300]}")
    print(f"\n完成：{out}")


if __name__ == "__main__":
    sys.exit(main())
