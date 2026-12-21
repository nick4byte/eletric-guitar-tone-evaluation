# -*- coding: utf-8 -*-
"""
virtual_pedal.py — 虛擬吉他 + 虛擬效果器（取代實體吉他和效果器）

    虛擬吉他（synth.py 的 riff，或自己的 DI 錄音）一直循環播放
      -> 虛擬效果器（Gain / Treble / Mid / Presence，和 agent.py 的旋鈕一致）
      -> 輸出：
           1. 電腦的音訊輸出（耳機孔接板子的 mic 輸入，或讓觀眾聽）
           2. --udp 板子IP：把 16 kHz PCM 用 UDP 直接送給板子（不用接線）
           3. 本機用 board_rt 即時算分數（不接板子也能完整跑一次 demo）

用法：
    pip install sounddevice numpy scipy soundfile
    python virtual_pedal.py                       # 開 GUI，只在本機算分數
    python virtual_pedal.py --udp 192.168.43.50   # 同時用 UDP 把音訊送給板子
    python virtual_pedal.py --riff short          # 改回 synth.py 的 2.5 秒 riff
    python virtual_pedal.py --dry my_di.wav       # 用自己的 DI 錄音當虛擬吉他
    python virtual_pedal.py --dry song.wav --start 30 --length 15   # 只循環 30–45 秒
    python virtual_pedal.py --make-ref            # 只產生目標音色的 profile，不開 GUI
    python virtual_pedal.py --selftest            # 檢查效果鏈和 synth.py 一致

「問 AI 教練」會 POST 到 server.py 的 /coach（先在另一個終端機跑 python server.py）。
server 用 port 5050：macOS 的 AirPlay 接收器占用 5000，連過去會得到 403。
"""
import argparse
import json
import os
import queue
import socket
import struct
import threading
import time
import urllib.request

import numpy as np
from scipy import signal

import board_rt
from board_rt import BoardToneMeter, HOP

BOARD_SR = board_rt.SR          # 16 kHz，板子的取樣率
ENGINE_SR = 48000               # 效果器內部和音訊輸出的取樣率
DECIM = ENGINE_SR // BOARD_SR   # 3
BLOCK = HOP * DECIM             # 1536 @48k = 512 @16k = 板子的一個 hop
OUT_GAIN = 0.22                 # 效果鏈輸出的固定增益（分數和音量無關）。
                                # 旋鈕全開時效果鏈峰值約 3.8，乘上 0.22 約 0.83，不會削波

# 旋鈕：名稱 -> (參數名, 最小, 最大, 單位)。範圍和 agent.UserSimulator 一致
KNOBS = {
    "gain":     ("gain_db",    0.0,    30.0,   "dB"),
    "treble":   ("treble_db", -8.0,     8.0,   "dB"),
    "mid":      ("mid_db",    -8.0,     8.0,   "dB"),
    "presence": ("cab_cutoff", 2000.0, 7500.0, "Hz"),
}
# 目標音色 = synth.py 的 reference。起點是 Demo 開場「調壞的音色」：用 16 秒 riff 約 64 分，
# 規則版教練第 3 輪 91、第 5 輪 98（2026-12-10 實測）
# 即時分數的 EMA α：16 秒 riff 每 0.25 秒換和弦，用板端原本的 0.06 時，目標音色的分數
# 會在 88–97 跳動；0.04 時是 92–98，轉旋鈕後約 0.7 秒到位。板端要用同一個值。
LIVE_ALPHA = 0.04
TARGET_PRESET = {"gain_db": 24.0, "treble_db": 5.0, "mid_db": -2.0, "cab_cutoff": 5500.0}
START_PRESET = {"gain_db": 8.0, "treble_db": -4.0, "mid_db": 3.0, "cab_cutoff": 3200.0}

REF_JSON = "out/ref_profile.json"
REF_HEADER = "out/ref_profile.h"
REF_WAV = "out/virtual_ref.wav"


# ---------------------------------------------------------------------------
# 效果鏈：和 synth.tone_chain 同一套運算，但改成可以一塊一塊處理（濾波器保留狀態）
# ---------------------------------------------------------------------------
class PedalChain:
    def __init__(self, sr=ENGINE_SR, params=None):
        self.sr = sr
        self.zi_hi = self.zi_pk = self.zi_lp = None
        self.p = None
        self.set_params(params or START_PRESET)

    def set_params(self, params):
        p = dict(params)
        sr = self.sr
        self.g = 10 ** (p["gain_db"] / 20)
        self.tanh_g = np.tanh(self.g)
        self.k_hi = 10 ** (p["treble_db"] / 20) - 1
        self.k_pk = 10 ** (p["mid_db"] / 20) - 1
        if self.p is None:
            self.b_hi, self.a_hi = signal.iirfilter(2, 3000 / (sr / 2), btype="highpass")
            self.b_pk, self.a_pk = signal.iirpeak(800 / (sr / 2), Q=1.0)
            self.zi_hi = np.zeros(max(len(self.a_hi), len(self.b_hi)) - 1)
            self.zi_pk = np.zeros(max(len(self.a_pk), len(self.b_pk)) - 1)
        if self.p is None or p["cab_cutoff"] != self.p["cab_cutoff"]:
            cut = min(p["cab_cutoff"], 0.45 * sr)
            self.b_lp, self.a_lp = signal.butter(4, cut / (sr / 2), btype="lowpass")
            if self.zi_lp is None:
                self.zi_lp = np.zeros(max(len(self.a_lp), len(self.b_lp)) - 1)
        self.p = p

    def process(self, x):
        y = np.tanh(self.g * x) / self.tanh_g
        # treble / mid 和 tone_chain 一樣是串接；濾波器一直跑，|dB|<0.1 時係數就是 0
        s, self.zi_hi = signal.lfilter(self.b_hi, self.a_hi, y, zi=self.zi_hi)
        if abs(self.p["treble_db"]) >= 0.1:
            y = y + self.k_hi * s
        s, self.zi_pk = signal.lfilter(self.b_pk, self.a_pk, y, zi=self.zi_pk)
        if abs(self.p["mid_db"]) >= 0.1:
            y = y + self.k_pk * s
        y, self.zi_lp = signal.lfilter(self.b_lp, self.a_lp, y, zi=self.zi_lp)
        return y


class Decimator:
    """48 kHz -> 16 kHz，抗混疊 FIR 保留狀態，可以一塊一塊處理"""

    def __init__(self, factor=DECIM, sr=ENGINE_SR):
        self.f = factor
        self.b = signal.firwin(121, 7000, fs=sr)
        self.zi = np.zeros(len(self.b) - 1)

    def process(self, x):
        y, self.zi = signal.lfilter(self.b, [1.0], x, zi=self.zi)
        return y[::self.f]       # 區塊長度是 factor 的倍數，相位不會亂


# ---------------------------------------------------------------------------
# 虛擬吉他：16 秒的搖滾 riff（8 小節，120 BPM，八分音符），比 synth.py 的 2.5 秒 riff 耐聽
# ---------------------------------------------------------------------------
E2, G2, A2, B2, C3, D3 = 82.41, 98.00, 110.00, 123.47, 130.81, 146.83
# 每小節 8 個八分音符：(根音, 類型)，"o"=開放和弦、"m"=悶音、None=休止
_O, _M = "o", "m"
# 每小節都是「悶悶 開 休 悶悶 開 開」同一個節奏型，只換音高。
# 織度（悶音和開放和弦的比例）每小節一樣，同一個音色的分數才不會因為彈到不同小節而跳動。
def _bar(r, a, b):
    return [(r, _M), (r, _M), (r, _O), None, (r, _M), (r, _M), (a, _O), (b, _O)]


LONG_RIFF_BARS = [
    _bar(E2, G2, A2), _bar(E2, D3, C3), _bar(E2, G2, A2), _bar(A2, G2, E2),
    _bar(A2, C3, D3), _bar(G2, B2, A2), _bar(E2, G2, A2), _bar(E2, B2, G2),
]

def _ks(freq, n, sr, damp, rng):
    """Karplus-Strong 撥弦（每次處理一個週期，用 numpy 向量化）"""
    p = max(2, int(round(sr / freq)))
    buf = rng.uniform(-1, 1, p)
    out = np.empty(n)
    for i in range(0, n, p):
        k = min(p, n - i)
        out[i:i + k] = buf[:k]
        buf = damp * 0.5 * (buf + np.roll(buf, -1))
    return out


def long_riff(sr=ENGINE_SR, bpm=120, seed=42, octave=0, lead=False):
    """octave：整段移高幾個八度。lead=True：只彈單音（不加五度），像在高把位彈 solo"""
    rng = np.random.default_rng(seed)
    mult = 2.0 ** octave
    eighth = int(sr * 60 / bpm / 2)
    tail = int(sr * 0.6)                     # 開放和弦可以延續到下一拍
    total = eighth * 8 * len(LONG_RIFF_BARS)
    x = np.zeros(total + tail)
    pos = 0
    for bar in LONG_RIFF_BARS:
        for ev in bar:
            if ev is not None:
                f, kind = ev
                f *= mult
                n = eighth if kind == _M else eighth + tail
                damp = 0.990 if kind == _M else 0.997
                if lead:
                    v = _ks(f, n, sr, damp, rng)
                else:
                    v = _ks(f, n, sr, damp, rng) + 0.7 * _ks(f * 1.5, n, sr, damp, rng) \
                        + 0.4 * _ks(f * 2, n, sr, damp, rng)
                env = np.exp(-np.linspace(0, 6.0 if kind == _M else 2.5, n))
                if kind == _M:                # 悶音：短、暗
                    b, a = signal.butter(2, 1500 / (sr / 2))
                    v = signal.lfilter(b, a, v)
                    v *= 0.8
                fade = np.ones(n)
                fade[-64:] = np.linspace(1, 0, 64)
                jitter = int(rng.integers(0, sr // 400))   # 一點點不整齊，像真人
                s0 = pos + jitter
                seg = (v * env * fade)[:len(x) - s0]
                x[s0:s0 + len(seg)] += seg
            pos += eighth
    # 尾巴疊回開頭，循環時不會斷
    x[:tail] += x[total:]
    return x[:total]


def source_name(path=None, start=0.0, length=None, riff="long"):
    if not path:
        return "synth" if riff == "short" else "synth-long"
    return f"{os.path.basename(path)}@{start:g}+{length if length else 'all'}"


def load_dry(path=None, start=0.0, length=None, riff="long"):
    """虛擬吉他的乾聲（未經效果器），回傳 ENGINE_SR 的 float 陣列。
    start / length（秒）可以只取音檔的一段來循環。"""
    if path:
        import soundfile as sf
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = x.mean(axis=1)
        i0 = int(start * sr)
        i1 = len(x) if not length else i0 + int(length * sr)
        x = x[i0:i1]
        if len(x) < sr:
            raise SystemExit(f"{path} 取出來的長度不到 1 秒，檢查 --start / --length")
    elif riff == "long":
        x, sr = long_riff(), ENGINE_SR
    else:
        from synth import riff as short_riff
        np.random.seed(42)
        x, sr = short_riff(), 16000
    if sr != ENGINE_SR:
        from math import gcd
        g = gcd(sr, ENGINE_SR)
        x = signal.resample_poly(x, ENGINE_SR // g, sr // g)
    x = x / (np.max(np.abs(x)) + 1e-9)
    n = (len(x) // BLOCK) * BLOCK          # 剪成整數個 block，循環比較乾淨
    return x[:n].astype(np.float64)


def to_int16(x16k):
    return (np.clip(x16k, -1.0, 1.0) * 32767).astype(np.int16)


# ---------------------------------------------------------------------------
# 目標音色：用同一條效果鏈離線跑一次，再走 board_rt 的 run_segment
# ---------------------------------------------------------------------------
def render(params, dry, loops=2):
    chain, dec = PedalChain(params=params), Decimator()
    out = []
    for _ in range(loops):
        for i in range(0, len(dry), BLOCK):
            out.append(dec.process(chain.process(dry[i:i + BLOCK]) * OUT_GAIN))
    return to_int16(np.concatenate(out))


def make_reference(params=TARGET_PRESET, dry=None, write=True, source="synth"):
    dry = load_dry() if dry is None else dry
    pcm = render(params, dry)
    prof, _ = board_rt.run_segment(pcm)
    prof["preset"] = {k: round(float(v), 2) for k, v in params.items()}
    prof["source"] = source
    if write:
        os.makedirs("out", exist_ok=True)
        if os.path.exists(REF_JSON) and not os.path.exists("out/ref_profile_synth16k.json"):
            os.replace(REF_JSON, "out/ref_profile_synth16k.json")   # 保留舊的那份
        with open(REF_JSON, "w") as f:
            json.dump(prof, f)
        write_ref_header(prof)
        import soundfile as sf
        sf.write(REF_WAV, pcm, BOARD_SR, subtype="PCM_16")
    return prof


def write_ref_header(prof, path=REF_HEADER):
    """板子用的 C header，省掉在板子上解析 JSON"""
    lm = ", ".join(f"{v:.3f}f" for v in prof["logmel"])
    with open(path, "w") as f:
        f.write("// 由 virtual_pedal.py 產生，不要手改\n#pragma once\n")
        f.write(f"// preset: {json.dumps(prof.get('preset', {}))}\n")
        f.write(f"static const float REF_LOGMEL[32] = {{{lm}}};\n")
        f.write(f"static const float REF_CREST = {prof['crest_factor']:.3f}f;\n")
        f.write(f"static const float REF_F0 = {prof.get('f0', 0.0):.3f}f;\n")


# ---------------------------------------------------------------------------
# 即時引擎：音訊 callback 每次拿一個 block
# ---------------------------------------------------------------------------
class VirtualRig:
    WARMUP = 16

    def __init__(self, dry, ref_prof, udp=None):
        self.dry = dry
        self.pos = 0
        self.chain = PedalChain(params=START_PRESET)
        self.dec = Decimator()
        self._pending = None
        self.params = dict(START_PRESET)
        self.playing = True
        self.q = queue.Queue(maxsize=200)
        self.meter = BoardToneMeter(ref_profile=ref_prof, alpha=LIVE_ALPHA)
        self.display = None
        self.udp = None
        self.seq = 0
        if udp:
            host, _, port = udp.partition(":")
            self.udp = (socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (host, int(port or 5005)))
        self.reset_segment()

    # --- UI 執行緒呼叫 ---
    def set_dry(self, dry):
        """換音源（例如切到高把位 solo）；長度不同時從頭播"""
        if len(dry) != len(self.dry):
            self.pos = 0
        self.dry = dry

    def set_params(self, params):
        self.params = dict(params)
        self._pending = dict(params)

    def set_reference(self, prof):
        self.meter = BoardToneMeter(ref_profile=prof, alpha=LIVE_ALPHA)
        self.reset_segment()

    def reset_segment(self):
        self.acc_lm = self.acc_desc = None
        self.acc_crest = 0.0
        self.acc_n = 0

    # --- 音訊執行緒呼叫 ---
    def next_block(self):
        if self._pending is not None:
            self.chain.set_params(self._pending)
            self._pending = None
        if not self.playing:
            return np.zeros(BLOCK), None
        d = self.dry
        if self.pos + BLOCK > len(d):
            self.pos = 0
        x = d[self.pos:self.pos + BLOCK]
        self.pos = (self.pos + BLOCK) % len(d)
        y = self.chain.process(x) * OUT_GAIN
        pcm = to_int16(self.dec.process(y))
        if self.udp:
            sock, addr = self.udp
            sock.sendto(struct.pack("<I", self.seq) + pcm.tobytes(), addr)
            self.seq += 1
        try:
            self.q.put_nowait(pcm)
        except queue.Full:
            pass
        return y, pcm

    # --- 評分執行緒（UI 的 after loop）呼叫 ---
    def drain(self):
        m = self.meter
        while True:
            try:
                pcm = self.q.get_nowait()
            except queue.Empty:
                break
            before = m.n_voiced
            m.push_samples(pcm)
            if m.n_voiced > before:
                self.display = m.get_display_score()
                if m.n_voiced >= self.WARMUP:      # 段落累加，和 board_rt.run_segment 一樣
                    if self.acc_lm is None:
                        self.acc_lm = m.ema_logmel.copy()
                        self.acc_desc = m.ema_desc.copy()
                    else:
                        self.acc_lm += m.ema_logmel
                        self.acc_desc += m.ema_desc
                    self.acc_crest += m.peak / (np.sqrt(m.rms_sq) + 1e-9)
                    self.acc_n += 1
        return self.display

    def segment_profile(self):
        """兩次按「問 AI 教練」之間的平均特徵（給 /coach）"""
        if self.acc_n == 0:
            return None, None
        n = self.acc_n
        lm, d = self.acc_lm / n, self.acc_desc / n
        prof = {
            "logmel": [round(float(v), 3) for v in lm],
            "band_ratio": {k: round(float(v), 4) for k, v in zip(board_rt.BAND_NAMES, d[:5])},
            "centroid_hz": round(float(d[5]), 1),
            "flatness": round(float(d[6]), 6),
            "crest_factor": round(self.acc_crest / n, 2),
        }
        ref = self.meter.ref
        r = np.array(ref["logmel"]); rc, uc = r - r.mean(), lm - lm.mean()
        cos = float(np.dot(rc, uc) / (np.linalg.norm(rc) * np.linalg.norm(uc) + 1e-9))
        shape = min(max(cos - 0.7, 0.0) / 0.3 * 100, 100.0)
        pen = board_rt.crest_penalty(prof["crest_factor"], ref.get("crest_factor", prof["crest_factor"]))
        return prof, round(max(shape - pen, 0.0), 1)


# ---------------------------------------------------------------------------
# 和 server.py 溝通
# ---------------------------------------------------------------------------
def post_json(url, body=None, timeout=15):
    data = json.dumps(body or {}).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


AMOUNT = {"小": "一點", "中": "一些", "大": "很多"}
NAME_ZH = {"gain": "Gain", "treble": "Treble", "mid": "Mid", "presence": "Presence"}


def advice_text(resp):
    adv = resp.get("advice", {})
    if isinstance(adv, str):
        return adv
    lines = []
    for a in adv.get("adjustments", []):
        arrow = "調高" if a.get("direction") == "+" else "調低"
        lines.append(f"{NAME_ZH.get(a.get('control'), a.get('control'))} {arrow}{AMOUNT.get(a.get('amount'), '')}")
    if adv.get("done") or not lines:
        lines.append("已經很接近目標音色了")
    src = "LLM" if resp.get("source") == "llm" else "規則"
    head = adv.get("analysis", "")
    return (head + "\n" if head else "") + "\n".join("• " + s for s in lines) + f"\n（來源：{src}，第 {resp.get('round', '?')} 輪）"


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------
def run_gui(args):
    import tkinter as tk
    import sounddevice as sd

    dry = load_dry(args.dry, args.start, args.length, args.riff)
    src = source_name(args.dry, args.start, args.length, args.riff)
    ref = json.load(open(REF_JSON)) if os.path.exists(REF_JSON) else {}
    if ref.get("source") != src:
        # 目標檔不存在、是舊格式、或是用別的音檔做的 -> 用這次的音檔重做
        print(f"用 {src} 產生目標音色 profile ...")
        ref = make_reference(TARGET_PRESET, dry, source=src)
        try:
            post_json(args.server + "/coach/reset", timeout=3)
        except Exception:
            pass
    rig = VirtualRig(dry, ref, udp=args.udp)

    root = tk.Tk()
    root.title("Virtual Pedal")
    big = ("Helvetica", 56, "bold")

    score_var = tk.StringVar(value="--")
    warn_var = tk.StringVar(value="")
    status_var = tk.StringVar(value="")
    tk.Label(root, text="Tone 分數（本機模擬）").grid(row=0, column=0, columnspan=3)
    tk.Label(root, textvariable=score_var, font=big).grid(row=1, column=0, columnspan=3)
    tk.Label(root, textvariable=warn_var, fg="red").grid(row=2, column=0, columnspan=3)

    scales = {}

    preview = [False]                      # 正在試聽目標音色
    high = [False]                         # 正在彈高把位 solo

    def slider_params():
        return {KNOBS[k][0]: float(s.get()) for k, s in scales.items()}

    def on_change(_=None):
        if len(scales) < len(KNOBS):       # 建立滑桿時 Tk 可能先觸發 command
            return
        if preview[0]:                     # 試聽中先不套用，結束試聽時再用滑桿的值
            return
        rig.set_params(slider_params())

    for i, (k, (_, lo, hi, unit)) in enumerate(KNOBS.items()):
        res = 50 if unit == "Hz" else 0.5
        s = tk.Scale(root, from_=hi, to=lo, resolution=res, length=220,
                     label=f"{NAME_ZH[k]} ({unit})", command=on_change)
        s.set(START_PRESET[KNOBS[k][0]])
        s.grid(row=3, column=i % 4, padx=8)
        scales[k] = s

    on_change()

    vol = tk.Scale(root, from_=0, to=-40, resolution=1, length=220, label="輸出音量 (dB)")
    vol.set(-12)
    vol.grid(row=3, column=4, padx=8)

    def set_preset(p):
        for k, s in scales.items():
            s.set(p[KNOBS[k][0]])
        on_change()

    def save_target():
        status_var.set("產生目標音色中 ...")
        root.update_idletasks()
        prof = make_reference(slider_params(), dry, source=src)
        rig.set_reference(prof)
        try:
            post_json(args.server + "/coach/reset", timeout=3)
        except Exception:
            pass
        status_var.set(f"目前旋鈕已存成目標：{REF_JSON}、{REF_HEADER}")

    advice = tk.Text(root, height=6, width=60)
    advice.grid(row=5, column=0, columnspan=5, pady=6)

    def ask_coach():
        prof, sc = rig.segment_profile()
        if prof is None:
            status_var.set("還沒有足夠的聲音，先播幾秒")
            return
        rig.reset_segment()
        status_var.set(f"這一輪平均分數 {sc}，問 AI 教練中 ...")

        def work():
            try:
                txt = advice_text(post_json(args.server + "/coach", {"profile": prof, "score": sc}))
            except Exception as e:
                txt = f"連不到 server（{args.server}）：{e}\n先在另一個終端機執行 python server.py"
            root.after(0, lambda: (advice.delete("1.0", tk.END), advice.insert(tk.END, txt),
                                   status_var.set(f"這一輪平均分數 {sc}")))
        threading.Thread(target=work, daemon=True).start()

    def reset_coach():
        try:
            post_json(args.server + "/coach/reset", timeout=3)
            rig.reset_segment()
            advice.delete("1.0", tk.END)
            status_var.set("AI 教練已重新開始")
        except Exception as e:
            status_var.set(f"連不到 server：{e}")

    def toggle():
        rig.playing = not rig.playing
        play_btn.config(text="暫停" if rig.playing else "播放")

    def toggle_preview():
        preview[0] = not preview[0]
        if preview[0]:
            rig.set_params(rig.meter.ref.get("preset", TARGET_PRESET))
            prev_btn.config(text="結束試聽")
            status_var.set("正在播放目標音色（滑桿先不動作）")
        else:
            rig.set_params(slider_params())
            prev_btn.config(text="試聽目標")
            status_var.set("回到滑桿的音色")

    dry_high = [None]

    def toggle_high():
        if args.dry or args.riff != "long":
            status_var.set("高把位 solo 只支援預設的 16 秒 riff")
            return
        high[0] = not high[0]
        if high[0]:
            if dry_high[0] is None:
                h = long_riff(octave=1, lead=True)
                dry_high[0] = h / (np.max(np.abs(h)) + 1e-9)
            rig.set_dry(dry_high[0])
            high_btn.config(text="回到原把位")
            status_var.set("改彈高八度單音（模擬跑到高把位），約 7 秒後會出現換把位警告")
        else:
            rig.set_dry(dry)
            high_btn.config(text="高把位 solo")
            status_var.set("回到原把位")

    btns = tk.Frame(root)
    btns.grid(row=4, column=0, columnspan=5, pady=6)
    play_btn = tk.Button(btns, text="暫停", command=toggle)
    play_btn.pack(side=tk.LEFT)
    prev_btn = tk.Button(btns, text="試聽目標", command=toggle_preview)
    prev_btn.pack(side=tk.LEFT)
    tk.Button(btns, text="起點（調壞的音色）", command=lambda: set_preset(START_PRESET)).pack(side=tk.LEFT)
    tk.Button(btns, text="目前旋鈕存成目標", command=save_target).pack(side=tk.LEFT)
    tk.Button(btns, text="問 AI 教練", command=ask_coach).pack(side=tk.LEFT)
    tk.Button(btns, text="教練重來", command=reset_coach).pack(side=tk.LEFT)
    high_btn = tk.Button(btns, text="高把位 solo", command=toggle_high)
    high_btn.pack(side=tk.LEFT)
    tk.Label(root, textvariable=status_var).grid(row=6, column=0, columnspan=5)

    def callback(outdata, frames, t, st):
        y, _ = rig.next_block()
        g = 10 ** (vol_db[0] / 20)
        outdata[:] = (np.clip(y * g, -1, 1)).astype(np.float32)[:, None].repeat(outdata.shape[1], axis=1)

    vol_db = [-12.0]

    def tick():
        vol_db[0] = float(vol.get())
        d = rig.drain()
        score_var.set("--" if d is None else f"{d:.0f}")
        warn_var.set("請在原曲把位附近彈" if rig.meter.register_warning() else "")
        root.after(100, tick)

    stream = sd.OutputStream(samplerate=ENGINE_SR, blocksize=BLOCK, channels=2,
                             dtype="float32", callback=callback, device=args.device)
    stream.start()
    mode = f"音訊輸出：{sd.query_devices(stream.device)['name']}"
    if args.udp:
        mode += f"；UDP -> {args.udp}"
    status_var.set(mode)
    tick()
    root.mainloop()
    stream.stop()


# ---------------------------------------------------------------------------
def selftest():
    from synth import riff, tone_chain
    ok = True

    # 1. 效果鏈在 16 kHz、一塊一塊處理，要和 synth.tone_chain 整段處理一致（差一個縮放）
    for p in ({"gain_db": 8.0, "treble_db": -4.0, "mid_db": 2.0, "cab_cutoff": 3200.0}, TARGET_PRESET):
        np.random.seed(42); x = riff()
        ref = tone_chain(x, **p)
        ch = PedalChain(sr=16000, params=p)
        y = np.concatenate([ch.process(x[i:i + 512]) for i in range(0, len(x), 512)])
        y = y / np.max(np.abs(y)) * 0.9
        err = np.max(np.abs(y - ref))
        print(f"[1] 效果鏈 vs tone_chain {p}: 最大誤差 {err:.2e}")
        ok &= err < 1e-6

    # 2. Decimator 分塊 == 整段
    x = np.random.default_rng(0).standard_normal(BLOCK * 10)
    d1 = Decimator(); a = np.concatenate([d1.process(x[i:i + BLOCK]) for i in range(0, len(x), BLOCK)])
    b = Decimator().process(x)
    print(f"[2] Decimator 分塊 vs 整段: 最大誤差 {np.max(np.abs(a - b)):.2e}")
    ok &= np.allclose(a, b)

    # 3. 即時引擎：起點音色分數低、目標音色分數接近 100、旋鈕轉到目標後分數爬升
    dry = load_dry()
    ref = make_reference(TARGET_PRESET, dry, write=False)
    rig = VirtualRig(dry, ref)
    secs = lambda s: int(s * BOARD_SR / HOP)
    for _ in range(secs(6)):
        rig.next_block()
    rig.drain()
    s_start = rig.display
    prof, seg = rig.segment_profile()
    rig.set_params(TARGET_PRESET)
    t_hit = None
    for i in range(secs(6)):
        rig.next_block(); rig.drain()
        if t_hit is None and rig.display is not None and rig.display >= 90:
            t_hit = i * HOP / BOARD_SR
    s_end = rig.display
    print(f"[3] 起點分數 {s_start}（段落平均 {seg}），轉到目標後 {s_end}，"
          f"到 90 分花 {t_hit if t_hit is not None else '>6'} 秒")
    ok &= s_start is not None and s_start < 85 and s_end >= 90
    print(f"[4] profile 大小 {len(json.dumps(prof))} bytes，crest {prof['crest_factor']}，ref crest {ref['crest_factor']}")
    print("PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--udp", help="板子 IP[:port]，預設 port 5005")
    ap.add_argument("--dry", help="虛擬吉他用的乾聲 wav（預設用 synth.py 的 riff）")
    ap.add_argument("--riff", choices=["long", "short"], default="long",
                    help="沒給 --dry 時用的虛擬吉他：long=16 秒 riff（預設），short=synth.py 的 2.5 秒 riff")
    ap.add_argument("--start", type=float, default=0.0, help="從音檔第幾秒開始取（配合 --dry）")
    ap.add_argument("--length", type=float, default=None, help="取幾秒來循環（配合 --dry，預設到結尾）")
    ap.add_argument("--device", help="音訊輸出裝置名稱或編號（預設系統輸出）")
    ap.add_argument("--server", default="http://127.0.0.1:5050", help="server.py 的位址")
    ap.add_argument("--make-ref", action="store_true", help="用目標 preset 產生 reference profile 後結束")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        raise SystemExit(0 if selftest() else 1)
    if args.make_ref:
        prof = make_reference(TARGET_PRESET, load_dry(args.dry, args.start, args.length, args.riff),
                              source=source_name(args.dry, args.start, args.length, args.riff))
        print(f"寫入 {REF_JSON}、{REF_HEADER}、{REF_WAV}（{len(json.dumps(prof))} bytes）")
        return
    run_gui(args)


if __name__ == "__main__":
    main()
