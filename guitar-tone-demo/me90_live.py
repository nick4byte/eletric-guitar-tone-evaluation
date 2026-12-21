# -*- coding: utf-8 -*-
"""
me90_live.py — 真吉他 + BOSS ME-90 現場輸入

    電吉他 -> ME-90（實體旋鈕）--USB-C--> Mac（本程式）--UDP--> AMB82-mini（評分）
    聲音從 ME-90 的耳機孔 / OUTPUT 聽，Mac 不播放。

用法：
    python me90_live.py --list                       # 列出音訊裝置，確認 ME-90 的名稱
    python me90_live.py --udp 板子IP                  # 現場模式：送給板子，視窗顯示本機分數和輸入音量
    python me90_live.py --record-ref 15               # 錄 15 秒目標音色，產生目標檔和板子用的 header
    加上 --monitor 就會同時從 Mac 喇叭播出彈的聲音

錄目標的流程：
    1. ME-90 調成目標音色，準備好要彈的 riff
    2. python me90_live.py --record-ref 15，看到「開始錄音」就彈，彈滿 15 秒
    3. 程式寫出 out/ref_profile.json、out/ref_profile.h、out/me90_ref.wav，
       並更新 firmware/*/ref_profile.h
    4. 重新燒錄板子（./firmware/ard.sh upload firmware/m7_board_web）
    5. server.py 用 ME-90 旋鈕名稱：TONE_RIG=me90 python server.py
    6. 視窗上勾選 ME-90 有開的區域（PREAMP / OD/DS / EQ），AI 教練只會建議那些旋鈕
也可以在視窗裡按「錄目標」。

問 AI 教練的兩種方式（視窗裡）：
    A. 「問 AI 教練（這一段）」/ Enter 鍵：用上次停頓之後彈的整段聲音（和自動模式一樣）。
    B. 「開始錄這一輪」/ 空白鍵：再按一次（或空白鍵）結束並問教練，只用中間錄到的聲音。
    C. 自動（預設開）：彈完一段、停下來超過 1.5 秒，就拿「這一段」整段（去掉開頭 1 秒）問教練，
       建議用語音唸出來（macOS 的 say）。整個過程不用碰電腦：彈一段 -> 停 -> 聽建議、轉旋鈕 -> 再彈一段。
       一段要彈滿 4 秒才算；短於 4 秒（例如邊轉旋鈕邊試一下）不會問。

錄 Demo：
    python me90_live.py --udp 板子IP --session demo1
    會存到 out/sessions/demo1/：input.wav（ME-90 進來的聲音）、events.jsonl（分數、教練建議）、
    speech_*.wav（教練語音）。之後 python make_demo_video.py out/sessions/demo1 產生影片。
    加 --camera 0 會同時錄攝影機（camera.mp4，每格的時間和聲音對齊），影片會放進鏡頭畫面。
    python me90_live.py --list-cameras 看有哪些攝影機（iPhone 接續互通相機也會列出來）。

ME-90 USB 的取樣率是 48 kHz，這裡轉成 16 kHz 再送板子（和 virtual_pedal.py 同一個 Decimator）。
"""
import argparse
import collections
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np

import board_rt
import virtual_pedal as vp

INPUT_SR = vp.ENGINE_SR          # 48000，ME-90 USB 音訊的取樣率
BLOCK = vp.BLOCK                 # 1536 @48k = 512 @16k
REF_WAV = "out/me90_ref.wav"
RECENT_SEC = 5.0                 # 「問 AI 教練（最近 5 秒）」用的長度
PLAY_RMS = 10 ** (-45 / 20)      # 一塊（32 ms）RMS 高於 -45 dBFS 才算有在彈；正常彈約 -27 dBFS
MIN_TAKE_SEC = 2.0               # 一輪至少要有這麼多秒有在彈的聲音
PAUSE_SEC = 1.5                  # 停下來超過這麼久，當成在轉旋鈕，之前的聲音不算
AUTO_MIN_SEC = 4.0               # 自動模式：一段至少彈這麼久，停下來才問教練
AUTO_SKIP_SEC = 1.0              # 每段開頭這麼久不算（剛開始彈、手還在旋鈕附近）
STRETCH_MAX_SEC = 60.0           # 一段最多保留這麼長
DONE_SCORE = 95                  # 這一輪平均分數到這裡就說完成
ROLE_SPEAK = {"gain": "破音量", "bass": "低音", "middle": "中音", "treble": "高音", "tone": "破音的音色"}
AMOUNT_SPEAK = {"小": "一點", "中": "一些", "大": "很多"}


def find_input_device(name):
    import sounddevice as sd
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0 and name.lower() in d["name"].lower():
            return i, d
    return None, None


def probe(args):
    """用 48 kHz 開 ME-90，印出每個聲道的音量，用來確認哪兩個聲道是效果處理後的聲音"""
    import sounddevice as sd
    dev, info = find_input_device(args.input)
    if dev is None:
        raise SystemExit(f"找不到名稱包含「{args.input}」的輸入裝置")
    nch = int(info["max_input_channels"])
    acc = {"sq": np.zeros(nch), "pk": np.zeros(nch), "n": 0}

    def cb(indata, frames, t, status):
        acc["sq"] += (indata.astype(np.float64) ** 2).sum(axis=0)
        acc["pk"] = np.maximum(acc["pk"], np.abs(indata).max(axis=0))
        acc["n"] += frames

    print(f"裝置：{info['name']}，{nch} 聲道，用 {INPUT_SR} Hz 開啟")
    try:
        stream = sd.InputStream(samplerate=INPUT_SR, channels=nch, dtype="float32",
                                callback=cb, device=dev)
    except Exception as e:
        raise SystemExit(f"用 {INPUT_SR} Hz 開不起來：{e}\n"
                         "到「音訊 MIDI 設定」App 把 ME-90 的格式改成 48000 Hz 再試")
    mon = make_monitor(args)
    if mon:
        orig_cb = cb

        def cb2(indata, frames, t, status):
            orig_cb(indata, frames, t, status)
            mon.push(indata[:, :2].mean(axis=1))
        stream = sd.InputStream(samplerate=INPUT_SR, channels=nch, dtype="float32",
                                callback=cb2, device=dev)
    print("開始：一直彈吉他，彈 8 秒")
    with stream:
        for sec in range(8):
            time.sleep(1)
            n = max(acc["n"], 1)
            rms = 20 * np.log10(np.sqrt(acc["sq"] / n) + 1e-9)
            pk = 20 * np.log10(acc["pk"] + 1e-9)
            cols = "  ".join(f"ch{i}: RMS {rms[i]:6.1f} 峰值 {pk[i]:6.1f}" for i in range(nch))
            print(f"{sec + 1}s  {cols}")
            acc["sq"][:] = 0; acc["pk"][:] = 0; acc["n"] = 0
    print("數字是 dBFS，-120 左右代表沒聲音。把結果貼給 Claude。")


def list_devices():
    import sounddevice as sd
    print(sd.query_devices())
    i, d = find_input_device("ME-90")
    if d:
        print(f"\n找到 ME-90：編號 {i}，{d['name']}，輸入 {d['max_input_channels']} 聲道，"
              f"預設取樣率 {d['default_samplerate']:.0f}")
    else:
        print("\n清單裡沒有 ME-90：確認驅動已安裝、USB 線能傳資料、ME-90 已開機")


class LiveRig(vp.VirtualRig):
    """和 VirtualRig 同一套評分、UDP、段落累加，只是音訊從外部餵進來"""

    def __init__(self, ref_prof, udp=None, gain_db=0.0):
        super().__init__(np.zeros(BLOCK), ref_prof, udp=udp)
        self.dec = vp.Decimator()
        self.gain = 10 ** (gain_db / 20)
        self.level_peak = 0.0          # 最近一段的輸入峰值（給音量表）
        self.level_rms = 0.0
        self.recording = None          # list：錄目標時收集 16 kHz PCM
        self.take = None               # list：「開始錄這一輪」時收集有在彈的 16 kHz PCM
        self.recent = collections.deque(maxlen=int(RECENT_SEC * board_rt.SR / (BLOCK // 3)))
        self.n48 = 0                   # 到目前為止收到幾個 48 kHz 樣本（session 的時間軸）
        self.last_play = -1e9          # 最後一次「有在彈」的時間（秒）
        self.stretch_start = 0.0       # 這一段連續彈奏從什麼時候開始
        self.stretch_asked = True      # 這一段是否已經自動問過教練
        self.session = None            # list：錄 Demo 時收集 48 kHz 的輸入聲音
        self.stretch = []              # 這一段（上次停頓之後）有在彈的 16 kHz PCM

    def now(self):
        return self.n48 / INPUT_SR

    def stretch_sec(self):
        return len(self.stretch) * (BLOCK // 3) / board_rt.SR

    def auto_due(self):
        """自動模式：這一段彈滿 AUTO_MIN_SEC 秒、現在已經停下來 PAUSE_SEC 秒、還沒問過"""
        return (not self.stretch_asked and self.now() - self.last_play > PAUSE_SEC
                and self.stretch_sec() >= AUTO_MIN_SEC)

    def stretch_pcm(self):
        """這一段的聲音，去掉開頭 AUTO_SKIP_SEC 秒"""
        skip = int(AUTO_SKIP_SEC * board_rt.SR / (BLOCK // 3))
        blocks = self.stretch[skip:]
        return np.concatenate(blocks) if blocks else np.zeros(0, np.int16)

    def feed(self, x48):
        """音訊 callback 呼叫：x48 是一塊 48 kHz mono float"""
        x = x48.astype(np.float64) * self.gain
        sess = self.session
        if sess is not None:
            sess.append(x.astype(np.float32))
        self.n48 += len(x)
        t = self.now()
        self.level_peak = max(self.level_peak * 0.9, float(np.max(np.abs(x))))
        self.level_rms = 0.9 * self.level_rms + 0.1 * float(np.sqrt(np.mean(x ** 2)))
        pcm = vp.to_int16(self.dec.process(x))
        rec = self.recording            # UI 執行緒可能同時把它設成 None，先存一份
        if rec is not None:
            rec.append(pcm)
        # 只留有在彈的聲音：停下來、走去按按鈕的那段靜音不算進這一輪
        if np.sqrt(np.mean((pcm.astype(np.float64) / 32768) ** 2)) > PLAY_RMS:
            if t - self.last_play > PAUSE_SEC:
                # 停過一陣子（在轉旋鈕）後又開始彈：之前的聲音不算這一輪
                self.recent.clear()
                self.stretch = []
                self.stretch_start = t
                self.stretch_asked = False
            self.last_play = t
            self.recent.append(pcm)
            if len(self.stretch) < STRETCH_MAX_SEC * board_rt.SR / (BLOCK // 3):
                self.stretch.append(pcm)
            take = self.take
            if take is not None:
                take.append(pcm)
        if self.udp:
            sock, addr = self.udp
            sock.sendto(vp.struct.pack("<I", self.seq) + pcm.tobytes(), addr)
            self.seq += 1
        try:
            self.q.put_nowait(pcm)
        except vp.queue.Full:
            pass


def make_live_reference(pcm16k, write=True):
    """錄好的 16 kHz PCM -> reference profile（和板子、虛擬模式同一條 pipeline）"""
    prof, _ = board_rt.run_segment(pcm16k)
    prof["source"] = "me90-live"
    prof["recorded_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if write:
        import soundfile as sf
        os.makedirs("out", exist_ok=True)
        with open(vp.REF_JSON, "w") as f:
            json.dump(prof, f)
        vp.write_ref_header(prof)
        sf.write(REF_WAV, pcm16k, board_rt.SR, subtype="PCM_16")
        # 更新板子 sketch 裡的 header
        r = subprocess.run([sys.executable, os.path.join("tools", "gen_board_headers.py")],
                           capture_output=True, text=True)
        print(r.stdout.strip() or r.stderr.strip())
    return prof


class Monitor:
    """把 ME-90 送進來的聲音從 Mac 喇叭（或指定的輸出裝置）播出來，讓自己聽得到。
    延遲約 50 ms；要最低延遲請用耳機接 ME-90 的 PHONES 孔。"""

    MAX_BUF = BLOCK * 3            # 緩衝超過這個就丟掉舊的，避免延遲越來越大

    def __init__(self, device=None, volume_db=0.0):
        import sounddevice as sd
        self.buf = np.zeros(0, np.float32)
        self.lock = threading.Lock()
        self.vol = 10 ** (volume_db / 20)
        self.stream = sd.OutputStream(samplerate=INPUT_SR, blocksize=256, channels=2,
                                      dtype="float32", callback=self._cb, device=device,
                                      latency="low")

    def push(self, x):
        with self.lock:
            self.buf = np.concatenate([self.buf, x.astype(np.float32)])
            if len(self.buf) > self.MAX_BUF:
                self.buf = self.buf[-BLOCK:]

    def _cb(self, outdata, frames, t, status):
        with self.lock:
            n = min(frames, len(self.buf))
            out = np.zeros(frames, np.float32)
            out[:n] = self.buf[:n]
            self.buf = self.buf[n:]
        outdata[:] = np.clip(out * self.vol, -1, 1)[:, None]

    def start(self):
        self.stream.start()

    def stop(self):
        self.stream.stop()


def open_stream(rig, device, channel, monitor=None):
    import sounddevice as sd
    info = sd.query_devices(device)
    # 一律打開裝置的全部聲道（ME-90 是 4 個），和 --probe 一樣。
    # 2026-12-19：只開前 2 聲道錄音時，ME-90 耳機裡的音量跟著變小、錄到的聲音又小又暗；
    # 全部打開時正常，推測是 BOSS 驅動在部分聲道時切到不同模式。
    n_open = int(info["max_input_channels"])
    use = min(2, n_open)          # "mix" = 前兩個聲道（ME-90 效果處理後的 L/R）平均

    def cb(indata, frames, t, status):
        if channel == "mix" or n_open == 1:
            x = indata[:, :use].mean(axis=1)
        else:
            x = indata[:, min(int(channel), n_open - 1)]
        if monitor is not None:
            monitor.push(x)
        rig.feed(x)

    return sd.InputStream(samplerate=INPUT_SR, blocksize=BLOCK, channels=n_open, dtype="float32",
                          callback=cb, device=device)


def make_monitor(args):
    if not args.monitor:
        return None
    m = Monitor(device=args.monitor_device, volume_db=args.monitor_volume)
    m.start()
    print("監聽：從 Mac 的音訊輸出播放（延遲約 50 ms）")
    return m


def record_cli(args):
    dev, info = find_input_device(args.input)
    if dev is None:
        raise SystemExit(f"找不到名稱包含「{args.input}」的輸入裝置，先跑 python me90_live.py --list")
    rig = LiveRig({"logmel": [0.0] * 32}, gain_db=args.gain)
    rig.recording = []
    mon = make_monitor(args)
    stream = open_stream(rig, dev, args.channel, mon)
    print(f"裝置：{info['name']}")
    for i in (3, 2, 1):
        print(f"{i} ...")
        time.sleep(1)
    rig.recording = []
    stream.start()
    print(f"開始錄音，彈 {args.record_ref:g} 秒")
    t0 = time.time()
    while time.time() - t0 < args.record_ref:
        time.sleep(0.5)
        print(f"  {time.time() - t0:4.1f} s  峰值 {20 * np.log10(rig.level_peak + 1e-9):6.1f} dBFS")
    stream.stop()
    if mon:
        mon.stop()
    pcm = np.concatenate(rig.recording)
    f = pcm.astype(np.float64) / 32768
    peak = np.max(np.abs(f))
    rms = np.sqrt(np.mean(f ** 2))
    print(f"錄到 {len(pcm) / board_rt.SR:.1f} 秒，峰值 {20 * np.log10(peak + 1e-9):.1f} dBFS，"
          f"RMS {20 * np.log10(rms + 1e-9):.1f} dBFS")
    if peak > 0.99:
        print("警告：有削波，調低 ME-90 的 LEVEL，或減少 --gain 再錄一次")
    if rms < 10 ** (-45 / 20):
        # 板子的靜音閘是 RMS -60 dBFS；音量太小時，現場把 GAIN 轉小，聲音就會被當成靜音、分數停住不動
        print("警告：音量偏小（RMS 低於 -45 dBFS）。調高 ME-90 的 PREAMP LEVEL / 主音量，"
              "或錄目標和現場模式都加上同樣的 --gain（例如 --gain 15）")
    prof = make_live_reference(pcm)
    print(f"寫入 {vp.REF_JSON}、{vp.REF_HEADER}、{REF_WAV}；crest {prof['crest_factor']}，f0 {prof.get('f0')}")
    print("下一步：重新燒錄板子 ./firmware/ard.sh upload firmware/m7_board_web")


def compare_cli(args):
    """照現在的旋鈕彈一段，和目標比較，印出差在哪裡；錄音存成 out/me90_take.wav（不會動到目標）"""
    import soundfile as sf
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import agent
    dev, info = find_input_device(args.input)
    if dev is None:
        raise SystemExit(f"找不到名稱包含「{args.input}」的輸入裝置")
    ref = json.load(open(vp.REF_JSON))
    rig = LiveRig(ref, gain_db=args.gain)
    stream = open_stream(rig, dev, args.channel)
    for i in (3, 2, 1):
        print(f"{i} ...")
        time.sleep(1)
    rig.recording = []
    stream.start()
    print(f"開始，照錄目標時一樣的方式彈 {args.compare:g} 秒")
    time.sleep(args.compare)
    stream.stop()
    pcm = np.concatenate(rig.recording)
    rig.recording = None
    os.makedirs("out", exist_ok=True)
    sf.write("out/me90_take.wav", pcm, board_rt.SR, subtype="PCM_16")
    cur, score = board_rt.run_segment(pcm, ref_profile=ref)
    f = pcm.astype(np.float64) / 32768
    print(f"\n分數 {score}（峰值 {20 * np.log10(np.max(np.abs(f)) + 1e-9):.1f} dBFS，"
          f"RMS {20 * np.log10(np.sqrt(np.mean(f ** 2)) + 1e-9):.1f} dBFS）")
    print(f"動態 crest：現在 {cur['crest_factor']}，目標 {ref['crest_factor']}"
          f"（比值 {cur['crest_factor'] / ref['crest_factor']:.2f}，大於 1 = 破音比目標少）")
    diff = agent.eq_shape_diff(ref, cur)
    print("各區和目標差多少（已扣掉整體音量，正 = 比目標多，0.1 約 1 dB）：")
    for k, name in (("bass", "低頻 ~90-260 Hz"), ("middle", "中頻 ~300-2000 Hz"), ("treble", "高頻 ~2-7.4 kHz")):
        print(f"  {name:18s} {diff[k]:+.2f}")
    r = np.array(ref["logmel"]); u = np.array(cur["logmel"])
    d = (u - u.mean()) - (r - r.mean())
    fb = board_rt.mel_filterbank()
    freqs = np.arange(fb.shape[1]) * board_rt.SR / board_rt.N_FFT
    print("每個 band（目標 / 現在 / 差）：")
    for m in range(len(d)):
        c = float((fb[m] * freqs).sum() / fb[m].sum())
        bar = ("+" if d[m] > 0 else "-") * min(30, int(abs(d[m]) * 20))
        print(f"  {c:6.0f} Hz  {r[m]:6.2f} {u[m]:6.2f} {d[m]:+.2f} {bar}")
    print("\n錄音存在 out/me90_take.wav，可以給 Claude 分析")


class SessionRecorder:
    """錄 Demo：輸入聲音寫成 input.wav，分數和教練建議寫成 events.jsonl（時間 = 輸入聲音的秒數）"""

    def __init__(self, name):
        import soundfile as sf
        # 同名的已經錄過就自動換名字（demo1 -> demo1-2 ...），不會蓋掉之前錄的
        base = os.path.join("out", "sessions", name)
        self.dir, k = base, 2
        while os.path.exists(os.path.join(self.dir, "input.wav")):
            self.dir = f"{base}-{k}"
            k += 1
        if self.dir != base:
            print(f"{base} 已經有錄過的紀錄，這次存到 {self.dir}")
        os.makedirs(self.dir, exist_ok=True)
        self.wav = sf.SoundFile(os.path.join(self.dir, "input.wav"), "w",
                                samplerate=INPUT_SR, channels=1, subtype="PCM_16")
        self.ev = open(os.path.join(self.dir, "events.jsonl"), "w", encoding="utf-8")
        self.lock = threading.Lock()
        self.n_speech = 0

    def write_audio(self, blocks):
        if blocks:
            self.wav.write(np.clip(np.concatenate(blocks), -1, 1))

    def event(self, **kw):
        with self.lock:
            self.ev.write(json.dumps(kw, ensure_ascii=False) + "\n")
            self.ev.flush()

    def speech_path(self):
        with self.lock:
            self.n_speech += 1
            return os.path.join(self.dir, f"speech_{self.n_speech:02d}.wav")

    def close(self):
        self.wav.close()
        self.ev.close()


class CameraRecorder:
    """錄攝影機到 camera.mp4；每一格記下當時的 session 時間（輸入聲音的秒數），做影片時用來對齊"""

    def __init__(self, index, d, clock, width=1280, height=720):
        import cv2
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"打不開攝影機 {index}（系統設定 > 隱私權 > 相機，要允許終端機）")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        ok, f = None, None
        t_end = time.time() + 3
        while time.time() < t_end:                 # 前幾格的大小可能還沒換成設定的，丟掉幾格再看
            ok, f = self.cap.read()
            if ok:
                break
            time.sleep(0.05)
        if not ok:
            raise RuntimeError(f"攝影機 {index} 讀不到畫面（第一次用要允許終端機使用相機）")
        for _ in range(10):
            ok2, f2 = self.cap.read()
            if ok2:
                f = f2
        h, w = f.shape[:2]
        self.size = (w, h)
        self.writer = None
        for cc in ("mp4v", "avc1"):                # 有些 OpenCV 版本 mp4v 開不起來，換 avc1
            wr = cv2.VideoWriter(os.path.join(d, "camera.mp4"), cv2.VideoWriter_fourcc(*cc), 30, (w, h))
            if wr.isOpened():
                self.writer = wr
                break
        if self.writer is None:
            raise RuntimeError("OpenCV 開不了影片檔（mp4v / avc1 都不行）")
        self.ts_path = os.path.join(d, "camera_ts.json")
        self.ts = []
        self.clock = clock
        self.running = True
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        while self.running:
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            if (f.shape[1], f.shape[0]) != self.size:
                # 鏡頭中途換了畫面大小（iPhone 接續互通相機常見），縮放成一開始的大小再寫
                f = self.cv2.resize(f, self.size)
            self.ts.append(round(self.clock(), 3))
            self.writer.write(f)

    def close(self):
        self.running = False
        self.th.join(timeout=2)
        self.cap.release()
        self.writer.release()
        with open(self.ts_path, "w") as f:
            json.dump(self.ts, f)
        n = len(self.ts)
        if n > 1:
            print(f"攝影機：{n} 格，{self.size[0]}x{self.size[1]}，"
                  f"平均 {n / max(self.ts[-1] - self.ts[0], 1e-3):.1f} fps")


def list_cameras():
    import cv2
    found = False
    for i in range(6):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ok, f = cap.read()
            if ok:
                print(f"攝影機 {i}：{f.shape[1]}x{f.shape[0]}")
                found = True
        cap.release()
    if not found:
        print("找不到攝影機；第一次用要在系統設定 > 隱私權 > 相機允許終端機")
    else:
        print("用 --camera 編號 選一個。不確定是哪一個，可以先用「Photo Booth」看鏡頭位置，"
              "通常 0 是 Mac 內建，iPhone 接續互通相機是另一個編號")


def speak(text, voice="Meijia", path=None):
    """用 macOS 的 say 唸出來；path 有給的話同時存成 wav（做影片用）。不是 macOS 就略過"""
    if sys.platform != "darwin" or not text:
        return

    def work():
        if path:
            fmt = ["-o", path, "--file-format=WAVE", "--data-format=LEI16@22050"]
            r = subprocess.run(["say", "-v", voice] + fmt + [text], capture_output=True)
            if r.returncode != 0:                      # 沒有這個聲音就用系統預設
                subprocess.run(["say"] + fmt + [text], capture_output=True)
            subprocess.run(["afplay", path])
        else:
            r = subprocess.run(["say", "-v", voice, text], capture_output=True)
            if r.returncode != 0:
                subprocess.run(["say", text])
    threading.Thread(target=work, daemon=True).start()


def speech_text(resp, score):
    """把教練回覆變成一句要唸的話"""
    adv = resp.get("advice", {})
    rnd = resp.get("round", 0)
    head = f"第{rnd}輪，{score:.0f}分。" if score is not None else ""
    if isinstance(adv, str):
        return head
    parts = []
    for a in adv.get("adjustments", []):
        who = ROLE_SPEAK.get(a.get("role"), a.get("control", ""))
        arrow = "調高" if a.get("direction") == "+" else "調低"
        parts.append(f"{who}{arrow}{AMOUNT_SPEAK.get(a.get('amount'), '')}")
    if not parts:
        return head + "已經很接近目標音色了。"
    if score is not None and score >= DONE_SCORE:
        # 分數對小的 EQ 差異不敏感，教練還有建議就照講，不要說完成
        return head + "很接近了，再微調：" + "，".join(parts) + "。"
    return head + "，".join(parts) + "。"


def run_gui(args):
    import tkinter as tk

    dev, info = find_input_device(args.input)
    if dev is None:
        raise SystemExit(f"找不到名稱包含「{args.input}」的輸入裝置，先跑 python me90_live.py --list")
    src = json.load(open(vp.REF_JSON)).get("source", "") if os.path.exists(vp.REF_JSON) else ""
    if src != "me90-live" and not src.startswith("media:"):
        print("提醒：out/ref_profile.json 不是用 ME-90 錄的目標，先按「錄目標」或跑 --record-ref")
    ref = json.load(open(vp.REF_JSON)) if os.path.exists(vp.REF_JSON) else {"logmel": [0.0] * 32}
    rig = LiveRig(ref, udp=args.udp, gain_db=args.gain)

    root = tk.Tk()
    root.title("ME-90 Live")
    score_var = tk.StringVar(value="--")
    warn_var = tk.StringVar(value="")
    level_var = tk.StringVar(value="")
    status_var = tk.StringVar(value="")
    tk.Label(root, text="Tone 分數（本機模擬，板子上的才是正式的）").pack()
    tk.Label(root, textvariable=score_var, font=("Helvetica", 56, "bold")).pack()
    tk.Label(root, textvariable=warn_var, fg="red").pack()
    tk.Label(root, textvariable=level_var, font=("Menlo", 13)).pack()
    advice = tk.Text(root, height=6, width=60)

    cur_ref = [ref]                     # 錄了新目標會換掉
    hist_var = tk.StringVar(value="")
    auto_var = tk.BooleanVar(value=not args.no_auto)
    rec = SessionRecorder(args.session) if args.session else None

    def show_advice(txt):
        advice.configure(state=tk.NORMAL)
        advice.delete("1.0", tk.END)
        advice.insert(tk.END, txt)
        advice.configure(state=tk.DISABLED)   # 避免空白鍵打進文字框

    busy = [False]
    history = []                        # [(輪, 分數, 建議文字)]，顯示在視窗下方

    def ask_coach_pcm(pcm, label):
        """用一段有在彈的聲音算這一輪的特徵，送給 server.py 的 /coach"""
        sec = len(pcm) / board_rt.SR
        if busy[0]:
            return
        if sec < MIN_TAKE_SEC:
            status_var.set(f"{label}只有 {sec:.1f} 秒有在彈，至少要 {MIN_TAKE_SEC:g} 秒，再彈久一點")
            return
        busy[0] = True
        t_ask = rig.now()
        status_var.set(f"{label}（{sec:.1f} 秒），問 AI 教練中 ...")

        def work():
            resp, sc = None, None
            try:
                prof, sc = board_rt.run_segment(pcm, ref_profile=cur_ref[0])
                resp = vp.post_json(args.server + "/coach", {"profile": prof, "score": sc})
                txt = vp.advice_text(resp)
                st = f"{label}（{sec:.1f} 秒）平均分數 {sc}"
            except AssertionError:
                txt, st = "", "聲音太短或幾乎是靜音，再彈一次"
            except Exception as e:
                txt, st = f"連不到 server（{args.server}）：{e}", ""
            if resp is not None:
                say_txt = speech_text(resp, sc)
                path = rec.speech_path() if rec else None
                if args.speak:
                    speak(say_txt, voice=args.voice, path=path)
                if rec:
                    adv = resp.get("advice", {})
                    rec.event(type="advice", t=round(rig.now(), 3), t_ask=round(t_ask, 3),
                              seconds=round(sec, 2), round=resp.get("round"), score=sc,
                              source=resp.get("source"), text=txt, say=say_txt,
                              speech=os.path.basename(path) if (path and args.speak) else None,
                              logmel=prof["logmel"],
                              adjustments=adv.get("adjustments", []) if isinstance(adv, dict) else [])
                history.append(f"第 {resp.get('round')} 輪  {sc:5.1f} 分  " +
                               say_txt.split("。", 1)[-1].strip("。"))

            def done():
                busy[0] = False
                show_advice(txt)
                status_var.set(st)
                hist_var.set("\n".join(history[-8:]))
            root.after(0, done)
        threading.Thread(target=work, daemon=True).start()

    def ask_coach(_=None):
        if rig.take is not None:              # 正在錄這一輪時按 Enter：當成結束
            return toggle_take()
        rig.stretch_asked = True              # 手動問過了，停下來時就不再自動問同一段
        ask_coach_pcm(rig.stretch_pcm(), "這一段")

    def toggle_take(_=None):
        if rig.take is None:
            rig.take = []
            take_btn.configure(text="結束，問 AI 教練（空白鍵）")
            status_var.set("錄這一輪中：照平常彈，彈完按空白鍵或「結束」")
        else:
            take, rig.take = rig.take, None
            take_btn.configure(text="開始錄這一輪（空白鍵）")
            ask_coach_pcm(np.concatenate(take) if take else np.zeros(0, np.int16), "這一輪")

    def reset_coach():
        try:
            vp.post_json(args.server + "/coach/reset", timeout=3)
            rig.reset_segment()
            rig.recent.clear()
            history.clear()
            hist_var.set("")
            show_advice("")
            status_var.set("AI 教練已重新開始")
            if rec:
                rec.event(type="reset", t=round(rig.now(), 3))
        except Exception as e:
            status_var.set(f"連不到 server：{e}")

    rec_end = [0.0]

    def record_ref():
        if rig.recording is not None:
            return
        rig.recording = []
        rec_end[0] = time.time() + args.record_seconds
        status_var.set(f"錄目標中：彈 {args.record_seconds:g} 秒")

    # ---- ME-90 有開哪些區域：AI 教練只會建議這些區域的旋鈕 ----
    sec_frame = tk.Frame(root)
    sec_frame.pack(pady=4)
    tk.Label(sec_frame, text="ME-90 有開的區域：").pack(side=tk.LEFT)
    init = {x.strip() for x in args.sections.split(",")}
    sec_vars = {}
    knob_var = tk.StringVar(value="")

    def push_sections(_=None):
        secs = [k for k, v in sec_vars.items() if v.get()]
        try:
            r = vp.post_json(args.server + "/coach/config", {"sections": secs}, timeout=3)
            names = "、".join(r.get("knobs", {}).values()) or "（沒有可調的旋鈕）"
            knob_var.set(f"AI 教練會建議的旋鈕：{names}")
        except Exception:
            knob_var.set("連不到 server.py，區域設定還沒送出（server 開好後再勾一次）")

    for key, label in (("pre", "PREAMP"), ("od", "OD/DS"), ("eq", "EQ")):
        v = tk.BooleanVar(value=key in init)
        sec_vars[key] = v
        tk.Checkbutton(sec_frame, text=label, variable=v, command=push_sections).pack(side=tk.LEFT)
    tk.Label(root, textvariable=knob_var).pack()

    btns = tk.Frame(root)
    btns.pack(pady=6)
    tk.Button(btns, text=f"錄目標（{args.record_seconds:g} 秒）", command=record_ref).pack(side=tk.LEFT)
    tk.Button(btns, text="問 AI 教練（這一段，Enter）", command=ask_coach).pack(side=tk.LEFT)
    take_btn = tk.Button(btns, text="開始錄這一輪（空白鍵）", command=toggle_take)
    take_btn.pack(side=tk.LEFT)
    tk.Checkbutton(btns, text="自動問教練", variable=auto_var).pack(side=tk.LEFT)
    tk.Button(btns, text="教練重來", command=reset_coach).pack(side=tk.LEFT)
    advice.configure(state=tk.DISABLED, takefocus=0)
    advice.pack(pady=6)
    # 按鈕不拿鍵盤焦點，空白鍵 / Enter 才不會同時觸發按鈕
    for w in list(btns.winfo_children()) + list(sec_frame.winfo_children()):
        try:
            w.configure(takefocus=0)
        except tk.TclError:
            pass
    root.focus_set()
    root.bind("<space>", toggle_take)
    root.bind("<Return>", ask_coach)
    tk.Label(root, textvariable=status_var).pack()
    tk.Label(root, textvariable=hist_var, justify=tk.LEFT, font=("Menlo", 13)).pack(pady=4)

    def tick():
        d = rig.drain()
        if rec:
            blocks, rig.session = rig.session, []
            rec.write_audio(blocks)
            rec.event(type="score", t=round(rig.now(), 3),
                      score=None if d is None else round(float(d), 1),
                      warn=bool(rig.meter.register_warning()))
        if auto_var.get() and rig.take is None and not busy[0] and rig.auto_due():
            rig.stretch_asked = True
            ask_coach_pcm(rig.stretch_pcm(), "這一段")
        score_var.set("--" if d is None else f"{d:.0f}")
        warn_var.set("請在原曲把位附近彈" if rig.meter.register_warning() else "")
        pk = 20 * np.log10(rig.level_peak + 1e-9)
        rms = 20 * np.log10(rig.level_rms + 1e-9)
        bar = "#" * int(max(0, min(40, (pk + 60) / 60 * 40)))
        clip = "  削波!" if rig.level_peak > 0.99 else ""
        level_var.set(f"輸入 峰值 {pk:6.1f} dBFS  RMS {rms:6.1f}  |{bar:<40}|{clip}")
        if rig.recording is not None:
            left = rec_end[0] - time.time()
            if left <= 0:
                pcm = np.concatenate(rig.recording) if rig.recording else np.zeros(0, np.int16)
                rig.recording = None
                if len(pcm) < board_rt.SR * 3:
                    status_var.set("錄到的聲音太短，再錄一次")
                else:
                    try:
                        prof = make_live_reference(pcm)
                        rig.set_reference(prof)
                        cur_ref[0] = prof
                        try:
                            vp.post_json(args.server + "/coach/reset", timeout=3)
                        except Exception:
                            pass
                        status_var.set("目標已更新。板子要重新燒錄才會用新目標"
                                       "（./firmware/ard.sh upload firmware/m7_board_web）")
                    except AssertionError:
                        status_var.set("錄到的大多是靜音，再錄一次")
            else:
                status_var.set(f"錄目標中：還剩 {left:4.1f} 秒")
        root.after(100, tick)

    mon = make_monitor(args)
    stream = open_stream(rig, dev, args.channel, mon)
    if rec:
        rig.session = []
        try:                                       # 錄 Demo 一定從第 0 輪開始
            vp.post_json(args.server + "/coach/reset", timeout=3)
        except Exception:
            print("連不到 server.py，教練沒有重來")
        rec.event(type="start", t=0.0, ref_source=cur_ref[0].get("source"), ref_logmel=cur_ref[0].get("logmel"),
                  recorded_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    stream.start()
    push_sections()
    cam = None
    if rec and args.camera is not None:
        try:
            cam = CameraRecorder(args.camera, rec.dir, rig.now)
            print(f"攝影機 {args.camera} 錄影中 {cam.size[0]}x{cam.size[1]}")
        except Exception as e:
            print(f"攝影機沒有錄：{e}")
    if rec and args.udp:
        # 錄 Demo 時順便記板子上的正式分數（影片優先用這個）
        board_url = f"http://{args.udp.partition(':')[0]}/score"

        def poll_board():
            import urllib.request
            while rig.session is not None:
                try:
                    with urllib.request.urlopen(board_url, timeout=0.8) as r:
                        b = json.loads(r.read().decode())
                    rec.event(type="board", t=round(rig.now(), 3), score=b.get("score"),
                              warn=bool(b.get("register_warning")))
                except Exception:
                    pass
                time.sleep(0.25)
        threading.Thread(target=poll_board, daemon=True).start()
    mode = f"輸入：{info['name']}"
    if rec:
        mode += f"；錄 Demo 到 {rec.dir}" + ("（含攝影機）" if cam else "")
    if mon:
        mode += "；Mac 喇叭監聽中"
    if args.udp:
        mode += f"；UDP -> {args.udp}"
    status_var.set(mode)
    tick()
    import signal
    # 在終端機按 Ctrl+C 也正常結束（存好聲音、紀錄和影片），和關掉視窗一樣
    signal.signal(signal.SIGINT, lambda *_: root.after(0, root.quit))
    root.mainloop()
    stream.stop()
    if cam:
        cam.close()
    if rec:
        blocks, rig.session = rig.session, None
        rec.write_audio(blocks)
        rec.event(type="end", t=round(rig.now(), 3))
        rec.close()
        print(f"Demo 紀錄存在 {rec.dir}，產生影片：python make_demo_video.py {rec.dir}")
    if mon:
        mon.stop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="列出音訊裝置")
    ap.add_argument("--probe", action="store_true", help="彈 8 秒，印出每個聲道的音量")
    ap.add_argument("--input", default="ME-90", help="輸入裝置名稱（包含這段文字就算，預設 ME-90）")
    ap.add_argument("--channel", default="mix", help="用哪個聲道：0、1 或 mix（預設兩聲道平均）")
    ap.add_argument("--gain", type=float, default=0.0, help="輸入增益（dB），ME-90 送來的聲音太小時用")
    ap.add_argument("--monitor", action="store_true", help="從 Mac 喇叭播出彈的聲音（延遲約 50 ms）")
    ap.add_argument("--monitor-device", default=None, help="監聽用的輸出裝置（預設系統輸出）")
    ap.add_argument("--monitor-volume", type=float, default=0.0, help="監聽音量（dB）")
    ap.add_argument("--udp", help="板子 IP[:port]，預設 port 5005")
    ap.add_argument("--server", default="http://127.0.0.1:5050", help="server.py 的位址")
    ap.add_argument("--sections", default="od,eq",
                    help="ME-90 有開的區域，逗號分隔：pre（PREAMP）、od（OD/DS）、eq（EQ），預設 od,eq")
    ap.add_argument("--record-ref", type=float, metavar="秒", help="錄目標音色後結束（不開視窗）")
    ap.add_argument("--compare", type=float, metavar="秒",
                    help="照現在的旋鈕彈一段，和目標比較差在哪裡（不會改目標）")
    ap.add_argument("--record-seconds", type=float, default=15.0, help="視窗裡「錄目標」錄幾秒")
    ap.add_argument("--session", metavar="名稱", help="錄 Demo：聲音和分數、教練建議存到 out/sessions/名稱/")
    ap.add_argument("--camera", type=int, default=None, metavar="編號",
                    help="錄 Demo 時同時錄攝影機（要配合 --session），編號用 --list-cameras 查")
    ap.add_argument("--list-cameras", action="store_true", help="列出攝影機")
    ap.add_argument("--no-auto", action="store_true", help="關掉自動問教練（視窗裡也可以取消勾選）")
    ap.add_argument("--no-speak", dest="speak", action="store_false", help="教練建議不要用語音唸")
    ap.add_argument("--voice", default="Meijia", help="say 用的聲音（預設 Meijia，台灣中文）")
    args = ap.parse_args()
    if args.list_cameras:
        list_cameras()
    elif args.list:
        list_devices()
    elif args.probe:
        probe(args)
    elif args.record_ref:
        record_cli(args)
    elif args.compare:
        compare_cli(args)
    else:
        run_gui(args)


if __name__ == "__main__":
    main()
