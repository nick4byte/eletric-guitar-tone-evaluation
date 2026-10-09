# -*- coding: utf-8 -*-
"""
board_rt.py — AMB82-mini 板端「即時 tone 評分」參考實作（Python 模擬）

設計對齊 KM4 CPU 上可實作的運算：
  - 輸入: int16 PCM, 16kHz，每次 push 一個 audio frame（模擬 I2S/mic callback）
  - 1024 點 FFT（板端用 CMSIS-DSP arm_rfft_fast_f32 / q15）、hop 512
  - 功率譜 -> 預先算好的 mel filterbank 常數表（32 band，板端放 const 表）
  - log-mel 以 EMA（指數移動平均）累積 -> 代表「最近約 2 秒」的音色
  - 描述子（band energy / centroid / crest / flatness）同樣 EMA 累積
  - 本地評分: 與儲存的 reference profile 做 mean-centered cosine -> 0-100
  - 上傳 payload: get_profile() 輸出 <1KB JSON（給雲端 LLM 產生文字建議用）

真正的板端 C 實作把這個 class 一對一翻過去即可；mel 表用本檔 export_mel_table()
生成 C header。
"""
import json
import numpy as np

SR = 16000
N_FFT = 1024
HOP = 512
N_MEL = 32
EMA_ALPHA = 0.06          # 每 frame 更新權重；時間常數 ≈ 1/(0.06*31.25fps) ≈ 0.53s

BAND_EDGES = [(0, 250), (250, 1000), (1000, 3000), (3000, 6000), (6000, 8000)]
BAND_NAMES = ["low", "mid", "high_mid", "treble", "presence"]


def mel_filterbank(n_mels=N_MEL, n_fft=N_FFT, sr=SR):
    """三角 mel filterbank（板端做成 const 查表，不在線上算）"""
    def hz2mel(f): return 2595 * np.log10(1 + f / 700)
    def mel2hz(m): return 700 * (10 ** (m / 2595) - 1)
    mel_pts = np.linspace(hz2mel(40), hz2mel(sr / 2), n_mels + 2)
    hz_pts = mel2hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mels):
        l, c, r = bins[i], bins[i + 1], bins[i + 2]
        if c == l: c = l + 1
        if r == c: r = c + 1
        fb[i, l:c] = np.linspace(0, 1, c - l, endpoint=False)
        fb[i, c:r] = np.linspace(1, 0, r - c, endpoint=False)
    return fb


def export_mel_table(path="out/mel_table.h"):
    fb = mel_filterbank()
    with open(path, "w") as f:
        f.write(f"// auto-generated mel filterbank {N_MEL}x{N_FFT//2+1}\n")
        f.write(f"const float MEL_FB[{N_MEL}][{N_FFT//2+1}] = {{\n")
        for row in fb:
            f.write("{" + ",".join(f"{v:.5g}" for v in row) + "},\n")
        f.write("};\n")
    return path



# ---- 動態(破音量)懲罰：真實音訊測試發現的評分盲區 ----
# 真歌 clean tone 加重破音後 logmel「形狀」變化不大(95分)，但 crest 9.5->2.2。
# 分數只看形狀會分不出破音量，所以加 crest 項：
#   penalty = K * max(0, |log2(crest_u/crest_r)| - DEADBAND)
# DEADBAND=0.3 容忍正常演奏力度差（真歌彈別段 |log2 ratio|≈0.25 不受罰）。
CREST_DEADBAND = 0.3
CREST_K = 16.0

def crest_penalty(crest_u, crest_r):
    d = abs(np.log2((crest_u + 1e-9) / (crest_r + 1e-9)))
    return CREST_K * max(0.0, d - CREST_DEADBAND)

class BoardToneMeter:
    """板端即時 tone 評分器（C 實作的 1:1 參考）"""

    # 自適應平滑參數（adaptive=True 時生效）— 雙時間尺度變化偵測:
    # 快 tracker(FAST_A) 與慢 tracker(主 EMA) 同時跑。正常演奏時快 tracker
    # 繞著慢 tracker 對稱抖動、分歧平均近 0；旋鈕轉動後快 tracker 移到新音色
    # 並「持續」偏離 -> 分歧 EMA 升高 -> 把慢 tracker 的 alpha 拉快。
    ALPHA_MIN = 0.05      # 形狀穩定時：慢窗，分數穩
    ALPHA_MAX = 0.40      # 旋鈕轉動中：快窗，分數即時跟
    FAST_A = 0.30         # 快 tracker
    DIV_ALPHA = 0.15      # 分歧量的平滑
    DIV_DEADBAND = 0.10   # 正常演奏的分歧底噪（低於此不加速）
    DIV_GAIN = 2.0        # 分歧 -> alpha 增益

    def __init__(self, ref_profile: dict | None = None,
                 alpha: float = EMA_ALPHA, hop: int = HOP,
                 adaptive: bool = False, uniform: bool = False):
        self.alpha = alpha
        self.hop = hop
        self.adaptive = adaptive
        self.uniform = uniform    # True=建 reference 模式：保留完整 F0 歷史
        self.window = np.hanning(N_FFT).astype(np.float32)
        self.fb = mel_filterbank()
        self.freqs = np.arange(N_FFT // 2 + 1) * SR / N_FFT
        self.band_idx = [(self.freqs >= lo) & (self.freqs < hi) for lo, hi in BAND_EDGES]
        self.buf = np.zeros(0, dtype=np.float32)
        self.reset()
        self.ref = ref_profile

    def reset(self):
        self.ema_logmel = None
        self.ema_desc = None
        self.peak = 1e-9
        self.rms_sq = 1e-9
        self.n_frames = 0
        self.n_voiced = 0
        self.ema_fast = None
        self.div_ema = 0.0
        self.alpha_now = self.alpha

    # ---- 即時入口：I2S/mic callback 把 int16 樣本丟進來 ----
    def push_samples(self, pcm_int16: np.ndarray):
        x = pcm_int16.astype(np.float32) / 32768.0
        self.buf = np.concatenate([self.buf, x])
        while len(self.buf) >= N_FFT:
            self._process_frame(self.buf[:N_FFT])
            self.buf = self.buf[self.hop:]

    def _process_frame(self, frame):
        # 靜音 frame 不更新（演奏間隙不汙染 EMA）
        rms = np.sqrt(np.mean(frame ** 2))
        if rms < 1e-3:
            return
        spec = np.abs(np.fft.rfft(frame * self.window)).astype(np.float32)
        power = spec ** 2
        logmel = np.log10(self.fb @ power + 1e-9)

        total = power.sum() + 1e-12
        bands = np.array([power[idx].sum() / total for idx in self.band_idx])
        centroid = float((self.freqs * power).sum() / total)
        # flatness: 幾何平均/算術平均（log domain 算，板端一樣便宜）
        flat = float(np.exp(np.mean(np.log(power + 1e-12))) / (np.mean(power) + 1e-12))
        desc = np.concatenate([bands, [centroid, flat]])

        a = self.alpha
        if self.ema_logmel is None:
            self.ema_logmel, self.ema_desc = logmel, desc
            self.ema_fast = logmel.copy()
        else:
            if self.adaptive:
                fa = self.FAST_A
                self.ema_fast = (1 - fa) * self.ema_fast + fa * logmel
                # 分歧 = 兩條 tracker 的「形狀」差（去掉音量項）
                f = self.ema_fast - self.ema_fast.mean()
                s_ = self.ema_logmel - self.ema_logmel.mean()
                div = float(np.mean(np.abs(f - s_)))
                self.div_ema = ((1 - self.DIV_ALPHA) * self.div_ema
                                + self.DIV_ALPHA * div)
                a = float(np.clip(
                    self.ALPHA_MIN + self.DIV_GAIN *
                    max(0.0, self.div_ema - self.DIV_DEADBAND),
                    self.ALPHA_MIN, self.ALPHA_MAX))
                self.alpha_now = a
            self.ema_logmel = (1 - a) * self.ema_logmel + a * logmel
            self.ema_desc = (1 - a) * self.ema_desc + a * desc
        self.peak = max(self.peak * 0.999, float(np.max(np.abs(frame))))
        self.rms_sq = (1 - a) * self.rms_sq + a * float(np.mean(frame ** 2))
        if self.n_frames % self.F0_EVERY == 0:
            f0 = self._estimate_f0(frame)
            if f0 is not None:
                if not hasattr(self, "_f0s"):
                    self._f0s = []
                self._f0s.append(f0)
                if not self.uniform:
                    self._f0s = self._f0s[-40:]    # 即時模式只留最近約 10 秒
        self.n_frames += 1
        self.n_voiced += 1

    # ---- 輸出 ----
    def get_profile(self) -> dict:
        """<1KB 的特徵 payload：存成 reference、或上傳給 LLM 產生建議"""
        if self.ema_logmel is None:
            return {}
        d = self.ema_desc
        return {
            "logmel": [round(float(v), 3) for v in self.ema_logmel],
            "band_ratio": {n: round(float(v), 4) for n, v in zip(BAND_NAMES, d[:5])},
            "centroid_hz": round(float(d[5]), 1),
            "flatness": round(float(d[6]), 6),
            "crest_factor": round(self.peak / (np.sqrt(self.rms_sq) + 1e-9), 2),
        }

    # ---- 音域守衛（exp_register.py 實驗結論）----
    # 內容(樂句/和弦/彈不準)幾乎不影響分數(98+)，但音域差一個八度分數掉到
    # 87、兩個八度掉到 31，會被誤讀成 tone 問題。守衛用「F0 中位數」而非
    # 頻譜重心：EQ/gain 不改變音高，所以 F0 與 tone 解耦（重心版會被爛 tone
    # 誤觸發 2.38 vs 高八度 0.30，已棄用）。偏移 >0.65 八度 -> 顯示「換把位」
    # 警告取代分數。實測：合法內容 0.00~0.51 通過 / 高八度 0.73⚠ /
    # 高兩個八度 1.87⚠ / 爛tone 0.26 不誤報（餘裕偏窄，實機用真吉他重校）。
    REGISTER_WARN_OCT = 0.65
    F0_EVERY = 8           # 每 8 個 frame 估一次 F0（省板端算力）

    def _estimate_f0(self, frame):
        ac = np.correlate(frame, frame, "full")[len(frame) - 1:]
        lo, hi = int(SR / 400), int(SR / 50)      # 50~400 Hz
        pk = int(np.argmax(ac[lo:hi])) + lo
        return SR / pk if ac[pk] > 0.3 * ac[0] else None

    def register_offset_octaves(self) -> float | None:
        """與 reference 的音域偏移（八度）；reference profile 需含 f0。
        用 F0 中位數，門檻 0.65 八度（合法內容偏移實測最高 0.43、
        升八度實測 0.86，取中間切，兩側各留 ~0.2 餘裕）。"""
        if not getattr(self, "_f0s", None) or not self.ref or "f0" not in self.ref:
            return None
        return float(np.log2(np.median(self._f0s) / self.ref["f0"]))

    def register_warning(self) -> bool:
        off = self.register_offset_octaves()
        return off is not None and abs(off) > self.REGISTER_WARN_OCT

    def get_display_score(self, med: int = 9) -> float | None:
        """顯示用分數：對 get_score() 做 median 濾波（預設 9 點 ≈ 0.29s）。
        median 會濾掉撥弦 attack 造成的單點尖波，但單調變化照常通過，
        實測 settle 0.5s 左右、穩態抖動比原始分數低 ~20%。"""
        s = self.get_score()
        if s is None:
            return None
        if not hasattr(self, "_score_hist"):
            self._score_hist = []
        self._score_hist.append(s)
        self._score_hist = self._score_hist[-med:]
        return float(np.median(self._score_hist))

    def get_score(self) -> float | None:
        """本地即時分數：與 reference profile 的 mean-centered cosine -> 0-100"""
        if self.ema_logmel is None or self.ref is None:
            return None
        r = np.array(self.ref["logmel"], dtype=np.float32)
        u = self.ema_logmel
        rc, uc = r - r.mean(), u - u.mean()
        cos = float(np.dot(rc, uc) / (np.linalg.norm(rc) * np.linalg.norm(uc) + 1e-9))
        shape = min(max(cos - 0.7, 0.0) / 0.3 * 100, 100.0)
        pen = 0.0
        if "crest_factor" in self.ref:
            crest_u = self.peak / (np.sqrt(self.rms_sq) + 1e-9)
            pen = crest_penalty(crest_u, self.ref["crest_factor"])
        return round(max(shape - pen, 0.0), 1)


def run_segment(pcm_int16, ref_profile=None):
    """整段量測（reference 建立與 agent 每輪量測共用）：
    live 即時顯示用「瞬時 EMA」（反應快但會隨段內內容 ±4 分波動），
    這裡用「EMA 快照的全段平均」——統計量與 live 一致（同一條 EMA），
    但對段落每個時間點等權重，所以：長段落不偏向尾端、
    描述子可與 reference 直接比、每輪(take)量測結果穩定。
    板端實作：在兩次按鈕之間把 ema 向量累加進 acc，按鈕按下時除以 n。
    回傳 (profile dict, score or None)。"""
    m = BoardToneMeter(uniform=True)
    WARMUP = 16                       # EMA 收斂前的 frame 不取樣
    acc_lm = acc_desc = None
    acc_crest, n = 0.0, 0
    for i in range(0, len(pcm_int16) - HOP, HOP):
        m.push_samples(pcm_int16[i:i + HOP])
        if m.ema_logmel is not None and m.n_voiced >= WARMUP:
            if acc_lm is None:
                acc_lm = m.ema_logmel.copy()
                acc_desc = m.ema_desc.copy()
            else:
                acc_lm += m.ema_logmel
                acc_desc += m.ema_desc
            acc_crest += m.peak / (np.sqrt(m.rms_sq) + 1e-9)
            n += 1
    assert n > 0, "段落太短或全靜音（有效長度需 > ~0.5s）"
    lm, d = acc_lm / n, acc_desc / n
    prof = {
        "logmel": [round(float(v), 3) for v in lm],
        "band_ratio": {k: round(float(v), 4) for k, v in zip(BAND_NAMES, d[:5])},
        "centroid_hz": round(float(d[5]), 1),
        "flatness": round(float(d[6]), 6),
        "crest_factor": round(acc_crest / n, 2),
    }
    if getattr(m, "_f0s", None):
        prof["f0"] = float(np.median(m._f0s))     # 音域守衛錨點
    score = None
    if ref_profile is not None:
        r = np.array(ref_profile["logmel"], dtype=np.float32)
        rc, uc = r - r.mean(), lm - lm.mean()
        cos = float(np.dot(rc, uc) / (np.linalg.norm(rc) * np.linalg.norm(uc) + 1e-9))
        shape = min(max(cos - 0.7, 0.0) / 0.3 * 100, 100.0)
        pen = crest_penalty(prof["crest_factor"], ref_profile.get("crest_factor",
                                                                  prof["crest_factor"]))
        score = round(max(shape - pen, 0.0), 1)
    return prof, score


def build_reference_profile(wav_path="out/reference.wav",
                            out_path="out/ref_profile.json"):
    """用同一條板端 pipeline 把原曲片段轉成 reference profile。
    實機上：開機時從 SD 卡或雲端拿原曲 PCM 跑一次本函式即可。"""
    import soundfile as sf
    pcm, sr = sf.read(wav_path, dtype="int16")
    assert sr == SR
    prof, _ = run_segment(pcm)
    with open(out_path, "w") as f:
        json.dump(prof, f)
    return prof


if __name__ == "__main__":
    import soundfile as sf
    prof = build_reference_profile()
    print(f"reference profile: {len(json.dumps(prof))} bytes (上傳/儲存量)")
    meter = BoardToneMeter(ref_profile=prof)
    pcm, _ = sf.read("out/user.wav", dtype="int16")
    # 模擬即時：每 32ms 丟一個 512-sample frame
    chunk = HOP
    for i in range(0, len(pcm) - chunk, chunk):
        meter.push_samples(pcm[i:i + chunk])
    print(f"board local score (user vs ref): {meter.get_score()}")
    print(f"user profile payload: {len(json.dumps(meter.get_profile()))} bytes")
    print("mel table header ->", export_mel_table())
