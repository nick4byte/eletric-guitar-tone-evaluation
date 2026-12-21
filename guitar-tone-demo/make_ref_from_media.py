# -*- coding: utf-8 -*-
"""
make_ref_from_media.py — 從吉他影片或音檔挑一段當目標音色

    # 1. 找適合當目標的段落（音色穩定、一直有在彈），列出前幾名
    python make_ref_from_media.py "影片或音檔" --scan

    # 2. 用某一段當目標（時間可以寫 1:23 或 83）
    python make_ref_from_media.py "影片或音檔" --start 1:23 --length 15

第 2 步會寫出：
    out/ref_profile.json、out/ref_profile.h   目標（和 --record-ref 錄的一樣，me90_live / server 會直接用）
    out/me90_ref.wav                          這一段 16 kHz（和 --record-ref 一樣）
    out/target_clip.wav                       這一段原始音質，Demo 開場可以播
    out/target_clip.mp4                       輸入是影片時，順便剪出這一段影片（有譜，可以照著練）
並更新板子的 header；要讓板子用新目標，重新燒錄：./firmware/ard.sh upload firmware/m7_board_web

挑段落的原則（--scan 就是照這個排）：
    - 這一段前半和後半互比分數高 = 音色和內容穩定，教練才不會被彈到哪裡影響
    - 一直有在彈（沒有長停頓）
    - 之後你要照影片彈「同一段」，所以挑你彈得出來、會重複的段落（副歌刷弦、主 riff）
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import board_rt                      # noqa: E402
import virtual_pedal as vp          # noqa: E402

TARGET_RMS_DB = -25.0               # 和 ME-90 錄目標時的音量差不多（板子的靜音閘是 -60 dBFS）
PLAY_DB = -45.0                     # 0.1 秒 RMS 高於「這段的中位數 - 20 dB」且高於這個值才算有在彈


def parse_time(x):
    x = str(x)
    if ":" in x:
        m, s = x.split(":", 1)
        return int(m) * 60 + float(s)
    return float(x)


def fmt_time(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def ffmpeg_exe():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def load_audio(path):
    """讀成 mono float。影片用 ffmpeg 抽聲音（imageio-ffmpeg 自帶 ffmpeg）"""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".wav", ".flac", ".aiff", ".aif", ".ogg"):
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        return x.mean(axis=1), sr
    with tempfile.TemporaryDirectory() as td:
        tmp = os.path.join(td, "a.wav")
        r = subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", path,
                            "-vn", "-ac", "1", "-ar", "48000", tmp], capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"抽不出聲音：{r.stderr.strip()[:300]}")
        x, sr = sf.read(tmp, dtype="float32")
    return x, sr


def to16k(x, sr):
    from math import gcd
    g = gcd(int(sr), board_rt.SR)
    return resample_poly(x.astype(np.float64), board_rt.SR // g, int(sr) // g)


def level_norm(y):
    """把有在彈的部分調到 TARGET_RMS_DB，峰值不超過 -1 dBFS"""
    hop = board_rt.SR // 10
    n = len(y) // hop
    if n == 0:
        return y
    r = np.sqrt((y[:n * hop].reshape(n, hop) ** 2).mean(axis=1))
    act = r[r > np.median(r) * 0.1]
    rms = np.sqrt(np.mean(act ** 2)) if len(act) else np.sqrt(np.mean(y ** 2))
    g = 10 ** (TARGET_RMS_DB / 20) / (rms + 1e-12)
    g = min(g, 10 ** (-1 / 20) / (np.max(np.abs(y)) + 1e-12))
    return y * g


def pcm16(y):
    return (np.clip(y, -1, 1) * 32767).astype(np.int16)


def playing_fraction(y):
    hop = board_rt.SR // 10
    n = len(y) // hop
    db = 20 * np.log10(np.sqrt((y[:n * hop].reshape(n, hop) ** 2).mean(axis=1)) + 1e-12)
    thr = max(PLAY_DB, np.median(db) - 20)
    return float((db > thr).mean())


def window_stats(y16):
    """一段（已正規化）：前後半互比分數、有在彈的比例、crest、亮度"""
    h = len(y16) // 2
    p1, _ = board_rt.run_segment(pcm16(y16[:h]))
    _, s12 = board_rt.run_segment(pcm16(y16[h:]), ref_profile=p1)
    prof, _ = board_rt.run_segment(pcm16(y16))
    return s12, playing_fraction(y16), prof["crest_factor"], prof["centroid_hz"]


def scan(args, x, sr):
    y = to16k(x, sr)
    dur = len(y) / board_rt.SR
    L = args.length
    step = args.step
    print(f"長度 {fmt_time(dur)}，每 {step:g} 秒看一段 {L:g} 秒 ...")
    rows = []
    t0 = time.time()
    for s in np.arange(0, max(dur - L, 0) + 1e-6, step):
        seg = y[int(s * board_rt.SR):int((s + L) * board_rt.SR)]
        if playing_fraction(seg) < 0.6:
            continue
        try:
            s12, pf, crest, cen = window_stats(level_norm(seg))
        except AssertionError:
            continue
        rows.append((s, s12, pf, crest, cen))
    print(f"（{time.time() - t0:.0f} 秒）")
    if not rows:
        raise SystemExit("找不到一直有在彈的段落，試試 --length 10")
    # 排序：前後半互比為主，有在彈的比例為輔
    rows.sort(key=lambda r: r[1] + 10 * r[2], reverse=True)
    # 去掉彼此重疊太多的
    picked = []
    for r in rows:
        if all(abs(r[0] - p[0]) >= L * 0.75 for p in picked):
            picked.append(r)
        if len(picked) >= args.top:
            break
    print(f"\n適合當目標的段落（{L:g} 秒）：")
    print("  開始     前後半互比  有在彈   crest   亮度      音色")
    for s, s12, pf, crest, cen in picked:
        kind = "破音" if crest < 4.5 else ("輕破音" if crest < 7 else "乾淨")
        print(f"  {fmt_time(s):>7s}   {s12:6.1f}     {pf * 100:4.0f}%   {crest:5.2f}  {cen:6.0f} Hz  {kind}")
    print("\n前後半互比 95 以上比較好（ME-90 自己錄的 Em 和弦＋音階是 97.7）。")
    print("crest 越小越破、越壓縮。ME-90 開 OD/DS + COMP 錄的目標是 1.9；影片經過混音，"
          "破音段落多半在 3–4，要接近它可能要把 DRIVE 或 COMP 調小一點。")
    s = picked[0][0]
    print(f'\n用第一名：python make_ref_from_media.py "{args.media}" --start {fmt_time(s)} --length {L:g}')


def make(args, x, sr):
    st = parse_time(args.start)
    L = args.length
    seg = x[int(st * sr):int((st + L) * sr)]
    if len(seg) < sr * 4:
        raise SystemExit("這一段太短（至少 4 秒）")
    y16 = level_norm(to16k(seg, sr))
    s12, pf, crest, cen = window_stats(y16)
    prof, _ = board_rt.run_segment(pcm16(y16))
    name = os.path.basename(args.media)
    prof["source"] = f"media:{name}@{fmt_time(st)}+{L:g}"
    prof["recorded_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    os.makedirs("out", exist_ok=True)
    # 舊的目標先備份到 out/ref_history/，想換回來就把那兩個檔案複製回 out/（改名成 ref_profile.json、me90_ref.wav）
    if os.path.exists(vp.REF_JSON):
        import shutil
        old = json.load(open(vp.REF_JSON))
        tag = time.strftime("%m%d_%H%M%S") + "_" + "".join(c if c.isalnum() else "_" for c in old.get("source", "ref"))[:40]
        os.makedirs(os.path.join("out", "ref_history"), exist_ok=True)
        shutil.copy(vp.REF_JSON, os.path.join("out", "ref_history", tag + ".json"))
        if os.path.exists("out/me90_ref.wav"):
            shutil.copy("out/me90_ref.wav", os.path.join("out", "ref_history", tag + ".wav"))
        print(f"舊的目標（{old.get('source')}）備份在 out/ref_history/{tag}.json")
    with open(vp.REF_JSON, "w") as f:
        json.dump(prof, f)
    vp.write_ref_header(prof)
    sf.write("out/me90_ref.wav", pcm16(y16), board_rt.SR, subtype="PCM_16")
    clip = seg / (np.max(np.abs(seg)) + 1e-9) * 10 ** (-1 / 20)
    sf.write("out/target_clip.wav", clip, sr, subtype="PCM_16")
    print(f"目標：{name} {fmt_time(st)} 起 {L:g} 秒")
    print(f"  前後半互比 {s12}，有在彈 {pf * 100:.0f}%，crest {crest:.2f}，亮度 {cen:.0f} Hz")
    if s12 < 93:
        print("  注意：前後半互比偏低，這段裡面音色或內容變化大，教練的建議會比較不穩，可以用 --scan 換一段")
    ext = os.path.splitext(args.media)[1].lower()
    if ext in (".mp4", ".mov", ".mkv", ".webm", ".m4v") and not args.no_clip:
        r = subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", f"{st:.3f}", "-t", f"{L:.3f}",
                            "-i", args.media, "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                            "-c:a", "aac", "-b:a", "192k", "out/target_clip.mp4"],
                           capture_output=True, text=True)
        print("  剪出 out/target_clip.mp4" if r.returncode == 0 else f"  剪影片失敗：{r.stderr.strip()[:200]}")
    r = subprocess.run([sys.executable, os.path.join("tools", "gen_board_headers.py")],
                       capture_output=True, text=True)
    print((r.stdout.strip() or r.stderr.strip())[-400:])
    print("寫好 out/ref_profile.json、out/ref_profile.h、out/me90_ref.wav、out/target_clip.wav")
    print("下一步：重開 server.py 和 me90_live.py；要讓板子用新目標，重新燒錄 ./firmware/ard.sh upload firmware/m7_board_web")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("media", help="影片（mp4 等）或音檔（wav 等）")
    ap.add_argument("--scan", action="store_true", help="找適合當目標的段落")
    ap.add_argument("--start", help="目標從第幾秒開始（1:23 或 83）")
    ap.add_argument("--length", type=float, default=15.0, help="目標長度（秒，預設 15）")
    ap.add_argument("--step", type=float, default=2.5, help="--scan 每隔幾秒看一段")
    ap.add_argument("--top", type=int, default=6, help="--scan 列出幾段")
    ap.add_argument("--no-clip", action="store_true", help="不要剪 target_clip.mp4")
    args = ap.parse_args()
    if not os.path.exists(args.media):
        raise SystemExit(f"找不到 {args.media}")
    x, sr = load_audio(args.media)
    if args.scan:
        scan(args, x, sr)
    elif args.start is not None:
        make(args, x, sr)
    else:
        ap.error("要加 --scan 或 --start")


if __name__ == "__main__":
    main()
