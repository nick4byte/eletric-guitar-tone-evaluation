# -*- coding: utf-8 -*-
"""
gen_board_headers.py — 產生板端評分程式要用的 header，放進 firmware/m3_board_score/

    mel_sparse.h   mel filterbank 稀疏表（每個三角濾波器只存非零區段，約 4 KB，原本 64 KB）
    ref_profile.h  目標音色（從 out/ref_profile.json，也就是 virtual_pedal.py 目前的目標）
    test_vector.h  M4 測試用：起點音色 2 秒 PCM + Python 算出來的預期結果（只放 m3）
    ui_html.h      手機頁 ui.html 包成 C 字串（只放 m7，板子直接 serve）

會寫進 firmware/m3_board_score/ 和 firmware/m7_board_web/。

用法（在專案根目錄）：
    python tools/gen_board_headers.py
換了目標音色（virtual_pedal 按「存成目標」或換 --dry）之後要重跑，再重新燒錄。
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import board_rt                      # noqa: E402
import virtual_pedal as vp          # noqa: E402

M3_DIR = os.path.join("firmware", "m3_board_score")
M7_DIR = os.path.join("firmware", "m7_board_web")
TEST_SECONDS = 2.0


def cf(v):
    """C 的 float 常數：一定要有小數點，"1f" 不合法"""
    t = f"{float(v):.9g}"
    if "." not in t and "e" not in t and "n" not in t:
        t += ".0"
    return t + "f"


def fmt(vals, per_line=8):
    vals = [cf(v) for v in vals]
    return ",\n    ".join(", ".join(vals[i:i + per_line]) for i in range(0, len(vals), per_line))


def write_mel_sparse(path):
    fb = board_rt.mel_filterbank()
    starts, lens, offs, w = [], [], [], []
    for row in fb:
        nz = np.nonzero(row)[0]
        s, e = int(nz[0]), int(nz[-1]) + 1
        starts.append(s); lens.append(e - s); offs.append(len(w))
        w.extend(row[s:e].tolist())
    with open(path, "w") as f:
        f.write("// 由 tools/gen_board_headers.py 產生，不要手改\n")
        f.write("// board_rt.mel_filterbank() 的稀疏版：第 m 個 band 的權重是 MEL_W[MEL_OFF[m] ...]，\n")
        f.write("// 對應頻率 bin MEL_START[m] ... MEL_START[m]+MEL_LEN[m]-1\n#pragma once\n#include <stdint.h>\n")
        f.write(f"static const uint16_t MEL_START[32] = {{{', '.join(map(str, starts))}}};\n")
        f.write(f"static const uint16_t MEL_LEN[32] = {{{', '.join(map(str, lens))}}};\n")
        f.write(f"static const uint16_t MEL_OFF[32] = {{{', '.join(map(str, offs))}}};\n")
        f.write(f"static const float MEL_W[{len(w)}] = {{\n    {fmt(w)}\n}};\n")
    return len(w)


def write_ref(path, prof):
    with open(path, "w") as f:
        f.write("// 由 tools/gen_board_headers.py 產生，不要手改\n#pragma once\n")
        f.write(f"// source: {prof.get('source', '?')}  preset: {json.dumps(prof.get('preset', {}))}\n")
        f.write(f"static const float REF_LOGMEL[32] = {{\n    {fmt(prof['logmel'])}\n}};\n")
        f.write(f"static const float REF_CREST = {cf(prof['crest_factor'])};\n")
        f.write(f"static const float REF_F0 = {cf(prof.get('f0', 0.0))};\n")


def python_expected(pcm, prof):
    m = board_rt.BoardToneMeter(ref_profile=prof, alpha=vp.LIVE_ALPHA)
    disp = None
    for i in range(0, len(pcm), board_rt.HOP):
        before = m.n_voiced
        m.push_samples(pcm[i:i + board_rt.HOP])
        if m.n_voiced > before:
            disp = m.get_display_score()
    crest = m.peak / (np.sqrt(m.rms_sq) + 1e-9)
    off = m.register_offset_octaves()
    return m, disp, crest, off


def write_test_vector(path, prof):
    dry = vp.load_dry(riff="long")
    pcm = vp.render(vp.START_PRESET, dry, loops=1)[:int(TEST_SECONDS * board_rt.SR)]
    m, disp, crest, off = python_expected(pcm, prof)
    # M3：1 kHz 正弦的功率峰值 bin
    with open(path, "w") as f:
        f.write("// 由 tools/gen_board_headers.py 產生，不要手改\n#pragma once\n#include <stdint.h>\n")
        f.write(f"// 起點音色 {json.dumps(vp.START_PRESET)}，{TEST_SECONDS:g} 秒，配上 ref_profile.h 的目標\n")
        f.write(f"#define TV_ALPHA {cf(vp.LIVE_ALPHA)}\n")
        f.write(f"#define TV_N {len(pcm)}\n")
        f.write(f"static const int16_t TV_PCM[TV_N] = {{\n    " +
                ",\n    ".join(", ".join(str(int(v)) for v in pcm[i:i + 16]) for i in range(0, len(pcm), 16)) +
                "\n};\n")
        f.write("// Python（board_rt.BoardToneMeter）跑完整段的結果\n")
        f.write(f"static const float TV_EXP_LOGMEL[32] = {{\n    {fmt(m.ema_logmel)}\n}};\n")
        f.write(f"#define TV_EXP_SCORE {cf(m.get_score())}\n")
        f.write(f"#define TV_EXP_DISPLAY {cf(disp)}\n")
        f.write(f"#define TV_EXP_CREST {crest:.6f}f\n")
        f.write(f"#define TV_EXP_VOICED {m.n_voiced}\n")
        f.write(f"#define TV_EXP_REG_OFF {off if off is not None else 0.0:.6f}f\n")
        names = ["low", "mid", "high_mid", "treble", "presence", "centroid", "flatness"]
        f.write(f"static const float TV_EXP_DESC[7] = {{ {fmt(m.ema_desc)} }};  // {', '.join(names)}\n")
    return m.get_score(), disp


def write_ui(path, html_path="ui.html"):
    data = open(html_path, encoding="utf-8").read().encode("utf-8")
    with open(path, "w") as f:
        f.write("// 由 tools/gen_board_headers.py 從 ui.html 產生，不要手改；改 ui.html 後重跑\n#pragma once\n")
        f.write(f"static const unsigned int UI_HTML_LEN = {len(data)};\n")
        f.write("static const char UI_HTML[] =\n")
        for i in range(0, len(data), 64):
            chunk = data[i:i + 64]
            esc = "".join(f"\\x{b:02x}" for b in chunk)
            f.write(f'    "{esc}"\n')
        f.write(";\n")
    return len(data)


def main():
    prof = json.load(open(vp.REF_JSON))
    for d in (M3_DIR, M7_DIR):
        os.makedirs(d, exist_ok=True)
        n = write_mel_sparse(os.path.join(d, "mel_sparse.h"))
        write_ref(os.path.join(d, "ref_profile.h"), prof)
    sc, disp = write_test_vector(os.path.join(M3_DIR, "test_vector.h"), prof)
    nu = write_ui(os.path.join(M7_DIR, "ui_html.h"))
    print(f"mel_sparse.h: {n} 個權重（{n * 4} bytes）")
    print(f"ref_profile.h: source={prof.get('source')}")
    print(f"test_vector.h: {TEST_SECONDS:g} 秒，Python 分數 {sc}，顯示分數 {disp}")
    print(f"ui_html.h: {nu} bytes")


if __name__ == "__main__":
    main()
