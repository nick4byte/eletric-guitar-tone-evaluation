# -*- coding: utf-8 -*-
"""
board_sim.py — 模擬 AMB82-mini 板端能做的部分
重點：NPU 做不了 STFT（它是 INT8/INT16 的 CNN 推論引擎），
STFT 要在 KM4 CPU 上用軟體 FFT（CMSIS-DSP 風格）跑。
這裡用「int16 輸入 + 1024 點 FFT + Hann 窗、hop 512」模擬板端運算，
輸出壓縮過的 log-magnitude 頻譜(uint8) —— 這就是要上傳雲端的 payload。
"""
import numpy as np
import soundfile as sf

N_FFT = 1024
HOP = 512

def board_stft_int16(pcm_int16: np.ndarray):
    """模擬板端 STFT：定點輸入、逐 frame 處理（KM4 上會用 CMSIS-DSP rfft）"""
    window = np.hanning(N_FFT).astype(np.float32)
    n_frames = 1 + (len(pcm_int16) - N_FFT) // HOP
    mags = np.empty((N_FFT // 2 + 1, n_frames), dtype=np.float32)
    x = pcm_int16.astype(np.float32) / 32768.0
    for i in range(n_frames):
        frame = x[i * HOP: i * HOP + N_FFT] * window
        spec = np.fft.rfft(frame)          # 板端: arm_rfft_fast_f32 / q15
        mags[:, i] = np.abs(spec).astype(np.float32)
    return mags

def compress_for_upload(mags: np.ndarray):
    """log 壓縮 + uint8 量化，縮小上傳量（513 bins -> 1 byte/bin）"""
    logm = 20 * np.log10(mags + 1e-6)
    lo, hi = -80.0, 20.0
    q = np.clip((logm - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    return q, (lo, hi)

def decompress(q: np.ndarray, lohi):
    lo, hi = lohi
    logm = q.astype(np.float32) / 255 * (hi - lo) + lo
    return 10 ** (logm / 20)

if __name__ == "__main__":
    for name in ["reference", "user"]:
        pcm, sr = sf.read(f"out/{name}.wav", dtype="int16")
        mags = board_stft_int16(pcm)
        q, lohi = compress_for_upload(mags)
        np.savez_compressed(f"out/{name}_upload.npz", spec=q, lohi=lohi, sr=sr,
                            n_fft=N_FFT, hop=HOP)
        raw_kb = pcm.nbytes / 1024
        up_kb = q.nbytes / 1024
        print(f"{name}: {len(pcm)/sr:.2f}s  raw PCM {raw_kb:.0f} KB -> "
              f"上傳頻譜 {up_kb:.0f} KB ({q.shape[0]} bins x {q.shape[1]} frames)")
