// tone_meter：板端即時 tone 評分，board_rt.py 的 BoardToneMeter 一對一移植（純 C，不依賴板子）
// 在電腦上也能編譯，用來和 Python 逐項比對。
#ifndef TONE_METER_H
#define TONE_METER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TM_SR        16000
#define TM_NFFT      1024
#define TM_HOP       512
#define TM_NBIN      (TM_NFFT / 2 + 1)
#define TM_NMEL      32
#define TM_NDESC     7      // 5 個 band ratio + centroid + flatness
#define TM_F0_KEEP   40
#define TM_MED       9
#define TM_WARMUP    16

typedef struct {
    // reference
    float ref_logmel[TM_NMEL];
    float ref_crest;
    float ref_f0;
    int   has_ref;
    float alpha;
    // 輸入緩衝
    float buf[TM_NFFT];
    int   fill;
    // EMA 狀態
    float ema_logmel[TM_NMEL];
    float ema_desc[TM_NDESC];
    int   ema_init;
    float peak;
    float rms_sq;
    uint32_t n_frames;
    uint32_t n_voiced;
    // F0（最近 40 個）
    float f0s[TM_F0_KEEP];
    int   f0_n, f0_idx;
    // 顯示用 median-9
    float score_hist[TM_MED];
    int   sh_n, sh_idx;
    float last_score;      // 最新原始分數，-1 = 還沒有
    float display;         // 最新顯示分數，-1 = 還沒有
    // 段落累加（給 AI 教練）
    float acc_lm[TM_NMEL];
    float acc_desc[TM_NDESC];
    float acc_crest;
    uint32_t acc_n;
    // 最近一個 frame 的中間結果（除錯 / 比對用）
    float last_power_peak_bin;
} tm_state;

typedef struct {
    float logmel[TM_NMEL];
    float band_ratio[5];   // low, mid, high_mid, treble, presence
    float centroid_hz;
    float flatness;
    float crest_factor;
    float score;
    uint32_t n;
} tm_profile;

void  tm_init(tm_state *st, float alpha);
void  tm_set_ref(tm_state *st, const float *logmel, float crest, float f0);
// 丟入 int16 樣本，回傳這次處理了幾個「有聲」frame
int   tm_push(tm_state *st, const int16_t *pcm, int n);
// 先建好 FFT 查表（量 FFT 耗時前呼叫，免得把建表時間算進去）
void  tm_prepare(void);
// 單獨對一個 1024 點 frame 算功率譜（M3 測試用）
void  tm_power_spectrum(const float *frame, float *power);
float tm_score(const tm_state *st);                 // 原始分數，-1 = 還沒有
int   tm_register_offset(const tm_state *st, float *oct);   // 1 = 有值
int   tm_register_warning(const tm_state *st);
void  tm_current_crest(const tm_state *st, float *crest);
int   tm_segment_profile(const tm_state *st, tm_profile *out);  // 0 = 還沒有資料
void  tm_segment_reset(tm_state *st);

#ifdef __cplusplus
}
#endif

#endif
