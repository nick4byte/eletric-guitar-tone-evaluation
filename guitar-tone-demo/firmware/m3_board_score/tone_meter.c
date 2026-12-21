#include <math.h>
#include <string.h>
#include "tone_meter.h"
#include "mel_sparse.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define EMA_DEFAULT      0.04f
#define GATE_RMS         1e-3f
#define CREST_DEADBAND   0.3f
#define CREST_K          16.0f
#define REGISTER_WARN    0.65f
#define F0_EVERY         8

static const float BAND_LO[5] = {0, 250, 1000, 3000, 6000};
static const float BAND_HI[5] = {250, 1000, 3000, 6000, 8000};

// ---- FFT 表（第一次用時建立）----
static float hann[TM_NFFT];
static float tw_re[TM_NFFT / 2], tw_im[TM_NFFT / 2];
static uint16_t bitrev[TM_NFFT];
static int tables_ready = 0;

static void build_tables(void)
{
    if (tables_ready) return;
    for (int i = 0; i < TM_NFFT; i++) {
        // np.hanning：0.5 - 0.5 cos(2πi/(N-1))
        hann[i] = (float)(0.5 - 0.5 * cos(2.0 * M_PI * i / (TM_NFFT - 1)));
    }
    for (int k = 0; k < TM_NFFT / 2; k++) {
        tw_re[k] = (float)cos(-2.0 * M_PI * k / TM_NFFT);
        tw_im[k] = (float)sin(-2.0 * M_PI * k / TM_NFFT);
    }
    int bits = 0;
    while ((1 << bits) < TM_NFFT) bits++;
    for (int i = 0; i < TM_NFFT; i++) {
        int r = 0;
        for (int b = 0; b < bits; b++) if (i & (1 << b)) r |= 1 << (bits - 1 - b);
        bitrev[i] = (uint16_t)r;
    }
    tables_ready = 1;
}

// 1024 點複數 FFT（iterative radix-2），輸入實數 → 功率譜 |X|^2
static void fft_power(const float *x, float *power)
{
    static float re[TM_NFFT], im[TM_NFFT];
    for (int i = 0; i < TM_NFFT; i++) {
        re[bitrev[i]] = x[i];
        im[bitrev[i]] = 0.0f;
    }
    for (int len = 2; len <= TM_NFFT; len <<= 1) {
        int half = len >> 1, step = TM_NFFT / len;
        for (int i = 0; i < TM_NFFT; i += len) {
            for (int j = 0; j < half; j++) {
                float wr = tw_re[j * step], wi = tw_im[j * step];
                int a = i + j, b = a + half;
                float tr = re[b] * wr - im[b] * wi;
                float ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr; im[b] = im[a] - ti;
                re[a] += tr;        im[a] += ti;
            }
        }
    }
    for (int k = 0; k < TM_NBIN; k++) power[k] = re[k] * re[k] + im[k] * im[k];
}

void tm_prepare(void)
{
    build_tables();
}

void tm_power_spectrum(const float *frame, float *power)
{
    static float w[TM_NFFT];
    build_tables();
    for (int i = 0; i < TM_NFFT; i++) w[i] = frame[i] * hann[i];
    fft_power(w, power);
}

void tm_init(tm_state *st, float alpha)
{
    build_tables();
    memset(st, 0, sizeof(*st));
    st->alpha = alpha > 0 ? alpha : EMA_DEFAULT;
    st->peak = 1e-9f;
    st->rms_sq = 1e-9f;
    st->last_score = -1;
    st->display = -1;
}

void tm_set_ref(tm_state *st, const float *logmel, float crest, float f0)
{
    memcpy(st->ref_logmel, logmel, sizeof(st->ref_logmel));
    st->ref_crest = crest;
    st->ref_f0 = f0;
    st->has_ref = 1;
}

static float crest_penalty(float cu, float cr)
{
    float d = fabsf(log2f((cu + 1e-9f) / (cr + 1e-9f)));
    float p = d - CREST_DEADBAND;
    return p > 0 ? CREST_K * p : 0.0f;
}

static float shape_score(const float *r, const float *u)
{
    float mr = 0, mu = 0;
    for (int m = 0; m < TM_NMEL; m++) { mr += r[m]; mu += u[m]; }
    mr /= TM_NMEL; mu /= TM_NMEL;
    float dot = 0, nr = 0, nu = 0;
    for (int m = 0; m < TM_NMEL; m++) {
        float a = r[m] - mr, b = u[m] - mu;
        dot += a * b; nr += a * a; nu += b * b;
    }
    float c = dot / (sqrtf(nr) * sqrtf(nu) + 1e-9f);
    float s = (c - 0.7f) / 0.3f * 100.0f;
    if (s < 0) s = 0;
    if (s > 100) s = 100;
    return s;
}

void tm_current_crest(const tm_state *st, float *crest)
{
    *crest = st->peak / (sqrtf(st->rms_sq) + 1e-9f);
}

float tm_score(const tm_state *st)
{
    if (!st->ema_init || !st->has_ref) return -1;
    float cu;
    tm_current_crest(st, &cu);
    float s = shape_score(st->ref_logmel, st->ema_logmel) - crest_penalty(cu, st->ref_crest);
    if (s < 0) s = 0;
    return roundf(s * 10.0f) / 10.0f;     // 和 Python 一樣取到小數一位
}

static float estimate_f0(const float *x)
{
    const int lo = TM_SR / 400, hi = TM_SR / 50;      // 40 .. 320
    float ac0 = 0;
    for (int i = 0; i < TM_NFFT; i++) ac0 += x[i] * x[i];
    float best = -3.4e38f;
    int pk = lo;
    for (int lag = lo; lag < hi; lag++) {
        float s = 0;
        const float *y = x + lag;
        int n = TM_NFFT - lag;
        for (int i = 0; i < n; i++) s += x[i] * y[i];
        if (s > best) { best = s; pk = lag; }
    }
    return best > 0.3f * ac0 ? (float)TM_SR / pk : -1.0f;
}

static int cmp_float(const void *a, const void *b)
{
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

static float median(const float *v, int n)
{
    float tmp[TM_F0_KEEP > TM_MED ? TM_F0_KEEP : TM_MED];
    memcpy(tmp, v, n * sizeof(float));
    // 插入排序（n <= 40）
    for (int i = 1; i < n; i++)
        for (int j = i; j > 0 && tmp[j] < tmp[j - 1]; j--) {
            float t = tmp[j]; tmp[j] = tmp[j - 1]; tmp[j - 1] = t;
        }
    (void)cmp_float;
    if (n % 2) return tmp[n / 2];
    return 0.5f * (tmp[n / 2 - 1] + tmp[n / 2]);     // 和 np.median 一樣
}

int tm_register_offset(const tm_state *st, float *oct)
{
    if (st->f0_n == 0 || st->ref_f0 <= 0) return 0;
    *oct = log2f(median(st->f0s, st->f0_n) / st->ref_f0);
    return 1;
}

int tm_register_warning(const tm_state *st)
{
    float o;
    return tm_register_offset(st, &o) && fabsf(o) > REGISTER_WARN;
}

static int process_frame(tm_state *st, const float *x)
{
    static float w[TM_NFFT], power[TM_NBIN];
    float e = 0;
    float amax = 0;
    for (int i = 0; i < TM_NFFT; i++) {
        e += x[i] * x[i];
        float a = fabsf(x[i]);
        if (a > amax) amax = a;
    }
    float ms = e / TM_NFFT;
    if (sqrtf(ms) < GATE_RMS) return 0;            // 靜音 frame 不更新

    for (int i = 0; i < TM_NFFT; i++) w[i] = x[i] * hann[i];
    fft_power(w, power);

    float logmel[TM_NMEL];
    for (int m = 0; m < TM_NMEL; m++) {
        float acc = 0;
        const float *wt = MEL_W + MEL_OFF[m];
        const float *pw = power + MEL_START[m];
        for (int j = 0; j < MEL_LEN[m]; j++) acc += wt[j] * pw[j];
        logmel[m] = log10f(acc + 1e-9f);
    }

    // band 邊界換成 bin：f = k * 15.625 Hz，f >= lo 且 f < hi
    float total = 0, cen = 0, logsum = 0;
    float band[5] = {0};
    int pk = 0, b = 0;
    const float df = (float)TM_SR / TM_NFFT;
    for (int k = 0; k < TM_NBIN; k++) {
        float p = power[k], f = k * df;
        total += p;
        cen += f * p;
        logsum += logf(p + 1e-12f);
        while (b < 5 && f >= BAND_HI[b]) b++;
        if (b < 5 && f >= BAND_LO[b]) band[b] += p;
        if (p > power[pk]) pk = k;
    }
    st->last_power_peak_bin = (float)pk;
    float mean_p = total / TM_NBIN;
    total += 1e-12f;
    float desc[TM_NDESC];
    for (int i = 0; i < 5; i++) desc[i] = band[i] / total;
    desc[5] = cen / total;
    desc[6] = expf(logsum / TM_NBIN) / (mean_p + 1e-12f);

    float a = st->alpha;
    if (!st->ema_init) {
        memcpy(st->ema_logmel, logmel, sizeof(logmel));
        memcpy(st->ema_desc, desc, sizeof(desc));
        st->ema_init = 1;
    } else {
        for (int m = 0; m < TM_NMEL; m++) st->ema_logmel[m] = (1 - a) * st->ema_logmel[m] + a * logmel[m];
        for (int d = 0; d < TM_NDESC; d++) st->ema_desc[d] = (1 - a) * st->ema_desc[d] + a * desc[d];
    }
    float pd = st->peak * 0.999f;
    st->peak = amax > pd ? amax : pd;
    st->rms_sq = (1 - a) * st->rms_sq + a * ms;

    if (st->n_frames % F0_EVERY == 0) {
        float f0 = estimate_f0(x);
        if (f0 > 0) {
            st->f0s[st->f0_idx] = f0;
            st->f0_idx = (st->f0_idx + 1) % TM_F0_KEEP;
            if (st->f0_n < TM_F0_KEEP) st->f0_n++;
        }
    }
    st->n_frames++;
    st->n_voiced++;

    // 顯示分數：median-9，以 frame 速率累積
    float s = tm_score(st);
    if (s >= 0) {
        st->last_score = s;
        st->score_hist[st->sh_idx] = s;
        st->sh_idx = (st->sh_idx + 1) % TM_MED;
        if (st->sh_n < TM_MED) st->sh_n++;
        st->display = median(st->score_hist, st->sh_n);
    }
    // 段落累加
    if (st->n_voiced >= TM_WARMUP) {
        for (int m = 0; m < TM_NMEL; m++) st->acc_lm[m] += st->ema_logmel[m];
        for (int d = 0; d < TM_NDESC; d++) st->acc_desc[d] += st->ema_desc[d];
        float c;
        tm_current_crest(st, &c);
        st->acc_crest += c;
        st->acc_n++;
    }
    return 1;
}

int tm_push(tm_state *st, const int16_t *pcm, int n)
{
    int voiced = 0;
    for (int i = 0; i < n; i++) {
        st->buf[st->fill++] = pcm[i] / 32768.0f;
        if (st->fill == TM_NFFT) {
            voiced += process_frame(st, st->buf);
            memmove(st->buf, st->buf + TM_HOP, (TM_NFFT - TM_HOP) * sizeof(float));
            st->fill = TM_NFFT - TM_HOP;
        }
    }
    return voiced;
}

void tm_segment_reset(tm_state *st)
{
    memset(st->acc_lm, 0, sizeof(st->acc_lm));
    memset(st->acc_desc, 0, sizeof(st->acc_desc));
    st->acc_crest = 0;
    st->acc_n = 0;
}

int tm_segment_profile(const tm_state *st, tm_profile *out)
{
    if (st->acc_n == 0) return 0;
    float inv = 1.0f / st->acc_n;
    for (int m = 0; m < TM_NMEL; m++) out->logmel[m] = st->acc_lm[m] * inv;
    for (int b = 0; b < 5; b++) out->band_ratio[b] = st->acc_desc[b] * inv;
    out->centroid_hz = st->acc_desc[5] * inv;
    out->flatness = st->acc_desc[6] * inv;
    out->crest_factor = st->acc_crest / st->acc_n;
    out->n = st->acc_n;
    out->score = -1;
    if (st->has_ref) {
        float s = shape_score(st->ref_logmel, out->logmel)
                  - crest_penalty(out->crest_factor, st->ref_crest);
        out->score = s < 0 ? 0 : roundf(s * 10.0f) / 10.0f;
    }
    return 1;
}
