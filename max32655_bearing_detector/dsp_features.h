#ifndef DSP_FEATURES_H
#define DSP_FEATURES_H

#include <stdint.h>
#include <math.h>
#include "model_data.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static uint16_t s_bitrev[DSP_FFT_SIZE];
static float s_cos_tab[DSP_FFT_SIZE / 2];
static float s_sin_tab[DSP_FFT_SIZE / 2];

static float s_fft_re[DSP_FFT_SIZE];
static float s_fft_im[DSP_FFT_SIZE];
static float s_power[DSP_NUM_BINS];

// Store per-frame Mel energies so we can RMS-normalize the full 32-frame window
// to target RMS = 2000.0f before taking log(E + 1e-3f)
static float s_mel_frames[DSP_FRAMES_PER_WIN][DSP_NUM_MEL_BANDS];
static float s_last_band_pct[3] = {0.0f, 0.0f, 0.0f}; // <1kHz, 1-4kHz, >4kHz
static double s_win_sq_sum = 0.0;
static uint16_t s_frame_count = 0;

static inline void dsp_init(void)
{
    const int bits = 9; // log2(512)
    for (int i = 0; i < DSP_FFT_SIZE; i++) {
        uint16_t rev = 0;
        int x = i;
        for (int b = 0; b < bits; b++) {
            rev = (uint16_t)((rev << 1) | (x & 1));
            x >>= 1;
        }
        s_bitrev[i] = rev;
    }

    for (int k = 0; k < DSP_FFT_SIZE / 2; k++) {
        float angle = -2.0f * (float)M_PI * (float)k / (float)DSP_FFT_SIZE;
        s_cos_tab[k] = cosf(angle);
        s_sin_tab[k] = sinf(angle);
    }
}

static inline void dsp_reset_window(void)
{
    s_win_sq_sum = 0.0;
    s_frame_count = 0;
}

static inline void dsp_fft_512(float *re, float *im)
{
    for (int i = 0; i < DSP_FFT_SIZE; i++) {
        uint16_t j = s_bitrev[i];
        if (i < (int)j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }

    for (int len = 2; len <= DSP_FFT_SIZE; len <<= 1) {
        int half = len >> 1;
        int step = DSP_FFT_SIZE / len;
        for (int i = 0; i < DSP_FFT_SIZE; i += len) {
            int tw_idx = 0;
            for (int j = 0; j < half; j++) {
                float wr = s_cos_tab[tw_idx];
                float wi = s_sin_tab[tw_idx];
                tw_idx += step;

                int idx1 = i + j;
                int idx2 = idx1 + half;

                float tr = wr * re[idx2] - wi * im[idx2];
                float ti = wr * im[idx2] + wi * re[idx2];

                re[idx2] = re[idx1] - tr;
                im[idx2] = im[idx1] - ti;
                re[idx1] += tr;
                im[idx1] += ti;
            }
        }
    }
}

/**
 * Process one 512-sample PCM frame.
 * Returns true when DSP_FRAMES_PER_WIN (32) frames have been accumulated.
 */
static inline bool dsp_process_frame(const int16_t *pcm)
{
    if (s_frame_count >= DSP_FRAMES_PER_WIN) {
        dsp_reset_window();
    }

    float mean = 0.0f;
    for (int i = 0; i < DSP_FFT_SIZE; i++) {
        mean += (float)pcm[i];
    }
    mean /= (float)DSP_FFT_SIZE;

    for (int i = 0; i < DSP_FFT_SIZE; i++) {
        float ac = (float)pcm[i] - mean;
        s_win_sq_sum += (double)(ac * ac);
        s_fft_re[i] = ac * kHannWindow[i];
        s_fft_im[i] = 0.0f;
    }

    dsp_fft_512(s_fft_re, s_fft_im);
    const float inv_n2 = 1.0f / ((float)DSP_FFT_SIZE * (float)DSP_FFT_SIZE);
    for (int k = 0; k < DSP_NUM_BINS; k++) {
        s_power[k] = (s_fft_re[k] * s_fft_re[k] + s_fft_im[k] * s_fft_im[k]) * inv_n2;
    }

    int coeff_offset = 0;
    for (int m = 0; m < DSP_NUM_MEL_BANDS; m++) {
        uint16_t start_bin = kMelStartBin[m];
        uint16_t num_bins = kMelNumBins[m];
        float energy = 0.0f;
        for (uint16_t j = 0; j < num_bins; j++) {
            energy += kMelCoeffs[coeff_offset + j] * s_power[start_bin + j];
        }
        coeff_offset += (int)num_bins;
        s_mel_frames[s_frame_count][m] = energy;
    }

    s_frame_count++;
    return (s_frame_count >= DSP_FRAMES_PER_WIN);
}

/**
 * Finalize the 24-dim gain-invariant dB-shape feature vector and return window AC RMS.
 * Automatically resets accumulators for the next window.
 */
static inline float dsp_finalize_features(float *out_feat)
{
    float rms = (float)sqrt(s_win_sq_sum / (double)(DSP_FFT_SIZE * DSP_FRAMES_PER_WIN));
    float rms_safe = rms + 1e-6f;
    float gain_sq = (2000.0f / rms_safe) * (2000.0f / rms_safe);

    const float inv_frames = 1.0f / (float)DSP_FRAMES_PER_WIN;
    float mean_mel[DSP_NUM_MEL_BANDS];

    float m_mu = 0.0f;
    for (int m = 0; m < DSP_NUM_MEL_BANDS; m++) {
        float sum_lm = 0.0f;
        for (int f = 0; f < DSP_FRAMES_PER_WIN; f++) {
            sum_lm += logf(s_mel_frames[f][m] * gain_sq + 1e-3f);
        }
        mean_mel[m] = sum_lm * inv_frames;
        m_mu += mean_mel[m];
    }
    m_mu /= (float)DSP_NUM_MEL_BANDS;

    for (int m = 0; m < DSP_NUM_MEL_BANDS; m++) {
        out_feat[m] = mean_mel[m] - m_mu;
    }

    // Coarse band energy % for live Serial diagnostics (<1kHz: bands 0..6, 1-4kHz: 7..16, 4-9.5kHz: 17..23)
    float e_lo = 0.0f, e_mid = 0.0f, e_hi = 0.0f;
    for (int f = 0; f < DSP_FRAMES_PER_WIN; f++) {
        for (int m = 0; m < 7; m++) e_lo += s_mel_frames[f][m];
        for (int m = 7; m < 17; m++) e_mid += s_mel_frames[f][m];
        for (int m = 17; m < DSP_NUM_MEL_BANDS; m++) e_hi += s_mel_frames[f][m];
    }
    float e_tot = e_lo + e_mid + e_hi + 1e-12f;
    s_last_band_pct[0] = 100.0f * e_lo / e_tot;
    s_last_band_pct[1] = 100.0f * e_mid / e_tot;
    s_last_band_pct[2] = 100.0f * e_hi / e_tot;

    dsp_reset_window();
    return rms;
}

#endif // DSP_FEATURES_H
