/*
 * MAX32655FTHR TinyML Motor Bearing Fault Detector
 * ------------------------------------------------
 * Captures 48 kHz 16-bit audio from the onboard digital microphone via
 * MAX9867 codec (I2C1) + I2S0 DMA ping-pong buffering, extracts 48 gain-invariant
 * log-Mel spectral features (24 mean + 24 temporal std over 32 x 512-sample frames),
 * runs a TinyML neural network, and prints live predictions to Serial Monitor.
 *
 * Board: MAX32655FTHR (Arm Cortex-M4F @ 100 MHz)
 * Serial Monitor Baud: 115200
 * Onboard RGB LED:
 *   GREEN = Normal motor
 *   RED   = Bearing issue detected
 *   BLUE  = Quiet / motor off (below RMS threshold)
 */

#include <Arduino.h>
#include <stdint.h>
#include <stdbool.h>

extern "C" {
#include "mxc_device.h"
#include "mxc_sys.h"
#include "mxc_delay.h"
#include "dma.h"
#include "i2s.h"
#include "icc.h"
#include "nvic_table.h"
#include "max20303.h"
}

#include "max9867_codec.h"
#include "model_data.h"
#include "dsp_features.h"

#define AUDIO_I2C_INST        MXC_I2C1       // SCL=P0.16, SDA=P0.17
#define AUDIO_MCLK_HZ         12288000
#define AUDIO_SAMPLE_RATE     DSP_SAMPLE_RATE

// Thresholds (quiet room digital mic noise floor on MAX32655FTHR measured ~5-7 RMS)
#define QUIET_RMS_THRESHOLD   15.0f          // Raise/lower if ambient floor differs near your motor
#define FAULT_PROB_THRESHOLD  0.50f
#define EMA_ALPHA             0.45f          // Temporal smoothing across ~0.34 s windows

// Ping-pong DMA buffers: 4 FFT frames per DMA transfer = 2048 samples (42.67 ms @ 48 kHz)
// Gives >30 ms headroom so 115200 baud Serial.print never causes I2S FIFO overflow
#define DMA_FRAMES_PER_BUF    4
#define DMA_BUF_SAMPLES       (DSP_FFT_SIZE * DMA_FRAMES_PER_BUF)

static int16_t s_dma_buf[2][DMA_BUF_SAMPLES] __attribute__((aligned(4)));
static volatile uint8_t s_dma_done = 0;
static volatile int s_dma_err = 0;
static int s_active_buf = 0;
static int s_dma_ch = 0;

static mxc_i2s_req_t s_i2s_req;
static float s_ema_prob = 0.0f;
static bool s_ema_init = false;
static uint32_t s_window_idx = 0;
static bool s_audio_ready = false;

extern "C" void DMA0_IRQHandler(void)
{
    MXC_DMA_Handler();
}

static void i2s_dma_callback(int handle, int error)
{
    (void)handle;
    s_dma_err = error;
    s_dma_done = 1;
}

static void set_status_led(bool r, bool g, bool b)
{
    // MAX32655FTHR RGB LED is active-low (LED_ON = 0, LED_OFF = 1)
    digitalWrite(LED_RED, r ? LED_ON : LED_OFF);
    digitalWrite(LED_GREEN, g ? LED_ON : LED_OFF);
    digitalWrite(LED_BLUE, b ? LED_ON : LED_OFF);
}

static int init_i2s_mic(void)
{
    int err;

    s_i2s_req.wordSize = MXC_I2S_WSIZE_HALFWORD;
    s_i2s_req.sampleSize = MXC_I2S_SAMPLESIZE_SIXTEEN;
    s_i2s_req.bitsWord = 16;
    s_i2s_req.adjust = MXC_I2S_ADJUST_LEFT;
    s_i2s_req.justify = MXC_I2S_LSB_JUSTIFY;
    s_i2s_req.wsPolarity = MXC_I2S_POL_NORMAL;
    s_i2s_req.channelMode = MXC_I2S_EXTERNAL_SCK_EXTERNAL_WS; // BCLK & LRCLK from MAX9867
    s_i2s_req.stereoMode = MXC_I2S_MONO_RIGHT_CH;             // Onboard digital mic is Right channel
    s_i2s_req.bitOrder = MXC_I2S_LSB_FIRST;
    s_i2s_req.clkdiv = (uint16_t)(MXC_I2S_CalculateClockDiv(AUDIO_SAMPLE_RATE, s_i2s_req.wordSize) + 1);
    s_i2s_req.rawData = NULL;
    s_i2s_req.txData = NULL;
    s_i2s_req.rxData = s_dma_buf[0];
    s_i2s_req.length = sizeof(s_dma_buf[0]);

    err = MXC_I2S_Init(&s_i2s_req);
    if (err != E_NO_ERROR) {
        return err;
    }

    MXC_I2S_RegisterDMACallback(i2s_dma_callback);
    MXC_NVIC_SetVector(DMA0_IRQn, DMA0_IRQHandler);
    NVIC_EnableIRQ(DMA0_IRQn);

    return E_NO_ERROR;
}

static void start_next_dma(int buf_idx)
{
    s_dma_done = 0;
    MXC_DMA_ReleaseChannel(s_dma_ch);
    s_dma_ch = MXC_I2S_RXDMAConfig(s_dma_buf[buf_idx], sizeof(s_dma_buf[buf_idx]));
    if (s_dma_ch < 0) {
        s_dma_ch = 0;
        s_dma_err = -1;
    }
}

void setup()
{
    MXC_ICC_Enable(MXC_ICC0); // Enable instruction cache for fast DSP & ML inference

    Serial.begin(115200);
    delay(300);

    pinMode(LED_RED, OUTPUT);
    pinMode(LED_GREEN, OUTPUT);
    pinMode(LED_BLUE, OUTPUT);
    set_status_led(false, false, true); // Blue during boot

    Serial.println();
    Serial.println("=========================================================");
    Serial.println("  MAX32655FTHR TinyML Motor Bearing Fault Detector");
    Serial.println("  Mic: Onboard Digital MEMS via MAX9867 (48 kHz I2S)");
    Serial.println("=========================================================");

    dsp_init();
    dsp_reset_window();

    // 1. Enable onboard microphone power rail via MAX20303 PMIC (LDO1 1.8V switch)
    int pmic_err = max20303_init(AUDIO_I2C_INST);
    if (pmic_err == E_NO_ERROR) {
        pmic_err = max20303_mic_power(1);
    }
    if (pmic_err != E_NO_ERROR) {
        Serial.print("[WARN] MAX20303 mic_power returned ");
        Serial.println(pmic_err);
    } else {
        Serial.println("[OK] MAX20303 microphone power enabled");
    }
    delay(20);

    // 2. Initialize I2S peripheral
    int i2s_err = init_i2s_mic();
    if (i2s_err != E_NO_ERROR) {
        Serial.print("[ERR] MXC_I2S_Init failed: ");
        Serial.println(i2s_err);
        set_status_led(true, false, false);
        return;
    }

    // 3. Initialize MAX9867 audio codec
    int codec_err = max9867_codec_init(AUDIO_I2C_INST, AUDIO_MCLK_HZ, AUDIO_SAMPLE_RATE);
    if (codec_err != E_NO_ERROR) {
        Serial.print("[ERR] MAX9867 init failed: ");
        Serial.println(codec_err);
        set_status_led(true, false, false);
        return;
    }
    Serial.println("[OK] MAX9867 codec & I2S RX initialized @ 48 kHz");
    Serial.println("Listening... (updates every ~0.34 s)");
    Serial.println();

    s_audio_ready = true;
    s_active_buf = 0;
    start_next_dma(s_active_buf);
}

void loop()
{
    if (!s_audio_ready) {
        delay(500);
        return;
    }

    // Wait for current 2048-sample DMA buffer to complete (42.67 ms @ 48 kHz)
    uint32_t t0 = millis();
    while (!s_dma_done) {
        if ((millis() - t0) > 250UL) {
            Serial.println("[WARN] I2S DMA timeout - restarting RX DMA");
            start_next_dma(s_active_buf);
            t0 = millis();
        }
    }

    int finished_buf = s_active_buf;
    s_active_buf = 1 - s_active_buf;
    // Immediately start capturing next 42.67 ms buffer while CPU runs DSP & Serial
    start_next_dma(s_active_buf);

    for (int f = 0; f < DMA_FRAMES_PER_BUF; f++) {
        if (dsp_process_frame(&s_dma_buf[finished_buf][f * DSP_FFT_SIZE])) {
            float feat[MODEL_INPUT_DIM];
            uint32_t t_inf0 = micros();
            float rms = dsp_finalize_features(feat);
            float p_raw = tinyml_predict(feat);
            uint32_t inf_us = micros() - t_inf0;

            s_window_idx++;

            const char *label;
            if (rms < QUIET_RMS_THRESHOLD) {
                label = "QUIET / NO MOTOR";
                // Decay EMA toward 0 when no motor is running
                s_ema_prob = s_ema_init ? (0.5f * s_ema_prob) : 0.0f;
                set_status_led(false, false, true); // Blue
            } else {
                if (!s_ema_init) {
                    s_ema_prob = p_raw;
                    s_ema_init = true;
                } else {
                    s_ema_prob = EMA_ALPHA * p_raw + (1.0f - EMA_ALPHA) * s_ema_prob;
                }
                if (s_ema_prob >= FAULT_PROB_THRESHOLD) {
                    label = "BEARING ISSUE";
                    set_status_led(true, false, false); // Red
                } else {
                    label = "NORMAL MOTOR";
                    set_status_led(false, true, false); // Green
                }
            }

            Serial.print("#");
            Serial.print(s_window_idx);
            Serial.print(" | ");
            Serial.print(label);
            Serial.print(" | P(fault)=");
            Serial.print(s_ema_prob * 100.0f, 1);
            Serial.print("% (raw=");
            Serial.print(p_raw * 100.0f, 1);
            Serial.print("%) | RMS=");
            Serial.print(rms, 1);
            Serial.print(" | L/M/H=");
            Serial.print(s_last_band_pct[0], 0);
            Serial.print("/");
            Serial.print(s_last_band_pct[1], 0);
            Serial.print("/");
            Serial.print(s_last_band_pct[2], 0);
            Serial.print("% | ");
            Serial.print(inf_us);
            Serial.println(" us");
        }
    }
}
