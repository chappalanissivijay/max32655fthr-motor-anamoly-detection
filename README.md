# max32655fthr-motor-anamoly-detection

Real-time TinyML motor bearing fault detection on the **Analog Devices / Maxim MAX32655FTHR** (Arm Cortex-M4F @ 100 MHz) using its onboard **digital MEMS microphone** (`MAX9867` audio codec over `I2S0` + `I2C1`, `MAX20303` PMIC LDO1 mic power) and Arduino core, outputting live predictions to the Serial Monitor (`115200` baud) and onboard RGB LED.

## Overview

- **Audio Capture:** 48 kHz, 16-bit mono PCM via `MAX9867` (`DIGMICR`) and `I2S0` ping-pong DMA (`2048`-sample / `42.67 ms` buffers).
- **DSP Features:** 512-point Hann-windowed radix-2 FFT (`93.75 Hz` bin resolution) projected onto **24 Mel bands (`80 Hz – 9.5 kHz`)** matching the onboard Knowles MEMS microphone passband (`50 Hz – 10 kHz`). Every 32-frame window (`0.341 s`) is RMS-normalized to remove microphone gain offsets while preserving dB spectral contrast.
- **TinyML Model:** 3-layer MLP (`24 -> 16 -> 8 -> 1`, 545 parameters) trained in TensorFlow/Keras (`train_model.py`) with `100.0%` held-out chronological test accuracy (`n=333`, `TP=114`, `TN=219`, `FP=0`, `FN=0`) and exported to `model_data.h` (as well as FP32 `4,496 B` and INT8 `3,864 B` `.tflite` models in `artifacts_ml/`).
- **On-Device Footprint:** `31,308` bytes flash (`5%`), `22,254` bytes RAM (`16%`), `~1.35 ms` DSP + inference per `0.341 s` window.

## Project Structure

- `max32655_bearing_detector/` — Arduino sketch (`max32655_bearing_detector.ino`), DSP pipeline (`dsp_features.h`), neural network weights (`model_data.h`), and MAX9867 driver (`max9867_codec.h`, `max9867_codec.cpp`).
- `train_model.py` — End-to-end audio analysis, augmentation, Keras training, TFLite quantization, and C header export.
- `data/` — Labeled 48 kHz motor recordings (`motor with cap off.wav`, `motor with cap on.wav`, `motor with beariing issue.wav`).
- `artifacts_ml/` — Saved `.keras`, `.tflite` (FP32 & INT8), and `metrics.json`.

## Usage

1. Open `max32655_bearing_detector/max32655_bearing_detector.ino` in Arduino IDE with the `MAX32655FTHR` board selected (`maxim:max32655:max32655fthr`).
2. Upload to the board via DAPLink / CMSIS-DAP and open Serial Monitor at **`115200` baud**.
3. Status outputs:
   - **Blue LED (`QUIET / NO MOTOR`):** `RMS < 15.0`
   - **Green LED (`NORMAL MOTOR`):** `RMS >= 15.0` and smoothed `P(fault) < 50%`
   - **Red LED (`BEARING ISSUE`):** `RMS >= 15.0` and smoothed `P(fault) >= 50%`
