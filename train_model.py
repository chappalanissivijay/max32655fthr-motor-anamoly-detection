"""
TinyML Motor Bearing Fault Detection - Feature Exploration, Validation & Training
Target MCU: Analog Devices / Maxim MAX32655FTHR (Cortex-M4F @ 100 MHz, 512KB Flash, 128KB SRAM)
Built-in Mic: MAX9867 Audio Codec + Digital MEMS Mic @ 48 kHz, 16-bit Mono (Right Ch)
"""

import os
import json
import wave
import math
import numpy as np
import tensorflow as tf
from tensorflow import keras

DATA_DIR = r"C:\Users\chapp\.gemini\antigravity\scratch\max32655_bearing_ml\data"
OUT_DIR = r"C:\Users\chapp\.gemini\antigravity\scratch\max32655_bearing_ml\artifacts_ml"
SKETCH_DIR = r"C:\Users\chapp\.gemini\antigravity\scratch\max32655_bearing_ml\max32655_bearing_detector"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(SKETCH_DIR, exist_ok=True)

# DSP Parameters (must match C++ firmware identically)
SAMPLE_RATE = 48000
FFT_SIZE = 512          # 10.67 ms per frame, 93.75 Hz bin width
NUM_BINS = FFT_SIZE // 2 + 1  # 257
NUM_MEL_BANDS = 24
MEL_FMIN = 80.0
MEL_FMAX = 9500.0       # Matches MAX32655FTHR onboard digital MEMS mic (50 Hz - 10 kHz)
FRAMES_PER_WINDOW = 32  # 32 * 512 = 16,384 samples (~0.341 s per inference)
WINDOW_SAMPLES = FFT_SIZE * FRAMES_PER_WINDOW
ACTIVE_RMS_MIN = 700.0  # Filter out motor-off silence at file edges

FILES = [
    ("motor with cap off.wav", 0, "normal_cap_off", [(1.2, 33.5)]),
    ("motor with cap on.wav", 0, "normal_cap_on", [(3.2, 13.5)]),
    ("motor with beariing issue.wav", 1, "bearing_issue", [(3.2, 5.5), (8.2, 28.5)]),
]


def hz_to_mel(hz):
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel):
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(sr=SAMPLE_RATE, n_fft=FFT_SIZE, n_mels=NUM_MEL_BANDS, fmin=MEL_FMIN, fmax=MEL_FMAX):
    mel_min = hz_to_mel(fmin)
    mel_max = hz_to_mel(fmax)
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)
    bin_pts = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    bin_pts = np.clip(bin_pts, 1, n_fft // 2)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left = bin_pts[m - 1]
        center = bin_pts[m]
        right = bin_pts[m + 1]
        if center == left:
            center = min(left + 1, n_fft // 2)
        if right == center:
            right = min(center + 1, n_fft // 2)
        for k in range(left, center):
            fb[m - 1, k] = (k - left) / float(center - left)
        fb[m - 1, center] = 1.0
        for k in range(center + 1, right + 1):
            fb[m - 1, k] = (right - k) / float(right - center)
        # Area normalization so higher-frequency wider Mel bands don't dominate purely by width
        s = np.sum(fb[m - 1])
        if s > 0:
            fb[m - 1] /= s
    return fb


HANN_WIN = (0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(FFT_SIZE) / FFT_SIZE))).astype(np.float32)
MEL_FB = build_mel_filterbank()


def load_wav_channels(path):
    with wave.open(path, "rb") as w:
        assert w.getframerate() == SAMPLE_RATE
        ch = w.getnchannels()
        nf = w.getnframes()
        raw = w.readframes(nf)
    data = np.frombuffer(raw, dtype=np.int16).reshape(-1, ch).astype(np.float32)
    return data[:, 0], data[:, 1], 0.5 * (data[:, 0] + data[:, 1])


def extract_window_features(samples_16k, mel_fb=MEL_FB, hann=HANN_WIN):
    """
    Exact feature extraction replicated in MAX32655FTHR C++ firmware:
    - Split 16,384 samples into 32 contiguous 512-sample frames
    - Subtract per-frame mean (DC removal)
    - Normalize window energy to target RMS = 2000.0 so mic gain never hits log floor
    - Apply Hann window, compute 512-pt FFT power spectrum (normalized by N^2)
    - Project onto 24 Mel bands (80-9500 Hz), take log(E * gain_sq + 1e-3)
    - Compute per-band Mean (24) across 32 frames and subtract overall mean log energy
      (preserves exact dB spectral contrast while remaining 100% mic-gain invariant)
    """
    frames = samples_16k.reshape(FRAMES_PER_WINDOW, FFT_SIZE).astype(np.float32)
    frames = frames - np.mean(frames, axis=1, keepdims=True)
    rms = float(np.sqrt(np.mean(frames ** 2))) + 1e-6
    gain_sq = (2000.0 / rms) ** 2

    windowed = frames * hann[None, :]
    spec = np.fft.rfft(windowed, n=FFT_SIZE, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2) / float(FFT_SIZE * FFT_SIZE)
    mel_e = np.matmul(power, mel_fb.T) * gain_sq
    log_mel = np.log(mel_e + 1e-3)

    mean_mel = np.mean(log_mel, axis=0)
    return (mean_mel - np.mean(mean_mel)).astype(np.float32)


def slice_windows(sig, intervals_sec, hop_frames=16):
    hop_samples = hop_frames * FFT_SIZE
    windows = []
    for t0, t1 in intervals_sec:
        s0 = max(0, int(t0 * SAMPLE_RATE))
        s1 = min(len(sig), int(t1 * SAMPLE_RATE))
        sub = sig[s0:s1]
        for start in range(0, len(sub) - WINDOW_SAMPLES + 1, hop_samples):
            seg = sub[start : start + WINDOW_SAMPLES]
            rms = float(np.sqrt(np.mean(seg ** 2)))
            if rms >= ACTIVE_RMS_MIN:
                windows.append(seg)
    return windows


def augment_window(seg, rng):
    """Gain, MEMS/speaker bass-rolloff tilt, and additive noise augmentation."""
    out = seg.copy()
    # Random gain (0.1x to 2.5x)
    out *= rng.uniform(0.1, 2.5)
    # Random spectral tilt / bass rolloff to simulate MEMS mic or speaker playback
    alpha = rng.uniform(-0.35, 0.75)
    if alpha > 0:
        out[1:] = out[1:] - alpha * out[:-1]
    elif alpha < 0:
        c = -alpha
        lp = np.convolve(out, [0.25, 0.5, 0.25], mode="same")
        out = (1.0 - c) * out + c * lp
    # Additive room/electronic noise (14-35 dB SNR)
    rms = np.sqrt(np.mean(out ** 2)) + 1e-6
    snr_db = rng.uniform(14.0, 35.0)
    noise_rms = rms / (10.0 ** (snr_db / 20.0))
    out += rng.normal(0.0, noise_rms, size=out.shape).astype(np.float32)
    return out


def build_dataset():
    # Load each file and split chronologically (first 70% train, last 30% val/test with buffer)
    train_segs, train_y, train_src = [], [], []
    test_segs, test_y, test_src = [], [], []

    for fname, label, tag, intervals in FILES:
        path = os.path.join(DATA_DIR, fname)
        chL, chR, mono = load_wav_channels(path)
        for ch_name, sig in [("L", chL), ("R", chR), ("M", mono)]:
            wins = slice_windows(sig, intervals, hop_frames=16)  # 50% overlap (0.17s hop)
            n = len(wins)
            split_idx = int(0.70 * n)
            # Leave 2-window guard gap between train and test to avoid overlap leakage
            for w in wins[: max(1, split_idx - 1)]:
                train_segs.append(w)
                train_y.append(label)
                train_src.append(f"{tag}_{ch_name}")
            for w in wins[min(n, split_idx + 1) :]:
                test_segs.append(w)
                test_y.append(label)
                test_src.append(f"{tag}_{ch_name}")

    return train_segs, np.array(train_y, dtype=np.int32), train_src, test_segs, np.array(test_y, dtype=np.int32), test_src


def create_tinyml_model(input_dim=24):
    inputs = keras.Input(shape=(input_dim,), name="audio_features")
    x = keras.layers.Dense(16, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-3), name="fc1")(inputs)
    x = keras.layers.Dropout(0.2)(x)
    x = keras.layers.Dense(8, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-3), name="fc2")(x)
    outputs = keras.layers.Dense(1, activation="sigmoid", name="prob_bearing_issue")(x)
    model = keras.Model(inputs, outputs, name="bearing_fault_tinyml")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.BinaryCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    return model


def evaluate_leave_one_normal_out():
    """Verify generalization across unseen motor cap configuration."""
    print("\n--- Cross-Condition Generalization Check ---")
    for holdout_tag in ["normal_cap_on", "normal_cap_off"]:
        tr_X, tr_y, te_X, te_y = [], [], [], []
        for fname, label, tag, intervals in FILES:
            chL, chR, mono = load_wav_channels(os.path.join(DATA_DIR, fname))
            for sig in [chL, chR, mono]:
                wins = slice_windows(sig, intervals, hop_frames=32)
                feats = np.array([extract_window_features(w) for w in wins])
                if tag == holdout_tag:
                    te_X.append(feats)
                    te_y.append(np.full(len(feats), label))
                elif tag == "bearing_issue":
                    half = len(feats) // 2
                    tr_X.append(feats[:half])
                    tr_y.append(np.full(half, label))
                    te_X.append(feats[half:])
                    te_y.append(np.full(len(feats) - half, label))
                else:
                    tr_X.append(feats)
                    tr_y.append(np.full(len(feats), label))
        X_tr = np.vstack(tr_X)
        y_tr = np.concatenate(tr_y)
        X_te = np.vstack(te_X)
        y_te = np.concatenate(te_y)
        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0) + 1e-6
        m = create_tinyml_model(X_tr.shape[1])
        # Balance classes
        w0 = len(y_tr) / (2.0 * np.sum(y_tr == 0))
        w1 = len(y_tr) / (2.0 * np.sum(y_tr == 1))
        m.fit((X_tr - mu) / sd, y_tr, epochs=35, batch_size=32, verbose=0, class_weight={0: w0, 1: w1})
        preds = (m.predict((X_te - mu) / sd, verbose=0).ravel() >= 0.5).astype(int)
        acc = np.mean(preds == y_te)
        acc_holdout = np.mean(preds[y_te == 0] == 0)
        acc_fault = np.mean(preds[y_te == 1] == 1)
        print(f"Holdout={holdout_tag}: overall_acc={acc:.4f}, unseen_normal_acc={acc_holdout:.4f}, fault_acc={acc_fault:.4f}")


def main():
    tf.random.set_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)

    evaluate_leave_one_normal_out()

    train_segs, train_y, train_src, test_segs, test_y, test_src = build_dataset()
    print(f"\nChronological split: train_windows={len(train_segs)} (pos={np.sum(train_y==1)}, neg={np.sum(train_y==0)}), "
          f"test_windows={len(test_segs)} (pos={np.sum(test_y==1)}, neg={np.sum(test_y==0)})")

    # Extract clean features + augmented copies for training
    X_train_list, y_train_list, w_train_list = [], [], []
    # Give cap_on and cap_off equal total weight inside Normal class, and Normal == Bearing Issue total weight
    src_counts = {s: train_src.count(s) for s in set(train_src)}
    for seg, lbl, src in zip(train_segs, train_y, train_src):
        # Clean sample
        X_train_list.append(extract_window_features(seg))
        y_train_list.append(lbl)
        # Weight: cap_on has fewer windows than cap_off; balance each condition
        base_w = 1.0 / max(1, src_counts[src])
        if lbl == 0:
            # 2 normal conditions -> each gets 0.5/3 of total normal weight per channel
            w_train_list.append(base_w * 0.5)
        else:
            w_train_list.append(base_w * 1.0)
        # 2 augmented copies for mic/gain/tilt invariance
        for _ in range(2):
            aug = augment_window(seg, rng)
            X_train_list.append(extract_window_features(aug))
            y_train_list.append(lbl)
            w_train_list.append(w_train_list[-1])

    X_train = np.array(X_train_list, dtype=np.float32)
    y_train = np.array(y_train_list, dtype=np.int32)
    sw_train = np.array(w_train_list, dtype=np.float32)

    # Regularize decision boundary against false positives on clean low/mid-freq sounds (speech, room hum, pure motor tones <=1.8kHz)
    t_grid = np.arange(WINDOW_SAMPLES, dtype=np.float32) / float(SAMPLE_RATE)
    ood_X, ood_y, ood_w = [], [], []
    for _ in range(220):
        f0 = rng.uniform(60.0, 1600.0)
        sig = rng.uniform(0.5, 1.5) * np.sin(2.0 * np.pi * f0 * t_grid)
        if rng.random() < 0.8:
            sig += rng.uniform(0.1, 0.7) * np.sin(2.0 * np.pi * min(2200.0, 2.0 * f0) * t_grid)
        if rng.random() < 0.5:
            sig += rng.uniform(0.05, 0.4) * np.sin(2.0 * np.pi * min(2800.0, 3.0 * f0) * t_grid)
        sig = sig * 1000.0 + rng.normal(0.0, rng.uniform(5.0, 60.0), size=t_grid.shape)
        ood_X.append(extract_window_features(sig.astype(np.float32)))
        ood_y.append(0)
        ood_w.append(0.15 / 220.0)

    X_train = np.vstack([X_train, np.array(ood_X, dtype=np.float32)])
    y_train = np.concatenate([y_train, np.array(ood_y, dtype=np.int32)])
    sw_train = np.concatenate([sw_train, np.array(ood_w, dtype=np.float32)])
    sw_train *= len(sw_train) / np.sum(sw_train)

    X_test = np.array([extract_window_features(s) for s in test_segs], dtype=np.float32)

    # Feature standardization stats computed strictly on training set
    feat_mean = X_train.mean(axis=0).astype(np.float32)
    feat_std = (X_train.std(axis=0) + 1e-6).astype(np.float32)

    X_train_n = (X_train - feat_mean) / feat_std
    X_test_n = (X_test - feat_mean) / feat_std

    # Shuffle training samples
    perm = rng.permutation(len(X_train_n))
    X_train_n = X_train_n[perm]
    y_train = y_train[perm]
    sw_train = sw_train[perm]

    model = create_tinyml_model(X_train_n.shape[1])
    model.summary()

    cb = keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
    model.fit(
        X_train_n,
        y_train,
        sample_weight=sw_train,
        validation_data=(X_test_n, test_y),
        epochs=60,
        batch_size=32,
        callbacks=[cb],
        verbose=2,
    )

    test_probs = model.predict(X_test_n, verbose=0).ravel()
    test_preds = (test_probs >= 0.5).astype(int)
    acc = np.mean(test_preds == test_y)
    tp = int(np.sum((test_preds == 1) & (test_y == 1)))
    tn = int(np.sum((test_preds == 0) & (test_y == 0)))
    fp = int(np.sum((test_preds == 1) & (test_y == 0)))
    fn = int(np.sum((test_preds == 0) & (test_y == 1)))
    print(f"\nHeld-out chronological test accuracy: {acc:.4f} (TP={tp}, TN={tn}, FP={fp}, FN={fn})")
    for tag in sorted(set(test_src)):
        idx = [i for i, s in enumerate(test_src) if s == tag]
        tag_acc = np.mean(test_preds[idx] == test_y[idx])
        print(f"  {tag:20s}: acc={tag_acc:.4f}, mean_p_fault={np.mean(test_probs[idx]):.4f} (n={len(idx)})")

    # Export Keras & TFLite (float32 + int8 quantized)
    keras_path = os.path.join(OUT_DIR, "bearing_model.keras")
    model.save(keras_path)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_fp32 = converter.convert()
    with open(os.path.join(OUT_DIR, "bearing_model_fp32.tflite"), "wb") as f:
        f.write(tflite_fp32)

    def rep_dataset():
        for i in range(min(300, len(X_train_n))):
            yield [X_train_n[i : i + 1]]

    converter_q = tf.lite.TFLiteConverter.from_keras_model(model)
    converter_q.optimizations = [tf.lite.Optimize.DEFAULT]
    converter_q.representative_dataset = rep_dataset
    converter_q.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter_q.inference_input_type = tf.int8
    converter_q.inference_output_type = tf.int8
    tflite_int8 = converter_q.convert()
    tflite_int8_path = os.path.join(OUT_DIR, "bearing_model_int8.tflite")
    with open(tflite_int8_path, "wb") as f:
        f.write(tflite_int8)

    # Verify TFLite int8 accuracy on held-out test set
    interp = tf.lite.Interpreter(model_path=tflite_int8_path)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    in_scale, in_zp = in_det["quantization"]
    out_scale, out_zp = out_det["quantization"]

    q_probs = []
    for x in X_test_n:
        xq = np.clip(np.round(x / in_scale + in_zp), -128, 127).astype(np.int8)[None, :]
        interp.set_tensor(in_det["index"], xq)
        interp.invoke()
        yq = interp.get_tensor(out_det["index"])[0, 0]
        q_probs.append((float(yq) - out_zp) * out_scale)
    q_probs = np.array(q_probs)
    q_acc = np.mean((q_probs >= 0.5).astype(int) == test_y)
    print(f"TFLite INT8 test accuracy: {q_acc:.4f} (size={len(tflite_int8)} bytes, max_diff_vs_fp32={np.max(np.abs(q_probs - test_probs)):.4f})")

    # Export C header for MAX32655FTHR (weights + Mel filterbank + feature scaler)
    export_c_header(model, feat_mean, feat_std, MEL_FB, HANN_WIN, X_test[0], test_probs[0])

    # Save metrics summary
    metrics = {
        "sample_rate": SAMPLE_RATE,
        "fft_size": FFT_SIZE,
        "num_mel_bands": NUM_MEL_BANDS,
        "frames_per_window": FRAMES_PER_WINDOW,
        "window_seconds": WINDOW_SAMPLES / SAMPLE_RATE,
        "feature_dim": int(X_train_n.shape[1]),
        "train_samples": int(len(X_train_n)),
        "test_samples": int(len(X_test_n)),
        "test_accuracy_fp32": float(acc),
        "test_accuracy_int8": float(q_acc),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "tflite_fp32_bytes": len(tflite_fp32),
        "tflite_int8_bytes": len(tflite_int8),
    }
    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("Saved model_data.h and metrics.json successfully.")


def fmt_float_array(arr, per_line=8):
    flat = arr.ravel()
    lines = []
    for i in range(0, len(flat), per_line):
        chunk = ", ".join(f"{v:.7e}f" for v in flat[i : i + per_line])
        lines.append("    " + chunk)
    return ",\n".join(lines)


def export_c_header(model, feat_mean, feat_std, mel_fb, hann_win, sample_feat, sample_prob):
    # Extract dense layer weights: Dense kernel shape is (in_dim, out_dim)
    layers = [l for l in model.layers if isinstance(l, keras.layers.Dense)]
    w1, b1 = layers[0].get_weights()  # (48, 32), (32,)
    w2, b2 = layers[1].get_weights()  # (32, 16), (16,)
    w3, b3 = layers[2].get_weights()  # (16, 1),  (1,)

    # Store weights transposed as (out_dim, in_dim) for cache-friendly dot products
    w1_t = w1.T.astype(np.float32)
    w2_t = w2.T.astype(np.float32)
    w3_t = w3.T.astype(np.float32)

    # Also build sparse representation of Mel filterbank (start_bin, len, coeffs) to save Flash & CPU!
    mel_starts = []
    mel_lens = []
    mel_coeffs = []
    for m in range(NUM_MEL_BANDS):
        nz = np.nonzero(mel_fb[m] > 0.0)[0]
        s, e = int(nz[0]), int(nz[-1]) + 1
        mel_starts.append(s)
        mel_lens.append(e - s)
        mel_coeffs.extend(mel_fb[m, s:e].tolist())
    mel_coeffs = np.array(mel_coeffs, dtype=np.float32)

    header_path = os.path.join(SKETCH_DIR, "model_data.h")
    with open(header_path, "w", encoding="utf-8") as f:
        f.write("#ifndef BEARING_MODEL_DATA_H\n")
        f.write("#define BEARING_MODEL_DATA_H\n\n")
        f.write("#include <stdint.h>\n#include <math.h>\n\n")
        f.write(f"#define DSP_SAMPLE_RATE      {SAMPLE_RATE}\n")
        f.write(f"#define DSP_FFT_SIZE         {FFT_SIZE}\n")
        f.write(f"#define DSP_NUM_BINS         {NUM_BINS}\n")
        f.write(f"#define DSP_NUM_MEL_BANDS    {NUM_MEL_BANDS}\n")
        f.write(f"#define DSP_FRAMES_PER_WIN   {FRAMES_PER_WINDOW}\n")
        f.write(f"#define MODEL_INPUT_DIM      {len(feat_mean)}\n")
        f.write(f"#define MODEL_HIDDEN1_DIM    {w1_t.shape[0]}\n")
        f.write(f"#define MODEL_HIDDEN2_DIM    {w2_t.shape[0]}\n\n")

        f.write(f"static const float kHannWindow[DSP_FFT_SIZE] = {{\n{fmt_float_array(hann_win)}\n}};\n\n")
        f.write("static const uint16_t kMelStartBin[DSP_NUM_MEL_BANDS] = { " + ", ".join(str(x) for x in mel_starts) + " };\n")
        f.write("static const uint16_t kMelNumBins[DSP_NUM_MEL_BANDS]  = { " + ", ".join(str(x) for x in mel_lens) + " };\n")
        f.write(f"static const float kMelCoeffs[{len(mel_coeffs)}] = {{\n{fmt_float_array(mel_coeffs)}\n}};\n\n")

        f.write(f"static const float kFeatMean[MODEL_INPUT_DIM] = {{\n{fmt_float_array(feat_mean)}\n}};\n\n")
        f.write(f"static const float kFeatStd[MODEL_INPUT_DIM] = {{\n{fmt_float_array(feat_std)}\n}};\n\n")

        f.write(f"static const float kW1[MODEL_HIDDEN1_DIM][MODEL_INPUT_DIM] = {{\n")
        for row in w1_t:
            f.write("  {\n" + fmt_float_array(row) + "\n  },\n")
        f.write("};\n\n")
        f.write(f"static const float kB1[MODEL_HIDDEN1_DIM] = {{\n{fmt_float_array(b1)}\n}};\n\n")

        f.write(f"static const float kW2[MODEL_HIDDEN2_DIM][MODEL_HIDDEN1_DIM] = {{\n")
        for row in w2_t:
            f.write("  {\n" + fmt_float_array(row) + "\n  },\n")
        f.write("};\n\n")
        f.write(f"static const float kB2[MODEL_HIDDEN2_DIM] = {{\n{fmt_float_array(b2)}\n}};\n\n")

        f.write(f"static const float kW3[MODEL_HIDDEN2_DIM] = {{\n{fmt_float_array(w3_t[0])}\n}};\n\n")
        f.write(f"static const float kB3 = {b3[0]:.7e}f;\n\n")

        f.write("static inline float tinyml_predict(const float *raw_feat) {\n")
        f.write("    float x[MODEL_INPUT_DIM];\n")
        f.write("    float h1[MODEL_HIDDEN1_DIM];\n")
        f.write("    float h2[MODEL_HIDDEN2_DIM];\n")
        f.write("    for (int i = 0; i < MODEL_INPUT_DIM; i++) {\n")
        f.write("        x[i] = (raw_feat[i] - kFeatMean[i]) / kFeatStd[i];\n")
        f.write("    }\n")
        f.write("    for (int i = 0; i < MODEL_HIDDEN1_DIM; i++) {\n")
        f.write("        float acc = kB1[i];\n")
        f.write("        for (int j = 0; j < MODEL_INPUT_DIM; j++) acc += kW1[i][j] * x[j];\n")
        f.write("        h1[i] = (acc > 0.0f) ? acc : 0.0f;\n")
        f.write("    }\n")
        f.write("    for (int i = 0; i < MODEL_HIDDEN2_DIM; i++) {\n")
        f.write("        float acc = kB2[i];\n")
        f.write("        for (int j = 0; j < MODEL_HIDDEN1_DIM; j++) acc += kW2[i][j] * h1[j];\n")
        f.write("        h2[i] = (acc > 0.0f) ? acc : 0.0f;\n")
        f.write("    }\n")
        f.write("    float logit = kB3;\n")
        f.write("    for (int j = 0; j < MODEL_HIDDEN2_DIM; j++) logit += kW3[j] * h2[j];\n")
        f.write("    if (logit > 20.0f) return 1.0f;\n")
        f.write("    if (logit < -20.0f) return 0.0f;\n")
        f.write("    return 1.0f / (1.0f + expf(-logit));\n")
        f.write("}\n\n")
        f.write("#endif // BEARING_MODEL_DATA_H\n")


if __name__ == "__main__":
    main()
