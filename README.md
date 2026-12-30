# TruePeak Phonk DSP

Procedural phonk audio synthesis, chunked STFT/FFT-autocorrelation beat analysis, typed-slot YAML preset graphs, and an iterative 4× oversampled Hann-notch limiter that repairs lossy AAC inter-sample true-peak overshoots without shifting integrated loudness.

Verified on **2026-12-29** with Python 3.9, NumPy, SciPy, PyYAML, and FFmpeg (`ebur128`, `loudnorm`, `aac`, `alimiter`).

## Why WAV-only limiting fails AAC delivery

Normalizing a dense percussive mix to **-14.0 LUFS** in PCM WAV does not prevent lossy AAC encoding from exceeding broadcast and streaming true-peak limits (**≤ -1.0 dBTP**). Inter-sample reconstruction peaks after MDCT quantization can jump several decibels above the source WAV ceiling.

`truepeak_dsp.limiter.tp_fix()` encodes a working copy to **256 kbps AAC**, decodes it back to 48 kHz PCM, clusters candidate overshoot regions, applies **4× polyphase oversampling** (`scipy.signal.resample_poly`) to locate exact inter-sample true peaks, and places smooth **150 ms Hann gain notches** (±3,600 samples at 48 kHz) only on offending transients in a working copy while leaving the original master untouched.

## Verified 2026-12-29 benchmark results

Run directly from this repository root:

```sh
python3 -m pip install -r requirements.txt
python3 -m truepeak_dsp validate
python3 -m unittest -v tests/test_truepeak_dsp.py
```

| Verification stage | Measured result (2026-12-29) | Threshold / Decision rule |
| --- | --- | --- |
| YAML preset & typed-slot graph validation | **16 / 16 presets passed** (`0` errors, `32` registered nodes, `$palette.*` refs resolved) | Reject unknown slots, nodes, or params |
| 140 BPM procedural beat analysis (`audio.py`) | Detected **140.0 BPM** (±1.5 BPM), **64-bin** log spectrum + 6 bands (`20–16,000 Hz`), `0` false drops on silence | Pad short signals; zero bands above Nyquist |
| AAC 256 kbps true-peak repair (`tp_fix`) | 48 kHz WAV master **-14.0 LUFS / -5.7 dBTP** → initial AAC **-14.1 LUFS / -0.9 dBTP** → repaired AAC **-14.1 LUFS / -1.3 dBTP** (`3` iterations, `2` Hann notches, **0.0 LU** integrated loudness drift) | Pass when final AAC true peak **≤ -1.05 dBTP** and loudness drift **≤ 0.25 LU** |
| 98 Hz mono-bass centering + 192 kHz 4× limiter (`club_weight` + `export_master`) | Mono collapse loss dropped from **11.29 dB to 4.38 dB** (`6.91 dB` recovery); side correlation improved **-0.872 → -0.2737**; 24-bit 48 kHz master **-14.0 LUFS / -8.9 dBTP** (`0` quiet spans) | Pass within **±0.4 LU** of `-14.0 LUFS` and **≤ -1.2 dBTP** |

## CLI usage

```sh
# Validate all 16 YAML presets and node parameter contracts
python3 -m truepeak_dsp validate

# Synthesize a 14-bar rights-clear procedural stereo phonk beat at 140 BPM
python3 -m truepeak_dsp synth work/beat.wav --bpm 140 --seed 7

# Extract BPM, kick/snare/hat onsets, sections, and drop timestamps
python3 -m truepeak_dsp analyze work/beat.wav

# Repair AAC true-peak overshoots to <= -1.05 dBTP at 256 kbps
python3 -m truepeak_dsp tp-fix work/beat.wav work/beat_safe.m4a --target -1.05 --bitrate 256k

# Apply 24 Hz rumble cut, 98 Hz side high-pass mono bass centering, and 192 kHz 4x limiter
python3 -m truepeak_dsp master work/beat.wav work/beat_master.wav --target -14.0
```

## Module overview

- `truepeak_dsp/audio.py` — Chunked STFT 6-band (`sub`, `bass`, `lowmid`, `mid`, `high`, `air`) + 64-bin log-spectrum analyzer, FFT-autocorrelation tempo estimator (70–200 BPM folded into 90–170 BPM), onset flux detector, section/drop segmenter, and attack/release per-video-frame envelopes.
- `truepeak_dsp/limiter.py` — EBU R128 loudness/true-peak/silence metering (`measure_ebur128`), 4× oversampled 150 ms Hann-notch AAC overshoot repair (`tp_fix`), 98 Hz side high-pass mono sub-bass centering (`club_weight`), and 192 kHz 4× oversampled `alimiter` mastering (`export_master`).
- `truepeak_dsp/synth.py` — Pure NumPy/SciPy procedural phonk drum, 808 drift-bass, cowbell, pad, and wrap-safe stereo convolution reverb synthesizer plus two-pass FFmpeg `loudnorm`.
- `truepeak_dsp/graph.py`, `truepeak_dsp/preset.py`, `truepeak_dsp/nodes/`, `presets/` — 7-slot typed visual/audio node graph (`camera`, `background`, `subject`, `fx`, `typography`, `post`, `transition`) with YAML `extends` deep-merge and `$palette.*` substitution across 16 style presets.

## License

MIT License — see [LICENSE](LICENSE).
