"""4x oversampled AAC true-peak overshoot repair and 192 kHz stereo mastering checks.

Combines:
- Iterative 4x polyphase oversampled (scipy.signal.resample_poly) 120 ms Hann-window gain-notch
  repair (`tp_fix`) that pulls lossy AAC inter-sample overshoots down to <= -1.05 dBTP while
  keeping integrated loudness within ~0.1 LU of -14.0 LUFS.
- 48 kHz mid/side bass centering (`club_weight`, 98 Hz side high-pass + 24 Hz rumble cut) and
  4x oversampled 192 kHz FFmpeg `alimiter` stereo mastering (`export_master`).
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import wave

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, resample_poly, sosfilt

from .ffmpeg_util import ffmpeg_exe

SR_DEFAULT = 48000


def filt(x: np.ndarray, mode: str, freq, order: int = 2, fs: int = SR_DEFAULT) -> np.ndarray:
    return sosfilt(butter(order, freq, btype=mode, fs=fs, output="sos"), x, axis=0).astype(np.float32)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x), dtype="float64") + 1e-18))


def db(x: float) -> float:
    return float(20.0 * np.log10(max(1e-12, x)))


def amp(d: float) -> float:
    return 10.0 ** (d / 20.0)


def read_wav_stereo(path: str | Path, expected_sr: int | None = None) -> tuple[int, np.ndarray]:
    fs, x = wavfile.read(str(path))
    if expected_sr is not None and fs != expected_sr:
        raise ValueError(f"Expected {expected_sr} Hz WAV, got {fs} Hz")
    if x.ndim == 1:
        x = np.column_stack((x, x))
    if x.shape[1] != 2:
        raise ValueError(f"Expected stereo audio, got shape {x.shape}")
    scale = float(2 ** (8 * x.dtype.itemsize - 1)) if x.dtype.kind == "i" else 1.0
    return int(fs), (x.astype(np.float32) / scale)


def write_wav_pcm16(path: str | Path, x: np.ndarray, sr: int = SR_DEFAULT) -> None:
    if not np.isfinite(x).all():
        raise ValueError("Non-finite audio samples")
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def write_wav_float32(path: str | Path, x: np.ndarray, sr: int = SR_DEFAULT) -> None:
    if not np.isfinite(x).all():
        raise ValueError("Non-finite audio samples")
    wavfile.write(str(path), sr, x.astype(np.float32))


def measure_ebur128(path: str | Path) -> dict:
    """Measure integrated LUFS, EBU R128 true peak (dBTP), LRA (LU), duration, and silence spans."""
    r = subprocess.run(
        [
            ffmpeg_exe(),
            "-hide_banner",
            "-nostdin",
            "-nostats",
            "-xerror",
            "-i",
            str(path),
            "-filter_threads",
            "1",
            "-af",
            "ebur128=peak=true,silencedetect=noise=-57dB:d=0.70",
            "-progress",
            "pipe:1",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    summary = r.stderr.split("Summary:")[-1]

    def pick(pattern: str) -> float:
        hits = re.findall(pattern, summary)
        if not hits:
            raise RuntimeError(f"Could not parse {pattern} from FFmpeg ebur128 output")
        return float(hits[-1])

    times = re.findall(r"out_time_us=(\d+)", r.stdout)
    seconds = round(int(times[-1]) / 1e6, 4) if times else 0.0
    return {
        "lufs": pick(r"I:\s+(-?[\d.]+)\s+LUFS"),
        "dbtp": pick(r"Peak:\s+(-?[\d.]+)\s+dBFS"),
        "lra": pick(r"LRA:\s+([\d.]+)\s+LU"),
        "seconds": seconds,
        "quiet_spans": [float(v) for v in re.findall(r"silence_duration:\s+([\d.]+)", r.stderr)],
    }


def stereo_stats(x: np.ndarray, fs: int = SR_DEFAULT) -> dict:
    mono = x.mean(axis=1)
    channels = np.corrcoef(x[::8].T)
    m = db(rms(mono))
    return {
        "rms_dbfs": round(db(rms(x)), 2),
        "mono_loss_db": round(db(rms(x)) - m, 2),
        "side_correlation": round(float(channels[0, 1]), 4),
        "bass_35_to_85_dbfs": round(db(rms(filt(mono, "bandpass", [35, 85], 4, fs=fs))), 2),
        "peak_dbfs": round(db(float(np.max(np.abs(x)))), 2),
    }


def club_weight(x: np.ndarray, lift_db: float = 1.2, fs: int = SR_DEFAULT) -> np.ndarray:
    """High-pass infrasonic rumble (24 Hz), mono-center sub-bass (98 Hz side HP), and add warm upper harmonics."""
    x = filt(x, "highpass", 24, 2, fs=fs)
    mid = (x[:, 0] + x[:, 1]) * 0.5
    side = (x[:, 0] - x[:, 1]) * 0.5
    side = filt(side, "highpass", 98, 2, fs=fs)
    low = filt(mid, "lowpass", 90, 1, fs=fs)
    soft = np.tanh(low * 3.15) - low * 3.15
    grit = filt(soft, "bandpass", [82, 290], 2, fs=fs) * 0.042
    bass = mid + low * (amp(lift_db) - 1.0) + grit
    return np.column_stack((bass + side, bass - side)).astype(np.float32)


def tp_fix(
    wav_path: str | Path,
    m4a_path: str | Path,
    *,
    target_dbtp: float = -1.05,
    notch_ceiling_db: float = -1.25,
    bitrate: str = "256k",
    notch_ms: float = 150.0,
    tries: int = 8,
) -> dict:
    """Eliminate lossy AAC inter-sample true-peak overshoots using local Hann gain notches.

    Algorithm:
      1. Encode working WAV to AAC (`bitrate`), decode back to PCM, and measure EBU R128 LUFS / dBTP.
      2. If measured AAC true peak <= `target_dbtp`, stop and return exact metrics.
      3. Cluster decoded samples above 80% of threshold, 4x-oversample each cluster via
         `scipy.signal.resample_poly(..., 4, 1)` to locate true inter-sample peaks, and apply a
         smooth Hann gain notch (`notch_ms` wide, default 150 ms = +/-3600 samples at 48 kHz)
         on the source working copy without touching the original WAV master.
    """
    wav_path = Path(wav_path)
    m4a_path = Path(m4a_path)
    sr, x = read_wav_stereo(wav_path)
    thr = 10.0 ** (notch_ceiling_db / 20.0)
    half = max(64, int(round((notch_ms / 1000.0) * sr / 2.0)))
    cluster_gap = max(128, int(round(0.05 * sr)))
    fixed = wav_path.with_suffix(".tpfix.wav")
    dec = wav_path.with_suffix(".tpdec.wav")
    history = []
    total_notches = 0
    ff = ffmpeg_exe()

    try:
        for it in range(tries):
            write_wav_pcm16(fixed, x, sr=sr)
            subprocess.run(
                [ff, "-v", "error", "-y", "-threads", "2", "-i", str(fixed), "-c:a", "aac", "-b:a", bitrate, str(m4a_path)],
                check=True,
            )
            subprocess.run(
                [ff, "-v", "error", "-y", "-threads", "2", "-i", str(m4a_path), "-ar", str(sr), str(dec)],
                check=True,
            )
            _, y = read_wav_stereo(dec, expected_sr=sr)
            qc = measure_ebur128(m4a_path)
            entry = {"iteration": it, "lufs": qc["lufs"], "dbtp": qc["dbtp"], "notches": 0}
            if qc["dbtp"] <= target_dbtp:
                history.append(entry)
                return {
                    "lufs": qc["lufs"],
                    "dbtp": qc["dbtp"],
                    "initial_lufs": history[0]["lufs"],
                    "initial_dbtp": history[0]["dbtp"],
                    "lufs_drift": round(abs(qc["lufs"] - history[0]["lufs"]), 3),
                    "iterations": it + 1,
                    "total_notches": total_notches,
                    "bitrate": bitrate,
                    "sr": sr,
                    "history": history,
                }
            m = np.abs(y).max(axis=1)
            cand = np.where(m > thr * 0.8)[0]
            if len(cand) == 0:
                history.append(entry)
                break
            groups = np.split(cand, np.where(np.diff(cand) > cluster_gap)[0] + 1)
            n_fix = 0
            for g in groups:
                a = max(0, int(g[0]) - 64)
                b = min(len(y), int(g[-1]) + 64)
                seg = np.stack([resample_poly(y[a:b, c], 4, 1) for c in (0, 1)], axis=1)
                pk = float(np.abs(seg).max())
                if pk <= thr:
                    continue
                gain = thr / pk * 0.97
                ctr = (a + b) // 2
                lo = max(0, ctr - half)
                hi = min(len(x), ctr + half)
                if hi - lo < 2:
                    continue
                win = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(hi - lo) / (hi - lo - 1)))[:, None]
                x[lo:hi] *= 1.0 - win * (1.0 - gain)
                n_fix += 1
            entry["notches"] = n_fix
            total_notches += n_fix
            history.append(entry)
            if not n_fix:
                break
    finally:
        for tmp in (fixed, dec):
            if tmp.exists():
                tmp.unlink()

    raise RuntimeError(f"tp_fix could not reach <= {target_dbtp} dBTP within {tries} iterations: {history}")


def export_master(
    x: np.ndarray,
    dst: str | Path,
    *,
    sr: int = SR_DEFAULT,
    target_lufs: float = -14.0,
    ceiling_db: float = -3.35,
) -> dict:
    """4x oversampled (192 kHz) FFmpeg lookahead limiter master to 24-bit 48 kHz WAV."""
    dst = Path(dst)
    temp = dst.with_suffix(".float.wav")
    stage = dst.with_suffix(".partial.wav")
    ff = ffmpeg_exe()
    try:
        write_wav_float32(temp, x, sr=sr)
        meter = measure_ebur128(temp)
        gain = target_lufs - meter["lufs"]
        qc = None
        for _ in range(3):
            af = (
                f"volume={gain:.3f}dB,aresample={sr * 4},"
                f"alimiter=limit={amp(ceiling_db):.5f}:attack=4:release=65:level=false:latency=true,"
                f"aresample={sr}"
            )
            subprocess.run(
                [ff, "-v", "error", "-nostdin", "-y", "-i", str(temp), "-filter_threads", "1", "-af", af, "-c:a", "pcm_s24le", str(stage)],
                check=True,
            )
            qc = measure_ebur128(stage)
            if abs(target_lufs - qc["lufs"]) < 0.2:
                break
            gain += target_lufs - qc["lufs"]
        if qc is None or abs(qc["seconds"] - len(x) / sr) > 0.02 or abs(target_lufs - qc["lufs"]) > 0.4 or qc["dbtp"] > -1.2:
            raise ValueError(f"Master failed QC thresholds: {qc}")
        os.replace(stage, dst)
        _, mastered = read_wav_stereo(dst, expected_sr=sr)
        qc.update(stereo_stats(mastered, fs=sr))
        return qc
    finally:
        for tmp in (temp, stage):
            if tmp.exists():
                tmp.unlink()
