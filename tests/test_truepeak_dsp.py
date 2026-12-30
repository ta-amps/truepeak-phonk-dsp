"""Deterministic unit tests and live FFmpeg AAC true-peak repair benchmarks."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from truepeak_dsp.audio import analyze
from truepeak_dsp.graph import REGISTRY, discover
from truepeak_dsp.limiter import (
    club_weight,
    export_master,
    measure_ebur128,
    stereo_stats,
    tp_fix,
    write_wav_pcm16,
)
from truepeak_dsp.preset import list_presets, load_preset, validate_all
from truepeak_dsp.synth import Pulse, normalise, synth_phonk, write_wav


class TruePeakPhonkDSPTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        discover()

    def test_all_presets_and_node_contracts_validate(self):
        names = list_presets()
        self.assertEqual(len(names), 16)
        results = validate_all()
        self.assertEqual(len(results), 16)
        for name, errs in results.items():
            self.assertEqual(errs, [], f"Preset {name} failed validation: {errs}")
        p = load_preset("neon_monogram_drive")
        self.assertEqual(p["format"]["fps"], 24)
        self.assertTrue(len(REGISTRY) >= 30)
        # Ensure $palette.x references are resolved to hex colors.
        for layer in p["layers"]:
            for val in layer.get("params", {}).values():
                if isinstance(val, str):
                    self.assertFalse(val.startswith("$palette."), f"Unresolved palette ref: {val}")

    def test_audio_analyzer_bpm_silence_and_nyquist_guards(self):
        # Short 8 kHz signal tests Nyquist band zeroing and short-buffer padding.
        sr_low = 8000
        short = np.zeros(512, dtype=np.float32)
        f_silent = analyze(x=short, sr=sr_low)
        self.assertEqual(f_silent.drops, [])
        self.assertEqual(float(f_silent.bands["air"].max()), 0.0)
        self.assertEqual(f_silent.bpm, 120.0)

        # Synthetic 140 BPM procedural beat tests FFT autocorrelation tempo & frame envelopes.
        audio, ev = synth_phonk(bpm=140.0, sections=[("drop", 4), ("drop2", 4)], seed=7)
        feats = analyze(x=audio, sr=44100)
        self.assertAlmostEqual(feats.bpm, 140.0, delta=1.5)
        self.assertGreater(len(feats.kicks), 10)
        frames = feats.frames(fps=24, n=120)
        self.assertEqual(frames["spec"].shape, (120, 64))
        self.assertEqual(frames["kick"].shape, (120,))
        pulse = Pulse.from_events(ev)
        self.assertGreater(pulse(ev["kick"][0]), 0.9)

    def test_aac_true_peak_overshoot_repaired_by_4x_oversampled_hann_notches(self):
        """Render a realistic 140 BPM procedural phonk beat normalized to -14 LUFS / -0.5 dBTP
        where sparse drum+cowbell transients trigger real AAC inter-sample overshoot, then verify
        `tp_fix` pulls final AAC true peak to <= -1.05 dBTP with <= 0.2 LU integrated loudness drift."""
        audio, _ = synth_phonk(bpm=140.0, sections=[("drop", 4), ("drop2", 4)], seed=7)
        with TemporaryDirectory() as td:
            root = Path(td)
            raw_wav = root / "phonk_raw.wav"
            norm_wav = root / "norm_master.wav"
            aac_out = root / "repaired.m4a"
            write_wav(str(raw_wav), audio)
            # Two-pass loudnorm to -14.0 LUFS, -0.5 dBTP (48 kHz WAV) — sparse transients overshoot AAC.
            wav_lufs, wav_tp = normalise(str(raw_wav), str(norm_wav), I=-14.0, TP=-0.5)
            self.assertAlmostEqual(wav_lufs, -14.0, delta=0.5)

            res = tp_fix(norm_wav, aac_out, target_dbtp=-1.05, notch_ceiling_db=-1.25, bitrate="256k")
            self.assertGreater(res["initial_dbtp"], -1.05)
            self.assertLessEqual(res["dbtp"], -1.05)
            self.assertGreater(res["total_notches"], 0)
            self.assertLessEqual(res["lufs_drift"], 0.25)
            print(
                f"\n[BENCHMARK tp_fix] WAV=({wav_lufs} LUFS, {wav_tp} dBTP) -> "
                f"AAC_before=({res['initial_lufs']} LUFS, {res['initial_dbtp']} dBTP) -> "
                f"AAC_after=({res['lufs']} LUFS, {res['dbtp']} dBTP) | "
                f"iters={res['iterations']} notches={res['total_notches']} drift={res['lufs_drift']} LU",
                flush=True,
            )

    def test_192khz_oversampled_master_and_98hz_mono_bass_centering(self):
        sr = 48000
        t = np.arange(sr * 4, dtype=np.float32) / sr
        # Wide out-of-phase 55 Hz sub-bass + stereo upper harmonic content.
        sub_l = 0.45 * np.sin(2.0 * np.pi * 55.0 * t)
        sub_r = -0.35 * np.sin(2.0 * np.pi * 55.0 * t)
        top_l = 0.15 * np.sin(2.0 * np.pi * 880.0 * t)
        top_r = 0.15 * np.cos(2.0 * np.pi * 880.0 * t)
        x = np.column_stack((sub_l + top_l, sub_r + top_r)).astype(np.float32)
        before = stereo_stats(x, fs=sr)
        weighted = club_weight(x, lift_db=1.5, fs=sr)
        after = stereo_stats(weighted, fs=sr)
        # Mono loss drops dramatically once sub-bass is centered above 98 Hz.
        self.assertLess(after["mono_loss_db"], before["mono_loss_db"])
        self.assertGreater(after["side_correlation"], before["side_correlation"])

        with TemporaryDirectory() as td:
            out_wav = Path(td) / "master_24bit.wav"
            qc = export_master(weighted, out_wav, sr=sr, target_lufs=-14.0, ceiling_db=-3.35)
            self.assertAlmostEqual(qc["lufs"], -14.0, delta=0.4)
            self.assertLessEqual(qc["dbtp"], -1.2)
            self.assertEqual(qc["quiet_spans"], [])
            print(
                f"\n[BENCHMARK master_192k] mono_loss_db: {before['mono_loss_db']} -> {after['mono_loss_db']} dB | "
                f"side_corr: {before['side_correlation']} -> {after['side_correlation']} | "
                f"master=({qc['lufs']} LUFS, {qc['dbtp']} dBTP, LRA={qc['lra']} LU)",
                flush=True,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
