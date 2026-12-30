"""CLI for truepeak-phonk-dsp: preset validation, audio analysis, synthesis, and AAC true-peak repair."""
from __future__ import annotations

import argparse
import json
import sys

from .audio import analyze
from .graph import REGISTRY, discover
from .limiter import club_weight, export_master, measure_ebur128, tp_fix
from .preset import list_presets, validate_all
from .synth import SECTIONS_LOOP, synth_phonk, write_wav


def main(argv=None):
    parser = argparse.ArgumentParser(prog="truepeak_dsp", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("nodes", help="List all registered typed-slot nodes")
    sub.add_parser("presets", help="List all available YAML presets")
    sub.add_parser("validate", help="Validate all YAML presets and node parameter contracts")

    p_an = sub.add_parser("analyze", help="Run chunked STFT / FFT-autocorrelation analysis on a WAV file")
    p_an.add_argument("wav")

    p_sy = sub.add_parser("synth", help="Generate a procedural stereo phonk WAV beat")
    p_sy.add_argument("out")
    p_sy.add_argument("--bpm", type=float, default=140.0)
    p_sy.add_argument("--seed", type=int, default=7)

    p_tp = sub.add_parser("tp-fix", help="Encode WAV to AAC and eliminate true-peak overshoots <= -1.05 dBTP")
    p_tp.add_argument("wav")
    p_tp.add_argument("m4a")
    p_tp.add_argument("--target", type=float, default=-1.05)
    p_tp.add_argument("--bitrate", default="256k")

    p_ms = sub.add_parser("master", help="Apply 98 Hz mono-bass centering and 4x 192 kHz oversampled limiter")
    p_ms.add_argument("wav")
    p_ms.add_argument("out")
    p_ms.add_argument("--target", type=float, default=-14.0)

    args = parser.parse_args(argv)
    discover()

    if args.cmd == "nodes":
        for name, cls in sorted(REGISTRY.items(), key=lambda kv: (kv[1].slot, kv[0])):
            tag = "planned" if cls.planned else "ready"
            print(f"{cls.slot:11s} {name:28s} [{tag:7s}] {cls.backend:8s} {cls.doc}")
    elif args.cmd == "presets":
        for name in list_presets():
            print(name)
    elif args.cmd == "validate":
        results = validate_all()
        bad = [name for name, errs in results.items() if errs]
        for name, errs in sorted(results.items()):
            print(f"{'FAIL' if errs else 'OK  '} {name}", errs or "")
        print(f"Validated {len(results)} presets ({len(results) - len(bad)} passed, {len(bad)} failed)")
        if bad:
            sys.exit(1)
    elif args.cmd == "analyze":
        feats = analyze(args.wav)
        print(json.dumps({
            "sr": feats.sr,
            "duration": round(feats.duration, 4),
            "bpm": feats.bpm,
            "beat0": round(feats.beat0, 4),
            "kicks": len(feats.kicks),
            "snares": len(feats.snares),
            "hats": len(feats.hats),
            "sections": feats.sections,
            "drops": feats.drops,
        }, indent=2))
    elif args.cmd == "synth":
        audio, ev = synth_phonk(bpm=args.bpm, sections=SECTIONS_LOOP, seed=args.seed)
        write_wav(args.out, audio)
        print(json.dumps({"out": args.out, "bpm": ev["bpm"], "bars": ev["bars"], "duration": round(ev["duration"], 3), "kicks": len(ev["kick"])}))
    elif args.cmd == "tp-fix":
        res = tp_fix(args.wav, args.m4a, target_dbtp=args.target, bitrate=args.bitrate)
        print(json.dumps(res, indent=2))
    elif args.cmd == "master":
        from .limiter import read_wav_stereo
        sr, x = read_wav_stereo(args.wav)
        qc = export_master(club_weight(x, fs=sr), args.out, sr=sr, target_lufs=args.target)
        print(json.dumps(qc, indent=2))


if __name__ == "__main__":
    main()
