"""Procedural phonk-style beat (cowbell, 808, drift bass, hats, clap, dark pad). Pure numpy/scipy, no samples, no
third-party audio, so it is rights-clear. Supports both procedural generation and user-supplied local WAV files via Pulse.from_wav().

synth_phonk(bpm, sections, seed) -> (stereo float32 [N,2], events{kick,snare,cowbell,beat_s})
All events are mixed with wrap-around so a section list used as a loop is sample-seamless.
Also: Pulse (bass envelope for visuals) built from the kick events or from any wav.
"""
import numpy as np, subprocess, json, os, re, wave
from .ffmpeg_util import ffmpeg_exe
from scipy.signal import butter, sosfilt, fftconvolve

SR = 44100

def _lp(x, hz, order=2): return sosfilt(butter(order, hz, "low", fs=SR, output="sos"), x)
def _hp(x, hz, order=2): return sosfilt(butter(order, hz, "high", fs=SR, output="sos"), x)
def _bp(x, lo, hi, order=2): return sosfilt(butter(order, [lo, hi], "band", fs=SR, output="sos"), x)

def _add(buf, start, sig, gain=1.0, pan=0.0):
    """wrap-around add of mono sig into stereo buf at sample `start`."""
    n = len(buf); L = len(sig)
    idx = (start + np.arange(L)) % n
    gl, gr = gain * (1 - max(0, pan)), gain * (1 + min(0, pan))
    np.add.at(buf[:, 0], idx, sig * gl); np.add.at(buf[:, 1], idx, sig * gr)

def kick(rng):
    t = np.arange(int(0.45 * SR)) / SR
    f = 42 + 110 * np.exp(-t * 28)
    ph = 2 * np.pi * np.cumsum(f) / SR
    body = np.sin(ph) * np.exp(-t * 7.5)
    click = _hp(rng.standard_normal(len(t)), 2500) * np.exp(-t * 180) * 0.25
    return np.tanh((body + click) * 1.6)

def clap(rng):
    t = np.arange(int(0.35 * SR)) / SR
    n = _bp(rng.standard_normal(len(t)), 900, 6500)
    env = sum(np.exp(-np.clip(t - d, 0, None) * 90) * (t >= d) for d in (0, 0.011, 0.022)) * 0.5
    env = env + np.exp(-t * 14) * 0.55
    return np.tanh(n * env * 2.0)

def hat(rng, open_=False):
    t = np.arange(int((0.28 if open_ else 0.06) * SR)) / SR
    return _hp(rng.standard_normal(len(t)), 7500) * np.exp(-t * (14 if open_ else 70)) * 0.6

def cowbell(freq_scale=1.0, dur=0.22):
    t = np.arange(int(dur * SR)) / SR
    f1, f2 = 540 * freq_scale, 800 * freq_scale
    sq = lambda f: np.sign(np.sin(2 * np.pi * f * t))
    s = _bp(0.5 * sq(f1) + 0.5 * sq(f2), 450 * freq_scale, 3200 * freq_scale)
    return s * (np.exp(-t * 22) * 0.7 + np.exp(-t * 6) * 0.3)

def bass808(freq, f_end, dur):
    t = np.arange(int(dur * SR)) / SR
    f = f_end + (freq - f_end) * np.exp(-t * 9)
    ph = 2 * np.pi * np.cumsum(f) / SR
    env = np.minimum(t / 0.004, 1) * np.exp(-t * 1.6) * np.clip((dur - t) / 0.05, 0, 1)
    s = np.sin(ph) + 0.28 * np.sin(2 * ph)
    return np.tanh(s * env * 2.6)           # drift-bass saturation

def pad(freqs, dur, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * SR)) / SR
    out = np.zeros_like(t)
    for f in freqs:
        for det in (-0.012, 0.0, 0.012):
            ph = rng.uniform(0, 6.28)
            out += 2 * ((f * (1 + det) * t + ph / 6.28) % 1) - 1
    out = _lp(out, 900) / (len(freqs) * 3)
    env = np.minimum(t / 0.9, 1) * np.clip((dur - t) / 0.9, 0, 1)
    return out * env

def reverb(x, rng, secs=1.6, wet=0.22):
    n = int(secs * SR); t = np.arange(n) / SR
    ir = rng.standard_normal((n, 2)) * np.exp(-t * 3.2)[:, None]
    ir = np.stack([_lp(ir[:, 0], 5000), _lp(ir[:, 1], 5000)], 1)
    out = np.zeros_like(x)
    for c in (0, 1):
        r = fftconvolve(np.concatenate([x[:, c], x[:, c]]), ir[:, c])[:2 * len(x)]
        out[:, c] = r[len(x):2 * len(x)] * 0.02          # wrap-safe tail
    return x + wet * out

def midi(n): return 440.0 * 2 ** ((n - 69) / 12)

# F minor drift: root F1(29). riff offsets over 16 steps (None = rest)
RIFF = [0, None, 0, None, 3, None, 0, 5, None, 3, None, 0, -2, None, 0, None]
BASS_PAT = {0: 0, 6: 0, 10: -2, 14: 3}               # step -> semitone from root, slide to next
CHORDS = [[53, 56, 60, 63], [51, 56, 60, 63], [49, 53, 56, 60], [51, 55, 58, 62]]

SECTIONS_72 = [("intro", 4), ("drop", 8), ("drop2", 8), ("break", 4), ("drop", 8), ("drop2", 8), ("outro", 2)]  # 42 bars
SECTIONS_LOOP = [("drop", 7), ("drop2", 7)]                                                                   # 14 bars

def synth_phonk(bpm=140.0, sections=SECTIONS_72, seed=7, root=29):
    rng = np.random.default_rng(seed)
    beat = 60.0 / bpm; step = beat / 4; bar = beat * 4
    bars = sum(b for _, b in sections)
    n = int(round(bars * bar * SR))
    buf = np.zeros((n, 2), np.float64)
    K, C, HC, HO = kick(rng), clap(rng), hat(rng), hat(rng, True)
    cb = {s: cowbell(2 ** (s / 12)) for s in sorted({x for x in RIFF if x is not None})}
    ev = {"kick": [], "snare": [], "cowbell": [], "beat_s": beat, "bpm": bpm, "bars": bars, "duration": bars * bar}
    bi = 0
    for name, nb in sections:
        for b in range(nb):
            t0 = bi * bar
            drums = name in ("drop", "drop2", "outro")
            cow = name != "outro" or b == 0
            at = lambda s: int(round((t0 + s * step) * SR))
            if name == "break" or name == "intro":
                if b % 2 == 0:
                    ch = CHORDS[(bi // 2) % len(CHORDS)]
                    _add(buf, at(0), pad([midi(m) for m in ch], bar * 2, seed + bi), 0.8)
            else:
                ch = CHORDS[(bi // 2) % len(CHORDS)]
                if b % 2 == 0: _add(buf, at(0), pad([midi(m) for m in ch], bar * 2, seed + bi), 0.55)
            if drums:
                for s in (0, 6, 10) if name == "drop" else (0, 3, 6, 10, 14):
                    _add(buf, at(s), K, 0.7); ev["kick"].append(t0 + s * step)
                for s in (8,):
                    _add(buf, at(s), C, 1.0, 0.05); ev["snare"].append(t0 + s * step)
                for s in range(0, 16, 2):
                    _add(buf, at(s), HC, 0.70 if s % 4 else 0.45, 0.15 * (1 if s % 4 else -1))
                if name == "drop2":
                    for s in range(1, 16, 2): _add(buf, at(s), HC, 0.30, -0.2)
                    for s in (13, 14, 15): _add(buf, at(s), HC, 0.5)
                _add(buf, at(12), HO, 0.45)
                notes = sorted(BASS_PAT.items())
                for i, (s, semi) in enumerate(notes):
                    nxt = notes[(i + 1) % len(notes)]
                    dur = ((nxt[0] - s) % 16 or 16) * step
                    f0 = midi(root + semi); f1 = midi(root + nxt[1])
                    _add(buf, at(s), bass808(f0, f0 * 0.985 if nxt[1] == semi else f0 * 0.9, dur * 1.02), 0.34)
            if cow:
                for s, semi in enumerate(RIFF):
                    if semi is None: continue
                    if name in ("intro", "break") and s % 4: continue
                    g = 0.95 if name in ("drop", "drop2") else 0.55
                    _add(buf, at(s), cb[semi], g, 0.25 if s % 2 else -0.25); ev["cowbell"].append(t0 + s * step)
            bi += 1
    buf = reverb(buf, rng)
    # gentle bus: low-cut rumble, soft clip, normalise peak
    for c in (0, 1): buf[:, c] = _hp(buf[:, c], 28)
    buf = np.tanh(buf * 1.15)
    buf /= np.max(np.abs(buf)) + 1e-9
    ev["kick"] = sorted(ev["kick"]); ev["snare"] = sorted(ev["snare"]); ev["cowbell"] = sorted(ev["cowbell"])
    return (buf * 0.89).astype(np.float32), ev

def write_wav(path, x):
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())

def measure_lufs(path):
    r = subprocess.run([ffmpeg_exe(), "-nostats", "-i", path, "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True)
    s = r.stderr.split("Summary:")[-1]
    import re
    I = re.search(r"I:\s+(-?[\d.]+) LUFS", s); TP = re.search(r"Peak:\s+(-?[\d.]+) dBFS", s)
    return (float(I.group(1)) if I else None, float(TP.group(1)) if TP else None)

def normalise(src, dst, I=-14.0, TP=-1.5, LRA=11.0):
    """two-pass ffmpeg loudnorm -> dst wav; returns (I, TP) measured on dst."""
    r = subprocess.run([ffmpeg_exe(), "-threads", "2", "-nostats", "-i", src, "-af", f"loudnorm=I={I}:TP={TP}:LRA={LRA}:print_format=json", "-f", "null", "-"],
                       capture_output=True, text=True)
    i0 = r.stderr.rfind("{"); j = json.loads(r.stderr[i0:r.stderr.find("}", i0) + 1])
    af = (f"loudnorm=I={I}:TP={TP}:LRA={LRA}:measured_I={j['input_i']}:measured_TP={j['input_tp']}:measured_LRA={j['input_lra']}"
          f":measured_thresh={j['input_thresh']}:offset={j['target_offset']}:linear=true")
    subprocess.run([ffmpeg_exe(), "-threads", "2", "-y", "-v", "error", "-i", src, "-af", af, "-ar", "48000", dst], check=True)
    return measure_lufs(dst)

class Pulse:
    """bass envelope 0..1 for visuals: p(t). From kick events or from a wav's <150 Hz energy (owned-track swap)."""
    def __init__(self, kicks, decay=7.0, snares=(), snare_gain=0.0):
        self.k = np.asarray(sorted(kicks), float); self.s = np.asarray(sorted(snares), float)
        self.decay = decay; self.sg = snare_gain; self.wav = None
    def __call__(self, t):
        if self.wav is not None:
            fps, env = self.wav; return float(np.interp(t, np.arange(len(env)) / fps, env))
        v = 0.0
        for arr, g in ((self.k, 1.0), (self.s, self.sg)):
            if g and len(arr):
                i = np.searchsorted(arr, t, side="right") - 1
                if i >= 0 and t - arr[i] < 1.0: v = max(v, g * np.exp(-(t - arr[i]) * self.decay))
        return float(v)
    @classmethod
    def from_events(cls, ev, loop=None): 
        return cls(ev["kick"], snares=ev["snare"], snare_gain=0.55)
    @classmethod
    def from_wav(cls, path, fps=60):
        r = subprocess.run([ffmpeg_exe(), "-v", "error", "-i", path, "-ac", "1", "-ar", "8000", "-f", "f32le", "-"], capture_output=True)
        x = np.frombuffer(r.stdout, np.float32); x = _lp(x, 150, 4) if len(x) else x
        h = 8000 // fps; n = len(x) // h
        e = np.sqrt((x[:n * h].reshape(n, h) ** 2).mean(1))
        e = np.maximum(0, e - np.convolve(e, np.ones(fps) / fps, "same") * 0.9)    # onset-ish: energy above local mean
        e = e / (np.percentile(e, 98) + 1e-9)
        p = cls([]); p.wav = (fps, np.clip(e, 0, 1)); return p
