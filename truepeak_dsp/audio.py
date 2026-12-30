"""Audio analysis layer (numpy/scipy only). One call -> Features: bands, kicks/snares/hats, onsets, tempo+beat grid,
sections, drops, and per-video-frame envelopes that every node reads. Works on any owned/procedural wav.

    f = analyze("track.wav"); F = f.frames(fps=24, n=360)   # dict of float32 arrays (n,) (+ 'spec' (n,64))
Chunked STFT so a 60-minute mix does not need the whole spectrogram in RAM.
"""
import json, wave
import numpy as np
from dataclasses import dataclass, field

BANDS = {"sub": (20, 60), "bass": (60, 150), "lowmid": (150, 500), "mid": (500, 2000), "high": (2000, 8000), "air": (8000, 16000)}

def load_audio(path):
    try:
        import soundfile as sf
        x, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception:
        with wave.open(path, "rb") as w:
            sr = w.getframerate(); n = w.getnchannels()
            x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32).reshape(-1, n) / 32768
    return x.mean(1), sr, x

def _stft_mag(x, sr, nfft=2048, hop=512, chunk=4096):
    if len(x) < nfft:
        x = np.pad(x, (0, nfft-len(x)))
    win = np.hanning(nfft).astype(np.float32)
    nfr = 1 + max(0, (len(x) - nfft)) // hop
    freqs = np.fft.rfftfreq(nfft, 1 / sr)
    edges = {k: (np.searchsorted(freqs, lo), np.searchsorted(freqs, hi)) for k, (lo, hi) in BANDS.items()}
    ledges = np.geomspace(30, 14000, 65); lidx = np.searchsorted(freqs, ledges)
    B = {k: np.zeros(nfr, np.float32) for k in BANDS}; S = np.zeros((nfr, 64), np.float32)
    def band(M, a, b):
        # Bands above the recording Nyquist frequency contain no energy.
        return M[:, a:max(b, a+1)].mean(1) if a < M.shape[1] else 0.0
    for c0 in range(0, nfr, chunk):
        c1 = min(nfr, c0 + chunk)
        idx = (np.arange(c0, c1)[:, None] * hop + np.arange(nfft)[None, :])
        M = np.abs(np.fft.rfft(x[idx] * win, axis=1)).astype(np.float32)
        for k, (a, b) in edges.items(): B[k][c0:c1] = band(M, a, b)
        for j in range(64): S[c0:c1, j] = band(M, lidx[j], lidx[j+1])
    return B, S, nfr

def _norm(a, pct=98.5):
    a = np.log1p(30 * a); return a / (np.percentile(a, pct) + 1e-9)

def _flux(a):
    d = np.diff(a, prepend=a[:1]); return np.maximum(d, 0)

def _peaks(env, hop_s, thr, min_gap_s):
    gap = max(1, int(min_gap_s / hop_s)); out = []; last = -10 ** 9
    for i in range(1, len(env) - 1):
        if env[i] >= thr and env[i] >= env[i - 1] and env[i] > env[i + 1]:
            if i - last >= gap: out.append(i); last = i
            elif out and env[i] > env[out[-1]]: out[-1] = i; last = i
    return out

@dataclass
class Features:
    sr: int; duration: float; hop_s: float
    bands: dict; spec: np.ndarray; rms: np.ndarray
    kicks: list; snares: list; hats: list
    bpm: float; beat0: float; beats: list
    sections: list; drops: list
    meta: dict = field(default_factory=dict)

    # ---- per-video-frame envelopes ------------------------------------------------------------
    def _env(self, ev, t, decay):
        out = np.zeros(len(t), np.float32)
        if not ev: return out
        et = np.array([e[0] for e in ev]); es = np.array([e[1] for e in ev])
        i = np.searchsorted(et, t, side="right") - 1; ok = i >= 0
        dt = np.where(ok, t - et[np.clip(i, 0, None)], 99)
        out[:] = np.where(ok, es[np.clip(i, 0, None)] * np.exp(-dt * decay), 0)
        return out

    def frames(self, fps, n, t0=0.0):
        t = t0 + np.arange(n) / fps
        ts = np.arange(len(self.rms)) * self.hop_s
        def smp(a): return np.interp(t, ts, a).astype(np.float32)
        def ar(a, att=0.02, rel=0.14):                 # attack/release smoothing at video rate
            o = np.zeros_like(a); y = 0.0; ka = 1 - np.exp(-1 / (fps * att)); kr = 1 - np.exp(-1 / (fps * rel))
            for i, v in enumerate(a): y += (ka if v > y else kr) * (v - y); o[i] = y
            return o
        F = {"t": t.astype(np.float32)}
        for k, v in self.bands.items(): F[k] = np.clip(ar(smp(v)), 0, 1.5)
        F["rms"] = np.clip(smp(self.rms), 0, 1.5)
        F["kick"] = self._env(self.kicks, t, 9.0); F["snare"] = self._env(self.snares, t, 11.0); F["hat"] = self._env(self.hats, t, 18.0)
        bt = np.array(self.beats) if self.beats else np.array([0.0, 1.0]); bi = np.clip(np.searchsorted(bt, t, side="right") - 1, 0, len(bt) - 1)
        beat_s = 60.0 / max(self.bpm, 1); F["beat_phase"] = np.clip((t - bt[bi]) / beat_s, 0, 1).astype(np.float32)
        F["bar_phase"] = (((t - self.beat0) / (4 * beat_s)) % 1.0).astype(np.float32)
        sec = np.zeros(n, np.int32)
        for k, (a, b, lab) in enumerate(self.sections): sec[(t >= a) & (t < b)] = k
        F["section"] = sec
        dr = np.zeros(n, np.float32)
        for d in self.drops: dr += np.exp(-np.clip(t - d, 0, None) * 2.5) * (t >= d)
        F["drop"] = np.clip(dr, 0, 1)
        spec = np.stack([np.interp(t, ts, self.spec[:, j]) for j in range(64)], 1).astype(np.float32)
        F["spec"] = spec
        return F

    def to_json(self, path=None):
        d = {"sr": self.sr, "duration": self.duration, "bpm": self.bpm, "beat0": self.beat0, "kicks": self.kicks, "snares": self.snares,
             "hats": self.hats, "sections": self.sections, "drops": self.drops, "beats": self.beats[:4096], **self.meta}
        if path: json.dump(d, open(path, "w"), indent=1)
        return d

def analyze(path=None, x=None, sr=None, hop=512):
    if x is None: x, sr, _ = load_audio(path)
    x = np.asarray(x, np.float32)
    if x.ndim == 2: x = x.mean(1)
    if not sr or sr <= 0 or hop <= 0 or x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected non-empty finite samples, positive rate and positive hop")
    B, S, nfr = _stft_mag(x, sr, hop=hop); hs = hop / sr
    nb = {k: _norm(v) for k, v in B.items()}; spec = _norm(S, 99)
    # A pair of adjacent hop-energy bins makes one centered RMS window.
    # Bound temporary arrays even when analyzing an hour-long stereo mix.
    sq = np.zeros(nfr+1, np.float64)
    for start in range(0, nfr, 2048):
        end = min(start+2048, nfr)
        samples = x[start*hop:end*hop]
        if len(samples) < (end-start)*hop:
            samples = np.pad(samples, (0,(end-start)*hop-len(samples)))
        sq[start+1:end+1] = np.square(samples.reshape(-1,hop)).sum(axis=1,dtype=np.float64)
    rms = np.sqrt((sq[:-1]+sq[1:]) / (2*hop)).astype(np.float32)
    rms /= np.percentile(rms, 98) + 1e-9
    # onsets: positive flux per band group (kick = sub+bass, snare = low-mid/mid, hat = high+air)
    fk = _flux(0.6 * nb["sub"] + 0.4 * nb["bass"]); fs = _flux(0.5 * nb["lowmid"] + 0.5 * nb["mid"]); fh = _flux(0.6 * nb["high"] + 0.4 * nb["air"])
    def pick(f, q, gap, scale=1.0):
        thr = max(np.percentile(f, q), 1e-3) * scale; ix = _peaks(f, hs, thr, gap); mx = f[ix].max() if ix else 1
        return [(round(i * hs + 0.5 * 2048 / sr, 4), float(min(1.0, 0.45 + 0.55 * f[i] / mx))) for i in ix]
    kicks = pick(fk, 95, 0.12); snares = pick(fs, 96.5, 0.18); hats = pick(fh, 94, 0.05)
    # tempo from kick-ish onset autocorrelation (60-200 BPM, folded into 90-170)
    ac_env = fk + 0.3 * fs
    # Only the first four beats at 70 BPM can be consulted below.
    mid = ac_env - ac_env.mean()
    size = 1 << (2*len(mid)-1).bit_length()
    transformed = np.fft.rfft(mid, n=size)
    ac = np.fft.irfft(transformed * transformed.conj(), n=size)[:min(len(mid),int(np.ceil(240/(70*hs)))+1)]
    best, bs = 120.0, -1
    for bpm in np.arange(70, 200, 0.5):
        L = 60 / bpm; sc = sum(ac[int(round(L * m / hs))] for m in (1, 2, 4) if int(round(L * m / hs)) < len(ac))
        if sc > bs: best, bs = float(bpm), sc
    if not np.any(ac_env): best = 120.0
    while best < 90: best *= 2
    while best > 170: best /= 2
    beat_s = 60 / best; kt = np.array([k[0] for k in kicks]) if kicks else np.array([0.0])
    cand = np.arange(0, beat_s, 0.005); score = [np.sum(np.cos(2 * np.pi * (kt - c) / beat_s)) for c in cand]; beat0 = float(cand[int(np.argmax(score))])
    dur = len(x) / sr; beats = [round(beat0 + i * beat_s, 4) for i in range(int((dur - beat0) / beat_s) + 1)]
    # sections: per-bar energy -> levels -> segments; drops = big low->high jumps in bass energy
    bar_s = 4 * beat_s; nbar = max(1, int(dur / bar_s)); bi = (np.arange(nfr) * hs - beat0) / bar_s
    ok = (bi >= 0) & (bi < nbar)
    bars = bi[ok].astype(np.int64)
    denom = np.maximum(1, np.bincount(bars, minlength=nbar))
    e = np.bincount(bars, weights=rms[ok], minlength=nbar) / denom
    bs_ = np.bincount(bars, weights=nb["bass"][ok], minlength=nbar) / denom
    lvl = e + 0.6 * bs_; hi, lo = np.percentile(lvl, 60), np.percentile(lvl, 35)
    lab = ["drop" if v > 1e-6 and v >= hi else ("break" if v <= lo else "build") for v in lvl]
    if nbar > 2: lab[0] = lab[0] if lab[0] == "drop" else "intro"; lab[-1] = "outro" if lab[-1] != "drop" else lab[-1]
    sections = []; s = 0
    for k in range(1, nbar + 1):
        if k == nbar or lab[k] != lab[s]: sections.append((round(beat0 + s * bar_s, 3), round(min(dur, beat0 + k * bar_s), 3), lab[s])); s = k
    if sections: sections[0] = (0.0, sections[0][1], sections[0][2]); sections[-1] = (sections[-1][0], round(dur, 3), sections[-1][2])
    drops = [a for (a, b, l), (pa, pb, pl) in zip(sections[1:], sections[:-1]) if l == "drop" and pl != "drop"]
    if sections and sections[0][2] == "drop": drops.insert(0, 0.0)
    return Features(sr, dur, hs, nb, spec, rms, kicks, snares, hats, best, beat0, beats, sections, drops, {"nbars": nbar})
