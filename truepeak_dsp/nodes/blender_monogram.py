"""Blender (bpy, headless) node: glowing extruded 3D monogram + rings + shards, emission/scale/camera keyed to the audio.
Renders RGBA PNGs (film_transparent) at `render_fps` and caches them under ctx.cache keyed by the full config hash."""
import os, json, subprocess, glob, shutil
import numpy as np
from ..graph import Node, register

BLENDER = os.environ.get("PHONK_BLENDER", "blender")
SCRIPT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "blender", "monogram_scene.py")

@register("blender_monogram3d")
class BlenderMonogram(Node):
    slot = "subject"; backend = "blender"; cost = "high"
    doc = "3D extruded text/logo mesh, dark metal body + keyed emission, 2 rings, N shards, rim lights, camera orbit/punch/shake from ctx.cam"
    PARAMS = {"text": ("TP", "monogram text (custom mark or SVG-extrude replacement)"), "engine": ("CYCLES", "CYCLES | BLENDER_WORKBENCH | BLENDER_EEVEE_NEXT"),
              "samples": (10, "cycles spp (OIDN denoise on)"), "render_fps": (12, "Blender layer fps; frames are blended up to video fps"),
              "scale": (0.75, "render res vs frame (layer is upscaled)"), "shards": (40, ""), "extrude": (0.22, ""), "size": (3.4, ""),
              "emit_color": ("$palette.b", ""), "rim1": ("$palette.c1", ""), "rim2": ("$palette.c2", ""), "ring_color": ("$palette.a", ""),
              "offset_y": (0.06, "vertical offset (frame fraction, + is down)"), "threads": (3, ""),
              "loop_s": (0.0, "if >0: bake a seamless audio-independent loop of this length (integer-cycle motion); beat response is added in the compositor"),
              "cam_dist": (1.0, "camera distance multiplier"), "orbit_deg": (14.0, "loop-mode azimuth sweep")}
    def prepare(self, ctx):
        p = self.p; rfps = min(p["render_fps"], ctx.fps); L = float(p["loop_s"]); nr = int(round(L * rfps)) if L > 0 else int(ctx.duration * rfps) + 2; self.rfps = rfps; self.L = L
        W, H = int(ctx.W * p["scale"]) // 2 * 2, int(ctx.H * p["scale"]) // 2 * 2
        t = np.arange(nr) / rfps
        if L > 0:   # seamless loop: periodic camera + gentle breathing, no audio dependence
            ph = 2 * np.pi * t / L; z = np.zeros(nr)
            cam = {"az": p["orbit_deg"] * np.sin(ph), "el": 6 + 3 * np.sin(ph + 1.0), "dist": z + p["cam_dist"], "shake_x": z, "shake_y": z, "roll": z}
            au = {"kick": z, "bass": 0.5 + 0.25 * np.sin(2 * ph), "hat": z, "snare": z, "drop": z + 0.25}
            cam = {k: [round(float(x), 5) for x in v] for k, v in cam.items()}; au = {k: [round(float(x), 4) for x in v] for k, v in au.items()}
        else:
            idx = np.clip((t * ctx.fps).round().astype(int), 0, ctx.n - 1)
            cam = {k: [round(float(v), 5) for v in ctx.cam[k][idx]] for k in ("az", "el", "dist", "shake_x", "shake_y", "roll")}
            au = {k: [round(float(v), 4) for v in ctx.F[k][idx]] for k in ("kick", "bass", "hat", "snare", "drop")}
        cfg = {"W": W, "H": H, "n": nr, "rfps": rfps, "text": p["text"], "engine": p["engine"], "samples": p["samples"], "shards": p["shards"],
               "extrude": p["extrude"], "size": p["size"], "emit": p["emit_color"], "rim1": p["rim1"], "rim2": p["rim2"], "ring": p["ring_color"],
               "threads": p["threads"], "loop_s": L, "cam": cam, "audio": au, "t": [round(float(x), 4) for x in t]}
        key = ctx.key(cfg, os.path.getmtime(SCRIPT)); self.dir = os.path.join(ctx.cache, "blender_monogram_" + key); os.makedirs(self.dir, exist_ok=True)
        cfg["outdir"] = self.dir; have = len(glob.glob(os.path.join(self.dir, "f_*.png")))
        if have >= nr: ctx.log(f"blender_monogram3d: cache hit ({have} frames) {key}"); self.nr = nr; return
        cfgp = os.path.join(self.dir, "config.json"); json.dump(cfg, open(cfgp, "w"))
        cmd = [BLENDER, "-b", "--factory-startup", "--python", SCRIPT, "--", cfgp]
        if p["engine"] == "BLENDER_EEVEE_NEXT": cmd = ["xvfb-run", "-a", BLENDER.replace("/blender", "/blender-softwaregl")] + cmd[1:]
        ctx.log(f"blender_monogram3d: rendering {nr} frames {W}x{H} @{rfps}fps engine={p['engine']} spp={p['samples']}")
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        open(os.path.join(self.dir, "blender.log"), "w").write(r.stdout)
        got = len(glob.glob(os.path.join(self.dir, "f_*.png")))
        if r.returncode or got < nr: raise RuntimeError(f"blender failed rc={r.returncode} frames={got}/{nr}; tail:\n" + "\n".join(r.stdout.splitlines()[-15:]))
        self.nr = nr
    def _load(self, j):
        j = (j % self.nr) if self.L > 0 else min(max(j, 0), self.nr - 1); c = self.__dict__.setdefault("_c", {})
        if j not in c:
            if len(c) > 4: c.clear()
            im = cv2.imread(os.path.join(self.dir, f"f_{j:05d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
            c[j] = np.dstack([im[..., 2], im[..., 1], im[..., 0], im[..., 3]])
        return c[j]
    def rgba(self, t):
        """Straight-alpha RGBA float32 of the Blender layer at time t (seconds), blended between baked frames; loop mode wraps."""
        x = (t % self.L if self.L > 0 else t) * self.rfps; j = int(np.floor(x)); w = x - j
        a = self._load(j); return a if w < 1e-3 else (a * (1 - w) + self._load(j + 1) * w)
    def apply(self, ctx, i, canvas):
        im = cv2.resize(self.rgba(i / ctx.fps), (ctx.W, ctx.H), interpolation=cv2.INTER_CUBIC)
        dy = int(self.p["offset_y"] * ctx.H)
        if dy: im = np.roll(im, dy, 0)
        im = np.clip(im, 0, 1)
        return self.over(canvas, im) + im[..., :3] * im[..., 3:4] * 0.25     # extra additive lift = emissive glow
