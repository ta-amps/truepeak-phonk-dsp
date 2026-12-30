"""Adapter: the existing audio-reactive 2D FX (FluidSmear + FlareStrobe + kick RGB split) from optional $PHONK_LEGACY_FX plugin module."""
import sys, numpy as np
from ..graph import Node, register
import os
LEGACY = os.environ.get("PHONK_LEGACY_FX", "")

class _Shim:
    fps = 24
    def __init__(self): self.im = None
    def frame(self, t, **kw): return self.im

@register("fx2d_fluid_flare")
class Fluid2D(Node):
    slot = "fx"; backend = "numpy2d"; cost = "med"
    doc = "legacy phonk_fx.FXScene: flow-field smear, anamorphic flares, burst ring, kick RGB split, <3 Hz strobe (photosensitivity-safe)"
    PARAMS = {"smear": (1.0, ""), "flare": (1.0, ""), "strobe": (0.8, ""), "wash1": ("$palette.c1", ""), "wash2": ("$palette.c2", ""), "work_scale": (0.4, ""), "seed": (5, "")}
    def prepare(self, ctx):
        if LEGACY and LEGACY not in sys.path: sys.path.append(LEGACY)
        from phonk_fx import FXScene
        self.shim = _Shim(); self.shim.fps = ctx.fps; f = ctx.feats
        self.fx = FXScene(self.shim, ctx.W, ctx.H, [k[0] for k in f.kicks], [s[0] for s in f.snares], [], seed=self.p["seed"], smear=self.p["smear"],
                          flare=self.p["flare"], strobe=self.p["strobe"], wash=(self.p["wash1"], self.p["wash2"]), work_scale=self.p["work_scale"])
    def apply(self, ctx, i, canvas):
        self.shim.im = (np.clip(canvas, 0, 1) * 255 + 0.5).astype(np.uint8)
        out = self.fx.frame(i / ctx.fps).astype(np.float32) / 255
        return canvas * (1 - self.opacity) + out * self.opacity
