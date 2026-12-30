import numpy as np
from ..graph import Node, register, hex2rgb

@register("post_bloom_split")
class PostBloom(Node):
    slot = "post"; backend = "numpy2d"; cost = "low"
    doc = "bloom + kick-driven RGB split + vignette + light grain; final clamp"
    PARAMS = {"bloom": (0.55, ""), "thresh": (0.62, ""), "split_px": (4.0, "max kick split"), "vignette": (0.35, ""), "grain": (0.025, ""), "seed": (9, "")}
    def prepare(self, ctx):
        H, W = ctx.H, ctx.W; yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); r = np.hypot((xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2))
        self.vig = (1 - self.p["vignette"] * np.clip(r - 0.45, 0, 1.2) ** 1.6)[..., None].astype(np.float32); self.rng = np.random.default_rng(self.p["seed"])
    def apply(self, ctx, i, canvas):
        import cv2
        p = self.p; c = np.clip(canvas, 0, 4); k = float(ctx.F["kick"][i])
        hi = np.clip(c - p["thresh"], 0, 2); small = cv2.resize(hi, (ctx.W // 4, ctx.H // 4), interpolation=cv2.INTER_AREA)
        bl = cv2.resize(cv2.GaussianBlur(small, (0, 0), 6), (ctx.W, ctx.H), interpolation=cv2.INTER_LINEAR) + cv2.GaussianBlur(hi, (0, 0), 3)
        c = c + bl * p["bloom"] * (1 + 0.5 * k)
        s = int(round(p["split_px"] * k))
        if s: c[..., 0] = np.roll(c[..., 0], s, 1); c[..., 2] = np.roll(c[..., 2], -s, 1)
        c = c * self.vig + self.rng.standard_normal(c.shape[:2])[..., None].astype(np.float32) * p["grain"]
        return np.clip(1 - np.exp(-c * 1.15), 0, 1) if p.get("tonemap", False) else np.clip(c, 0, 1)

@register("transition_fade_out")
class FadeOut(Node):
    slot = "transition"; backend = "python"; cost = "none"
    doc = "fade to black over the last `secs` (frame 0 is never touched: the title must be on frame 0)"
    PARAMS = {"secs": (0.5, "")}
    def apply(self, ctx, i, canvas):
        import cv2
        k = np.clip((ctx.duration - i / ctx.fps) / self.p["secs"], 0, 1); return canvas * k
