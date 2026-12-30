import numpy as np
from ..graph import Node, register, hex2rgb

@register("fx_spectrum_ring")
class SpectrumRing(Node):
    slot = "fx"; backend = "numpy2d"; cost = "low"
    doc = "neon ring of radial spectrum bars (96) driven by the 64-band log spectrum, additive"
    PARAMS = {"cx": (0.5, ""), "cy": (0.56, ""), "radius": (0.30, "ring radius / frame width"), "bars": (96, ""), "length": (0.11, ""),
              "color": ("$palette.b", ""), "color2": ("$palette.c1", ""), "thick": (3, "")}
    def apply(self, ctx, i, canvas):
        import cv2
        W, H = ctx.W, ctx.H; sp = ctx.F["spec"][i]; n = self.p["bars"]; layer = np.zeros((H, W, 3), np.float32)
        cx, cy = self.p["cx"] * W + ctx.cam["shake_x"][i] * W, self.p["cy"] * H; R = self.p["radius"] * W * (1 + 0.05 * ctx.F["kick"][i])
        c1, c2 = hex2rgb(self.p["color"]), hex2rgb(self.p["color2"]); img = np.zeros((H, W, 3), np.uint8)
        for k in range(n):
            a = 2 * np.pi * k / n - np.pi / 2; m = abs(2 * k / n - 1) if k < n else 0   # mirrored: low freqs at the bottom
            v = float(np.clip(sp[int(min(63, (1 - m) * 63))] ** 1.3, 0, 1.2)); L = self.p["length"] * W * (0.12 + v)
            x0, y0 = cx + R * np.cos(a), cy + R * np.sin(a); x1, y1 = cx + (R + L) * np.cos(a), cy + (R + L) * np.sin(a)
            col = tuple(int(255 * x) for x in (c1 * (1 - m) + c2 * m))
            cv2.line(img, (int(x0), int(y0)), (int(x1), int(y1)), col, self.p["thick"], cv2.LINE_AA)
        cv2.circle(img, (int(cx), int(cy)), int(R * 0.97), tuple(int(255 * x) for x in c1), 2, cv2.LINE_AA)
        f = img.astype(np.float32) / 255; glow = cv2.GaussianBlur(f, (0, 0), 6)
        return canvas + (f + glow * 1.3) * self.opacity
