import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from ..graph import Node, register, hex2rgb
FONT = os.environ.get("PHONK_TITLE_FONT", "")
FONT2 = os.environ.get("PHONK_SUB_FONT", "")

def _fit(draw_font, text, maxw, size):
    while size > 12:
        f = ImageFont.truetype(draw_font, size) if draw_font and os.path.exists(draw_font) else ImageFont.load_default(); b = f.getbbox(text)
        if b[2] - b[0] <= maxw: return f, b
        size -= 4
    return (ImageFont.truetype(draw_font, 12) if draw_font and os.path.exists(draw_font) else ImageFont.load_default()), (0, 0, 10, 10)

@register("title_card")
class TitleCard(Node):
    slot = "typography"; backend = "numpy2d"; cost = "low"
    doc = "frame-0 orange-yellow title (~30% from top, gradient + dark outline + glow, kick scale pulse) and a yellow facts line lower"
    PARAMS = {"title": ("NEON MONOGRAM", "\\n for 2 lines"), "sub": ("3D  ·  SHADERS  ·  BEAT-DRIVEN FX", ""), "title_y": (0.30, "centre y / H"), "sub_y": (0.80, ""),
              "c_top": ("$palette.a", ""), "c_bot": ("$palette.b", ""), "sub_color": ("$palette.b", ""), "pulse": (0.045, "kick scale")}
    def prepare(self, ctx):
        W, H = ctx.W, ctx.H; lines = self.p["title"].split("\\n"); R = min(W, H * 0.6); size = int(R * 0.17)
        fonts = [_fit(FONT, ln, min(W * 0.9, R * 1.6), size) for ln in lines]; fs = min(f.size for f, _ in fonts)
        f = ImageFont.truetype(FONT, fs) if FONT and os.path.exists(FONT) else ImageFont.load_default(); lh = int(fs * 1.12)
        lay = Image.new("RGBA", (W, lh * len(lines) + 40), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
        for k, ln in enumerate(lines):
            w = d.textlength(ln, font=f); d.text(((W - w) / 2, 20 + k * lh), ln, font=f, fill=(255, 255, 255, 255), stroke_width=max(3, fs // 14), stroke_fill=(30, 10, 0, 255))
        a = np.asarray(lay).astype(np.float32) / 255; hh = a.shape[0]
        g = np.linspace(0, 1, hh)[:, None, None]; col = hex2rgb(self.p["c_top"]) * (1 - g) + hex2rgb(self.p["c_bot"]) * g
        stroke = (a[..., :3].sum(-1, keepdims=True) < 1.0)                # outline = not white
        rgb = np.where(stroke, np.array([0.12, 0.04, 0.0], np.float32), col * np.ones((hh, W, 3), np.float32)); self.title = np.dstack([rgb, a[..., 3]])
        sf, _ = _fit(FONT2, self.p["sub"], W * 0.92, int(R * 0.05)); lay2 = Image.new("RGBA", (W, int(sf.size * 1.6)), (0, 0, 0, 0)); d2 = ImageDraw.Draw(lay2)
        w = d2.textlength(self.p["sub"], font=sf); d2.text(((W - w) / 2, sf.size * 0.2), self.p["sub"], font=sf, fill=tuple(int(255 * x) for x in hex2rgb(self.p["sub_color"])) + (255,), stroke_width=2, stroke_fill=(20, 8, 0, 255))
        a2 = np.asarray(lay2).astype(np.float32) / 255; self.sub = a2
    def _place(self, canvas, layer, cy, scale=1.0):
        import cv2
        H, W = canvas.shape[:2]; h, w = layer.shape[:2]
        if scale != 1.0: layer = cv2.resize(layer, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR); h, w = layer.shape[:2]
        y0 = int(cy * H - h / 2); x0 = (W - w) // 2; ys, ye = max(0, y0), min(H, y0 + h); xs, xe = max(0, x0), min(W, x0 + w)
        if ys >= ye or xs >= xe: return canvas
        l = layer[ys - y0:ye - y0, xs - x0:xe - x0]; a = l[..., 3:4]
        glow = cv2.GaussianBlur(l[..., :3] * a, (0, 0), 9) * 0.9
        canvas[ys:ye, xs:xe] = canvas[ys:ye, xs:xe] * (1 - a) + l[..., :3] * a + glow * 0.5; return canvas
    def apply(self, ctx, i, canvas):
        k = float(ctx.F["kick"][i]); canvas = self._place(canvas, self.title, self.p["title_y"], 1 + self.p["pulse"] * k)
        return self._place(canvas, self.sub, self.p["sub_y"])
