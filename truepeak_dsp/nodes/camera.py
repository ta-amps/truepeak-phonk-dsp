import numpy as np
from ..graph import Node, register

@register("camera_kick_shake")
class CameraKickShake(Node):
    """Builds per-frame camera curves from the audio: slow orbit, kick dolly-punch, noise shake. Backends read ctx.cam."""
    slot = "camera"; backend = "python"; cost = "none"
    doc = "ctx.cam: az(deg) el(deg) dist(mult) shake_x shake_y roll(deg) travel(tunnel units)"
    PARAMS = {"orbit_deg": (16.0, "azimuth sweep amplitude"), "orbit_period_s": (9.0, ""), "punch": (0.16, "dolly-in on kick (fraction)"),
              "shake": (0.025, "kick-scaled shake amplitude (screen fraction)"), "roll_deg": (2.5, ""), "speed": (4.0, "tunnel travel units/s"),
              "boost": (3.0, "extra travel speed on kick"), "seed": (3, "")}
    def prepare(self, ctx):
        p = self.p; F = ctx.F; t = F["t"]; r = np.random.default_rng(p["seed"]); k = F["kick"]; n = ctx.n
        def noise(sc):
            g = r.standard_normal(int(ctx.duration * 9) + 3); return np.interp(t * 9, np.arange(len(g)), g) * sc
        ctx.cam["az"] = p["orbit_deg"] * np.sin(2 * np.pi * t / p["orbit_period_s"]) + 4 * noise(1) * 0.2
        ctx.cam["el"] = 6 + 4 * np.sin(2 * np.pi * t / (p["orbit_period_s"] * 1.7) + 1.0)
        ctx.cam["dist"] = 1.0 - p["punch"] * k - 0.05 * F["drop"]
        ctx.cam["shake_x"] = p["shake"] * k * noise(1) ; ctx.cam["shake_y"] = p["shake"] * k * noise(1)
        ctx.cam["roll"] = p["roll_deg"] * np.clip(k, 0, 1) * np.tanh(noise(1))
        ctx.cam["travel"] = np.cumsum(p["speed"] + p["boost"] * (k + 0.5 * F["bass"])) / ctx.fps
