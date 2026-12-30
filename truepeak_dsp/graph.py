"""Node system with typed slots. A *layer* = one node instance in one slot. Plugins register nodes with @register.

Lifecycle per node:   prepare(ctx)  once (batch pre-render, caches, camera curves)
                      apply(ctx, i, canvas) -> canvas   per video frame i; canvas float32 (H,W,3) in 0..1
Slots run in SLOT_ORDER (camera only fills ctx.cam in prepare). A node never imports another node: it talks through ctx
(audio frame arrays ctx.F, camera curves ctx.cam, palette ctx.pal, cache dir ctx.cache, scratch bag ctx.bag).
"""
import importlib, importlib.util, os, pkgutil, sys, hashlib, json
import numpy as np

SLOT_ORDER = ["camera", "background", "subject", "fx", "typography", "post", "transition"]
BACKENDS = ("numpy2d", "glsl", "blender", "ffmpeg", "python")
REGISTRY = {}

def register(name):
    def deco(cls):
        cls.name = name; REGISTRY[name] = cls; return cls
    return deco

def hex2rgb(h):
    h = h.lstrip("#"); return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255

class Node:
    """Subclass me. Declare PARAMS = {name: (default, 'doc')}; set slot/backend/cost; implement prepare/apply."""
    name = "node"; slot = "fx"; backend = "numpy2d"; cost = "low"; planned = False; doc = ""
    PARAMS = {}
    def __init__(self, params=None, blend="normal", opacity=1.0, enabled=True):
        p = {k: v[0] for k, v in self.PARAMS.items()}
        unknown = set(params or {}) - set(self.PARAMS)
        if unknown: raise ValueError(f"{self.name}: unknown params {sorted(unknown)} (known: {sorted(self.PARAMS)})")
        p.update(params or {}); self.p = p; self.blend = blend; self.opacity = opacity; self.enabled = enabled
    def prepare(self, ctx): pass
    def apply(self, ctx, i, canvas): return canvas
    def close(self, ctx): pass
    # helper: composite an RGBA float layer (premultiplied=False) on the canvas
    def over(self, canvas, rgba):
        a = rgba[..., 3:4] * self.opacity; rgb = rgba[..., :3]
        if self.blend == "add": return canvas + rgb * a
        if self.blend == "screen": return 1 - (1 - canvas) * (1 - rgb * a)
        return canvas * (1 - a) + rgb * a

class Planned(Node):
    """Placeholder slot: declares the contract of a node an agent can implement later. apply() is a no-op unless --strict."""
    planned = True
    def apply(self, ctx, i, canvas):
        if ctx.strict: raise NotImplementedError(f"planned node {self.name}: {self.doc}")
        return canvas

def planned(name, slot, backend, cost, doc, params=None):
    cls = type("P_" + name, (Planned,), {"slot": slot, "backend": backend, "cost": cost, "doc": doc, "PARAMS": params or {}})
    register(name)(cls); return cls

def discover(extra_dirs=()):
    """Import phonkengine.nodes.* and every .py in extra_dirs / $PHONK_PLUGINS (os.pathsep-separated)."""
    from . import nodes as pkg
    for m in pkgutil.iter_modules(pkg.__path__):
        importlib.import_module(f"{pkg.__name__}.{m.name}")
    dirs = list(extra_dirs) + [d for d in os.environ.get("PHONK_PLUGINS", "").split(os.pathsep) if d]
    for d in dirs:
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".py") and not fn.startswith("_"):
                spec = importlib.util.spec_from_file_location(f"phonk_plugin_{fn[:-3]}", os.path.join(d, fn))
                mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return REGISTRY

class Ctx:
    def __init__(self, W, H, fps, n, F, feats, pal, work, strict=False):
        self.W, self.H, self.fps, self.n, self.F, self.feats, self.pal = W, H, fps, n, F, feats, pal
        self.work = work; self.cache = os.path.join(work, "cachestore"); os.makedirs(self.cache, exist_ok=True)
        self.cam = {}; self.bag = {}; self.strict = strict; self.duration = n / fps
        self.log = lambda *a: print("[engine]", *a, flush=True)
    def key(self, *parts):
        return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:12]
