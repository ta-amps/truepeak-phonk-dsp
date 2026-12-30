"""Style presets: one YAML per channel look. Supports `extends` (deep merge; `layers` merge by slot+node id), `$palette.x` refs."""
import os, yaml, copy
from .graph import SLOT_ORDER, REGISTRY, hex2rgb

PRESET_DIRS = [os.path.join(os.path.dirname(os.path.dirname(__file__)), "presets")]

def _merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        if k == "layers": continue
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out

def _find(name):
    if os.path.exists(name): return name
    for d in PRESET_DIRS:
        p = os.path.join(d, name if name.endswith(".yaml") else name + ".yaml")
        if os.path.exists(p): return p
    raise FileNotFoundError(name)

def load(name, _depth=0):
    path = _find(name)
    with open(path, encoding="utf-8") as fh:
        y = yaml.safe_load(fh)
    y.setdefault("name", os.path.basename(path)[:-5])
    base = {}
    if y.get("extends"):
        if _depth > 6: raise RecursionError("preset extends loop")
        base = load(y["extends"], _depth + 1)
    out = _merge(base, y); layers = {(l["slot"], l.get("id", l["node"])): l for l in base.get("layers", [])}
    for l in y.get("layers", []):
        k = (l["slot"], l.get("id", l["node"]))
        layers[k] = _merge(layers[k], l) if k in layers else copy.deepcopy(l)
    out["layers"] = sorted(layers.values(), key=lambda l: SLOT_ORDER.index(l["slot"]))
    return out

def resolve_refs(v, pal):
    if isinstance(v, str) and v.startswith("$palette."): return pal[v.split(".", 1)[1]]
    if isinstance(v, dict): return {k: resolve_refs(x, pal) for k, x in v.items()}
    if isinstance(v, list): return [resolve_refs(x, pal) for x in v]
    return v

def validate(p):
    errs = []
    for l in p["layers"]:
        if l["slot"] not in SLOT_ORDER: errs.append(f"bad slot {l['slot']}")
        n = REGISTRY.get(l["node"])
        if n is None: errs.append(f"unknown node {l['node']}"); continue
        if n.slot != l["slot"]: errs.append(f"node {l['node']} belongs to slot {n.slot}, not {l['slot']}")
        bad = set(l.get("params", {})) - set(n.PARAMS)
        if bad: errs.append(f"{l['node']}: unknown params {sorted(bad)}")
    for k in ("format", "palette", "audio"):
        if k not in p: errs.append(f"missing {k}")
    return errs

def list_presets():
    return sorted(f[:-5] for d in PRESET_DIRS for f in os.listdir(d) if f.endswith(".yaml") and not f.startswith("_"))

def load_preset(name):
    p = load(name)
    pal = p.get("palette", {})
    p["layers"] = [resolve_refs(l, pal) for l in p.get("layers", [])]
    return p

def validate_all():
    return {name: validate(load_preset(name)) for name in list_presets()}
