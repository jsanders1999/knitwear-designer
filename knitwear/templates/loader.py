"""Loads and checks the booklet templates (see docs/ARCHITECTURE.md for the JSON format)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from ..garment.gauge import Gauge

DATA_DIR = Path(__file__).parent / "data"


class Template:
    """One booklet. Per-size values are lists in the order of ``sizes``."""

    def __init__(self, data: dict):
        self.data = data
        self.id: str = data["id"]
        self.name: str = data["name"]
        self.ply: int = data["ply"]
        self.construction: str = data["construction"]  # "raglan" or "set_in"
        self.sizes: list[str] = data["sizes"]
        self.gauge = Gauge(data["gauge"]["stitches"], data["gauge"]["rows"])
        self.pieces: dict = {k: dict(v) for k, v in data["pieces"].items()}
        for p in self.pieces.values():      # "same_as": armhole steps shared with another piece
            src = p.get("same_as")
            if src:
                for key in ("armhole", "total_rows", "remaining"):
                    if key in data["pieces"][src]:
                        p.setdefault(key, data["pieces"][src][key])
        self.necks: dict = data["necks"]
        self.neckbands: dict = data.get("neckbands", {})
        self.measurements: dict = data.get("measurements", {})

    def size_index(self, size: str) -> int:
        return self.sizes.index(size)

    def has_piece(self, name: str) -> bool:
        return name in self.pieces

    def garments(self) -> list[str]:
        return [g for g in ("jumper", "cardigan") if f"{g}_back" in self.pieces]

    def sleeves(self, garment: str) -> list[str]:
        return [s for s in ("long", "short") if f"{garment}_{s}_sleeve" in self.pieces]


def pick(value, i: int):
    """A per-size value: either one number for all sizes or a list."""
    v = value[i] if isinstance(value, list) else value
    return 0 if v is None else v


def check(t: Template) -> list[str]:
    """Verify a template against the booklet's own arithmetic. Returns the problems found."""
    out: list[str] = []
    n = len(t.sizes)

    def walk(obj, path):
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, f"{path}.{k}")
        elif isinstance(obj, list):
            if obj and all(isinstance(v, (int, float, type(None))) for v in obj):
                if len(obj) != n:
                    out.append(f"{path}: {len(obj)} values for {n} sizes")
            else:
                for j, v in enumerate(obj):
                    walk(v, f"{path}[{j}]")
    for key in ("pieces", "necks", "neckbands", "measurements"):
        walk(t.data.get(key, {}), key)
    if out:
        return out

    ends: dict[str, list[int]] = {}
    for name, p in t.pieces.items():
        sides = 1 if p.get("half") else 2
        res = []
        for i, size in enumerate(t.sizes):
            st = pick(p["cast_on"], i)
            rows = pick(p["body_rows"], i)
            inc = p.get("increase")
            if inc:
                st += sides * pick(inc["times"], i)
                if st != pick(inc["stitches_after"], i):
                    out.append(f"{name} {size}: {st} stitches after increasing, "
                               f"booklet says {pick(inc['stitches_after'], i)}")
                need = pick(inc["first"], i) + pick(inc["every"], i) * (pick(inc["times"], i) - 1)
                if need > rows:
                    out.append(f"{name} {size}: increases need {need} rows, body has {rows}")
            r = 0
            for op in p["armhole"]:
                kind = op["op"]
                if kind == "cast_off":
                    st -= sides * pick(op["stitches"], i)
                elif kind == "decrease":
                    st -= sides * pick(op["times"], i)
                    r += op["every"] * pick(op["times"], i)
                elif kind == "straight_to":
                    if r > pick(op["row"], i):
                        out.append(f"{name} {size}: row {r} is past 'straight to' {pick(op['row'], i)}")
                    r = pick(op["row"], i)
                elif kind == "shoulder":
                    st -= sides * pick(op["stitches"], i) * pick(op["times"], i)
                    r += 2 * pick(op["times"], i)
                elif kind == "expect_stitches":
                    if st != pick(op["stitches"], i):
                        out.append(f"{name} {size}: {st} stitches, booklet says {pick(op['stitches'], i)}")
                else:
                    out.append(f"{name}: unknown step {kind}")
            if "total_rows" in p:
                slack = pick(p["total_rows"], i) - r
                if slack not in (0, 1, 2):
                    out.append(f"{name} {size}: shaping takes {r} rows, booklet says {pick(p['total_rows'], i)}")
            if "remaining" in p and st != pick(p["remaining"], i):
                out.append(f"{name} {size}: {st} stitches remain, booklet says {pick(p['remaining'], i)}")
            res.append(st)
        ends[name] = res

    last = 2 if t.construction == "raglan" else 0   # raglan fronts bind off the last 2 stitches
    for name, k in t.necks.items():
        garment = name.split("_")[0]
        for i, size in enumerate(t.sizes):
            removed = pick(k["centre"], i) + (2 if garment == "jumper" else 1) * pick(k["times"], i)
            if garment == "jumper":
                have = ends["jumper_back"][i]
                if removed + last != have:
                    out.append(f"{name} {size}: neck opening {removed} + {last} does not match back neck {have}")
            else:
                have = ends["cardigan_front"][i]
                if removed + last != have:
                    out.append(f"{name} {size}: neck removes {removed}, leaving {have - removed} stitches, "
                               f"expected {last}")
    return out


@lru_cache(maxsize=None)
def load_all() -> dict[str, Template]:
    out = {}
    for f in sorted(DATA_DIR.glob("*.json")):
        t = Template(json.loads(f.read_text(encoding="utf-8")))
        out[t.id] = t
    return dict(sorted(out.items(), key=lambda kv: (kv[1].construction, kv[1].ply)))


def get(template_id: str) -> Template:
    return load_all()[template_id]
