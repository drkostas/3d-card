"""Test pieces cut out of a finished card, and a check that each prints as the card prints there.

A fit coupon drawn by its own code is a copy of a joint, and a copy can differ from the joint on the
card in ways nobody thought to compare: the socket's depth, what surrounds it, which way it faces on
the plate. A fit found on such a coupon then does not hold on the card. The cure is to test the card
itself. `column` cuts a block straight down to the plate out of the card's meshes, at the height the
block has on the card, so the slicer cuts the same layers through it. `region_match` then reads the
two sliced files and says, layer by layer, whether the lines printed inside the block are the lines
the full card prints there. Only the cut faces differ (the slicer puts a wall where the block was
cut), so a margin inside the block's edge is left out of the comparison.

Two things a block cannot copy from the card are measured instead of assumed. `layer_seconds` gives
each layer's printing time, since a small piece finishes a layer faster than the whole card and the
slicer slows down a layer that is too quick. And a block moved on the plate can meet the sparse
infill's grid at another phase, which `region_match` reports per feature, so the walls (which decide
a fit) can be judged apart from the infill.
"""
from __future__ import annotations

import math
import re

import numpy as np

from .slicecheck import WALLS, _readable        # the walls decide a fit
from .threemf import as_solid



def column(meshes: dict, box, z_top: float | None = None) -> dict:
    """Each mesh cut to the block over `box` (x0, y0, x1, y1), from below the plate to `z_top` (the
    meshes' top if None). Heights are kept, so the block prints the card's own layers. Meshes with
    nothing in the block are left out, and one that is not a closed solid is refused by name, because a
    cut through it comes back empty."""
    import trimesh
    x0, y0, x1, y1 = (float(v) for v in box)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"empty box {box}")
    lo = min(float(m.bounds[0][2]) for m in meshes.values()) - 1.0
    hi = (max(float(m.bounds[1][2]) for m in meshes.values()) if z_top is None else float(z_top))
    cutter = trimesh.creation.box(extents=[x1 - x0, y1 - y0, hi - lo])
    cutter.apply_translation([(x0 + x1) / 2.0, (y0 + y1) / 2.0, (lo + hi) / 2.0])
    out = {}
    for name, m in meshes.items():
        b0, b1 = m.bounds
        if b1[0] <= x0 or b0[0] >= x1 or b1[1] <= y0 or b0[1] >= y1:
            continue
        # A card welds many parts into one mesh, and two parts touching along a line leave edges shared
        # by more than two faces. The slicer prints such a mesh, so the cut must take it too: the
        # boolean is asked not to refuse it, and its volume is checked against a cut by planes in the
        # tests.
        got = trimesh.boolean.intersection([as_solid(m, name), cutter], check_volume=False)
        if got is not None and not got.is_empty and got.volume > 1e-6:
            out[name] = got
    return out


def _strips(segs, width):
    import shapely
    if not segs:
        return shapely.Polygon()
    lines = [shapely.LineString([(a, b), (c, d)]) for a, b, c, d in segs if (a, b) != (c, d)]
    return shapely.union_all([ln.buffer(width / 2.0, cap_style="round") for ln in lines]) if lines \
        else shapely.Polygon()


def region_match(full: dict, piece: dict, box, shift=(0.0, 0.0), margin: float = 1.2,
                 width: float = 0.42, full_features: dict | None = None,
                 piece_features: dict | None = None, only=None, tol: float = 0.05,
                 region=None) -> dict:
    """How far the lines printed inside `box` differ between the full card and the cut block.

    `full` and `piece` are `slicecheck.toolpath(..., every=...)` dicts (layer z to segments). The
    block was moved by `shift` (dx, dy) on its own plate, so its lines are moved back first. Only the
    part of `box` more than `margin` inside its edge is compared, since the cut faces print a wall the
    card does not have there. Give `full_features`/`piece_features` (toolpath's `features` dicts) and
    `only` (a tuple of feature names, e.g. `WALLS`) to compare those features alone.

    Each layer's lines are drawn as strips `width` wide, and the reading is the area printed in one
    file and not the other, over the area printed in either. `ok` is True when no layer passes `tol`
    and both files print the same layers inside the box.

    `region` (a shapely shape in the card's plate coordinates) narrows the comparison to the joint
    itself, for example a circle round a socket: the block's edge cuts through neighbouring parts, and
    a sliver of a neighbour left at the edge prints differently from the whole of it."""
    import shapely
    x0, y0, x1, y1 = (float(v) for v in box)
    inner = shapely.box(x0 + margin, y0 + margin, x1 - margin, y1 - margin)
    if region is not None:
        inner = inner.intersection(region)
    if inner.is_empty:
        raise ValueError(f"box {box} has nothing left inside a margin of {margin} mm")
    dx, dy = float(shift[0]), float(shift[1])

    def pick(every, feats, z, move):
        segs = every.get(z, [])
        if only is not None and feats is not None:
            segs = [s for s, f in zip(segs, feats.get(z, [])) if f in only]
        if move:
            segs = [(a - dx, b - dy, c - dx, d - dy) for a, b, c, d in segs]
        lo_x, lo_y, hi_x, hi_y = inner.bounds
        return [s for s in segs if not (max(s[0], s[2]) < lo_x - width or min(s[0], s[2]) > hi_x + width or
                                         max(s[1], s[3]) < lo_y - width or min(s[1], s[3]) > hi_y + width)]

    rows, only_full, only_piece = [], [], []
    for z in sorted(set(full) | set(piece)):
        a = _strips(pick(full, full_features, z, False), width).intersection(inner)
        b = _strips(pick(piece, piece_features, z, True), width).intersection(inner)
        if a.is_empty and b.is_empty:
            continue
        if b.is_empty:
            only_full.append(z)
        elif a.is_empty:
            only_piece.append(z)
        both = a.union(b).area
        diff = a.symmetric_difference(b).area
        rows.append((z, round(diff / both, 4) if both > 0 else 0.0, round(diff, 3)))
    worst = max(rows, key=lambda r: r[1]) if rows else (None, 0.0)
    worst = worst[:2]
    return {"layers": len(rows), "worst": worst, "worst_mm2": max((r[2] for r in rows), default=0.0),
            "mean": round(float(np.mean([r[1] for r in rows])), 4) if rows else 0.0,
            "only_full": only_full, "only_piece": only_piece, "per_layer": [r[:2] for r in rows],
            "ok": bool(rows) and worst[1] <= tol and not only_full and not only_piece}


def layer_seconds(gcode: str) -> dict:
    """Layer z to the seconds the printer spends moving on that layer, from each move's length and
    feed rate. Acceleration is left out, so this is a lower bound and good for comparing two slices
    of the same printer and settings, not for a clock."""
    out, z, t = {}, None, 0.0
    x = y = 0.0
    f = 3000.0
    num = r"-?(\d+\.?\d*|\.\d+)"
    for line in _readable(gcode).splitlines():
        if line.startswith("; CHANGE_LAYER"):
            if z is not None:
                out[z] = out.get(z, 0.0) + t
            t = 0.0
            continue
        if line.startswith("; Z_HEIGHT:"):
            z = round(float(line.split(":")[1]), 3)
            continue
        if not line[:3] in ("G0 ", "G1 ", "G2 ", "G3 "):
            continue
        code = line.split(";", 1)[0]
        vals = dict((w[0], float(w[1:])) for w in code.split()[1:]
                    if len(w) > 1 and w[0] in "XYFIJ" and re.fullmatch(num, w[1:]))
        f = vals.get("F", f)
        nx, ny = vals.get("X", x), vals.get("Y", y)
        if line[:2] in ("G2", "G3"):
            # an arc's length, not its chord: a full circle ends where it starts
            cx, cy = x + vals.get("I", 0.0), y + vals.get("J", 0.0)
            r = math.hypot(x - cx, y - cy)
            a0, a1 = math.atan2(y - cy, x - cx), math.atan2(ny - cy, nx - cx)
            sweep = (a0 - a1) if line[:2] == "G2" else (a1 - a0)
            sweep = sweep % (2 * math.pi) or 2 * math.pi
            length = r * sweep
        else:
            length = math.hypot(nx - x, ny - y)
        if f > 0:
            t += length / (f / 60.0)
        x, y = nx, ny
    if z is not None:
        out[z] = out.get(z, 0.0) + t
    return {k: round(v, 2) for k, v in out.items()}


def best_shift(full: dict, piece: dict, boxes, shift, span: float = 0.2, **kw):
    """The plate move that lines the blocks' lines up best with the card's, searched round `shift`.

    The slicer moves each file on its plate, and reading that move back from the outline of the first
    layer is good to about a tenth of a millimetre, which is a quarter of a line. All blocks share one
    plate, so one move is searched for all of them together: a move cannot make a block of another
    size match, so this lines the files up without hiding a difference in a block. It searches a
    coarse grid and then a fine one round the best, down to `span` / 16. Returns (dx, dy, mean
    mismatch)."""
    best = (shift[0], shift[1], None)
    for half, st in ((span, span / 4.0), (span / 4.0, span / 16.0)):
        steps = np.arange(-half, half + 1e-9, st)
        cx, cy = best[0], best[1]
        for ddx in steps:
            for ddy in steps:
                s = (cx + ddx, cy + ddy)
                m = float(np.mean([region_match(full, piece, b, shift=s, **kw)["mean"] for b in boxes]))
                if best[2] is None or m < best[2]:
                    best = (s[0], s[1], m)
    return best
