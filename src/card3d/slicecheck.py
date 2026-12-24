"""Read a sliced plate back and check it against the card it was sliced from.

A slicer can drop an override, slice for the wrong plate, start a card in the air, or leave a thin
part out, and none of that shows in the slicer's own summary. This module reads the G-code 3MF that
Bambu Studio and OrcaSlicer write (`read_3mf`), the settings block in the G-code (`settings_in`)
and the extrusion moves of every layer (`toolpath`, arcs included), and checks them against the
card's mesh (`check`, `coverage`):

- every setting you asked for is in the G-code,
- the slice is for the plate you meant,
- each filament prints on the nozzle you meant (`nozzles_used`),
- the first layer carries more filament than any other layer, since a card that starts in the air
  lays a few mm on layer 1 and hundreds on layer 4,
- every island of the card on the plate gets first-layer lines and a brim ring (with no brim asked
  for, first-layer lines and no brim line anywhere, and the first layer need not be the largest),
- each piece of the card, cut every few layers, has its walls drawn.

The slicer may move and turn the card on the plate. `placed_as_sliced` finds the quarter turn and
the move that put it there, so the checks read the card where it was printed. `parts_as_sliced`
places each part the same way, and `part_at` names the part at a spot on the plate, for reading a
camera picture of the finished print.

    sliced = read_3mf("card.gcode.3mf")
    card, turns = placed_as_sliced(card, sliced)
    report = check(sliced, card, overrides={"brim_width": "5"}, bed_type="Textured PEI Plate")
    report["uncovered"] = coverage(card, sliced, report["shift_mm"])
"""
import io
import pathlib
import re
import zipfile

import numpy as np

def read_3mf(path: pathlib.Path) -> dict:
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        gcode = z.read(next(n for n in names if n.endswith("plate_1.gcode"))).decode("utf-8", "replace")
        info = z.read("Metadata/slice_info.config").decode() if "Metadata/slice_info.config" in names else ""
        png = z.read("Metadata/plate_1.png") if "Metadata/plate_1.png" in names else None
    return {"gcode": gcode, "slice_info": info, "plate_png": png}


def settings_in(gcode: str) -> dict:
    """The `; key = value` settings block the slicer writes into the G-code."""
    return {m.group(1): m.group(2).strip() for m in re.finditer(r"^; ([a-z0-9_]+) = (.*)$", gcode, re.M)}


def nozzles_used(gcode: str) -> dict:
    """{filament number: extruder number}, both counted from 1, read from the G-code's moves.

    On a two-nozzle Bambu printer (the X2D) the slicer starts each nozzle with a line
    `M620.17 T<physical nozzle> S<temperature> L<filament index>`, and `; physical_extruder_map`
    turns the physical nozzle back into the extruder the slicer counts (1 is the left one on the
    X2D). Read the nozzle here rather than from the `filament_map` setting: a slicer can write
    `filament_map` into the file and still slice with another map, so the setting says what was
    asked and these lines say what will print.
    """
    st = settings_in(gcode)
    phys = [int(v) for v in st.get("physical_extruder_map", "").split(",") if v.strip().lstrip("-").isdigit()]
    used = {}
    for m in re.finditer(r"^\s*M620\.17 T(\d+)\b[^\n]*?\bL(-?\d+)", gcode, re.M):
        t, f = int(m.group(1)), int(m.group(2))
        if f < 0:
            continue
        used[f + 1] = (phys.index(t) if t in phys else t) + 1
    return used


def _arc(x, y, nx, ny, i, j, clockwise, step_mm=0.5):
    """The points along a G2/G3 arc from (x, y) to (nx, ny) about the centre (x + i, y + j)."""
    import math
    cx, cy = x + i, y + j
    r = math.hypot(i, j)
    a0 = math.atan2(y - cy, x - cx)
    a1 = math.atan2(ny - cy, nx - cx)
    if clockwise:
        sweep = (a0 - a1) % (2 * math.pi) or 2 * math.pi
        sweep = -sweep
    else:
        sweep = (a1 - a0) % (2 * math.pi) or 2 * math.pi
    n = max(2, int(abs(sweep) * r / step_mm) + 1)
    return [(cx + r * math.cos(a0 + sweep * k / (n - 1)), cy + r * math.sin(a0 + sweep * k / (n - 1)))
            for k in range(n)]


def _readable(gcode: str) -> str:
    """The G-code as every reader here takes it: with layer comments, and with relative extrusion.

    The readers find a layer by its `; CHANGE_LAYER` line. G-code that marks its layers in another way
    (`;LAYER_CHANGE`, `;LAYER:0`) has none, and every reading of it came back empty, which looks the
    same as a clean slice, so it raises `ValueError`. So does a text in which no move lays a line (an
    empty file, or one cut off in the start code), and one whose only lines come before the first layer
    (the purge line of the start code).

    After `M82` the E value is the filament's running total and not the filament of one move. Each E
    is then written as what its own move pushes, following the resets (`G92 E0`), and the rest of the
    text is unchanged."""
    lays = re.compile(r"^G[123] (?=[^;\n]*\b[XYIJ])[^;\n]*\bE[\d.]*[1-9]", re.M)
    if not lays.search(gcode):
        raise ValueError("no move in this G-code lays a line, so there is no slice in it to read")
    if "; CHANGE_LAYER" not in gcode:
        raise ValueError("this G-code has no '; CHANGE_LAYER' lines, so its layers cannot be read. "
                         "Bambu Studio and OrcaSlicer write them for a Bambu Lab printer")
    if not lays.search(gcode, gcode.index("; CHANGE_LAYER")):
        raise ValueError("no move after the first '; CHANGE_LAYER' lays a line, so every layer of this "
                         "G-code is empty")
    if not re.search(r"^M82\b", gcode, re.M):
        return gcode
    out, absolute, at = [], False, 0.0
    for line in gcode.splitlines():
        word = line[:3]
        if word == "M82":
            absolute = True
            continue
        if word == "M83":
            absolute = False
        elif word in ("G0 ", "G1 ", "G2 ", "G3 ", "G92"):
            code, mark, note = line.partition(";")
            m = re.search(r"\bE(-?(?:\d+\.?\d*|\.\d+))", code)
            if m and word == "G92":
                at = float(m.group(1))
            elif m and absolute:
                e = float(m.group(1))
                line = f"{code[:m.start()]}E{e - at:.5f}{code[m.end():]}{mark}{note}"
                at = e
            elif m:
                at += float(m.group(1))
            elif word == "G92" and not re.search(r"\b[A-Z]-?[\d.]", code[3:]):
                at = 0.0                              # G92 with no letters sets every axis to 0
        out.append(line)
    return "\n".join(out) + "\n"


#: features that print the prime tower, not the card: left out of every reading of the card
TOWER_FEATURES = ("Prime tower", "Wipe tower")


def toolpath(gcode: str, every: dict | None = None, features: dict | None = None):
    """Per layer: (z, filament mm) and the first layer's extrusion segments with their feature. Pass
    a dict as `every` to have each layer's extrusion segments put in it, keyed by the layer's z.

    Only moves that lay a line count. A push of filament with no move (the slicer's re-prime after
    a retraction) is left out of both the segments and the filament. It marks no place the card is
    printed, and the one written at the prime tower before the tower's feature tag would read as a dot
    of the card beside the tower and widen the card's outline.

    The prime tower of a slice in two or more colours is left out (`TOWER_FEATURES`): it is not part
    of the card, so it would pull `placed_as_sliced` off the card, and each colour change purges into
    it, which would make a layer with a change read as the largest. What the start code prints before
    the first layer change (a purge line) is left out for the same reason.

    Pass a dict as `features` too to have each segment's feature put in it, in the same order as
    `every`'s segments for that layer."""
    layers, segs = [], []
    x = y = z = 0.0
    feature, layer = "", 0
    cur = 0.0
    for line in _readable(gcode).splitlines():
        if line.startswith("; CHANGE_LAYER"):
            if layer:
                layers.append((z, cur))
            layer += 1
            cur = 0.0
            continue
        if line.startswith("; Z_HEIGHT:"):
            z = float(line.split(":")[1])
            continue
        if line.startswith("; FEATURE:"):
            feature = line.split(":", 1)[1].strip()
            continue
        if not (line.startswith("G1 ") or line.startswith("G0 ") or line.startswith("G2 ") or line.startswith("G3 ")):
            continue
        code = line.split(";", 1)[0]
        vals = dict((w[0], float(w[1:])) for w in code.split()[1:] if len(w) > 1 and w[0] in "XYZEIJ" and
                    re.fullmatch(r"-?(\d+\.?\d*|\.\d+)", w[1:]))   # Bambu writes .0321, no leading zero
        nx, ny = vals.get("X", x), vals.get("Y", y)
        e = vals.get("E", 0.0)
        # A push of filament with no move lays no line. The slicer writes one after each travel to
        # take back the retraction, and the one before the prime tower's feature tag still carries
        # the card's feature, so read as a line it was a dot of the card where the tower stands.
        laid = line[:2] in ("G2", "G3") or (nx, ny) != (x, y)
        # Lines laid before the first layer change are the printer's own start code. Several printers
        # draw a purge line there, and filed as a layer at height 0 it stood under the card's first
        # layer, which then read as printed in the air from end to end.
        if layer and e > 0 and laid and feature not in TOWER_FEATURES:
            cur += e
            # Round walls are arcs. The slicer fits arcs (G2 clockwise, G3 counter-clockwise, centre
            # at I, J from the start), and a full circle is one arc that ends where it starts: read as
            # a straight move it has no length, and a round part's wall would vanish from the check.
            pts = _arc(x, y, nx, ny, vals.get("I", 0.0), vals.get("J", 0.0), line.startswith("G2")) \
                if line[:2] in ("G2", "G3") else [(x, y), (nx, ny)]
            for (a, b), (c, d) in zip(pts[:-1], pts[1:]):
                if layer == 1:
                    segs.append((a, b, c, d, feature))
                if every is not None:
                    every.setdefault(round(z, 3), []).append((a, b, c, d))
                    if features is not None:
                        features.setdefault(round(z, 3), []).append(feature)
        x, y = nx, ny
    if layer:
        layers.append((z, cur))
    return layers, segs


#: how far from an island's outline its own brim may start, in mm, on top of the slice's `brim_object_gap`
BRIM_NEAR_MM = 1.0

#: features that draw a part's outline and its holes
WALLS = ("Outer wall", "Inner wall", "Overhang wall")

#: features printed in the air on purpose, left out of `in_air`'s count (still read as support)
BRIDGES = ("Bridge", "Internal Bridge")


def in_air(gcode: str, layers: int = 12, line_w: float = 0.42, res: float = 0.2,
           skip=BRIDGES) -> dict:
    """How much each of the first `layers` layers prints with nothing under it, read from the G-code.

    Every line is laid on a grid of `res` mm cells, `line_w` wide. A cell of layer k counts as in the
    air when no line of any layer below it lies within one line width. Bridges are in the air by
    design and the slicer prints them as such, so they are left out of the count (`skip`). A part
    lying on its round side shows here: from its second layer its sides grow past its first layer
    with nothing under them, droop, curl and are caught by the nozzle. Returns `per_layer_mm2` (from
    layer 2), `total_mm2`, and `where`, the largest patches as (x, y, mm2), largest first."""
    from scipy import ndimage
    every, feats = {}, {}
    toolpath(gcode, every, feats)
    zs = sorted(every)[:layers]
    if not zs:
        return {"per_layer_mm2": [], "total_mm2": 0.0, "where": []}
    allseg = np.vstack([np.asarray(every[z], float).reshape(-1, 4) for z in zs])
    lo = np.minimum(allseg[:, :2], allseg[:, 2:]).min(axis=0) - 2.0
    hi = np.maximum(allseg[:, :2], allseg[:, 2:]).max(axis=0) + 2.0
    shape = (int((hi[1] - lo[1]) / res) + 1, int((hi[0] - lo[0]) / res) + 1)
    grow = max(0, int(round(line_w / 2.0 / res)))

    def lay(segs):
        g = np.zeros(shape, bool)
        for x0, y0, x1, y1 in segs:
            n = max(2, int(np.hypot(x1 - x0, y1 - y0) / (res / 2.0)) + 1)
            xs = ((np.linspace(x0, x1, n) - lo[0]) / res).astype(int)
            ys = ((np.linspace(y0, y1, n) - lo[1]) / res).astype(int)
            g[ys, xs] = True
        return ndimage.binary_dilation(g, iterations=grow) if grow else g

    below = lay(every[zs[0]])
    per, air_all = [], np.zeros(shape, bool)
    reach = max(1, int(round(line_w / res)))
    for z in zs[1:]:
        segs = every[z]
        f = feats.get(z, [""] * len(segs))
        counted = lay([sg for sg, ft in zip(segs, f) if ft not in skip])
        air = counted & ~ndimage.binary_dilation(below, iterations=reach)
        per.append(round(float(air.sum()) * res * res, 1))
        air_all |= air
        below |= lay(segs)
    lab, n = ndimage.label(ndimage.binary_dilation(air_all, iterations=reach))
    where = []
    for i in range(1, n + 1):
        cells = (lab == i) & air_all
        a = float(cells.sum()) * res * res
        if a >= 1.0:
            ys, xs = np.nonzero(cells)
            where.append((round(float(xs.mean() * res + lo[0]), 1), round(float(ys.mean() * res + lo[1]), 1),
                          round(a, 1)))
    where.sort(key=lambda w: -w[2])
    return {"per_layer_mm2": per, "total_mm2": round(float(sum(per)), 1), "where": where[:20]}


def overhangs(gcode: str, lookback: int = 2, line_w: float = 0.42, res: float = 0.2,
              skip=BRIDGES, min_mm2: float = 1.0) -> list:
    """Every patch of every layer printed with nothing under it, read from the G-code.

    `in_air` reads the first layers for a card's footing, and it counts a line as held when any
    lower layer printed near it at any height. That misses a ledge over a hollow, because the
    hollow's floor was printed earlier, and anything above its window. This reading compares each
    layer only with the `lookback` layers right under it, over every layer. Two is the default, so
    a part that starts one empty layer over a peel-off sheet (the usual gap above a support) still
    counts as held, while a ledge, a lip or a tube that starts in mid air does not. Bridges are left
    out (`skip`), since the slicer lays them over air on purpose.

    Returns the patches of at least `min_mm2` as dicts {x, y, z, mm2}, largest first."""
    from scipy import ndimage
    every, feats = {}, {}
    toolpath(gcode, every, feats)
    zs = sorted(every)
    if len(zs) < 2:
        return []
    allseg = np.vstack([np.asarray(every[z], float).reshape(-1, 4) for z in zs])
    lo = np.minimum(allseg[:, :2], allseg[:, 2:]).min(axis=0) - 2.0
    hi = np.maximum(allseg[:, :2], allseg[:, 2:]).max(axis=0) + 2.0
    shape = (int((hi[1] - lo[1]) / res) + 1, int((hi[0] - lo[0]) / res) + 1)
    grow = max(0, int(round(line_w / 2.0 / res)))
    reach = max(1, int(round(line_w / res)))

    def lay(segs):
        g = np.zeros(shape, bool)
        for x0, y0, x1, y1 in segs:
            n = max(2, int(np.hypot(x1 - x0, y1 - y0) / (res / 2.0)) + 1)
            xs = ((np.linspace(x0, x1, n) - lo[0]) / res).astype(int)
            ys = ((np.linspace(y0, y1, n) - lo[1]) / res).astype(int)
            g[ys, xs] = True
        return ndimage.binary_dilation(g, iterations=grow) if grow else g

    recent = [lay(every[zs[0]])]
    out = []
    for z in zs[1:]:
        segs = every[z]
        f = feats.get(z, [""] * len(segs))
        held = np.logical_or.reduce(recent)
        counted = lay([sg for sg, ft in zip(segs, f) if ft not in skip])
        air = counted & ~ndimage.binary_dilation(held, iterations=reach)
        if air.any():
            lab, n = ndimage.label(ndimage.binary_dilation(air, iterations=reach))
            for i in range(1, n + 1):
                cells = (lab == i) & air
                a = float(cells.sum()) * res * res
                if a >= min_mm2:
                    ys, xs = np.nonzero(cells)
                    out.append({"x": round(float(xs.mean() * res + lo[0]), 1),
                                "y": round(float(ys.mean() * res + lo[1]), 1),
                                "z": round(float(z), 2), "mm2": round(a, 1)})
        recent = (recent + [lay(segs)])[-max(1, int(lookback)):]
    out.sort(key=lambda p: -p["mm2"])
    return out


#: two variants of a test closer than this in every printed size are one variant
SAME_PRINT_MM = 0.1


def _in_box(every: dict, z: float, lo, hi) -> np.ndarray:
    """Which extrusion segments of layer `z` have their middles in the box `lo` to `hi` (x and y)."""
    s = np.asarray(every.get(z, ()), dtype=float).reshape(-1, 4)
    c = (s[:, :2] + s[:, 2:]) / 2
    return (c[:, 0] > lo[0]) & (c[:, 0] < hi[0]) & (c[:, 1] > lo[1]) & (c[:, 1] < hi[1])


def _lines_in(every: dict, z: float, lo, hi) -> np.ndarray:
    """The extrusion segments of layer `z` whose middles lie in the box `lo` to `hi` (x and y)."""
    return np.asarray(every.get(z, ()), dtype=float).reshape(-1, 4)[_in_box(every, z, lo, hi)]


def lying_hole(every: dict, lo, hi, line_w: float = 0.42, features: dict | None = None) -> dict:
    """A hole through a part lying down, as the G-code prints it. `every` is what `toolpath` fills and
    `lo`, `hi` are the corners of the part on the plate, with the hole running along its longer side.
    A layer is open when no line passes within `line_w` of the hole's axis and there is a line on each
    side of it. The height moves only in whole layers (`open_layers`, `height`), so a test that varies
    this hole has to step whole layers. The width is the gap round the axis on the middle open layer,
    less one line.

    Give `features` (what `toolpath` fills beside `every`) for a part thick enough to have sparse
    infill. The space between two infill lines looks like a hole to the lines alone, so without the
    features a 2 mm hole in a 16 mm block read 4.8 mm. With them a layer is open only when the nearest
    line on each side of the axis is a wall, which is what bounds a hole. A layer in `every` that
    `features` does not have raises `ValueError`, since it would read as closed."""
    along_x = (hi[0] - lo[0]) > (hi[1] - lo[1])
    i = 1 if along_x else 0
    mid = (lo[i] + hi[i]) / 2
    zs = sorted(z for z in every if lo[2] < z <= hi[2] + 1e-6)
    if features is not None and any(z not in features for z in zs):
        raise ValueError("`features` has no entry for a layer in `every`. Fill both in the same toolpath call")
    gaps = {}
    for z in zs:
        keep = _in_box(every, z, lo, hi)
        s = np.asarray(every.get(z, ()), dtype=float).reshape(-1, 4)[keep]
        a, b = s[:, i] - mid, s[:, i + 2] - mid
        near = np.where(a * b <= 0, 0.0, np.minimum(np.abs(a), np.abs(b)))
        left, right = a + b < 0, a + b > 0
        if not left.any() or not right.any() or near.min() <= line_w:
            continue
        if features is not None:
            f = np.asarray(features.get(z, [""] * len(keep)), dtype=object)[keep]
            if any(f[side][np.argmin(near[side])] not in WALLS for side in (left, right)):
                continue
        gaps[z] = float(near[left].min() + near[right].min())
    if not gaps:
        return {"open_layers": 0, "height": 0.0, "width": 0.0}
    opened = list(gaps)
    step = min(b - a for a, b in zip(zs[:-1], zs[1:])) if len(zs) > 1 else 0.0
    return {"open_layers": len(opened), "height": round(len(opened) * step, 3),
            "width": round(gaps[opened[len(opened) // 2]] - line_w, 3)}


def standing_hole(every: dict, lo, hi, z: float, line_w: float = 0.42) -> dict:
    """A hole standing upright in a part whose round body fills `lo` to `hi`, read on the layer nearest
    `z`: the diameter is twice the nearest line to the centre, less half a line each side, and 0 where
    a line crosses the centre, so the hole is covered there."""
    near = min(every, key=lambda k: abs(k - z))
    s = _lines_in(every, near, lo, hi)
    c = (np.asarray(lo[:2], dtype=float) + np.asarray(hi[:2], dtype=float)) / 2
    a, d = s[:, :2], s[:, 2:] - s[:, :2]
    # the nearest point of each whole line, since a long line over the hole has both ends outside it
    t = np.clip(((c - a) * d).sum(axis=1) / np.maximum((d * d).sum(axis=1), 1e-12), 0.0, 1.0)
    r = np.linalg.norm(a + d * t[:, None] - c, axis=1)
    return {"diameter": max(0.0, round(2 * float(r.min()) - line_w, 3))}


def same_print(readings: dict, step: float = SAME_PRINT_MM) -> list:
    """The pairs of test variants the printer will not tell apart: closer than `step` in every printed
    size. `readings` maps a variant's name to one size or a tuple of sizes read from the G-code. Run it
    before printing a test that varies a size. Eight tubes stepped 0.04 mm in the model all printed the
    same height, with widths within 0.11 mm, and the print could not answer what it was made to ask."""
    names = list(readings)
    sizes = {n: np.atleast_1d(np.asarray(readings[n], dtype=float)) for n in names}
    return [(a, b) for k, a in enumerate(names) for b in names[k + 1:]
            if np.all(np.abs(sizes[a] - sizes[b]) < step)]


#: a move in the air shorter than this is a hop inside one part's outline, not a crossing
AIR_MIN_MM = 1.0
#: the spacing of the points a move is read at
AIR_STEP_MM = 0.2


def _sample(segs, step):
    """Points every `step` along each segment (x0, y0, x1, y1): their x and y, the segment each belongs
    to, how many each segment got, and each segment's length."""
    length = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    k = np.maximum(2, np.ceil(length / step).astype(int) + 1)
    owner = np.repeat(np.arange(len(segs)), k)
    start = np.repeat(np.cumsum(k) - k, k)
    f = (np.arange(int(k.sum())) - start) / np.repeat(k - 1, k)
    px = segs[owner, 0] + f * (segs[owner, 2] - segs[owner, 0])
    py = segs[owner, 1] + f * (segs[owner, 3] - segs[owner, 1])
    return px, py, owner, k, length


def travels(gcode: str, line_w: float = 0.42) -> dict:
    """How much the nozzle moves without printing, layer by layer, and how much of it is in open air.

    A plate of many separate parts is printed by jumping between them on every layer. Each jump is a
    pull-back of the filament, a move, and a restart, and a nozzle that oozes leaves a string across
    the gap or a blob where it starts again. For each layer this counts the pull-backs (`retracts`),
    the moves that print nothing (`travels`, with their length `travel_mm`), and the part of those
    moves that runs over no line printed in that layer (`air_mm`, read against the layer's own lines
    widened to `line_w`, on a grid of cells a third of a line wide). A move with more than `AIR_MIN_MM` of it in the air is a `crossing`.
    Two slices of the same plate can be compared by these numbers before either is printed.
    """
    per = []
    x = y = z = 0.0
    layer = 0
    lines, moves, retracts, pulled = [], [], 0, False

    def close():
        if not layer:
            return
        air, crossings = 0.0, 0
        if moves:
            # The layer's printed lines go on a grid of cells a third of a line wide: points every sixth
            # line along each line mark their cell, and one cell of growth gives the line its width.
            # Each move is then read at points every AIR_STEP_MM, all at once, as the share of them
            # on no marked cell.
            cell = line_w / 3.0
            m = np.asarray(moves, float)
            mpx, mpy, owner, k, length = _sample(m, AIR_STEP_MM)
            if lines:
                segs = np.asarray([(a, b, c, d) for pts in lines for (a, b), (c, d) in zip(pts[:-1], pts[1:])], float)
                lx, ly, _o, _k, _l = _sample(segs, cell / 2.0)
                x0, y0 = min(lx.min(), mpx.min()) - 2 * cell, min(ly.min(), mpy.min()) - 2 * cell
                nx_ = int((max(lx.max(), mpx.max()) - x0) / cell) + 3
                ny_ = int((max(ly.max(), mpy.max()) - y0) / cell) + 3
                grid = np.zeros((nx_, ny_), bool)
                grid[((lx - x0) / cell).astype(int), ((ly - y0) / cell).astype(int)] = True
                grown = grid.copy()
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                    grown |= np.roll(np.roll(grid, dx, 0), dy, 1)
                inside = grown[((mpx - x0) / cell).astype(int), ((mpy - y0) / cell).astype(int)]
            else:
                inside = np.zeros(len(mpx), bool)
            out = np.bincount(owner, weights=~inside, minlength=len(m)) / k * length
            air = float(out.sum())
            crossings = int((out > AIR_MIN_MM).sum())
        per.append({"z": round(z, 3), "retracts": retracts, "travels": len(moves),
                    "travel_mm": round(sum(float(np.hypot(c - a, d - b)) for a, b, c, d in moves), 1),
                    "air_mm": round(air, 1), "crossings": crossings})

    for line in _readable(gcode).splitlines():
        if line.startswith("; CHANGE_LAYER"):
            close()
            layer += 1
            lines, moves, retracts, pulled = [], [], 0, False
            continue
        if line.startswith("; Z_HEIGHT:"):
            z = float(line.split(":")[1])
            continue
        if not (line.startswith("G1 ") or line.startswith("G0 ") or line.startswith("G2 ") or line.startswith("G3 ")):
            continue
        code = line.split(";", 1)[0]
        vals = dict((w[0], float(w[1:])) for w in code.split()[1:] if len(w) > 1 and w[0] in "XYZEIJ" and
                    re.fullmatch(r"-?(\d+\.?\d*|\.\d+)", w[1:]))
        nx, ny = vals.get("X", x), vals.get("Y", y)
        e = vals.get("E", 0.0)
        moved = (nx, ny) != (x, y)
        if layer:
            if e < 0:
                if not pulled:
                    retracts += 1
                pulled = True
            elif e > 0:
                pulled = False
                if moved:
                    pts = _arc(x, y, nx, ny, vals.get("I", 0.0), vals.get("J", 0.0), line.startswith("G2")) \
                        if line[:2] in ("G2", "G3") else [(x, y), (nx, ny)]
                    lines.append(pts)
            elif moved:
                moves.append((x, y, nx, ny))
        x, y = nx, ny
    close()
    return {"layers": per,
            "retracts": sum(p["retracts"] for p in per),
            "crossings": sum(p["crossings"] for p in per),
            "air_mm": round(sum(p["air_mm"] for p in per), 1),
            "worst_layer": max(per, key=lambda p: p["crossings"]) if per else None}


def _same(want, got: str | None) -> bool:
    """Whether a setting landed as wanted. A list is one value per extruder or filament, which the
    slicer writes joined by commas."""
    if got is None:
        return False
    g = got.strip().strip('"')
    if isinstance(want, (list, tuple)):
        parts = [x.strip() for x in g.split(",")]
        return len(parts) == len(want) and all(_same(w, x) for w, x in zip(want, parts))
    w = str(want).strip()
    if w == g:
        return True
    try:
        return all(abs(float(a) - float(w)) < 1e-6 for a in g.split(","))
    except ValueError:
        return False


def first_layer_islands(card, z=0.1):
    """The card's cross-section just above the plate, as shapely polygons (one per island)."""
    sec = card.section(plane_origin=[0, 0, float(card.bounds[0][2]) + z], plane_normal=[0, 0, 1])
    if sec is None:
        return []
    planar, T = sec.to_2D(to_2D=np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, -z], [0, 0, 0, 1.0]]),
                              normal=[0, 0, 1], check=False)
    return list(planar.polygons_full)


def plate_transform(card, sliced):
    """The move the slicer gave the card on the plate: (4x4 matrix, quarter turns), or (None, 0).

    A slicer turns a card a quarter when it fits the plate better, so a card lined up by a move alone
    can lie across its own toolpath, with islands that read as having no first layer. Each quarter
    turn whose outline is the size of the first layer's lines is tried, and the one with the most of
    those lines inside the card's outline wins, which also tells a turn from its half-turn twin.
    The matrix is a turn about the card's own origin followed by a move, so the same matrix places
    every part of the card (`parts_as_sliced`).
    """
    import trimesh
    from shapely.geometry import Point
    from shapely.affinity import translate
    from shapely.ops import unary_union
    _layers, segs = toolpath(sliced["gcode"])
    body = [sg for sg in segs if any(w in sg[4].lower() for w in ("wall", "surface", "infill", "gap"))]
    if not body:
        return None, 0
    bx = np.array([[a, b] for a, b, c, d, _f in body] + [[c, d] for a, b, c, d, _f in body])
    (gx0, gy0), (gx1, gy1) = bx.min(axis=0), bx.max(axis=0)
    mids = [Point((a + c) / 2, (b + d) / 2) for a, b, c, d, _f in body]
    best = None
    for k in range(4):
        turn = trimesh.transformations.rotation_matrix(k * np.pi / 2, [0, 0, 1])
        m = card.copy()
        m.apply_transform(turn)
        islands = first_layer_islands(m)
        if not islands:
            continue
        cx0, cy0, cx1, cy1 = unary_union(islands).bounds
        if abs((gx1 - gx0) - (cx1 - cx0)) >= 2.0 or abs((gy1 - gy0) - (cy1 - cy0)) >= 2.0:
            continue
        dx, dy = (gx0 + gx1) / 2 - (cx0 + cx1) / 2, (gy0 + gy1) / 2 - (cy0 + cy1) / 2
        inside = unary_union([translate(p, dx, dy) for p in islands])
        score = sum(1 for q in mids if inside.contains(q))
        if best is None or score > best[0]:
            best = (score, trimesh.transformations.translation_matrix([dx, dy, 0.0]) @ turn, k)
    return (best[1], best[2]) if best else (None, 0)


def placed_as_sliced(card, sliced):
    """The card turned and moved to where the slicer put it on the plate: (mesh, quarter turns).

    See `plate_transform`. Returns (card, 0) when no turn matches, and `check` then reports
    `lined_up` false.
    """
    matrix, turns = plate_transform(card, sliced)
    if matrix is None:
        return card, 0
    m = card.copy()
    m.apply_transform(matrix)
    return m, turns


def parts_as_sliced(parts: dict, card, sliced) -> dict:
    """Each part of the card where it was printed on the plate: {name: mesh}, in the slicer's
    plate coordinates. `parts` are the card's parts in the card's own frame, as the card was built.
    Use it to tell which part a spot on a camera picture of the plate is, with `part_at`. Empty
    when the card cannot be lined up with the slice.
    """
    matrix, _turns = plate_transform(card, sliced)
    if matrix is None:
        return {}
    out = {}
    for name, part in parts.items():
        m = part.copy()
        m.apply_transform(matrix)
        out[name] = m
    return out


def _xy_distance(mesh, x: float, y: float) -> float:
    """How far a point on the plate is from the mesh's shadow, in mm (0 inside the shadow)."""
    t = mesh.triangles[:, :, :2]
    p = np.array([x, y])
    a, b, c = t[:, 0], t[:, 1], t[:, 2]

    def cross(u, v):
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

    d1, d2, d3 = cross(b - a, p - a), cross(c - b, p - b), cross(a - c, p - c)
    inside = ((d1 >= 0) & (d2 >= 0) & (d3 >= 0)) | ((d1 <= 0) & (d2 <= 0) & (d3 <= 0))
    if inside.any():
        return 0.0
    best = np.inf
    for u, v in ((a, b), (b, c), (c, a)):
        e = v - u
        ll = np.maximum((e * e).sum(axis=1), 1e-12)
        s = np.clip(((p - u) * e).sum(axis=1) / ll, 0.0, 1.0)
        best = min(best, float(np.sqrt((((u + e * s[:, None]) - p) ** 2).sum(axis=1)).min()))
    return best


def part_at(placed: dict, x: float, y: float):
    """The part whose shadow on the plate is nearest the point (x, y): (name, distance in mm).

    `placed` is what `parts_as_sliced` returns. The distance is 0 when the point is over the part,
    so a large distance says the point is on the frame or the bare plate, not on a part.
    """
    if not placed:
        return None, float("inf")
    got = {name: _xy_distance(m, x, y) for name, m in placed.items()}
    name = min(got, key=got.get)
    return name, got[name]


def check(sliced: dict, card, overrides=None, bed_type=None, brim_width=None,
          air_max_mm2: float | None = None, overhang_max_mm2: float | None = None,
          cross_max_mm: float | None = None) -> dict:
    """Read a slice against its card: settings, plate, first layer, islands and brims.

    `sliced` is `read_3mf`'s result and `card` the mesh as it lies on the plate in the G-code's
    frame (see `placed_as_sliced`). `overrides` is {setting: wanted value}, each checked in the
    G-code's settings block. `bed_type` is the plate's name as the slicer writes it. `brim_width`
    (mm) is the brim asked for, by default the `brim_width` override or 5, and 0 means none.
    Returns a report whose `ok` is true only when every check passed.

    `in_air` is always read (see `in_air`). With `air_max_mm2` the slice fails when its first layers
    print more than that much with nothing under it.

    With `overhang_max_mm2` every layer is read too (see `overhangs`), and the slice fails when any
    one patch prints more than that with nothing in the two layers under it.

    With `cross_max_mm` the moves of each nozzle over parts printed by another filament are read
    (see `cross_travel`), and the slice fails when one nozzle travels more than that over them.

    A brim is wanted unless the overrides ask for `brim_type` `no_brim` or the brim width is 0. When
    it is wanted, every island needs a brim ring and the first layer has to be the largest. When it
    is not, an island needs only its first-layer lines, the first layer may be smaller than a later
    one (a card that is wider above its first layer), and no brim line may be printed (`brim_lines`). The largest
    layer is reported either way.
    """
    overrides = dict(overrides or {})
    gcode = sliced["gcode"]
    s = settings_in(gcode)
    landed = {k: {"want": str(v), "got": s.get(k), "ok": _same(v, s.get(k))} for k, v in overrides.items()}
    bed = {"want": bed_type, "got": s.get("curr_bed_type"),
           "ok": bed_type is None or s.get("curr_bed_type") == bed_type}
    layers, segs = toolpath(gcode)
    per_layer = [mm for _z, mm in layers]
    first_is_largest = bool(bool(per_layer) and per_layer[0] >= max(per_layer))
    brim_w = float(brim_width if brim_width is not None else overrides.get("brim_width", 5))
    brim_wanted = str(overrides.get("brim_type", "")).strip().strip('"') != "no_brim" and brim_w > 0

    from shapely.geometry import LineString, Point
    from shapely.affinity import translate
    islands = first_layer_islands(card)
    brim = [sg for sg in segs if "brim" in sg[4].lower()]
    # the card's own lines only: the printer's start sequence and any purge are not the card
    body = [sg for sg in segs if any(w in sg[4].lower() for w in ("wall", "surface", "infill", "gap"))]
    out_islands = []
    shift = None
    if islands and body:
        # line the card's first layer up with the G-code's by the middle of their outlines, and
        # refuse the reading if their sizes do not match (a card the slicer turned, unturned)
        bx = np.array([[a, b] for a, b, c, d, _f in body] + [[c, d] for a, b, c, d, _f in body])
        from shapely.ops import unary_union
        u = unary_union(islands)
        cx0, cy0, cx1, cy1 = u.bounds
        gx0, gy0 = bx.min(axis=0)
        gx1, gy1 = bx.max(axis=0)
        size_ok = abs((gx1 - gx0) - (cx1 - cx0)) < 2.0 and abs((gy1 - gy0) - (cy1 - cy0)) < 2.0
        shift = [float((gx0 + gx1) / 2 - (cx0 + cx1) / 2), float((gy0 + gy1) / 2 - (cy0 + cy1) / 2)]
        mids = [Point((a + c) / 2, (b + d) / 2) for a, b, c, d, _f in body]
        brims = [LineString([(a, b), (c, d)]) for a, b, c, d, _f in brim if (a, b) != (c, d)]
        # An island's own brim starts at its outline (a `brim_object_gap` away, when one is set). Looked
        # for over the whole brim width, an island whose brim is missing passed on its neighbour's.
        near = _number(s.get("brim_object_gap")) + BRIM_NEAR_MM
        for poly in sorted(islands, key=lambda p: -p.area):
            p = translate(poly, *shift)
            fed = sum(1 for m in mids if p.contains(m))
            ring = p.exterior.buffer(near)
            ringed = any(ring.intersects(b) for b in brims) if brims else False
            out_islands.append({"area_mm2": round(float(poly.area), 1), "first_layer_moves": fed,
                                "brim": bool(ringed)})
    else:
        size_ok = False
    info = sliced.get("slice_info") or ""
    pred = re.search(r'key="prediction" value="([\d.]+)"', info)
    weight = re.search(r'key="weight" value="([\d.]+)"', info)
    warnings = re.findall(r'<warning[^>]*msg="([^"]*)"', info)
    brim_ok = first_is_largest if brim_wanted else not brim
    air = in_air(gcode)
    air["max_mm2"] = air_max_mm2
    air["ok"] = air_max_mm2 is None or air["total_mm2"] <= air_max_mm2
    over = None
    if overhang_max_mm2 is not None:
        patches = overhangs(gcode)
        largest = patches[0]["mm2"] if patches else 0.0
        over = {"max_mm2": overhang_max_mm2, "largest_mm2": largest, "ok": largest <= overhang_max_mm2,
                "over_bar": [p for p in patches if p["mm2"] > overhang_max_mm2][:20], "patches": len(patches)}
    cross = None
    if cross_max_mm is not None:
        per = cross_travel(gcode)
        worst = max((r["over_other_mm"] for r in per.values()), default=0.0)
        cross = {"max_mm": cross_max_mm, "worst_mm": worst, "by_filament": per, "ok": worst <= cross_max_mm}
    ok = (all(v["ok"] for v in landed.values()) and bed["ok"] and brim_ok and size_ok and air["ok"]
          and (over is None or over["ok"]) and (cross is None or cross["ok"])
          and all(i["first_layer_moves"] > 0 and (i["brim"] or not brim_wanted) for i in out_islands)
          and bool(out_islands))
    return {"ok": bool(ok), "time_s": float(pred.group(1)) if pred else None,
            "grams": float(weight.group(1)) if weight else None, "layers": len(layers),
            "first_layer_mm": round(per_layer[0], 1) if per_layer else None,
            "largest_layer_mm": round(max(per_layer), 1) if per_layer else None,
            "first_layer_is_largest": first_is_largest, "brim_wanted": brim_wanted,
            "brim_lines": len(brim), "settings": landed, "bed": bed,
            "islands": out_islands, "lined_up": bool(size_ok), "shift_mm": shift, "slicer_warnings": warnings,
            "per_layer_mm": [round(v, 1) for v in per_layer], "in_air": air, "overhangs": over,
            "cross_travel": cross}


def _number(v, default: float = 0.0) -> float:
    """A setting as a number, the first one when it is a list per extruder."""
    try:
        return float(str(v).split(",")[0].strip().strip('"'))
    except ValueError:
        return default


def coverage(card, sliced, shift, line_w=0.42, step=5):
    """Every `step`-th layer, the card cut at that height and how much of each cut piece's walls (its
    outer two line widths, all of a thin piece) the sliced lines cover. A wall the slicer did not
    print reads near 0. Heights the card has above the last printed layer are read too, so a piece
    the slicer dropped is found when it is also the tallest. Returns the pieces under 60% covered,
    least covered first."""
    from shapely.geometry import LineString
    from shapely.ops import unary_union
    from shapely.affinity import translate
    every = {}
    toolpath(sliced["gcode"], every)
    z0 = float(card.bounds[0][2])
    low = []
    zs = sorted(every)
    if len(zs) > 1:
        pitch = float(np.median(np.diff(zs)))
        while zs[-1] + pitch <= float(card.extents[2]) + 1e-6:
            zs.append(round(zs[-1] + pitch, 3))
    for i, z in enumerate(zs):
        if i % step or z < 0.3:
            continue
        sec = card.section(plane_origin=[0, 0, z0 + z - 0.1], plane_normal=[0, 0, 1])
        if sec is None:
            continue
        try:
            planar, _T = sec.to_2D(to_2D=np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, -(z0 + z - 0.1)], [0, 0, 0, 1.0]]),
                                       normal=[0, 0, 1], check=False)
        except Exception:
            continue
        lines = [LineString([(a, b), (c, d)]) for a, b, c, d in every.get(z, []) if (a, b) != (c, d)]
        printed = unary_union([ln.buffer(line_w / 2, cap_style=2) for ln in lines])
        for poly in planar.polygons_full:
            p = translate(poly, *shift)
            if p.area < 0.5:
                continue
            # the walls only: the outer two line widths of the piece (all of a thin piece), since the
            # inside of a thick piece is sparse infill by design
            band = p.difference(p.buffer(-2 * line_w))
            if band.area < 0.3:
                continue
            got = band.intersection(printed).area / band.area
            if got < 0.6:
                c = p.representative_point()
                low.append({"z": round(z, 2), "area_mm2": round(float(p.area), 2), "covered": round(float(got), 2),
                            "at": [round(float(c.x - shift[0]), 1), round(float(c.y - shift[1]), 1)]})
    # A piece the card does not hold is the section's mistake, not the slicer's. Where two sheets of
    # a mesh touch along an edge, trimesh's section can close a loop with a straight chord, and the
    # "piece" it makes is air (a bore read as 0% printed while the G-code drew the whole band round
    # it). Each low piece is kept only if the card holds its own point at that height.
    if low:
        pts = np.array([[r["at"][0], r["at"][1], z0 + r["z"] - 0.1] for r in low])
        held = card.contains(pts)
        for r, h in zip(low, held):
            r["in_card"] = bool(h)
    return sorted([r for r in low if r.get("in_card", True)], key=lambda r: r["covered"])


def picture(card, sliced, rep, path: pathlib.Path):
    """The first layer as sliced over the card's own outline, beside the slicer's picture of the plate."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from shapely.affinity import translate
    _layers, segs = toolpath(sliced["gcode"])
    fig = plt.figure(figsize=(14, 7), dpi=110, facecolor="#16181b")
    ax = fig.add_subplot(1, 2, 1, facecolor="#16181b")
    for poly in first_layer_islands(card):
        p = translate(poly, *(rep["shift_mm"] or [0, 0]))
        xs, ys = p.exterior.xy
        ax.fill(xs, ys, color="#5a5f66", lw=0)
        for hole in p.interiors:                     # the frame's windows are open, not card
            hx, hy = hole.xy
            ax.fill(hx, hy, color="#16181b", lw=0)
    for a, b, c, d, f in segs:
        ax.plot([a, c], [b, d], color="#e8a33d" if "brim" in f.lower() else "#7fb2ff", lw=0.35)
    ax.set_aspect("equal")
    ax.set_title("first layer as sliced: the card in grey, its lines in blue, the brim in orange",
                 color="#e2e8ee", fontsize=10)
    ax.tick_params(colors="#9aa3ad")
    ax2 = fig.add_subplot(1, 2, 2, facecolor="#16181b")
    if sliced["plate_png"]:
        import matplotlib.image as mpimg
        ax2.imshow(mpimg.imread(io.BytesIO(sliced["plate_png"]), format="png"))
    ax2.axis("off")
    ax2.set_title(f"the slicer's own picture of the plate      {rep['time_s'] / 3600:.1f} h, {rep['grams']:.0f} g",
                  color="#e2e8ee", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def cross_travel(gcode: str, cell: float | None = None, width: float = 0.42) -> dict:
    """How far each filament's nozzle travels over what the other filaments printed, per layer.

    On a card in two colours a nozzle that moves over parts printed in the other colour can leave a
    drop of its own colour there (dark dots along the edges of a white frame, say). This reads every
    move that lays no line, by the filament active at the time (`T<n>` lines), and measures how much
    of it passes over a line another filament printed on the same layer or the one below. Each
    printed line counts as a strip as wide as the G-code's own `; LINE_WIDTH:` says (`width` until
    the first one), so a move inside a detail that runs beside the other colour's wall is not read
    as crossing it. Round walls, which the slicer writes as arcs (G2 and G3), are read along the arc.
    The prime tower is left out. Returns {filament: {"travel_mm", "over_other_mm",
    "worst_layers": [(z, mm), ...]}} with filaments counted from 0 as the G-code names them.
    `cell` is accepted for older callers and ignored: a grid read the same G-code as 3.4, 2.7 or
    1.8 m at cells of 1, 0.5 and 0.25 mm.
    """
    import re
    import shapely
    tool, z, x, y, feat, w = None, 0.0, 0.0, 0.0, "", float(width)
    lines: dict = {}
    moves = []
    for line in _readable(gcode).splitlines():
        if line.startswith("; Z_HEIGHT:"):
            z = round(float(line.split(":")[1]), 3)
            continue
        if line.startswith("; LINE_WIDTH:"):
            try:
                w = float(line.split(":")[1])
            except ValueError:
                pass
            continue
        if line.startswith("; FEATURE:"):
            feat = line[10:].strip()
            continue
        m = re.match(r"^T(\d+)\b", line)
        if m and int(m.group(1)) < 64:
            tool = int(m.group(1))
            continue
        if line[:3] not in ("G0 ", "G1 ", "G2 ", "G3 "):
            continue
        arc = line[:2] in ("G2", "G3")
        mx, my = re.search(r" X(-?[\d.]+)", line), re.search(r" Y(-?[\d.]+)", line)
        if not (mx or my or arc):
            continue
        X = float(mx.group(1)) if mx else x
        Y = float(my.group(1)) if my else y
        me = re.search(r" E(-?[\d.]+)", line)
        pts = [(x, y), (X, Y)]
        if arc:
            mi, mj = re.search(r" I(-?[\d.]+)", line), re.search(r" J(-?[\d.]+)", line)
            pts = _arc(x, y, X, Y, float(mi.group(1)) if mi else 0.0, float(mj.group(1)) if mj else 0.0,
                       line.startswith("G2"))
        steps = [(a, b, c, d) for (a, b), (c, d) in zip(pts[:-1], pts[1:])]
        if tool is not None:
            if me and float(me.group(1)) > 0:
                if feat not in TOWER_FEATURES:
                    lines.setdefault(z, {}).setdefault(tool, []).extend((*st, w) for st in steps)
            else:
                moves.extend((z, tool, *st) for st in steps)
        x, y = X, Y
    printed: dict = {}
    for zz, by_tool in lines.items():
        for tt, segs in by_tool.items():
            a = np.asarray(segs, float)
            strips = shapely.buffer(shapely.linestrings(np.stack([a[:, [0, 1]], a[:, [2, 3]]], axis=1)),
                                    a[:, 4] / 2.0, quad_segs=2)
            printed.setdefault(zz, {})[tt] = shapely.union_all(strips)
    zs = sorted(printed)
    prev = {zz: (zs[i - 1] if i else None) for i, zz in enumerate(zs)}
    others: dict = {}
    out: dict = {}
    for z, t, x0, y0, x1, y1 in moves:
        r = out.setdefault(t, {"travel_mm": 0.0, "over_other_mm": 0.0, "_layers": {}})
        d = float(np.hypot(x1 - x0, y1 - y0))
        r["travel_mm"] += d
        if d == 0:
            continue
        if (z, t) not in others:
            parts = [g for zz in (z, prev.get(z)) if zz is not None
                     for tt, g in printed.get(zz, {}).items() if tt != t]
            other = shapely.union_all(parts) if parts else None
            if other is not None:
                shapely.prepare(other)
            others[(z, t)] = other
        other = others[(z, t)]
        if other is None:
            continue
        over = float(shapely.intersection(shapely.linestrings([(x0, y0), (x1, y1)]), other).length)
        if over <= 0:
            continue
        r["over_other_mm"] += over
        r["_layers"][z] = r["_layers"].get(z, 0.0) + over
    for t, r in out.items():
        layers = r.pop("_layers")
        r["travel_mm"] = round(r["travel_mm"], 1)
        r["over_other_mm"] = round(r["over_other_mm"], 1)
        r["worst_layers"] = [(zz, round(v, 1)) for zz, v in sorted(layers.items(), key=lambda kv: -kv[1])[:5]]
    return out
