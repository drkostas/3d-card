"""Whether a loose part will stay on the plate, judged by the shape of its first layer, and mouse ears
for one that will not.

A part printed on its own (not held by runners to a frame) stays down only by its first layer. Its
area (`tosprue.bed_area`) is not enough to judge that. A rod laid on its flat side can have a first
layer of nearly 20 mm2, above the area where parts are starved, spread as a single strip 2 mm wide
and 17 mm long, under a round body that is more than twice as wide a millimetre higher. Such a part
peels from its ends as it cools, the nozzle catches it, and it is dragged across the plate.

`footing(mesh)` reads the first layer the way that failure happens: its widest solid spot (the
diameter of the largest circle that fits inside it), its length, and how much the part grows in the
first `RISE_MM` above the plate. `ears(mesh)` adds a one-layer disc at each end of the first layer,
the mouse ears printers peel off after printing, without changing the part's own shape.

⛔ EARS UNDER THE PART DO NOT COME OFF. The first ears were two layers thick and sat wholly under the
ends of a printed axle, and the person could not remove them. An ear is one layer and reaches only
`EAR_OVERLAP` under the tip, the rest of it beyond the part, so it holds the tip down and peels away.

    f = footing(axle)            # {"area_mm2", "width_mm", "length_mm", "growth", "narrow", "why"}
    if f["narrow"]:
        axle = ears(axle)        # two 7 mm discs, two layers thick, under its ends

`sheet(meshes)` is the other answer, for a whole card: one layer under everything, which the round
sides of the parts rest on while they print and which comes away from the card in one piece.
A part lying on its round side (a rod, a ball, a curved limb) stands on a narrow first layer, and
its sides grow outwards over the next millimetre with nothing under them. Without a brim those
sides droop and curl, the nozzle catches them, and the part is torn off the plate. A brim holds them,
but it is welded to every part and has to be cut away ring by ring. The sheet holds them the way a
support does: it keeps `SHEET_GAP_XY` away from every first-layer outline and the card is left
empty for `SHEET_GAP_Z` above it, so nothing is welded to it.

    sheet_mesh, (card, black), info = sheet([card, black])
"""
from __future__ import annotations

import numpy as np
import shapely
import trimesh
from shapely.geometry import Polygon
from shapely.ops import unary_union

#: a first layer whose widest solid spot is under this is a strip, not a foot
FOOT_MIN_W = 3.0
#: and it peels when it is also this many times longer than wide
FOOT_MAX_ASPECT = 4.0
#: or when the part above it grows to this many times the first layer's area within RISE_MM
FOOT_MAX_GROWTH = 2.0
#: how high above the plate the growth is read
RISE_MM = 1.0
#: mouse ear size: diameter and thickness (one 0.2 mm layer, so it peels off by hand)
EAR_D = 7.0
EAR_H = 0.2
#: how far an ear reaches under the part's tip; the rest of the disc lies beyond it
EAR_OVERLAP = 1.5


def _section(mesh, z):
    """The part's cross-section at height z above its lowest point, as one shapely geometry."""
    return _cut(mesh, float(mesh.bounds[0][2]) + z)


def _cut(mesh, z):
    """The mesh's cross-section at the absolute height z, as one shapely geometry.

    An outline inside another is the wall of a hole or a second body standing inside the first, and
    only the mesh tells which: its faces point away from the material. A place is solid when more
    bodies than holes lie over it."""
    if not float(mesh.bounds[0][2]) < z < float(mesh.bounds[1][2]):
        return Polygon()
    lines, faces = trimesh.intersections.mesh_plane(mesh, [0, 0, 1], [0, 0, z], return_faces=True)
    if not len(lines):
        return Polygon()
    polys, edges = [], []
    for loop in trimesh.load_path(lines).discrete:
        if len(loop) >= 3:
            ring = np.asarray(loop)[:, :2]
            p = Polygon(ring).buffer(0)
            if not p.is_empty:
                polys.append(p)
                k = int(np.argmax(np.linalg.norm(np.diff(ring, axis=0), axis=1)))
                left = np.array([ring[k][1] - ring[k + 1][1], ring[k + 1][0] - ring[k][0]])
                turn = np.sum(ring[:-1, 0] * ring[1:, 1] - ring[1:, 0] * ring[:-1, 1])
                edges.append((ring[k] + ring[k + 1]) / 2.0)
                edges.append(left if turn > 0 else -left)       # the way into the outline
    if mesh.is_winding_consistent:
        crossing = len(polys) > 1 and len(shapely.STRtree(polys).query(polys, predicate="overlaps")[0]) > 0
        met = _where_walls_meet(mesh, lines[:, :, :2], faces, crossing)
        if met is not None:
            return met
    if not polys:
        return Polygon()
    if len(polys) == 1:
        return polys[0]
    order = sorted(range(len(polys)), key=lambda i: -polys[i].area)
    at, inward = np.asarray(edges)[0::2][order], np.asarray(edges)[1::2][order]
    polys = [polys[i] for i in order]
    inside = [[] for _ in polys]
    for i, j in shapely.STRtree(polys).query(polys, predicate="within").T.tolist():
        if j < i:
            inside[i].append(j)
    if mesh.is_winding_consistent:
        from scipy.spatial import cKDTree
        near = cKDTree(lines[:, :, :2].mean(axis=1)).query(at)[1]
        # from the corners, because a mesh can carry face normals from before it was turned over
        t = np.asarray(mesh.vertices)[np.asarray(mesh.faces)[faces[near]]]
        out = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, :2] * (-1.0 if mesh.volume < 0 else 1.0)
        # an outline with nothing round it cannot be a hole, whichever way its faces point
        solid = [not inside[i] or float(out[i] @ inward[i]) < 0 for i in range(len(polys))]
    else:
        solid = [len(js) % 2 == 0 for js in inside]             # the faces say nothing, so by turns
    next_in = [[] for _ in polys]
    for k, js in enumerate(inside):
        for i in js:
            if len(js) == len(inside[i]) + 1:
                next_in[i].append(polys[k])
    kept = []
    for i, p in enumerate(polys):
        if sum(1 if solid[j] else -1 for j in (*inside[i], i)) > 0:
            kept.append(p.difference(unary_union(next_in[i])) if next_in[i] else p)
    return unary_union(kept)


def _where_walls_meet(mesh, segments, faces, crossing):
    """The cross-section when the walls of two bodies cross (`crossing`) or lie on each other, or None
    when no walls do, or when a body is inside out.

    An outline is then no longer wholly inside or outside another, and two walls in one place are one
    outline. So every piece of the plane is judged by itself: walking in from far away, each wall
    crossed is a step into a body or out of one, and the piece is solid when it is still inside one."""
    merged = trimesh.grouping.unique_rows(segments.reshape(-1, 2), digits=6)
    points, ends = segments.reshape(-1, 2)[merged[0]], merged[1].reshape(-1, 2)
    real = ends[:, 0] != ends[:, 1]
    ends, segments = ends[real], points[ends[real]]
    low, high = np.sort(ends, axis=1).astype(np.int64).T
    if not crossing and len(np.unique(low * len(points) + high)) == len(ends):
        return None
    # each wall runs with the material on its left. From the corners, because a mesh can carry face
    # normals from before it was turned over
    t = np.asarray(mesh.vertices)[np.asarray(mesh.faces)[faces[real]]]
    out = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, :2] * (-1.0 if mesh.volume < 0 else 1.0)
    along = segments[:, 1] - segments[:, 0]
    back = along[:, 1] * out[:, 0] - along[:, 0] * out[:, 1] < 0
    a = np.where(back[:, None], segments[:, 1], segments[:, 0])
    b = np.where(back[:, None], segments[:, 0], segments[:, 1])
    pieces = shapely.get_parts(shapely.polygonize([shapely.unary_union(shapely.linestrings(segments))]))
    kept = []
    for piece in pieces:
        x, y = shapely.get_coordinates(piece.representative_point())[0]
        up, down = (a[:, 1] <= y) & (b[:, 1] > y), (b[:, 1] <= y) & (a[:, 1] > y)
        side = (b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (x - a[:, 0]) * (b[:, 1] - a[:, 1])
        depth = int(np.sum(up & (side > 0))) - int(np.sum(down & (side < 0)))
        if depth < 0:
            return None
        if depth:
            kept.append(piece)
    return unary_union(kept)


def footing(mesh, layer: float = 0.2) -> dict:
    """How the part stands on the plate: the first layer's area, its widest solid spot (`width_mm`,
    the diameter of the largest circle inside it), its `length_mm` (the long side of the smallest
    rectangle round it), and `growth`, the part's area `RISE_MM` up over the first layer's. `narrow`
    is True when the widest spot is under `FOOT_MIN_W` and the strip is either longer than
    `FOOT_MAX_ASPECT` times its width or carries a part that grows past `FOOT_MAX_GROWTH`."""
    first = _section(mesh, layer / 2.0)
    area = float(first.area)
    if area <= 0:
        return {"area_mm2": 0.0, "width_mm": 0.0, "length_mm": 0.0, "growth": float("inf"),
                "narrow": True, "why": "no first layer"}
    width = 2.0 * float(shapely.maximum_inscribed_circle(first, 0.01).length)
    rect = first.minimum_rotated_rectangle
    xs, ys = rect.exterior.coords.xy
    sides = [float(np.hypot(xs[i + 1] - xs[i], ys[i + 1] - ys[i])) for i in range(2)]
    length = max(sides)
    above = float(_section(mesh, min(RISE_MM, float(mesh.extents[2]) - layer / 2.0)).area)
    growth = above / area
    why = []
    if width < FOOT_MIN_W:
        if length > FOOT_MAX_ASPECT * width:
            why.append(f"a strip {width:.2f} mm wide and {length:.1f} mm long")
        if growth > FOOT_MAX_GROWTH:
            why.append(f"{growth:.1f} times as wide {RISE_MM:g} mm up")
    return {"area_mm2": round(area, 1), "width_mm": round(width, 2), "length_mm": round(length, 1),
            "growth": round(growth, 2), "narrow": bool(why), "why": "; ".join(why)}


def ears(mesh, d: float = EAR_D, h: float = EAR_H, overlap: float = EAR_OVERLAP, layer: float = 0.2):
    """The part with a thin disc of diameter `d` and height `h` at each end of its first layer.

    The ends are the two ends of the first layer's long axis. Each disc reaches `overlap` under the
    tip and lies beyond it otherwise, so it holds the tip down and peels off by hand."""
    first = _section(mesh, layer / 2.0)
    if first.is_empty:
        raise ValueError("the part has no first layer to put ears under")
    rect = first.minimum_rotated_rectangle
    c = np.asarray(rect.exterior.coords)[:4]
    e1, e2 = c[1] - c[0], c[2] - c[1]
    axis = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
    u = axis / float(np.linalg.norm(axis))
    # ⛔ AT THE FIRST LAYER'S OWN ENDS, NOT THE RECTANGLE'S. On a curved part (an arm) the ends of
    # the first layer lie off the rectangle's centre line, and a disc on that line missed the part.
    # Each ear is centred beyond the farthest point of the first layer along its long axis.
    geoms = getattr(first, "geoms", [first])
    pts = np.vstack([np.asarray(g.exterior.coords)[:, :2] for g in geoms])
    proj = pts @ u
    z0 = float(mesh.bounds[0][2])
    parts = [mesh]
    for sgn in (-1.0, 1.0):
        tip = pts[int(np.argmax(sgn * proj))]
        at = tip + sgn * (d / 2.0 - overlap) * u
        disc = trimesh.creation.cylinder(radius=d / 2.0, height=h, sections=48)
        disc.apply_translation([at[0], at[1], z0 + h / 2.0])
        parts.append(disc)
    return trimesh.boolean.union(parts)


#: the sheet: one layer thick, how far it keeps from the card's first-layer outlines, the empty
#: layer between it and the card above it, and how far it reaches past what it carries
SHEET_H = 0.2
SHEET_GAP_XY = 0.3
SHEET_GAP_Z = 0.2
SHEET_MARGIN = 3.0
#: the heights above the plate whose outlines the sheet is drawn under (the sides that need it)
SHEET_READ_AT = (0.3, 0.5, 0.8, 1.2, 1.6, 2.0)


def _extrude(poly, h):
    """A shapely (multi)polygon extruded `h` up from z = 0, as one watertight trimesh.

    manifold3d's cross-section takes every ring at once, which stays a closed volume where a hole
    runs close to an outline; trimesh's own extrusion did not, piece by piece. Each outline is turned
    counter-clockwise and each hole clockwise first, so the positive fill rule (the only one
    manifold3d 4 offers, and the default before it) leaves the holes open."""
    from manifold3d import CrossSection
    from shapely.geometry.polygon import orient
    rings = []
    for g in getattr(poly, "geoms", [poly]):
        if g.is_empty:
            continue
        g = orient(g, sign=1.0)
        rings.append(np.asarray(g.exterior.coords)[:-1, :2])
        rings.extend(np.asarray(r.coords)[:-1, :2] for r in g.interiors)
    if not rings:
        return None
    m = CrossSection(rings).extrude(h).to_mesh()
    return trimesh.Trimesh(np.asarray(m.vert_properties)[:, :3], np.asarray(m.tri_verts), process=True)


def _shadow(meshes, heights):
    """The union of the meshes' cross-sections at the absolute `heights`."""
    out = []
    for m in meshes:
        for z in heights:
            g = _cut(m, z)
            if not g.is_empty:
                out.append(g)
    return unary_union(out) if out else Polygon()


def sheet(meshes, parts=None, margin: float = SHEET_MARGIN, gap_xy: float = SHEET_GAP_XY,
          gap_z: float = SHEET_GAP_Z, h: float = SHEET_H, layer: float = 0.2):
    """A one-layer sheet under a card, and the card's meshes made ready to print on it.

    `meshes` is every body of the card on the plate (the card, and any body in a second colour),
    all in the same frame; the lowest point of them all is the plate. `parts` is each part as it
    lies on the card. The sheet keeps clear of the parts and is welded to everything else that
    stands on the plate (the frame and its runners), so it lifts off the plate with the card in one
    piece and stays on the frame when the parts are cut free. Without `parts`, everything on the plate
    is kept clear of and the largest piece of sheet is kept. Returns `(sheet, trimmed, info)`:

    - `sheet` is one layer `h` thick. It lies under the card's outlines from `SHEET_READ_AT` (the
      parts' sides and the gates in the first two millimetres) widened by `margin`, keeps `gap_xy` from every part's
      first layer, joins the frame and stays inside the card's outline. A piece of it that cannot reach the frame (inside a ring,
      say) would stay on the plate as a scrap, so it is left out and its area reported.
    - `trimmed` is `meshes` emptied for `gap_z` above the sheet, except over the frame, so the
      parts' sides start one layer clear of it and are not welded to it.
    - `info` has the sheet's area, the area left out and the volume taken from each mesh.
    """
    z0 = min(float(m.bounds[0][2]) for m in meshes)
    lift = lambda m: m.copy().apply_translation([0.0, 0.0, -z0])
    rel = [lift(m) for m in meshes]
    first = unary_union([_cut(m, layer / 2.0) for m in rel])
    if parts is None:
        held, frame = rel, Polygon()
    else:
        held = [lift(p) for p in parts]
        clear_of = unary_union([_cut(p, layer / 2.0) for p in held])
        frame = first.difference(clear_of.buffer(0.05))
    clear = unary_union([_cut(m, layer / 2.0) for m in held] +
                        ([] if parts is None else [first.difference(frame)]))
    # under the parts' sides, and under whatever joins them to the frame (the gates), so the sheet
    # round each part reaches the frame along its gate
    reach = _shadow(rel, SHEET_READ_AT).union(clear).buffer(margin)
    area = reach.union(frame).difference(clear.buffer(gap_xy))
    if not frame.is_empty:
        # inside the card's outline: past the frame's outer edge the sheet would be a brim
        from shapely.geometry import Polygon as _P
        outline = unary_union([_P(g.exterior) for g in getattr(first, "geoms", [first])])
        area = area.intersection(outline)
    pieces = [p for p in getattr(area, "geoms", [area]) if not p.is_empty]
    if not pieces:
        raise ValueError("the card leaves no room for a sheet under it")
    if parts is None or frame.is_empty:
        pieces.sort(key=lambda p: -p.area)
        kept, out = pieces[:1], pieces[1:]
    else:
        joined = frame.buffer(0.01)
        kept = [p for p in pieces if p.intersects(joined)]
        out = [p for p in pieces if not p.intersects(joined)]
    keep = unary_union(kept).simplify(0.02)
    s = _extrude(keep, h)
    s.apply_translation([0.0, 0.0, z0])
    # the empty layer goes over the sheet but not over the frame, which stays whole
    open_ = keep.difference(frame.buffer(0.01)) if not frame.is_empty else keep
    cut = _extrude(open_, gap_z) if open_.area > 1e-6 else None
    trimmed, taken = [], []
    for m in meshes:
        lo, hi = float(m.bounds[0][2]), float(m.bounds[1][2])
        if cut is None or hi <= z0 + h or lo >= z0 + h + gap_z:
            trimmed.append(m)
            taken.append(0.0)
            continue
        lifted = cut.copy()
        lifted.apply_translation([0.0, 0.0, z0 + h])
        t = trimesh.boolean.difference([m, lifted])
        trimmed.append(t)
        taken.append(round(float(m.volume - t.volume), 3))
    info = {"area_mm2": round(float(keep.area), 1),
            "left_out_mm2": round(float(sum(p.area for p in out)), 1), "taken_mm3": taken}
    return s, trimmed, info


#: a prop's shortest side and smallest area: a thinner column does not print as a column
PROP_MIN_MM2 = 2.0
#: how far a prop keeps from every body it does not hold up
PROP_GAP_XY = 0.3
#: undersides lower than this are the sheet's to hold (its reading heights reach 2 mm)
PROP_ABOVE = 2.0


#: how much of an underside's edge has to sit on material just below for the slicer to bridge it
PROP_BRIDGED = 0.7
#: the narrowest prop, in lines of the nozzle: a thinner column does not print as a column
PROP_MIN_LINES = 2
#: the tallest prop for its narrowest width: a taller one sways under the nozzle and falls
PROP_MAX_SLENDER = 8.0


def _prop_top(z: float, gap_z: float, layer: float) -> float:
    """Where a prop under an underside at height `z` stops, on the slicer's own layers.

    A slicer cuts layer k (from `(k - 1) * layer` to `k * layer`, counted from the plate) at its
    middle height, so the part above first prints in the first layer whose middle is over `z`. The
    prop fills every layer up to `gap_z` (in whole layers, at least one) below that one and stops
    on a layer boundary, so exactly that many layers stay empty. Stopping at `z - gap_z` instead
    leaves two empty layers whenever `z` sits in the upper half of a layer.
    """
    first = int(np.floor(z / layer + 0.5 - 1e-6)) + 1
    gap = max(1, int(round(gap_z / layer)))
    return max(0.0, (first - 1 - gap) * layer)


def props(meshes, gap_z: float = SHEET_GAP_Z, gap_xy: float = PROP_GAP_XY, min_mm2: float = PROP_MIN_MM2,
          above: float = PROP_ABOVE, flat: float = 0.9, layer: float = 0.2, bridged: float = PROP_BRIDGED,
          line_w: float = 0.42):
    """Columns from the plate up to every flat underside of the card that has open air below it.

    A part can start in mid air: a tube on the side of a part lying down, a ledge sticking out. Its
    first layer is then laid over nothing, and it sags into loose loops. A prop is a column under
    that underside, shaped like it, standing on the plate and stopping `gap_z` (one empty layer)
    short of it, so the part prints on it the way it prints on a support and the prop breaks away.
    The prop stops on the slicer's layer grid (`layer` thick from the plate up), so exactly that
    many layers stay empty wherever the underside sits inside a layer (`_prop_top`).

    `meshes` is every body of the card on the plate, in one frame; the lowest point of them all is
    the plate. An underside counts when its faces point down within acos(`flat`) of straight down and
    it is more than `above` over the plate (lower ones are what `sheet` holds). The column is the
    underside's shadow less every body below it, kept `gap_xy` clear, so a ledge inside a hollow gets
    no prop: nothing can reach it from the plate. Returns `(props, info)`, the columns as meshes in
    the meshes' frame, and for each underside its height, its area and how much of it a prop holds
    (`held`), so an underside no prop can reach is reported rather than left silently in the air.

    ⛔ A ROOF IS A BRIDGE, NOT A PLACE FOR A PROP. A wheel lying with its bore open to the plate has
    a roof inside the bore that a column could reach, and a prop there would fill the bore for
    good. An underside whose edge sits on material just below it for at least `bridged` of its
    length is held at its edge, so the slicer lays it as a bridge; it is reported as `bridged` and
    gets no prop. A column narrower than `PROP_MIN_LINES` lines of `line_w` is left out too, since
    it would not print as a column, and so is one taller than `PROP_MAX_SLENDER` times its
    narrowest width (`too_slender` in the info), which sways under the nozzle, and one that is not a
    closed solid.
    """
    from shapely.ops import polylabel
    z0 = min(float(m.bounds[0][2]) for m in meshes)
    rel = [m.copy().apply_translation([0.0, 0.0, -z0]) for m in meshes]
    out, info = [], []
    cuts: dict = {}

    def section(k):
        """Every body's cross-section at height `k`, kept, since the undersides share their heights."""
        k = round(float(k), 6)
        if k not in cuts:
            cuts[k] = unary_union([_cut(o, k) for o in rel])
        return cuts[k]

    for idx, m in enumerate(rel):
        n, c = np.asarray(m.face_normals), np.asarray(m.triangles_center)
        sel = np.nonzero((n[:, 2] < -flat) & (c[:, 2] > above))[0]
        if not len(sel):
            continue
        bands = np.round(c[sel, 2] / layer).astype(int)
        for b in sorted(set(bands.tolist())):
            faces = sel[bands == b]
            tris = [Polygon(t[:, :2]).buffer(0) for t in m.triangles[faces]]
            whole = unary_union([t for t in tris if not t.is_empty])
            fc = np.asarray(c[faces][:, :2], float)
            # each separate underside at this height is judged on its own: a roof inside one part
            # and a ledge beside another can share a height and nothing else
            for foot in getattr(whole, "geoms", [whole]):
                if foot.is_empty or foot.area < min_mm2:
                    continue
                # ⛔ ITS OWN HEIGHT, NOT THE BAND'S. A band is every downward face within half a layer
                # of one height anywhere on the card, so the lowest face in it can belong to another
                # underside. A tube at 6.30 mm shared a band with a small ledge at 6.22 mm, took 6.22
                # as its height, and its prop stopped two empty layers under it.
                own = shapely.contains_xy(foot.buffer(1e-3), fc[:, 0], fc[:, 1])
                z = float(np.min(m.triangles[faces[own] if own.any() else faces][:, :, 2]))
                top = _prop_top(z, gap_z, layer)
                under = unary_union([_cut(o, z - 2.0 * layer) for o in rel])
                edge = foot.buffer(line_w).difference(foot)
                on = float(edge.intersection(under).area) / max(float(edge.area), 1e-9)
                if on >= bridged:
                    info.append({"mesh": idx, "z_mm": round(z, 2), "area_mm2": round(float(foot.area), 1),
                                 "held_mm2": 0.0, "bridged": round(on, 2)})
                    continue
                room = foot
                # Every layer is read. A plate one or two layers thick fits between two readings taken
                # further apart, and the prop then went straight through it.
                for k in np.arange(layer / 2.0, top, layer):
                    below = section(k)
                    if not below.is_empty:
                        room = room.difference(below.buffer(gap_xy))
                    if room.is_empty:
                        break
                # an opening by half the narrowest width drops slivers a nozzle cannot lay as a column
                half = PROP_MIN_LINES * line_w / 2.0
                room = room.buffer(-half).buffer(half)
                pieces = [g for g in getattr(room, "geoms", [room]) if not g.is_empty and g.area >= min_mm2]
                held = sum(g.area for g in pieces)
                info.append({"mesh": idx, "z_mm": round(z, 2), "area_mm2": round(float(foot.area), 1),
                             "held_mm2": round(float(held), 1)})
                kept = []
                for g in pieces:
                    # the narrowest width: twice the largest circle that fits inside
                    w = (2.0 * float(g.exterior.distance(polylabel(g, tolerance=0.05)))
                         if g.geom_type == "Polygon" else 0.0)
                    if w <= 0 or top / w > PROP_MAX_SLENDER:
                        continue
                    kept.append(g)
                if len(kept) != len(pieces):
                    info[-1]["held_mm2"] = round(float(sum(g.area for g in kept)), 1)
                    info[-1]["too_slender"] = len(pieces) - len(kept)
                for g in kept:
                    col = _extrude(g, top)
                    if col is not None and col.is_volume:
                        col.apply_translation([0.0, 0.0, z0])
                        out.append(col)
    return out, info
