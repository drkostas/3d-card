"""Turn a set of 3D-printable parts into one printable card.

A card is a flat frame with fully three-dimensional parts attached to it by small gates, like the
sprue of an injection-moulded model kit. The parts keep their joints (posts and sockets) and hang
off the frame until they are snipped.

The pipeline seats each part on its best face for printing, lays the parts out on the card, runs
runner bars across or through the layout, places gates from the runner to each part, and unions
everything into one solid. A round trip then cuts every gate and checks that each part comes off
clean.

The frame is flat and the parts are not, so the card is as tall as its tallest part. That height
is checked when the bed has one (`bed=(width, depth, height)`). Every gate sits at the bottom, in
the frame's own plane. A gate higher up would print in mid-air, and a gate on a post would break
the joint.

Main entry points:
    build       build the card from a source of parts and joints
    best_card   build with each layout option and keep the first that passes its own checks
    snip        cut every gate the way flush nippers would
    round_trip  snip a built card and match every piece back to its part
    export      build and write the card to an STL file
"""
import hashlib
import json
import pathlib
import threading
from collections import OrderedDict

import numpy as np
import trimesh
from shapely import affinity as shapely_affinity
from shapely.geometry import Point, Polygon, box as shapely_box
from shapely.ops import unary_union

from base3d.mesh import as_written as _as_written
from base3d.mesh import surface_points as _surface_points
from card3d import joints as J
from card3d import simulator as S
from card3d import sprue

OUT = pathlib.Path.cwd() / "card"

FRAME_W = 6.0            # the border bar, wide because it carries the whole card
FRAME_T = 2.4            # the frame's own thickness, 12 layers at 0.2
# This margin is added on top of the packer's own `sprue.GAP` (7 mm). It is a safety margin, not a
# second copy of the gap. When both were full gaps the parts sat 15 mm apart and a card came out
# 84% empty space (412 cm2 of bed for 67 cm2 of parts), which costs print time and plate space.
GAP = 2.0                # extra clear space around each part, on top of sprue.GAP
BAR_BACK = 3.2           # how far the shelf bar sits behind the parts it carries
GATE = 1.8               # the gate's width, which snips with nippers and survives the print
GATE_H = 2.0             # how tall a gate is: it lives in the frame, never up the part
# The gate ends in a neck where it meets the part, as on printed kit cards: Rego Kit Card's gates
# neck to about 0.8 mm at whole layers, and a gate as thick as the part it holds is too strong and
# tears on removal (Nakozen). The neck is where the cutter takes it, so the mark on the part is the
# neck's small section, and the bar behind it keeps the part held.
NECK_W = 1.0             # two lines of a 0.4 mm nozzle
NECK_H = 0.8             # four layers of 0.2 mm
NECK_L = 1.0             # how far the neck runs out from the part, room for the cutter's jaws
BED = sprue.BED


SLIVER_MM3 = 1.0         # a shell smaller than this is tessellation noise, not a part


def heal(mesh, verbose=False):
    """Close the few broken faces a large union leaves, so the card is a volume and not only a shape.

    A mesh that is one connected body with consistent winding is not necessarily a solid. A handful
    of broken faces in a mesh of hundreds of thousands (a few tiny holes, `is_watertight` False) is
    enough for a boolean engine to refuse it with "Not all meshes are volumes!", and the body count
    says nothing about it.

    The result is checked afterwards. If the repair does not produce a volume, the original mesh
    is returned unchanged.
    """
    m = mesh.copy()
    m.merge_vertices()
    try:
        m.update_faces(m.nondegenerate_faces())
        m.update_faces(m.unique_faces())
        m.remove_unreferenced_vertices()
    except Exception:
        pass
    if not m.is_watertight:
        try:
            trimesh.repair.fill_holes(m)
        except Exception:
            pass
    if not m.is_winding_consistent:
        try:
            trimesh.repair.fix_winding(m)
        except Exception:
            pass
    if verbose:
        print(f"  heal: watertight {mesh.is_watertight} -> {m.is_watertight}, "
              f"volume {mesh.is_volume} -> {m.is_volume}")
    return m if m.is_volume else mesh


def _despeckle(mesh):
    """Drop the zero-volume shells a large union leaves behind, so a body count means something."""
    pieces = mesh.split(only_watertight=False)
    if len(pieces) <= 1:
        return mesh
    keep = [p for p in pieces if abs(p.volume) >= SLIVER_MM3]
    if not keep:
        return mesh
    return trimesh.util.concatenate(keep) if len(keep) > 1 else keep[0]


OUTLINE_CACHE = 1024     # how many part outlines are kept for reuse, and 0 keeps none
_OUTLINES = OrderedDict()                # mesh fingerprint -> (footprint array, outline polygon)
_OUTLINES_LOCK = threading.Lock()


def _mesh_key(mesh):
    """A fingerprint of everything `footprint` reads from a mesh: its vertices, faces and face normals,
    byte for byte. Moving, turning or editing a mesh changes the bytes, so it changes the key."""
    h = hashlib.blake2b(digest_size=20)
    for a in (mesh.vertices, mesh.faces, mesh.face_normals):
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype.str}{a.shape}".encode())
        h.update(a.tobytes())
    return h.digest()


def clear_outline_cache():
    """Forget every outline kept by `footprint`."""
    with _OUTLINES_LOCK:
        _OUTLINES.clear()


def _cached_outline(mesh):
    """(footprint array, outline polygon) for `mesh`, computed once per distinct mesh.

    A nested build asks for the outline of the same part, at the same place and turn, in every nest
    try and in every tag pass. The outline depends only on the mesh's bytes, so it is kept under
    their fingerprint and reused. Only an exact match is reused. An outline moved or turned with the
    part would differ in the last digits from one projected afresh, because the merge snaps to a
    fixed grid. An outline that fell back to the bounding box is not kept, so it is tried again.
    """
    if OUTLINE_CACHE <= 0:
        fp, _exact = _footprint(mesh)
        return fp, Polygon(fp).buffer(0)
    key = _mesh_key(mesh)
    with _OUTLINES_LOCK:
        hit = _OUTLINES.get(key)
        if hit is not None:
            _OUTLINES.move_to_end(key)
            return hit
    fp, exact = _footprint(mesh)
    fp.setflags(write=False)
    got = (fp, Polygon(fp).buffer(0))
    if exact:
        with _OUTLINES_LOCK:
            _OUTLINES[key] = got
            while len(_OUTLINES) > OUTLINE_CACHE:
                _OUTLINES.popitem(last=False)
    return got


def footprint(mesh):
    """The whole part's shadow on the frame plane, which is the space it actually occupies.

    A thin slice near the frame is not a footprint. A tilted part can be small at the bottom and
    lean far out higher up, so nesting by a low slice lets it hang over its neighbours and the
    frame. What must not overlap is the whole part.

    The shadow is the union of the part's upward-facing triangles, merged on a 0.001 mm grid.
    Merged exactly (`trimesh.path.polygons.projected`), the many near-degenerate triangles a boolean
    leaves can stop GEOS with a topology error, or come back as a few broken pieces, and a bounding
    box was used instead. That box is up to three times the part's real shadow (a C-shaped clip, a
    board lying on its side), so a nest packed round it wasted the room the outline was meant to save.
    """
    return np.array(_cached_outline(mesh)[0])


def _footprint(mesh):
    """`footprint` computed afresh: (outline points, True), or (bounding box, False) when the merge
    gave no polygon."""
    try:
        import shapely
        tri = np.asarray(mesh.triangles)[:, :, :2]
        tri = tri[np.asarray(mesh.face_normals)[:, 2] > 1e-9]
        e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        tri = tri[np.abs(e1[:, 0] * e2[:, 1] - e2[:, 0] * e1[:, 1]) > 2e-9]
        if len(tri):
            g = shapely.union_all(shapely.polygons(np.concatenate([tri, tri[:, :1]], axis=1)),
                                  grid_size=1e-3)
            if g.geom_type == "MultiPolygon":
                # hairline gaps the grid left between triangles, closed so no real piece is dropped
                g = g.buffer(0.05).buffer(-0.05)
            if g.geom_type == "MultiPolygon":
                g = max(g.geoms, key=lambda q: q.area)
            if g.geom_type == "Polygon" and not g.is_empty:
                return np.asarray(g.exterior.coords)[:-1], True
    except Exception:
        pass
    b = mesh.bounds
    return np.array([[b[0][0], b[0][1]], [b[1][0], b[0][1]],
                     [b[1][0], b[1][1]], [b[0][0], b[1][1]]]), False


def low_edge(mesh, height=None):
    """Where the part still has material down at frame level, and how far forward it reaches.

    A gate has to meet solid material, and near the frame that means whatever sits in the gate's
    own height band. Asking about the whole part can aim a gate at the underside of a surface that
    curves away.
    """
    height = GATE_H if height is None else height
    band = mesh.slice_plane([0, 0, mesh.bounds[0][2] + height], [0, 0, -1], cap=True)
    if band is None or band.is_empty or band.volume <= 0:
        band = mesh
    v = band.vertices
    lo = float(v[:, 1].min())
    near = v[v[:, 1] < lo + 1.5]
    return lo, float(near[:, 0].min()), float(near[:, 0].max())


MARK_H = 4.2             # cap height of the part numbers stamped on the frame
MARK_DEPTH = 0.6          # how far they stand off the frame, 3 layers at 0.2
MARK_SINK = 0.4           # and how far they reach down into it, so the union is a real join
GATE_BITE = 2.0          # how far a gate reaches into the part, enough to hold and short to snip


def _glyphs(text, size):
    """A string as 2D polygons, holes included.

    `TextPath.to_polygons` returns rings, not shapes. The outside of a 6 and the inside of its loop
    arrive as two equal rings, and unioning them fills the hole. A ring that contains another is
    treated as that one's outline, and the inner ring as its hole.
    """
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    rings = [Polygon(r).buffer(0) for r in
             TextPath((0, 0), text, size=size,
                      prop=FontProperties(family="DejaVu Sans", weight="bold")).to_polygons()
             if len(r) > 2]
    rings = [r for r in rings if not r.is_empty]
    rings.sort(key=lambda g: -g.area)
    out = None
    for g in rings:
        out = g if out is None else (out.difference(g) if out.contains(g) else out.union(g))
    return out


def number_stamp(text, at, height=MARK_H, depth=MARK_DEPTH):
    """One part number, standing proud of the frame so it survives handling."""
    g = _glyphs(text, height * 1.38)
    if g is None or g.is_empty:
        return None
    pieces = g.geoms if g.geom_type == "MultiPolygon" else [g]
    solids = []
    for q in pieces:
        try:
            solids.append(trimesh.creation.extrude_polygon(q, depth))
        except Exception:
            continue
    if not solids:
        return None
    m = trimesh.util.concatenate(solids)
    m.apply_translation([-m.bounds.mean(axis=0)[0], -m.bounds[0][1], 0])
    m.apply_translation(at)
    return m
GATE_MAX = 6.0            # a gate longer than this leaves a long whisker on the part
GATE_ROOT = 1.6          # and into the frame


def _thickness_at(part, a, b):
    """How much material the part has at `a`, measured along the direction the gate comes from.

    The gate arrives from `b` on the frame, so the cutter drives along b->a and keeps going. What
    matters is how far it can travel inside the part before coming out the other side. That is
    the thickness the cut has to survive.
    """
    d = np.asarray(a, float) - np.asarray(b, float)
    n = float(np.linalg.norm(d))
    if n < 1e-9:
        return None
    u = d / n
    try:
        hits = part.ray.intersects_location(
            ray_origins=np.atleast_2d(a - u * 0.05), ray_directions=np.atleast_2d(u))[0]
    except Exception:
        return None
    if not len(hits):
        return None
    return float(np.max(np.linalg.norm(hits - np.asarray(a, float), axis=1)))


def _hemisphere(k=36):
    """`k` directions spread evenly over the unit sphere (a Fibonacci lattice), fixed, not random."""
    i = np.arange(k, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / k)
    th = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.column_stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)])


def visibility(scene, points, normals, k=36):
    """How much of the world each point on the assembled model can see, from 0 (hidden) to 1.

    A gate leaves a mark however cleanly it is cut, so the useful question is where the mark ends
    up. A point counts as hidden when the rays leaving it run into another part (the inside of a
    cap, a joint face, an armpit) or point steeply downwards, where nobody looks at a model
    standing on a table.
    """
    dirs = _hemisphere(k)
    out = np.ones(len(points))
    try:
        ray = scene.ray
    except Exception:
        return out
    for i, (p, n) in enumerate(zip(np.asarray(points, float), np.asarray(normals, float))):
        d = dirs[dirs @ n > 0.08]
        if not len(d):
            continue
        down = d[:, 2] < -0.35
        o = np.repeat((p + n * 0.08)[None, :], len(d), axis=0)
        try:
            hit = ray.intersects_any(o, d)
        except Exception:
            hit = np.zeros(len(d), bool)
        out[i] = float(np.mean(~(hit | down)))
    return out


def _gates_for(part, frame_mesh, want=2, seed=11, keep_out=(), seen=None):
    """One or two thin bridges from the frame to this part, aimed by geometry.

    Sampling is seeded so the same design always gets the same gates. With random sampling, two
    builds of one design placed gates slightly differently, and one build freed every part while
    the next left one attached. A result that changes between runs cannot be trusted or debugged.
    """
    pts = _surface_points(part, 4000, seed=seed)
    close, dist, _tri = trimesh.proximity.closest_point(frame_mesh, pts)
    order = np.argsort(dist)
    # Among the points that can carry a gate, the least visible ones come first. The frame decides
    # which points are reachable (near it, low on the plate). Inside that set a point is ranked by
    # how visible it is on the assembled model, and distance only breaks ties. `seen` maps card
    # points back to the assembled model and measures them there.
    if seen is not None:
        ok = [i for i in order if pts[i][2] <= GATE_H * 1.6 and dist[i] <= GATE_MAX][:320]
        if ok:
            _c, _d, tri = trimesh.proximity.closest_point(part, pts[ok])
            v = seen(pts[ok], part.face_normals[tri])
            score = v + 0.015 * dist[ok]
            front = [ok[j] for j in np.argsort(score, kind="stable")]
            rest = [i for i in order if i not in set(front)]
            order = np.asarray(front + rest)

    # A filter must never leave a part without gates. A part with one gate instead of two can fail
    # to come off the card at all. So the thickness rule is a preference: pick with it first, and
    # if that cannot find enough places, pick again without it. A part gated through a thin
    # section might break, but a part with no gate is certainly lost.
    picked = []
    for fussy in (True, False):
        picked = _choose(part, pts, close, dist, order, want, keep_out, fussy)
        if len(picked) >= want:
            break
    return _gates_from(picked or _far_from_joints(pts, keep_out), frame_mesh, part)


def _far_from_joints(pts, keep_out):
    """The low point farthest from every joint, for a part with no point outside the keep-outs (a
    small wheel round its axle). A gate near a joint can be trimmed, a part with no gate falls off."""
    low = pts[pts[:, 2] <= GATE_H * 1.6]
    if not len(low) or not keep_out:
        return []
    off = np.min([np.linalg.norm(low - k, axis=1) - r for k, r in keep_out], axis=0)
    return [np.asarray(low[int(np.argmax(off))], float)]


def _choose(part, pts, close, dist, order, want, keep_out, fussy):
    """Which points on the part to gate from. `fussy` applies the thickness and length rules."""
    picked = []
    for i in order:
        a = np.asarray(pts[i], float)              # on the part
        b = np.asarray(close[i], float)            # on the frame
        if a[2] > GATE_H * 1.6:                    # a gate must stay down at frame level
            continue
        # Measure gate separation in the plane, not in 3D. Two gates 1.7 mm apart across the part
        # but a few millimetres apart in Z would pass a 3D distance test, yet they behave as one
        # wide gate with a nick in it and the part does not come off.
        if any(np.linalg.norm(a[:2] - q[:2]) < sprue.MIN_GATE_SEP for q in picked):
            continue
        # Never gate onto a joint. A post can be thinner than the nipper's bite (for example a
        # 2.8 mm post against a 3.06 mm bite), so a gate that lands on one severs it outright. On
        # a seated part the material nearest the frame is often exactly a post sticking out.
        if any(float(np.linalg.norm(a - k)) < r for k, r in keep_out):
            continue
        # Avoid thin sections too. Where the part is barely thicker than the nipper's bite, the
        # cut goes straight through it, and a slender part comes off in pieces. Keeping clear of
        # the joints is not enough when the whole part is thin.
        if fussy:
            # A gate must also stay short. Searching for thick material can move the attachment
            # point up into the part, and the gate grows to span the distance (over 10 mm against
            # about 7 mm for a good gate). A long gate leaves a long whisker, the recovered piece
            # comes out much longer than its part, and the round trip then mismatches parts.
            # A wider cutter does not fix this. It does not reduce the whisker, and its larger
            # bite starts severing thin parts again.
            if float(dist[i]) > GATE_MAX:
                continue
            thick = _thickness_at(part, a, b)
            if thick is not None and thick < GATE * NIPPER * 1.6:
                continue
        picked.append(a)
        if len(picked) >= want:
            break
    return picked


def _gate_solid(p0, p1, top=None):
    """A gate from `p0` (inside the frame) to `p1` (`GATE_BITE` inside the part): a `GATE` square bar
    from the frame that ends in a `NECK_W` by `NECK_H` neck for the last `NECK_L` before the part and
    on into it. The neck is laid flat (its height along Z) and starts on a layer line, so it prints as
    whole layers.
    `top` is the part's height, so that the neck of a gate on a thin part sits inside it.
    """
    from .simulator import LAYER
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    u = d / L
    start = max(L - GATE_BITE - NECK_L, 0.0)          # where the neck begins, along the gate
    bar_len = min(start + 0.2, L)                     # the bar overlaps the neck a little
    bar = trimesh.creation.box(extents=[GATE, GATE, bar_len])
    bar.apply_transform(trimesh.geometry.align_vectors([0.0, 0.0, 1.0], u))
    bar.apply_translation(p0 + u * bar_len / 2.0)
    side = np.cross(u, [0.0, 0.0, 1.0])
    side = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-6 else np.array([1.0, 0.0, 0.0])
    up = np.cross(side, u)
    up = up / np.linalg.norm(up)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2] = side, up, u
    M[:3, 3] = p0 + u * (start + (L - start) / 2.0)
    neck = trimesh.creation.box(extents=[NECK_W, NECK_H, L - start], transform=M)
    lo = float(neck.bounds[0][2])
    z = round(lo / LAYER) * LAYER
    if top is not None:
        z = min(z, np.floor(top / LAYER + 1e-6) * LAYER - NECK_H)     # the whole neck inside a thin part
    neck.apply_translation([0.0, 0.0, max(z, 0.0) - lo])
    try:
        g = trimesh.boolean.union([bar, neck])
        if g.is_volume:
            return g
    except Exception:
        pass
    return trimesh.util.concatenate([bar, neck])


def _gates_from(picked, frame_mesh, part=None):
    """Build the gate solids for the chosen points."""
    out = []
    for a in picked:
        _c, _d, _t = trimesh.proximity.closest_point(frame_mesh, a.reshape(1, 3))
        b = np.asarray(_c[0], float)
        d = a - b
        L = float(np.linalg.norm(d))
        if L < 1e-6:
            d, L = np.array([0.0, 1.0, 0.0]), 1.0
        u = d / L
        p0 = b - u * GATE_ROOT
        p1 = a + u * GATE_BITE
        top = None if part is None else float(part.bounds[1][2])
        g = _gate_solid(p0, p1, top)
        # A gate must not reach below the plate. It is aimed at the closest point on the part, and
        # a part resting on the plate touches z=0 there, so the gate would be a bar centred on
        # z=0 with half of it below the plate. The slicer then lowers the whole card until that
        # nub touches the bed, and the frame and every part start several layers up, printing
        # into the air.
        #
        # Translating the finished gate upwards does not fix it. A gate is built to span exactly
        # from the frame to the part, and moving it bodily detaches it from both, leaving loose
        # bars and unattached parts.
        #
        # So the aim is raised, not the gate. Both endpoints are moved up before the gate is
        # built, so it clears the plate by construction and still lands on the two things it
        # joins. The frame is solid from z=0 to FRAME_T, so a root at this height is still inside
        # it, and `low_edge` only offers part material within the gate's height band.
        # The floor applies to the box, not its axis. A square bar's lowest corner can sit up to
        # half its diagonal below its centreline (1.27 mm for a 1.8 mm section, not 0.9). A gate
        # only microns below the plate still triggers the z=0 trim in `build`, and that trim can
        # leave holes that make the whole card impossible to cut.
        floor = GATE * 0.75
        if p0[2] < floor or p1[2] < floor:
            p0 = np.array([p0[0], p0[1], max(float(p0[2]), floor)])
            p1 = np.array([p1[0], p1[1], max(float(p1[2]), floor)])
            if float(np.linalg.norm(p1 - p0)) < 1e-6:
                continue
            g = _gate_solid(p0, p1, top)
        # A gate that is only a hair below the plate is lifted, not re-aimed. Re-aiming would move
        # it off the two things it joins, while a lift of a few microns cannot detach anything and
        # keeps the card off the trim path.
        dip = -float(g.bounds[0][2])
        if 0 < dip <= 0.15:
            g.apply_translation([0.0, 0.0, dip])
            p0 = np.asarray(p0, float) + np.array([0.0, 0.0, dip])
            p1 = np.asarray(p1, float) + np.array([0.0, 0.0, dip])
        # keep the axis and the span, so the nippers can be built to overshoot it exactly
        out.append((g, (float(a[0]), float(b[1]), float(a[1])),
                    (p0.tolist(), p1.tolist())))
    return out


def oriented(parts, made, verbose=False):
    """Turn every part so its posts lie in the print plane where possible.

    A post printed standing in Z shears along its layer lines, so posts should print lying down.

    Bed adhesion normally outranks support. `simulator.best_orientation` scores contact area first
    because a part balanced on a post tip with about 11 mm2 on the plate comes loose part way
    through the print, however little support it needed.
    """
    # On a sprue, bed adhesion is partly the frame's job. A part gated to a frame with a large
    # footprint is held down even with very little contact of its own. What the frame cannot fix
    # is a post printed standing in Z, or support scarring a mating face. So the same candidate
    # orientations are scored for this situation instead of the stand-alone one.
    axes = {}
    for j in made:
        axes.setdefault(j["child"], []).append(j["axis"])
    out, log = {}, []
    for n, m in parts.items():
        best = None
        for rot in S.candidate_orientations():
            q = m.copy()
            if rot is not None:
                q.apply_transform(rot)
            q.apply_translation([0, 0, -q.bounds[0][2]])
            rep = S.overhang_report(q)
            pegs = max((S.peg_axis_vs_plate(a, rot) for a in axes.get(n, ())), default=0.0)
            # This function is not on the default path. `build` runs `seated()` and reaches
            # `oriented()` only when seat=False. Changes here do not show up in a default build.
            # A part with no first layer is not printable however little support it needs. The
            # bed term is capped at 0.35 while support scores up to 2.0, so without a penalty an
            # orientation with marginally less overhang can win even with the part standing on
            # end. Starvation is penalised rather than contact rewarded, so nothing changes for a
            # part that already has a first layer.
            starved = max(0.0, 1.0 - rep["bed_area"] / 14.0)
            score = (-rep["support_frac"] * 2.0
                     - (pegs / 90.0) * 1.6
                     - starved * 1.2
                     + min(rep["bed_area"], 300.0) / 300.0 * 0.35)
            if best is None or score > best[0]:
                M = np.eye(4) if rot is None else np.array(rot, float)
                M = trimesh.transformations.translation_matrix([0, 0, -float(trimesh.transform_points(m.vertices, M)[:, 2].min())]) @ M
                best = (score, rep, pegs, q, M)
        if best is None:
            out[n] = m
            continue
        _score, rep, pegs, turned, M = best
        out[n] = turned
        log.append({"part": n, "matrix": M.tolist(), "support_frac": round(rep["support_frac"], 3),
                    "bed_mm2": round(rep["bed_area"], 1), "post_off_plate_deg": round(pegs, 1)})
    if verbose:
        for r in sorted(log, key=lambda r: -r["support_frac"]):
            print(f"  {r['part']:12s} support {r['support_frac']*100:4.1f}%  "
                  f"bed {r['bed_mm2']:6.1f} mm2  post {r['post_off_plate_deg']:4.1f} deg off plate")
    return out, log


SOLE = 0.9               # how much is shaved off a part's underside to make it a real first layer
# The smallest sole step must fit parts with very little room before a post. A part that clears
# only 0.23 mm before its post cannot take a 0.3 mm cut, and without a sole it prints on a few
# mm2 of line contact. 0.2 mm is one layer at this layer height, which is the smallest useful cut.
SOLE_STEPS = (0.0, 0.2, 0.3, 0.6, 0.9, 1.2, 1.5)
SOLE_CLEAR = 0.4         # and how far the cut must stay clear of any post or socket
FIRST_LAYER_MIN = 2000.0  # mm2 the whole card lays down first, or 80% of its frame when that is less
MIN_BED = 30.0           # the smallest first layer a part is allowed to print on
REST_FACES = 60          # how many resting directions to try, biggest hull face first
# The faces a part may rest on, by part name, for the cases a score cannot judge. A wheel stood on
# its tread gets its sole cut into the tread and no longer rolls, and a figure's head laid on its
# face gets a flat on an eye. Neither shows in bed area, supports or post angle. Each entry is a list
# of directions in the frame of the parts passed to `seated`, each the outward normal of a face that
# may go down on the plate. A part not named here is scored over every face it can rest on.
REST = {}


def bed_area(mesh, layer=0.20):
    """The area the first layer lays down, which is all that holds a part to the plate.

    This number decides whether a print survives. A part with under about 5 mm2 of first layer
    comes loose in the first few layers and the nozzle drags it, turning the plate into a tangle.
    Only parts with a real footprint stay on the plate.
    """
    return float(sum(abs(p.area) for p in _first_layer(mesh, layer)))


def _first_layer(mesh, layer=0.20):
    """The outlines the first layer draws, holes kept, in the mesh's own x and y."""
    z = float(mesh.bounds[0][2]) + layer / 2.0
    try:
        sec = mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
        if sec is None:
            return []
        flat, _ = sec.to_2D(trimesh.transformations.translation_matrix([0, 0, -z]))
        return list(flat.polygons_full)
    except Exception:
        return []


def rest_orientations(mesh, n=REST_FACES):
    """Every direction this part can actually rest on, biggest resting face first.

    Axis-aligned rotations are not enough for a part modelled at an angle, for example a limb in
    a diagonal pose, where no quarter turn lays it flat. The directions a part can rest on are the
    normals of its own convex hull, which is what a part does when dropped on a table.
    """
    hull = mesh.convex_hull
    normals = np.asarray(hull.face_normals, float)
    areas = np.asarray(hull.area_faces, float)
    keep = []
    for i in np.argsort(-areas):
        v = normals[i]
        if all(float(np.dot(v, k)) < 0.985 for k in keep):
            keep.append(v)
        if len(keep) >= n:
            break
    return keep


def flat_sides(mesh, tol_deg=3.0):
    """The two faces a part cut from a plate should rest on: [n, -n], for `REST`.

    `n` is the direction that carries the most flat area of the part's own surface (faces within
    `tol_deg` of it either way). For a clip, a C-ring or anything shaped like a cut-out plate, those
    are its two flat sides. Printed lying on one, its outline is in every layer and the arms that
    flex run along the layers. Stood on its edge, the same arms are split across the layer lines and
    are the first thing to snap when the part is pushed onto what it holds. Bed area and supports
    cannot see that, so the score alone can lay one of a mirrored pair flat and stand the other on
    its edge.
    """
    n = np.asarray(mesh.face_normals, float)
    a = np.asarray(mesh.area_faces, float)
    if not len(a):
        raise ValueError("flat_sides: the mesh has no faces")
    cos = np.cos(np.radians(tol_deg))
    # Coarse bins first (a normal and its opposite share one), then the exact grouping only from the
    # biggest bins. Comparing every face with every other face is quadratic in the face count.
    big = np.argmax(np.abs(n), axis=1)
    c = n * np.sign(n[np.arange(len(n)), big])[:, None]
    keys, inv = np.unique(np.round(c, 2), axis=0, return_inverse=True)
    binned = np.bincount(inv.reshape(-1), weights=a, minlength=len(keys))
    best, best_area = None, -1.0
    for k in np.argsort(-binned)[:24]:
        seed = keys[k] / max(float(np.linalg.norm(keys[k])), 1e-12)
        got = float(a[np.abs(n @ seed) >= cos].sum())
        if got > best_area:
            best, best_area = seed, got
    # the group's mean direction, not the one face that seeded it
    grp = np.abs(n @ best) >= cos
    v = ((n[grp] * np.sign(n[grp] @ best)[:, None]) * a[grp][:, None]).sum(axis=0)
    v = v / max(float(np.linalg.norm(v)), 1e-12)
    return [v, -v]


def _feature_floor(part_name, made, R):
    """How low the lowest post or socket wall sits once the part is turned this way.

    A sole cut through a post is a broken joint, and nothing downstream would catch it: the joint
    check rebuilds each post from its template rather than reading it off the part, so a shaved
    post still reports as fitting. The cut has to be stopped here, by the geometry itself.
    """
    floor = np.inf
    for j in made:
        if part_name == j["child"]:
            # The post is measured without its backset. `male` normally carries a 3.5 mm backset
            # so the post unions cleanly with its part. That tail is buried inside the part and
            # needs no protecting, but on a thin part it reaches out through the opposite face,
            # reads as "a post at the very bottom" in every direction and blocks every sole.
            # What must survive a sole is the post that sticks out.
            f = J.male(j["type"], j["size"], j["axis"], j["at"], backset=0.0)
        elif part_name == j["parent"]:
            # The hole is a void, and what must survive is the wall around it, starting at the mouth.
            # A protective solid carrying the backset would reach out of the part into open air
            # and block soles that would never touch the socket.
            f = J.male(j["type"], j["size"] + 2.0, j["axis"], j["at"], backset=0.0,
                       length=J._default_length(j["type"], j["size"]) + J.SOCKET_DEPTH)
        else:
            continue
        q = f.copy()
        q.apply_transform(R)
        floor = min(floor, float(q.bounds[0][2]))
    return floor


def _seat_sig(mesh):
    """How a seated part looks on the card, turned anyhow: its height and its outline's two sides."""
    fp = _outline(mesh)
    rect = np.asarray(fp.minimum_rotated_rectangle.exterior.coords)[:4]
    sides = sorted(float(np.linalg.norm(rect[(i + 1) % 4] - rect[i])) for i in range(2))
    return np.array([float(mesh.bounds[1][2] - mesh.bounds[0][2])] + sides)


def _twin_off(a, b, mirror=True, step_deg=10.0, cell=0.5, n=6000):
    """How unlike `b` is to `a`'s mirror image from above, at the turn about Z that matches best.

    Height maps (`_relief`) over a full circle of turns, `step_deg` apart. Height and outline alone
    (`_seat_sig`) cannot tell a flat part on one face from the same part on its other face, which
    has the same height and outline and still shows its other side.
    """
    pa = np.asarray(_surface_points(a, n, seed=7), float)
    pb = np.asarray(_surface_points(b, n, seed=7), float)
    ca, cb = _outline(a).centroid, _outline(b).centroid
    ax, ay = pa[:, 0] - ca.x, pa[:, 1] - ca.y
    if mirror:
        ax = -ax
    az, bz = pa[:, 2] - float(a.bounds[0][2]), pb[:, 2] - float(b.bounds[0][2])
    bx, by = pb[:, 0] - cb.x, pb[:, 1] - cb.y
    want = _heights(ax, ay, az, cell)
    best = np.inf
    for t in np.radians(np.arange(0.0, 360.0, step_deg)):
        c, s_ = np.cos(t), np.sin(t)
        best = min(best, _relief_off(want, _heights(c * bx - s_ * by, s_ * bx + c * by, bz, cell)))
    return best


def seated(parts, made, verbose=False, twins=None):
    """Sit every part on a face it can rest on, then shave that face flat.

    `twins` maps a part to the twin it should copy ({right: left}, as in `nest_mirror`'s pairs). The
    left part is seated by its score, and the right one on whichever of its faces makes it look most
    like the left one's mirror image (the same height and outline), so a pair lies the same way on
    the card even when the two are not exact mirror images and their scores pick different faces.

    The flat sole lets orientation serve the posts. Bed contact and post direction otherwise pull
    against each other. A flat sole gives a rounded part a real first layer in any orientation,
    so the turn can be chosen for the posts.

    The cost is small. A 0.9 mm sole takes 0.2 to 12 percent of a part's volume, from a face that
    is already the gate-mark side. The alternative is splitting rounded parts and gluing them.
    """
    out, log, notes_bad = {}, [], []
    twins = {b: a for b, a in (twins or {}).items() if b in parts and a in parts}
    order = [n for n in parts if n not in twins] + [n for n in parts if n in twins]
    for n in order:
        m = parts[n]
        best = None
        tried = []
        named = REST.get(n)
        dirs = ([np.asarray(v, float) / max(float(np.linalg.norm(v)), 1e-12) for v in named]
                if named else rest_orientations(m))
        for v in dirs:
            R = trimesh.geometry.align_vectors(np.asarray(v, float), [0.0, 0.0, -1.0])
            q = m.copy()
            q.apply_transform(R)
            drop = float(q.bounds[0][2])
            q.apply_translation([0, 0, -drop])
            T = np.eye(4)
            T[:3, :3] = R[:3, :3]
            T[:3, 3] = R[:3, 3] - np.array([0.0, 0.0, drop])
            headroom = _feature_floor(n, made, T) - SOLE_CLEAR
            # The sole's own drop belongs in the recorded matrix. Cutting at z=d and then standing
            # the part back on the plate moves it another d. Leaving that out puts every soled
            # part d millimetres off when it is mapped back to check its joints.
            s, d, a, drop2 = q, 0.0, bed_area(q), 0.0
            for step in SOLE_STEPS:
                if step > headroom:
                    break
                if step > 0:
                    # A rejected cut must not be left in `s`. `continue` skips the rest of the
                    # body but does not undo an assignment above it, so the last rejected slice
                    # would be what the loop exits holding.
                    cut = q.slice_plane(plane_origin=[0, 0, step], plane_normal=[0, 0, 1], cap=True)
                    if (cut is None or not len(cut.faces) or not cut.is_watertight
                            or len(cut.split(only_watertight=False)) > 1 or not cut.is_volume):
                        continue                   # `s`, `d` and `a` still describe the last sound cut
                    # A sole deep enough to split the part into several bodies is a cut, not a
                    # sole. A part that is not a single volume fails the whole card union, which
                    # then falls back to a plain concatenation and leaves loose pieces. No repair
                    # can rejoin severed bodies, so that depth is refused above.
                    s = cut.copy()
                    drop2 = float(s.bounds[0][2])
                    s.apply_translation([0, 0, -drop2])
                    d = step
                a = bed_area(s)
                if a >= MIN_BED:
                    break
            T = T.copy()
            T[2, 3] -= drop2
            rep = S.overhang_report(s)
            posts = [np.asarray(j["axis"], float) for j in made if j["child"] == n]
            tilt = max((abs(float(np.degrees(np.arcsin(
                np.clip(abs((T[:3, :3] @ p)[2]), 0, 1))))) for p in posts), default=0.0)
            # bed first, because that is what makes a print fail. Posts and support decide between
            # the orientations that clear the bar
            # The starvation term is a guard. Bed area is scored proportionally, so 5 mm2 and
            # 30 mm2 differ by only 0.6 of the 3.0 available, which is less than the tilt term can
            # swing. Without the guard a starved orientation could win on a small gain in post
            # angle. It does not help a part whose best available orientation is itself starved.
            starved = max(0.0, 1.0 - a / 14.0)
            score = (min(a, 120.0) / 120.0 * 3.0
                     - (tilt / 90.0) * 1.0
                     - starved * 1.5
                     - rep["support_frac"] * 0.8)
            tried.append((score, s, T, a, d, tilt, rep["support_frac"]))
            if best is None or score > best[0]:
                best = tried[-1]
        if n in twins and twins[n] in out and tried:
            pair = out[twins[n]]
            want = _seat_sig(pair)
            near = [(float(np.abs(_seat_sig(t[1]) - want).sum()), t) for t in tried]
            closest = min(k for k, _t in near)
            # Height and outline first, which is cheap and turns anyhow, then the height maps of the
            # faces that pass, which see which side is up. The best scored of the closest wins.
            close = [t for k, t in near if k <= closest + 2.0]
            offs = [(_twin_off(pair, t[1]), t) for t in close]
            least = min(o for o, _t in offs)
            best = max((t for o, t in offs if o <= least * 1.05 + 1e-6), key=lambda t: t[0])
        if best is None:
            out[n] = m
            continue
        _sc, mesh, T, a, d, tilt, sup = best
        # Seating can break a part that was sound. The turn plus the trim at z=0 can leave a few
        # degenerate faces, and one bad part fails the whole card union. Repair it here, where the
        # damage happens, and report it if the repair does not work.
        if not mesh.is_volume:
            fixed = heal(mesh)
            if fixed is not None and fixed.is_volume:
                mesh = fixed
            else:
                notes_bad.append(n)
        out[n] = mesh
        log.append({"part": n, "bed_mm2": round(a, 1), "sole_mm": d, "rest": "named" if named else "scored",
                    "post_off_plate_deg": round(tilt, 1), "support_frac": round(sup, 3),
                    "matrix": T.tolist(),
                    # the size as seated, so a later step can tell a pure slide on the card from a
                    # rotation the packer applied, instead of assuming which one happened
                    "size_mm": [float(v) for v in (mesh.bounds[1] - mesh.bounds[0])],
                    # and where it sat before the layout moved it. `seated` only drops a part to
                    # z=0, so its x and y are wherever the turn left them. Reading the slide off
                    # the placed part's corner alone would count that offset twice.
                    "origin_mm": [float(v) for v in mesh.bounds[0]],
                    "lost_pct": round(100.0 * (1.0 - mesh.volume / parts[n].volume), 1)})
    if verbose:
        for r in sorted(log, key=lambda r: r["bed_mm2"]):
            print(f"  {r['part']:12s} bed {r['bed_mm2']:7.1f} mm2  sole {r['sole_mm']:.1f} mm  "
                  f"post {r['post_off_plate_deg']:4.1f} deg  support {r['support_frac']*100:4.1f}%  "
                  f"-{r['lost_pct']:.1f}% volume")
    if notes_bad:
        print(f"  ! seating left {', '.join(notes_bad)} not a volume and the repair did not take, "
              f"the card union will fail and leave every part loose")
    out = {n: out[n] for n in parts if n in out}           # in the order the parts came
    log.sort(key=lambda r: list(parts).index(r["part"]))
    return out, log


def _slide(mesh, by, matrix):
    """Translate `mesh` and return the running record of every move applied to it.

    Where a part ended up on the card cannot be recovered from the part itself. A part reaches
    the card by a turn (`seated`, which records its matrix) and then a layout move, and the layout
    move may include a 90 degree spin as well as a slide. Reading the move back off the placed
    mesh's corner gives the wrong answer for the spun parts, with no way to tell which those were.
    Recording each move as it is made avoids that.
    """
    by = np.asarray(by, float)
    mesh.apply_translation(by)
    T = np.eye(4)
    T[:3, 3] = by
    return T @ matrix


BAR_PITCH = 34.0         # roughly how often a bar should cross the card, when there is room
BAR_CLEAR = 3.0          # a bar must miss every part by at least this
# Runner bars are narrower than the outer frame. The frame carries the whole card, while a runner bar
# only carries parts. Reserving the frame's width for each bar lane wastes the difference on
# every row (18 mm over six rows), which can decide whether a card fits the bed. One constant is
# used by both the lane and the bar box so they cannot drift apart.
BAR_W = 3.0              # the runner bars that cross the card, narrower than the frame


def _free_bands(placed, H, want=BAR_PITCH, clear=BAR_CLEAR):
    """Heights at which a bar can cross the whole card without touching a part."""
    spans = sorted((float(p.bounds[0][1]) - clear, float(p.bounds[1][1]) + clear)
                   for p in placed.values())
    merged = []
    for lo, hi in spans:
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    gaps = []
    prev = FRAME_W
    for lo, hi in merged:
        if lo - prev > 3.2:
            gaps.append((prev, lo))
        prev = max(prev, hi)
    if H - FRAME_W - prev > 3.2:
        gaps.append((prev, H - FRAME_W))
    bars = []
    for lo, hi in gaps:
        n = max(1, int((hi - lo) // want))
        for i in range(n):
            bars.append(lo + (hi - lo) * (i + 0.5) / n)
    return bars


def lay_out_packed(parts, inner_w=200.0, inner_h=250.0):
    """Nest with MaxRects instead of rows, and rotate parts 90 degrees where that helps.

    There are no shelves in this layout, so bar positions cannot be derived from rows. The runner
    has to be routed separately (see `routed_runner`). Gates are aimed by geometry, so a bar only
    has to be near a part, not directly underneath it.
    """
    placed, moved = {}, {}
    for n, m in parts.items():
        p = m.copy()
        placed[n] = p
        moved[n] = _slide(p, [0, 0, -p.bounds[0][2]], np.eye(4))
    pad = GAP + sprue.GAP
    sizes = {n: (float(p.bounds[1][0] - p.bounds[0][0]) + pad,
                 float(p.bounds[1][1] - p.bounds[0][1]) + pad) for n, p in placed.items()}
    got = maxrects(sizes, inner_w, inner_h)
    if got is None:
        return None
    shapes, top = {}, 0.0
    for n, (x, y, rot) in got.items():
        p = placed[n]
        if rot:
            R = trimesh.transformations.rotation_matrix(np.pi / 2, [0, 0, 1])
            p.apply_transform(R)
            moved[n] = R @ moved[n]
            moved[n] = _slide(p, [0, 0, -p.bounds[0][2]], moved[n])
        dx = FRAME_W + x + pad / 2 - float(p.bounds[0][0])
        dy = FRAME_W + y + pad / 2 - float(p.bounds[0][1])
        moved[n] = _slide(p, [dx, dy, 0.0], moved[n])
        shapes[n] = footprint(p)
        top = max(top, float(p.bounds[1][1]))
    H = top - FRAME_W + pad / 2 + FRAME_W * 2
    return placed, shapes, (inner_w + 2 * FRAME_W, H), None, moved


# Reading-order layout. The caller fills these in through build(rows=..., down=..., across=...).
# Laying the parts out in the order they assemble (top to bottom) makes a kit that
# can be put together without instructions, because the card itself shows where each part goes.
#
# Spinning a part about Z after `seated` has chosen its resting face changes nothing about its
# bed contact, overhangs or first layer, so the reading order costs nothing that matters for print.
#
# ANATOMY is a list of rows of part names in reading order, top row first. Parts not named in any
# row are placed in a last row.
ANATOMY = []
# DOWN is the set of parts whose long axis should point down the card, for example long thin
# parts that hang. Every part of the same kind should be listed, or an unlisted one keeps its
# original angle and can set the width of the whole card by itself.
DOWN = set()
# how far a row must sit above its own bar so the bar's edge, not its centreline, keeps clear
BAR_ROOM = BAR_CLEAR + FRAME_W / 2.0
# ACROSS is the set of parts whose long axis should lie across the card. A long flat part standing
# lengthwise makes its row as tall as the part, which can push the card past the bed. Turned
# across, its row is only as tall as its width.
ACROSS = set()


def _spin_flat(mesh, want):
    """Turn a part about Z so it lies the way the card wants it.

    Only about Z. Any other axis would change which face is on the plate, and `seated` chose that
    face to give the part a first layer.

    `want` is one of:
      None            leave the part as it is.
      "down"/"across" put the part's long axis down the card, or across it.
      ("up", ref)     spin so `ref`, a direction in the part's own frame, points up the card. Give
                      the model's up here and a compact part stands the way it does on the model, so
                      the card read top down shows it the right way up.
      ("long", ref)   put the long axis down the card, with the end nearer `ref` at the top. For a
                      limb that hangs, give the model's up and the joint end goes up, the free end
                      down, however the limb is bent.
    `ref` may project to nothing on the card (it points straight at or away from the viewer); then
    "up" leaves the part alone and "long" falls back to the bare long axis.
    """
    if want is None:
        return mesh, 0.0
    v = np.asarray(mesh.vertices, float)[:, :2]
    c = v.mean(axis=0)
    if isinstance(want, tuple):
        mode, ref = want
        r = np.asarray(ref, float).reshape(-1)[:2]
        rn = float(np.hypot(r[0], r[1]))
        if mode == "up":
            if rn < 1e-6:
                return mesh, 0.0
            turn = np.pi / 2 - float(np.arctan2(r[1], r[0]))
        elif mode == "long":
            _u, _s, vt = np.linalg.svd(v - c, full_matrices=False)
            d = vt[0]
            if rn > 1e-6 and float(d @ (r / rn)) < 0.0:      # point its `ref` end up the card
                d = -d
            turn = np.pi / 2 - float(np.arctan2(d[1], d[0]))
        else:
            raise ValueError(f"_spin_flat: unknown reading mode {mode!r}")
        m = mesh.copy()
        m.apply_transform(trimesh.transformations.rotation_matrix(
            turn, [0, 0, 1], mesh.bounds.mean(axis=0)))
        return m, turn
    u, s, vt = np.linalg.svd(v - c, full_matrices=False)
    ang = float(np.arctan2(vt[0][1], vt[0][0]))          # where its long axis points now
    target = np.pi / 2 if want == "down" else 0.0
    turn = target - ang
    # There is no search for a narrower angle here. The card's width is set by its widest row, so
    # turning each part to its narrowest angle looks useful, but narrowing a part makes it taller
    # and every row grows with it. Measured on one card, a free search took the length from
    # 235.6 mm to 265.4 mm (past a 256 mm bed) and did not reduce the width at all.
    # The intent is then enforced on the bounding box, which is what the card pays for. "down"
    # means the part's long dimension runs down the card. The SVD is only a guess at which
    # dimension that is, and on a bent part with a large end it can guess wrong, leaving one part
    # wide enough to set the width of the whole card.
    # This costs no row height in practice. It only ever swaps a part's two box sides, and a row
    # is as tall as its tallest part, so turning a part upright rarely makes the row taller.
    for extra in (0.0, np.pi / 2):
        t = turn + extra
        R = trimesh.transformations.rotation_matrix(t, [0, 0, 1], mesh.bounds.mean(axis=0))
        pts = trimesh.transform_points(np.asarray(mesh.vertices, float), R)
        wide = float(pts[:, 0].max() - pts[:, 0].min())
        tall = float(pts[:, 1].max() - pts[:, 1].min())
        if (want == "down" and tall >= wide) or (want == "across" and wide >= tall):
            turn = t
            break
    m = mesh.copy()
    m.apply_transform(trimesh.transformations.rotation_matrix(
        turn, [0, 0, 1], mesh.bounds.mean(axis=0)))
    # The drop to the plate is the caller's job. The caller rebuilds this function's work from the
    # returned `turn`, which is a rotation only, and then slides the part down itself. Dropping
    # here as well would leave the caller's slide at zero and the recorded transform missing a
    # translation that was actually applied.
    return m, turn


def lay_out_anatomical(parts, inner_w=200.0, rows=None, down=None, across=None, upright=None,
                       frame_w=FRAME_W, clear=BAR_CLEAR, lane=None):
    """Lay the card out in reading order: the rows given, top to bottom, then any other parts.

    The layout is 2D and the model is 3D, so it is a reading order rather than a literal exploded
    view. A row that will not fit the card's width wraps, and any part the rows do not name is
    added in a last row rather than dropped.

    `upright`, when given, is {name: ("up"|"long", ref)}: parts to turn so they read the way they sit
    on the model (see `_spin_flat`). It wins over `down`/`across` for a part named in both.

    `frame_w` is the outer frame's width, `clear` how near a part may come to it, and `lane` the room
    between two rows besides the part gap. The defaults leave room for a bar under each row.
    """
    lane = BAR_W + 2 * BAR_CLEAR if lane is None else float(lane)
    rows = ANATOMY if rows is None else rows
    down = DOWN if down is None else set(down)
    across = ACROSS if across is None else set(across)
    upright = {} if upright is None else dict(upright)
    placed, shapes, moved = {}, {}, {}
    order, seen = [], set()
    for row in rows:
        keep = [n for n in row if n in parts]
        if keep:
            order.append(keep)
        seen.update(keep)
    leftover = sorted(n for n in parts if n not in seen)
    if leftover:
        order.append(leftover)                            # parts no row named

    for n, m in parts.items():
        want = upright.get(n, "down" if n in down else ("across" if n in across else None))
        p, turn = _spin_flat(m.copy(), want)
        placed[n] = p
        R = np.eye(4)
        if turn:
            R = trimesh.transformations.rotation_matrix(turn, [0, 0, 1], m.bounds.mean(axis=0))
        moved[n] = _slide(p, [0, 0, -p.bounds[0][2]], R)

    # The card is as wide as its widest row, not as wide as the bed. A fixed width leaves empty
    # frame beside narrow rows, which wastes filament and makes the reading order harder to see.
    need = 0.0
    for row in order:
        need = max(need, sum(float(placed[n].bounds[1][0] - placed[n].bounds[0][0]) + GAP
                             for n in row))
    # The width needs a little slack, or the row that defined it wraps out of it. Without slack the
    # usable width equals `need` exactly, and the last part on the widest row can fail
    # `wide + w > usable` on floating point alone. That throws it onto a line of its own and costs
    # a whole runner lane plus its height.
    widest = max(float(p.bounds[1][0] - p.bounds[0][0]) for p in placed.values()) + GAP + 2 * clear
    inner_w = max(min(inner_w, max(need + 2 * clear + 0.5, 60.0)), widest)

    y = frame_w + GAP / 2 + lane
    at, bar_ys = {}, []
    # Y grows upwards, so the first row placed is the bottom one. The rows are placed in reverse
    # so the first row given ends up at the top and the card reads from the top down.
    for row in reversed(order):
        # a row wider than the card wraps onto the next line rather than running off the edge
        # A part that reaches the side rail is welded to it, and snipping its gates cannot free
        # it, because the gates are not what holds it. The usable width is the inside of the
        # frame less that clearance at each end.
        usable = inner_w - 2 * clear
        lines, line, wide = [], [], 0.0
        for n in row:
            w = float(placed[n].bounds[1][0] - placed[n].bounds[0][0]) + GAP
            if line and wide + w > usable:
                lines.append(line)
                line, wide = [], 0.0
            line.append(n)
            wide += w
        if line:
            lines.append(line)
        for line in reversed(lines):       # rows are placed bottom first, and so are a row's own lines
            widths = [float(placed[n].bounds[1][0] - placed[n].bounds[0][0]) + GAP for n in line]
            tall = max(float(placed[n].bounds[1][1] - placed[n].bounds[0][1]) for n in line)
            # centred, so it reads straight, and never nearer the rail than a part may sit
            x = frame_w + clear + max(0.0, (usable - sum(widths))) / 2.0
            for n, w in zip(line, widths):
                dx = x + GAP / 2 - float(placed[n].bounds[0][0])
                dy = y - float(placed[n].bounds[0][1])
                moved[n] = _slide(placed[n], [dx, dy, 0.0], moved[n])
                shapes[n] = footprint(placed[n])
                # `at` is relative to the inside of the frame, not an absolute position. The
                # shelf bar placer reads it as `FRAME_W + at.y + GAP/2 - BAR_BACK`, so absolute
                # coordinates would count the frame twice and put every bar through the row above.
                at[n] = (x - frame_w, y - frame_w - GAP / 2)
                x += w
            # A bar is a box with width, not a line. Deriving its position from `at` with the
            # shelf packer's formula can put its edge inside a row. So this layout places its own
            # bars: the bar's centre sits half its width plus the clearance below the row it
            # carries, and the next row starts beyond it.
            bar_ys.append(y - clear - BAR_W / 2.0)
            # No extra `GAP` on top of the lane. The lane already has BAR_CLEAR on both sides of
            # the bar, so adding the part gap again would charge for the same clearance twice
            # (12 mm over six rows, enough to decide whether the card fits the bed).
            y += tall + GAP + lane
    H = y - GAP / 2 + frame_w
    return placed, shapes, (inner_w + 2 * frame_w, H), at, moved, bar_ys


# A nested card, the way most printed kit cards are drawn: the parts fitted close by their real
# outlines inside a thin frame, and thin straight runners in the gaps between them. Every part is
# held at two or more points on different sides, so the card can be picked up and shaken and
# nothing swings or drops. A part held at one point can pivot on its gate and snap it in handling.
NEST_GAP = 1.5           # air between a part and the runner end its gate crosses
NEST_RUNNER_W = 2.0      # a runner in the gaps
NEST_FRAME_W = 2.5       # the outer frame
NEST_CORNER = 3.0        # its corner radius
NEST_CORRIDOR = NEST_GAP + NEST_RUNNER_W / 2.0 + 0.5   # what each part keeps clear round it in the nest
NEST_STEP = 0.5          # the nest's raster, in mm
NEST_UPRIGHT_SLACK = 10.0  # how much lower in the nest a part may sit to keep reading the right way up
NEST_TAG_OWN = 2.0       # how much nearer its own part than any other a number tag must sit, in mm
NEST_TAG_APART = 3.0     # the least gap between two number tags, so two numbers never read as one
NEST_TRIES = 6           # how many times the nest is laid again with more room round crowded parts
NEST_TAG_STUB = 8.0      # the longest stub that may carry a number tag out to open space beside its part
SAME_SHAPE_TOL = 1e-3    # relative difference in volume, area and principal moments under which two parts are one shape
PLATE_H = 9.0            # a name plate along the top edge, when the card has a name
PLATE_TEXT_H = 6.5
HOLDS = ((20.0, 2), (40.0, 3), (float("inf"), 4))   # how many runners hold a part, by its size
HOLD_SPREAD_DEG = 90.0   # the widest angle between a part's holds, round its centre, at the least
NEST_ALIGN_MM = 3.0      # how much longer a runner may be when it continues a line already drawn


def _outline(mesh):
    return _cached_outline(mesh)[1]


def nest_outlines(parts, width=100.0, corridor=NEST_CORRIDOR, step=NEST_STEP, frame_w=NEST_FRAME_W,
                  top=0.0, prefer=None, slack=None, near=None):
    """Fit the parts close by their real outlines: (placed, moved, (W, H)).

    Largest first, each tried in four quarter turns about Z, at the lowest place where its outline,
    grown by `corridor`, overlaps nothing placed (a bottom-left fill on a raster of `step` mm). Two
    parts then stand at least twice `corridor` apart, room for one runner between them. `width` is
    the inside of the frame. `top` reserves room along the top edge (a name plate). `corridor` may
    be a mapping of part name to its own corridor, for a part that needs more room round it. A turn
    about Z keeps the face each part rests on, so it changes nothing about how it prints.

    `prefer` maps a part to the turn (radians about Z) at which it reads the way it sits on the model
    (from `_spin_flat`). That turn is kept unless another quarter turn sits more than `slack` mm
    (`NEST_UPRIGHT_SLACK`) lower in the nest, so a head reads face up wherever the space allows.

    `near` names parts to keep together along the left edge of the card (x = 0). They are placed
    first, largest first, each at the leftmost place and then the lowest, so they fill a strip down
    that edge; the rest fill round them as usual. On a card in two colours this gathers the parts
    with a second colour beside the second nozzle's prime tower, so that nozzle does not travel
    across the card, and over parts in the first colour, to reach them.
    """
    prefer = prefer or {}
    near = set(near or ())
    slack_rows = (NEST_UPRIGHT_SLACK if slack is None else float(slack)) / step
    from scipy.signal import fftconvolve
    from shapely import contains_xy
    cols = int(width / step)
    canvas = np.zeros((int(1200 / step), cols), bool)
    placed, moved = {}, {}
    order = sorted(parts, key=lambda n: (n not in near, -_outline(parts[n]).area))
    for n in order:
        m0 = parts[n]
        best, first = None, None
        base = float(prefer.get(n, 0.0))
        for k in range(4):
            c = m0.bounds.mean(axis=0)
            R = trimesh.transformations.rotation_matrix(base + k * np.pi / 2, [0, 0, 1], c)
            m = m0.copy()
            m.apply_transform(R)
            fp = _outline(m).buffer(corridor.get(n, NEST_CORRIDOR) if isinstance(corridor, dict) else corridor)
            x0, y0, x1, y1 = fp.bounds
            xs = x0 + (np.arange(int((x1 - x0) / step) + 1) + 0.5) * step
            ys = y0 + (np.arange(int((y1 - y0) / step) + 1) + 0.5) * step
            X, Y = np.meshgrid(xs, ys)
            mask = contains_xy(fp, X, Y)
            h, w = mask.shape
            if w > cols:
                continue
            hits = fftconvolve(canvas.astype(float), mask[::-1, ::-1].astype(float), mode="valid") > 0.5
            free = np.argwhere(~hits)
            if not len(free):
                continue
            tops = free[:, 0] + h
            if n in near:
                i = np.lexsort((tops, free[:, 1]))[0]
                key = (int(free[i][1]), int(tops[i]))
            else:
                i = np.lexsort((free[:, 1], tops))[0]
                key = (int(tops[i]), int(free[i][1]))
            got = (key, int(free[i][0]), int(free[i][1]), R, m, mask, x0, y0)
            if k == 0:
                first = got
            if best is None or key < best[0]:
                best = got
        if n in prefer and first is not None and first[0][0] - best[0][0] <= slack_rows:
            best = first                       # it reads the right way up, at little or no cost
        if best is None:
            raise ValueError(f"nest_outlines: {n} does not fit a card {width} mm wide")
        _key, r, cc, R, m, mask, x0, y0 = best
        h, w = mask.shape
        canvas[r:r + h, cc:cc + w] |= mask
        by = [frame_w + cc * step - x0, frame_w + r * step - y0, -float(m.bounds[0][2])]
        moved[n] = _slide(m, by, R)
        placed[n] = m
    used = np.argwhere(canvas.any(axis=1))
    H = frame_w + (int(used.max()) + 1) * step + top + frame_w
    return placed, moved, (width + 2 * frame_w, H)



def _straight_turn(mesh):
    """The turn about Z (radians) that lays a part's longest side along the card's Y axis.

    A part set at whatever angle packs tightest reads as scattered. Turned so its long side runs
    straight along or across the card, two parts of one shape read as a pair and the card as laid
    out on purpose. The long side is the long side of the smallest rectangle round the outline.
    """
    rect = _outline(mesh).minimum_rotated_rectangle
    xy = np.asarray(rect.exterior.coords)[:4]
    edges = [xy[(i + 1) % 4] - xy[i] for i in range(2)]
    long = max(edges, key=lambda e: float(np.hypot(*e)))
    return float(np.pi / 2.0 - np.arctan2(long[1], long[0]))


def _relief(mesh, mirror=False, cell=0.5, n=6000):
    """A part's top-down height map about the middle of its outline: {(column, row): highest z}.

    Two turns of a part can share an outline (a C seen edge-on and face-on, a square plate with a
    fin on one edge) and still look nothing alike on the card. The height over each spot tells them
    apart. With `mirror`, the map of the part's mirror image (x reversed).
    """
    pts = np.asarray(_surface_points(mesh, n, seed=7), float)
    o = _outline(mesh).centroid
    x = pts[:, 0] - o.x
    if mirror:
        x = -x
    return _heights(x, pts[:, 1] - o.y, pts[:, 2] - float(mesh.bounds[0][2]), cell)


def _heights(x, y, z, cell):
    """The highest z in each `cell`-sized square: {(column, row): z}."""
    k = np.stack([np.floor(x / cell), np.floor(y / cell)], axis=1).astype(np.int64)
    order = np.lexsort((-z, k[:, 1], k[:, 0]))           # highest point of each cell first
    k, z = k[order], z[order]
    first = np.r_[True, np.any(k[1:] != k[:-1], axis=1)]
    return {tuple(int(v) for v in q): float(h) for q, h in zip(k[first], z[first])}


def _relief_off(a, b):
    """How far apart two height maps are: the height difference summed over every cell either has."""
    return sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b))


def nest_mirror(parts, pairs, width=100.0, corridor=NEST_CORRIDOR, step=NEST_STEP, frame_w=NEST_FRAME_W,
                top=0.0, prefer=None):
    """Lay the parts out symmetrically about the card's centre line: (placed, moved, (W, H)).

    `pairs` lists (left, right) parts that mirror each other (a left and a right arm, two of four
    wheels). Every other part is a centre part and stands with the middle of its outline on the
    centre line. The right part of a pair stands where the left one's mirror image stands, turned to
    the quarter turn that looks most like that mirror image from above (its height map, `_relief`). Every part is first turned
    straight (`_straight_turn`), or to its turn in `prefer` (radians about Z) when it has one, and
    is then tried only in quarter turns, so it lies straight along or across the card. A part in
    `prefer` keeps that reading turn unless another quarter turn sits more than
    `NEST_UPRIGHT_SLACK` lower, as in `nest_outlines`, so a head reads face up where space allows.

    Largest first, a centre part takes the lowest place on the centre line where it overlaps nothing,
    and a pair takes the lowest place where both halves fit and then the one nearest the centre line,
    so the middle fills before the sides. Each outline is grown by `corridor` (a number, or a mapping
    of part name to its own), so two parts stand far enough apart for a runner. `width` is the inside
    of the frame and `top` reserves room along the top edge (a name plate).

    A turn about Z keeps the face each part rests on, so it changes nothing about how it prints.
    Use `mirror_report` to measure how symmetric the result is.
    """
    prefer = prefer or {}
    pairs = [tuple(p) for p in pairs]
    paired = [n for p in pairs for n in p]
    for n in paired:
        if n not in parts:
            raise ValueError(f"nest_mirror: {n} is named in a pair but is not a part")
    if len(set(paired)) != len(paired):
        raise ValueError("nest_mirror: a part is named in more than one pair")
    from scipy.signal import fftconvolve
    from shapely import contains_xy
    cols = int(round(width / step))
    canvas = np.zeros((int(1200 / step), cols), bool)

    def grow(n):
        return corridor.get(n, NEST_CORRIDOR) if isinstance(corridor, dict) else corridor

    if isinstance(corridor, dict):
        # room given to one half of a pair goes to both, or the pair stops mirroring
        corridor = dict(corridor)
        for a, b in pairs:
            if a in corridor or b in corridor:
                corridor[a] = corridor[b] = max(grow(a), grow(b))

    def turned(n, k):
        m0 = parts[n]
        base = float(prefer[n]) if n in prefer else _straight_turn(m0)
        R = trimesh.transformations.rotation_matrix(base + k * np.pi / 2, [0, 0, 1], m0.bounds.mean(axis=0))
        m = m0.copy()
        m.apply_transform(R)
        fp = _outline(m).buffer(grow(n))
        x0, y0, x1, y1 = fp.bounds
        xs = x0 + (np.arange(int((x1 - x0) / step) + 1) + 0.5) * step
        ys = y0 + (np.arange(int((y1 - y0) / step) + 1) + 0.5) * step
        X, Y = np.meshgrid(xs, ys)
        mask = contains_xy(fp, X, Y)
        # the outline's own middle, in raster columns from the mask's left edge
        ox0, _oy0, ox1, _oy1 = _outline(m).bounds
        mid = ((ox0 + ox1) / 2.0 - x0) / step
        return R, m, mask, x0, y0, mid

    def hits_of(mask):
        return fftconvolve(canvas.astype(float), mask[::-1, ::-1].astype(float), mode="valid") > 0.5

    placed, moved = {}, {}

    def put(n, R, m, mask, x0, y0, r, cc):
        h, w = mask.shape
        canvas[r:r + h, cc:cc + w] |= mask
        by = [frame_w + cc * step - x0, frame_w + r * step - y0, -float(m.bounds[0][2])]
        moved[n] = _slide(m, by, R)
        placed[n] = m

    units = [("pair", p) for p in pairs] + [("centre", (n,)) for n in parts if n not in paired]
    units.sort(key=lambda u: -sum(_outline(parts[n]).area for n in u[1]))
    centre_col = cols / 2.0
    slack_rows = NEST_UPRIGHT_SLACK / step         # as nest_outlines, a reading turn is kept within this
    for kind, names in units:
        if kind == "centre":
            n = names[0]
            best = first = None
            for k in range(4):
                R, m, mask, x0, y0, mid = turned(n, k)
                h, w = mask.shape
                cc = int(round(centre_col - mid))
                if w > cols or cc < 0 or cc + w > cols:
                    continue
                hits = hits_of(mask)
                free = np.flatnonzero(~hits[:, cc])
                if not len(free):
                    continue
                key = (int(free[0]) + h, k)
                got = (key, R, m, mask, x0, y0, int(free[0]), cc)
                if k == 0:
                    first = got
                if best is None or key < best[0]:
                    best = got
            if best is None:
                raise ValueError(f"nest_mirror: {n} does not fit on the centre line of a card {width} mm wide")
            if n in prefer and first is not None and first[0][0] - best[0][0] <= slack_rows:
                best = first                       # it reads the right way up for a little more height
            put(n, *best[1:])
            continue
        a, b = names
        best = first = None
        for k in range(4):
            Ra, ma, maska, xa, ya, mida = turned(a, k)
            # the right part: the quarter turn that looks most like the left one's mirror image from
            # above, by height as well as outline (`_relief`)
            want = _relief(ma, mirror=True)
            twin = None
            for j in range(4):
                Rb, mb, maskb, xb, yb, midb = turned(b, j)
                off = _relief_off(want, _relief(mb))
                if twin is None or off < twin[0]:
                    twin = (off, Rb, mb, maskb, xb, yb, midb)
            _off, Rb, mb, maskb, xb, yb, midb = twin
            ha, wa = maska.shape
            hb, wb = maskb.shape
            hits_a, hits_b = hits_of(maska), hits_of(maskb)
            rows = min(hits_a.shape[0], hits_b.shape[0])
            for ca in range(0, cols - wa + 1):
                # the right part's middle stands as far right of the centre line as the left one's is left
                cb = int(round(cols - (ca + mida) - midb))
                if cb < 0 or cb + wb > cols or ca + mida > centre_col or cb + midb < centre_col:
                    continue
                if ca + wa > cb:
                    continue                   # the halves stand side by side at one height, never overlapping
                free = np.flatnonzero(~(hits_a[:rows, ca] | hits_b[:rows, cb]))
                if not len(free):
                    continue
                r = int(free[0])
                key = (r + max(ha, hb), -ca, k)
                got = (key, (Ra, ma, maska, xa, ya, r, ca), (Rb, mb, maskb, xb, yb, r, cb))
                if k == 0 and (first is None or key < first[0]):
                    first = got
                if best is None or key < best[0]:
                    best = got
        if best is None:
            raise ValueError(f"nest_mirror: the pair {a}, {b} does not fit a card {width} mm wide")
        if a in prefer and first is not None and first[0][0] - best[0][0] <= slack_rows:
            best = first                           # the left one reads the right way up, its twin mirrors it
        put(a, *best[1])
        put(b, *best[2])
    used = np.argwhere(canvas.any(axis=1))
    H = frame_w + (int(used.max()) + 1) * step + top + frame_w
    return placed, moved, (width + 2 * frame_w, H)


def mirror_report(placed, pairs, W):
    """How symmetric a laid-out card is about its centre line x = W / 2.

    For each pair, how far the right part's middle is from the mirror image of the left one's
    (`off_mm`, across and along the card), and how different the right outline is from the left
    one's mirror image, as a share of the left one's area (`shape`). For each centre part, how far
    the middle of its outline is from the centre line (`centre_off_mm`). `whole` is the share of the
    card's whole footprint that its mirror image does not cover, 0 for a perfectly symmetric card.
    """
    mid = W / 2.0
    out = {"pairs": [], "centre": [], "whole": None}
    paired = {n for p in pairs for n in p}
    for a, b in pairs:
        oa, ob = _outline(placed[a]), _outline(placed[b])
        ma = shapely_affinity.scale(oa, xfact=-1.0, origin=(mid, 0.0))
        off = (float(ob.centroid.x - ma.centroid.x), float(ob.centroid.y - ma.centroid.y))
        shape = float(ma.symmetric_difference(ob).area / max(oa.area, 1e-9))
        out["pairs"].append({"pair": [a, b], "off_mm": [round(off[0], 2), round(off[1], 2)],
                             "shape": round(shape, 3)})
    for n in placed:
        if n not in paired:
            x0, _y0, x1, _y1 = _outline(placed[n]).bounds
            out["centre"].append({"part": n, "centre_off_mm": round((x0 + x1) / 2.0 - mid, 2)})
    whole = unary_union([_outline(m) for m in placed.values()])
    mirrored = shapely_affinity.scale(whole, xfact=-1.0, origin=(mid, 0.0))
    out["whole"] = round(float(whole.difference(mirrored).area / max(whole.area, 1e-9)), 3)
    return out

def _hold_count(outline):
    x0, y0, x1, y1 = outline.bounds
    size = max(x1 - x0, y1 - y0)
    return next(k for limit, k in HOLDS if size < limit)


def web_runners(placed, W, H, gap=NEST_GAP, width=NEST_RUNNER_W, frame_w=NEST_FRAME_W,
                corner=NEST_CORNER, extra=None, pairs=None):
    """The runners of a nested card: (network, holds, weak).

    `network` is one 2D shape (shapely): the outer frame, `extra` (a name plate) and thin straight
    runners in the gaps. Each part, largest first, is held by two to four runners (`HOLDS`), each
    running straight along an axis from a point `gap` off the part to the frame or to a runner
    already drawn, so the runners join into one web. A part boxed in by its neighbours is reached
    by an L of two straight runners. The holds of one part are spread round it, at least
    `HOLD_SPREAD_DEG` apart where its outline allows. `holds` maps each part to its hold points (on
    the `gap` ring, where its gates go). `weak` names the parts held at fewer than two points or not
    spread round, the parts that could swing on the card.

    With `pairs` (the (left, right) pairs of a card laid out by `nest_mirror`), the runners are
    mirrored too. They are drawn for the left half only, for the left part of each pair and the
    left side of each centre part, never cross the centre line, and are then copied mirrored onto the
    right half, so the frame is as symmetric as the parts. Each right part's holds are the mirror
    images of its left twin's, moved onto its own gap ring where the two outlines differ, and a
    centre part is held on both sides of the line.
    """
    from shapely.geometry import LineString
    from shapely.ops import nearest_points, unary_union
    fps = {n: _outline(m) for n, m in placed.items()}
    outer = shapely_box(0.0, 0.0, W, H).buffer(-corner).buffer(corner)
    net = outer.difference(outer.buffer(-frame_w))
    if extra is not None:
        net = unary_union([net, extra])
    mid = W / 2.0
    rights = {b for _a, b in pairs} if pairs else set()
    lefts = {a for a, _b in pairs} if pairs else set()
    own_fps = fps
    if pairs:
        # The runners of the left half are copied onto the right, so they must clear the right
        # parts too. A twin is rarely an exact mirror image (a right leg bent a little more than the
        # left), so runners drawn round the left part alone can run into its twin once copied, and
        # a runner inside a part fuses it to the frame. So the left half is drawn round each part's
        # envelope, the part together with its twin's mirror image (a centre part with its own), and
        # the right half's envelopes are the mirror images of those. Each hold then steps from the
        # envelope onto its own part's gap ring.
        def flip(g):
            return shapely_affinity.scale(g, xfact=-1.0, origin=(mid, 0.0))
        env = {}
        for a, b in pairs:
            env[a] = unary_union([fps[a], flip(fps[b])])
            env[b] = flip(env[a])
        for n in fps:
            if n not in env:
                env[n] = unary_union([fps[n], flip(fps[n])])
        fps = env
    strict = {n: p.buffer(gap * 0.95) for n, p in fps.items()}
    frame_only = net
    # ⛔ The centre line is no target. A runner ending on it meets only its own mirror image, and the
    # two make a bar between parts that reaches the frame only if something else happens to cross
    # it. Under one geometry library the test card had none, and two bars hung free. Every runner of
    # the left half ends on what is already joined to the frame, and none crosses the line, so the
    # web is joined by construction and so is its mirror image.
    axes = ((1, 0), (-1, 0), (0, 1), (0, -1))
    diagonals = tuple((dx * 0.7071067811865476, dy * 0.7071067811865476)
                      for dx in (1, -1) for dy in (1, -1))

    def clear(band, n):
        if pairs and band.bounds[2] > mid + 1e-6:
            return False                          # the right half is the mirror image, never drawn
        own = fps[n].buffer(gap * 0.6)
        return not band.intersects(own) and not any(band.intersects(s) for k, s in strict.items() if k != n)

    def straight(a, n, current, dirs=axes):
        out = []
        for dx, dy in dirs:
            ray = LineString([(a.x, a.y), (a.x + dx * 1000.0, a.y + dy * 1000.0)])
            hit = ray.intersection(current)
            if hit.is_empty:
                continue
            b = nearest_points(a, hit)[1]
            d = a.distance(b)
            if d <= width / 2.0:
                out.append((0.0, None, (dx, dy)))           # the frame or a runner is right there
                continue
            band = LineString([(a.x, a.y), (b.x + dx * 0.4, b.y + dy * 0.4)]).buffer(width / 2.0, cap_style=2)
            if clear(band, n):
                out.append((d, band, (dx, dy)))
        return out

    def nearest(a, n, current):
        _a, b = nearest_points(a, current)
        d = a.distance(b)
        if d <= width / 2.0:
            return 0.0, None
        v = (np.asarray(b.coords[0]) - np.asarray(a.coords[0])) / d
        band = LineString([(a.x, a.y), tuple(np.asarray(b.coords[0]) + v * 0.4)]).buffer(width / 2.0, cap_style=2)
        return (d, band) if clear(band, n) else None

    def l_shaped(a, n, current):
        best = None
        for dx, dy in axes:
            for d in np.arange(2.0, 70.0, 1.0):
                q = (a.x + dx * d, a.y + dy * d)
                leg = LineString([(a.x, a.y), q]).buffer(width / 2.0, cap_style=2)
                if not clear(leg, n):
                    break
                for ex, ey in axes:
                    if (ex, ey) in ((dx, dy), (-dx, -dy)):
                        continue
                    ray = LineString([q, (q[0] + ex * 1000.0, q[1] + ey * 1000.0)])
                    hit = ray.intersection(current)
                    if hit.is_empty:
                        continue
                    b = nearest_points(Point(q), hit)[1]
                    leg2 = LineString([(q[0] - ex * width / 2.0, q[1] - ey * width / 2.0),
                                       (b.x + ex * 0.4, b.y + ey * 0.4)]).buffer(width / 2.0, cap_style=2)
                    if not clear(leg2, n):
                        continue
                    total = d + Point(q).distance(b)
                    if best is None or total < best[0]:
                        best = (total, unary_union([leg, leg2]))
        return best

    holds, weak = {}, []
    runners = []                                   # every runner drawn, without the centre line
    # The columns and rows runners already run along. A runner that continues one of them reads as
    # one straight line through the card instead of a new short one beside it, so it is preferred
    # by `NEST_ALIGN_MM` of length, and its start is moved to where that line meets the part's gap.
    lines_x, lines_y = [], []
    for n in sorted(fps, key=lambda k: -fps[k].area):
        if n in rights:
            continue                              # held by the mirror image of its left twin's runners
        p = fps[n]
        want = _hold_count(p)
        centre_part = bool(pairs) and n not in lefts
        if centre_part:
            want = max(1, -(-want // 2))          # each hold on the left side is mirrored to the right
        ring = p.buffer(gap).exterior
        c = np.asarray(p.centroid.coords[0])
        starts = [ring.interpolate(t) for t in np.linspace(0.0, ring.length, max(int(ring.length), 16),
                                                            endpoint=False)]
        if centre_part:
            starts = [q for q in starts if q.x <= mid - sprue.MIN_GATE_SEP / 2.0]
        x0, y0, x1, y1 = ring.bounds
        for lx in lines_x:
            if x0 < lx < x1:
                hit = ring.intersection(LineString([(lx, y0 - 1.0), (lx, y1 + 1.0)]))
                starts += [q for q in getattr(hit, "geoms", [hit]) if q.geom_type == "Point"]
        for ly in lines_y:
            if y0 < ly < y1:
                hit = ring.intersection(LineString([(x0 - 1.0, ly), (x1 + 1.0, ly)]))
                starts += [q for q in getattr(hit, "geoms", [hit]) if q.geom_type == "Point"]

        def lined_up(a, way):
            if way[0] == 0:
                return any(abs(a.x - lx) < 0.6 for lx in lines_x)
            return any(abs(a.y - ly) < 0.6 for ly in lines_y)
        cands = []
        for a in starts:
            for d, band, way in straight(a, n, net):
                cands.append((d - (NEST_ALIGN_MM if band is not None and lined_up(a, way) else 0.0), a, band, way))
        cands.sort(key=lambda x: x[0])
        need = HOLD_SPREAD_DEG if want == 2 else 360.0 / (want + 1)
        chosen = []

        def angle(a):
            return float(np.degrees(np.arctan2(a.y - c[1], a.x - c[0])))

        def apart(a):
            return all(abs((angle(a) - angle(b) + 180.0) % 360.0 - 180.0) >= need * 0.9
                       and a.distance(b) >= sprue.MIN_GATE_SEP for b, _band in chosen)
        for d, a, band, way in cands:
            if apart(a):
                chosen.append((a, band))
                if band is not None:
                    (lines_x if way[0] == 0 else lines_y).append(a.x if way[0] == 0 else a.y)
            if len(chosen) >= want:
                break
        if len(chosen) < want:
            # the sides no straight runner reaches get an L, where one fits
            for a in starts[::3]:
                if len(chosen) >= want:
                    break
                if not apart(a):
                    continue
                got = l_shaped(a, n, net)
                if got is not None:
                    chosen.append((a, got[1]))
        if len(chosen) < 2:
            # A part boxed in by its neighbours, with no way out along an axis, gets a runner at 45
            # degrees, and failing that the shortest straight runner at any angle. A part left
            # unattached prints as a loose piece that drops off the card.
            more = []
            for a in starts:
                for d, band, _way in straight(a, n, net, diagonals):
                    more.append((d, a, band))
                got = nearest(a, n, net)
                if got is not None:
                    more.append((got[0], a, got[1]))
            more.sort(key=lambda x: x[0])
            for d, a, band in more:
                if apart(a):
                    chosen.append((a, band))
                if len(chosen) >= want:
                    break
        bands = [b for _a, b in chosen if b is not None]
        if bands:
            net = unary_union([net] + bands)
            runners.extend(bands)
        holds[n] = [(float(a.x), float(a.y)) for a, _b in chosen]
        if centre_part:
            holds[n] += [(2.0 * mid - x, y) for x, y in holds[n]]
        if not pairs:
            widest = max((abs((angle(a1) - angle(a2) + 180.0) % 360.0 - 180.0)
                          for i, (a1, _b1) in enumerate(chosen) for a2, _b2 in chosen[i + 1:]), default=0.0)
            if len(chosen) < 2 or widest < HOLD_SPREAD_DEG * 0.9:
                weak.append(n)
    if not pairs:
        return net, holds, weak
    # the left half drawn, the right half its mirror image
    # the left half's runners and frame, cut exactly at the centre line, and their mirror image
    drawn = unary_union([frame_only] + runners).intersection(shapely_box(-1.0, -1.0, mid, H + 1.0))
    for a, b in pairs:
        holds[b] = [(2.0 * mid - x, y) for x, y in holds.get(a, [])]
    # Every hold so far is on an envelope's gap ring. It steps onto its own part's ring by a short
    # link. The hold is outside that ring (the envelope holds the part), and a straight line from a
    # point outside a shape to the nearest point of its boundary never enters the shape, so a link
    # cannot touch its part.
    links = []
    for n, pts in holds.items():
        ring = own_fps[n].buffer(gap).exterior
        got = []
        for x, y in pts:
            q = Point(x, y)
            on = ring.interpolate(ring.project(q))
            d = q.distance(on)
            if d > 0.05:
                # flat at the ring like every runner end, since a round end would reach into the
                # gap, and started half a width back so it overlaps the runner it leaves
                v = (np.asarray(on.coords[0]) - np.asarray(q.coords[0])) / d
                back = np.asarray(q.coords[0]) - v * width / 2.0
                links.append(LineString([tuple(back), (on.x, on.y)]).buffer(width / 2.0, cap_style=2))
            got.append((float(on.x), float(on.y)))
        holds[n] = got
    net = unary_union([frame_only, drawn, flip(drawn)] + links)
    for n, pts in holds.items():
        c = np.asarray(own_fps[n].centroid.coords[0])
        ang = [float(np.degrees(np.arctan2(y - c[1], x - c[0]))) for x, y in pts]
        widest = max((abs((a1 - a2 + 180.0) % 360.0 - 180.0) for i, a1 in enumerate(ang) for a2 in ang[i + 1:]),
                     default=0.0)
        if len(pts) < 2 or widest < HOLD_SPREAD_DEG * 0.9:
            weak.append(n)
    return net, holds, weak


def name_plate(text, W, H, frame_w=NEST_FRAME_W, height=FRAME_T):
    """A plate along the top edge with `text` standing on it, as kit cards carry their name:
    (plate shape, text solids). The text is `PLATE_TEXT_H` tall and stands `MARK_DEPTH` proud."""
    from shapely import affinity
    g = _glyphs(text, PLATE_TEXT_H * 1.38)
    if g is None or g.is_empty:
        return None, []
    x0, y0, x1, y1 = g.bounds
    w = (x1 - x0) + 8.0
    plate = shapely_box(W / 2.0 - w / 2.0, H - frame_w - PLATE_H + 1.0, W / 2.0 + w / 2.0, H - frame_w / 2.0)
    g = affinity.translate(g, W / 2.0 - (x0 + x1) / 2.0,
                           (plate.bounds[1] + plate.bounds[3]) / 2.0 - (y0 + y1) / 2.0)
    pieces = g.geoms if g.geom_type == "MultiPolygon" else [g]
    solids = [trimesh.creation.extrude_polygon(q, MARK_DEPTH + MARK_SINK,
                                               transform=trimesh.transformations.translation_matrix(
                                                   [0.0, 0.0, height - MARK_SINK]))
              for q in pieces]
    return plate, solids


def number_tags(placed, numbers, network, shape=None, gap=NEST_GAP, z=FRAME_T, reach=10.0, pairs=None,
                mid=None):
    """`_number_tags`, and for any part left without a tag, a second try at four times the reach.

    A tag must sit at least `NEST_TAG_OWN` nearer its own part than any other, so the number cannot
    send a reader to the wrong part. Only a part that finds no such place within four times the
    reach gets a tag without that rule, as near its own part as there is room for.

    With `pairs` and `mid` (a card laid out by `nest_mirror`, mirrored about x = `mid`), each pair's
    tags are mirror images where a place exists for both, and a centre part's tag stands on the
    centre line where it can.
    """
    out, missing = {}, list(numbers)
    for r, own in ((reach, NEST_TAG_OWN), (reach * 4.0, NEST_TAG_OWN), (reach * 4.0, None)):
        if not missing:
            break
        taken = [plate for plate, _s in out.values()]
        more, missing = _number_tags(placed, {n: numbers[n] for n in missing}, network, shape, gap, z,
                                     r, taken=taken, own=own, pairs=pairs, mid=mid)
        out.update(more)
    return out, missing


def same_shape(parts, tol=SAME_SHAPE_TOL):
    """The parts that share a shape: {name: [every part with that shape, itself included]}.

    Two parts are one shape when their volume, surface area and principal moments of inertia agree
    within `tol`, relative. None of these change when a part is moved or turned, so four wheels made
    from one mesh and placed at four corners are one group. A mirror image passes too, which suits
    the nest, since it lays out a part and its mirror image alike.
    """
    def sig(m):
        moments = np.sort(np.asarray(m.principal_inertia_components, float))
        return np.r_[abs(float(m.volume)), float(m.area), moments]
    seen = []                                  # (signature, [names])
    for n in sorted(parts):
        s = sig(parts[n])
        for t, names in seen:
            if np.all(np.abs(s - t) <= tol * np.maximum(np.abs(s), np.abs(t)) + 1e-9):
                names.append(n)
                break
        else:
            seen.append((s, [n]))
    return {n: list(names) for _s, names in seen for n in names}


def crowded_tags(tags, placed, numbers=None):
    """The parts whose number tag breaks the nesting rule: [name], sorted.

    A part is named when its tag sits less than `NEST_TAG_OWN` nearer its own part than any other
    (`tag_clearance`), and, when `numbers` is given, when it is numbered but has no tag at all.
    `tags` is `build`'s {name: [x0, y0, x1, y1]} and `placed` its parts.
    """
    bad = {n for n, (own, other, _w) in tag_clearance(tags, placed).items() if own + NEST_TAG_OWN > other}
    if numbers is not None:
        bad |= {n for n in numbers if n in placed and n not in tags}
    return sorted(bad)


def reading_numbers(names, rows=None):
    """The number of each part: {name: number}, from 1.

    They follow the reading order in `rows` (top row first, then left to right), so a nested card,
    whose layout has no rows, is still numbered in that order. Parts no row names come after, in
    alphabetical order. Both depend only on the names, so the numbers do not change between builds.
    """
    names = list(names)
    reading = [n for row in (ANATOMY if rows is None else rows) for n in row if n in names]
    order = list(dict.fromkeys(reading)) + sorted(n for n in names if n not in reading)
    return {n: i + 1 for i, n in enumerate(order)}


def off_reading(moved, reads):
    """The parts not lying at their reading turn: [name], from the nest's `moved` matrices and the
    turn (radians about Z) each part reads at (`build`'s `reads`)."""
    out = []
    for n, want in sorted(reads.items()):
        if n not in moved:
            continue
        R = np.asarray(moved[n], float)[:3, :3]
        got = float(np.arctan2(R[1, 0], R[0, 0]))
        if abs((got - want + np.pi) % (2 * np.pi) - np.pi) > 1e-3:
            out.append(n)
    return out


def _tag_box(stamp):
    """The plate a number stands on, [x0, y0, x1, y1]: the stamp's outline and 0.8 mm round it."""
    lo, hi = np.asarray(stamp.bounds, float)[:, :2]
    return [float(lo[0]) - 0.8, float(lo[1]) - 0.8, float(hi[0]) + 0.8, float(hi[1]) + 0.8]


def _unclear_tags(tags, placed):
    # on the boxes rounded as `build` returns them, so the nest and its caller judge alike
    return crowded_tags({n: [round(v, 3) for v in _tag_box(s)] for n, (_q, s) in tags.items()}, placed)


def tag_clearance(tags, placed):
    """How clearly each number tag belongs to its own part: {name: (own_mm, other_mm, other_name)}.

    `tags` is `build`'s {name: [x0, y0, x1, y1]} and `placed` its parts, in the same frame. `own_mm`
    is the gap from the tag to its own part's outline, `other_mm` the gap to the nearest other part,
    which is `other_name`. A tag reads as its own part's when `own_mm + NEST_TAG_OWN <= other_mm`.
    """
    fps = {n: _outline(m) for n, m in placed.items()}
    out = {}
    for n, b in tags.items():
        if n not in fps:
            continue
        plate = shapely_box(*b)
        rest = sorted((plate.distance(p), m) for m, p in fps.items() if m != n)
        other, who = rest[0] if rest else (float("inf"), None)
        out[n] = (float(plate.distance(fps[n])), float(other), who)
    return out


def _number_tags(placed, numbers, network, shape=None, gap=NEST_GAP, z=FRAME_T, reach=10.0, taken=(),
                 own=None, pairs=None, mid=None):
    """A number tag for each part: a small plate on or beside a runner near the part, with the part's
    number standing on it, as on a moulded frame (whose square tags sit at runner junctions). A tag
    keeps the gap from every part, joins the runners, stays inside `shape` (the card's outline) when
    it is given, and sits as near its own part as it can, within `reach` mm. With `own` set, a place
    is used only when it is at least `own` mm nearer the tag's own part than any other part. When no
    place on the runners passes, the tag may stand in the open beside its part on a stub of runner
    at most `NEST_TAG_STUB` long, as number tags on moulded frames often do. Returns
    ({name: (plate, stamp)}, missing). Plates are 2D shapes (with the stub when there is one),
    stamps are solids, and `missing` names parts that found no room.
    """
    from shapely.geometry import LineString
    from shapely.ops import nearest_points, unary_union
    fps = {n: _outline(m) for n, m in placed.items()}
    strict = unary_union([p.buffer(gap * 0.95) for p in fps.values()])
    others = {n: (unary_union([p for m, p in fps.items() if m != n]) if len(fps) > 1 else None)
              for n in numbers} if own is not None else {}
    out, missing = {}, []
    taken = [t.buffer(NEST_TAG_APART) for t in taken]
    # the parts with the least room round them choose first
    room = {n: network.intersection(fps[n].buffer(gap + reach)).area for n in numbers}
    mirrored = pairs is not None and mid is not None
    twin = {a: b for a, b in (pairs or ()) if a in numbers and b in numbers} if mirrored else {}
    in_pair = set(twin) | set(twin.values()) | {n for pr in (pairs or ()) for n in pr}

    def fits(plate, n):
        if plate.intersects(strict) or any(plate.intersects(o) for o in taken):
            return False
        if plate.intersection(network).area < 1.0 or (shape is not None and not shape.contains(plate)):
            return False
        if own is not None and others[n] is not None and plate.distance(fps[n]) + own > plate.distance(others[n]):
            return False
        return True

    def stamp_for(n):
        st = number_stamp(str(numbers[n]), [0.0, 0.0, z - MARK_SINK], depth=MARK_DEPTH + MARK_SINK)
        if st is None:
            return None, 0.0, 0.0
        sx, sy = (st.bounds[1] - st.bounds[0])[:2]
        return st, sx + 1.6, sy + 1.6

    def put(n, stamp, plate, q):
        taken.append(plate.buffer(NEST_TAG_APART))
        stamp.apply_translation([q[0] - (stamp.bounds[0][0] + stamp.bounds[1][0]) / 2.0,
                                 q[1] - (stamp.bounds[0][1] + stamp.bounds[1][1]) / 2.0, 0.0])
        out[n] = (plate, stamp)

    order = sorted(numbers.items(), key=lambda kv: (room.get(kv[0], 0.0), kv[1]))
    if twin:
        # a right part is tagged together with its left twin, at the mirror image of its place
        order = [kv for kv in order if kv[0] not in twin.values()]
    queue, solo = list(order), set()
    while queue:
        n, i = queue.pop(0)
        stamp, tw, th = stamp_for(n)
        if stamp is None:
            missing.append(n)
            continue
        near = network.intersection(fps[n].buffer(gap + reach))
        spots = []
        # on the runners near the part, and in the open just beside it
        for g in ([near] if near.geom_type == "Polygon" else list(getattr(near, "geoms", []))):
            if g.is_empty or g.geom_type != "Polygon":
                continue
            line = g.exterior
            spots += [np.asarray(line.interpolate(t).coords[0])
                      for t in np.linspace(0.0, line.length, max(int(line.length / 0.8), 4), endpoint=False)]
        for k in (0.5, 2.0, 4.0):
            ring = fps[n].buffer(gap + tw / 2.0 + k).exterior
            spots += [np.asarray(ring.interpolate(t).coords[0])
                      for t in np.linspace(0.0, ring.length, max(int(ring.length), 12), endpoint=False)]
        b = None if n in solo else twin.get(n)
        centre = mirrored and n not in in_pair
        if centre:
            # the same places moved onto the centre line, preferred when they are free
            spots += [np.array([mid, q[1]]) for q in spots]
        if b is not None:
            bstamp, btw, bth = stamp_for(b)
        best = None
        for q in spots:
            plate = shapely_box(q[0] - tw / 2, q[1] - th / 2, q[0] + tw / 2, q[1] + th / 2)
            if not fits(plate, n):
                continue
            bplate = None
            if b is not None:
                if bstamp is None:
                    continue
                bq = np.array([2.0 * mid - q[0], q[1]])
                bplate = shapely_box(bq[0] - btw / 2, bq[1] - bth / 2, bq[0] + btw / 2, bq[1] + bth / 2)
                if bplate.intersects(plate.buffer(NEST_TAG_APART)) or not fits(bplate, b):
                    continue
            score = plate.distance(fps[n]) + 0.05 * (q[1] - float(fps[n].bounds[1]))
            if shape is not None and plate.intersects(shape.exterior.buffer(NEST_FRAME_W + 0.5)):
                score += 6.0          # a tag on the outer frame reads as the card's, not the part's
            if centre and abs(q[0] - mid) < 1e-6:
                score -= 2.0          # on the centre line, so the card stays symmetric
            if best is None or score < best[0]:
                best = (score, plate, q, bplate)
        if b is not None:
            if best is not None:
                _s, plate, q, bplate = best
                put(n, stamp, plate, q)
                put(b, bstamp, bplate, np.array([2.0 * mid - q[0], q[1]]))
                continue
            # no mirrored place for both: each is tagged on its own, the twin straight after
            solo.add(n)
            queue[0:0] = [(n, i), (b, numbers[b])]
            continue
        if best is not None:
            best = best[:3]
        if best is None and own is not None and others[n] is not None:
            # out in the open beside the part, joined to the nearest runner by a short stub
            for k in (1.0, 3.0, 5.0):
                ring = fps[n].buffer(gap + max(tw, th) / 2.0 + k).exterior
                for t in np.linspace(0.0, ring.length, max(int(ring.length), 12), endpoint=False):
                    q = np.asarray(ring.interpolate(t).coords[0])
                    plate = shapely_box(q[0] - tw / 2, q[1] - th / 2, q[0] + tw / 2, q[1] + th / 2)
                    if plate.intersects(strict) or any(plate.intersects(o) for o in taken):
                        continue
                    if shape is not None and not shape.contains(plate):
                        continue
                    if plate.distance(fps[n]) + own > plate.distance(others[n]):
                        continue
                    a, b = nearest_points(plate, network)
                    length = a.distance(b)
                    if length > NEST_TAG_STUB:
                        continue
                    stub = (LineString([a, b]) if length > 1e-6 else a).buffer(NEST_RUNNER_W / 2.0)
                    if stub.intersects(strict) or any(stub.intersects(o) for o in taken):
                        continue
                    score = plate.distance(fps[n]) + 0.5 * length + 0.05 * (q[1] - float(fps[n].bounds[1]))
                    if best is None or score < best[0]:
                        best = (score, plate.union(stub), q)
        if best is None:
            missing.append(n)
            continue
        _s, plate, q = best
        put(n, stamp, plate, q)
    return out, missing


def _gates_at(part, frame_mesh, aims, keep_out=()):
    """One gate at each aim point (x, y): from the part's material nearest to it, low enough to stay
    at frame level, clear of the joints and at least `sprue.MIN_GATE_SEP` from the other gates."""
    pts = _surface_points(part, 4000, seed=11)
    low = pts[pts[:, 2] <= GATE_H * 1.6]
    picked = []
    for x, y in aims:
        if not len(low):
            break
        order = np.argsort(np.hypot(low[:, 0] - x, low[:, 1] - y))
        for i in order[:400]:
            a = np.asarray(low[i], float)
            if any(np.linalg.norm(a[:2] - q[:2]) < sprue.MIN_GATE_SEP for q in picked):
                continue
            if any(float(np.linalg.norm(a - k)) < r for k, r in keep_out):
                continue
            picked.append(a)
            break
    return _gates_from(picked or _far_from_joints(pts, keep_out), frame_mesh, part)


def cross_bars(placed, h_centres, W, H, pitch=BAR_PITCH):
    """Vertical runner segments that fill the clear lanes between the horizontal bars.

    The reading layout gives the card horizontal rungs, one under each row, and wide empty lanes
    beside the narrow rows. Vertical segments in those lanes make the frame read as a grid and hold
    each part on more than one side, so a long part is not cantilevered off a single rung. A segment
    is added only where a BAR_W-wide column clears every part by BAR_CLEAR, so it never fuses a part
    to the frame, which no amount of snipping would free. Returns [(x, y0, y1)] in frame coordinates,
    each spanning between two horizontal lines so it overlaps both and unions into one body.
    """
    # the horizontal lines a vertical may run between: the two rails' centres and every bar centre
    levels = sorted(set([FRAME_W / 2.0] + [float(c) for c in h_centres] + [H - FRAME_W / 2.0]))
    boxes = [(float(p.bounds[0][0]), float(p.bounds[1][0]),
              float(p.bounds[0][1]), float(p.bounds[1][1])) for p in placed.values()]
    xs = np.arange(FRAME_W + pitch / 2.0, W - FRAME_W, pitch)
    segs = []
    for x in xs:
        col_lo, col_hi = x - BAR_W / 2.0 - BAR_CLEAR, x + BAR_W / 2.0 + BAR_CLEAR
        for y0, y1 in zip(levels[:-1], levels[1:]):
            if y1 - y0 < BAR_W + 2 * BAR_CLEAR + 1.0:        # no useful room between these two lines
                continue
            band_lo, band_hi = y0 - BAR_CLEAR, y1 + BAR_CLEAR
            if any(col_hi > xlo and col_lo < xhi and band_hi > ylo and band_lo < yhi
                   for (xlo, xhi, ylo, yhi) in boxes):
                continue
            segs.append((float(x), float(y0), float(y1)))
    return segs


def lay_out(parts, inner_w=200.0):
    """Drop every part onto the frame plane and nest them in shelves, keeping each one's orientation.

    Nesting uses the bounding box, not the projected outline. The projection can under-report what
    a part occupies (a post, a brim, a piece the projector simplifies away), and parts nested by it
    can overlap each other. Fused parts cannot be snipped apart. The outline is still what
    the gates aim at. It does not decide how much room a part needs.
    """
    placed, shapes, moved = {}, {}, {}
    for n, m in parts.items():
        p = m.copy()
        placed[n] = p
        # stand it on the frame plane
        moved[n] = _slide(p, [0, 0, -p.bounds[0][2]], np.eye(4))
    sizes = {n: (float(p.bounds[1][0] - p.bounds[0][0]) + GAP,
                 float(p.bounds[1][1] - p.bounds[0][1]) + GAP) for n, p in placed.items()}
    at, (iw, ih) = sprue.shelf_nest(sizes, inner_w)
    for n, p in placed.items():
        dx = FRAME_W + at[n][0] + GAP / 2 - float(p.bounds[0][0])
        dy = FRAME_W + at[n][1] + GAP / 2 - float(p.bounds[0][1])
        moved[n] = _slide(p, [dx, dy, 0.0], moved[n])
        shapes[n] = footprint(p)
    return placed, shapes, (iw + 2 * FRAME_W, ih + 2 * FRAME_W), at, moved


# build() options.
# seat=True (default) runs `seated`, which gives each part a flat sole and a real first layer.
# orient=True runs `oriented` instead when seat=False. It lays posts in the print plane and makes
# the card flatter, but on some geometry it has left parts attached to the frame after snipping,
# for reasons not yet found, so it is off by default. `best_card` tries the options and keeps the
# one that passes the round trip.
# with_base=True adds a base plate from `base_for(parts)`. A model whose centre of mass is high
# over a small footprint topples, and a base fixes that. A model that stands on its own (its
# centre of mass projects inside its contact footprint) does not need one, so it is off by default.
def build(inner_w=200.0, verbose=True, with_base=False, orient=False, pack=True, seat=True,
          anatomical=True, source=None, base_for=None, rows=None, down=None, across=None, bed=None,
          upright=None, cross=False, nest=False, nest_width=100.0, plate=None, nest_near=None,
          nest_pairs=None):
    # the parts, the joints between them and the notes come from the caller's source
    if source is None:
        raise ValueError("build() needs source=: a callable returning (parts, made, notes)")
    parts, made, notes = source()
    notes = list(notes)      # the caller's own list stays as it is
    if with_base:
        # The base is part of the kit when the model cannot stand without it.
        base, spec = base_for(parts) if base_for else (None, None)
        if base is not None:
            parts["base"] = base
            notes.append(f"base {spec['size_mm'][0]}x{spec['size_mm'][1]} mm, sized for a "
                         f"{spec['tip_deg']} degree lean at a {spec['com_mm']} mm centre of mass")
    orient_log = []
    seat_log = []
    assembled = {n: m.copy() for n, m in parts.items()}
    if seat:
        # Each part needs its own first layer. The frame does not hold parts down at the start of
        # a print, because a gate at 2 mm height does not exist yet when layer 1 goes down. Parts
        # with under about 5 mm2 of first layer are dragged off the plate by the nozzle.
        parts, seat_log = seated(parts, made, twins={b: a for a, b in (nest_pairs or ())})
    elif orient:
        parts, orient_log = oriented(parts, made)
    # The reading-order layout is the default, because a kit that can be assembled without
    # instructions is worth more than a slightly denser pack.
    own_bars = None
    # A nested card fits the parts by their outlines (`nest_outlines`) and holds each with thin
    # runners from several sides (`web_runners`), instead of rows over bars.
    packed = lay_out_packed(parts, inner_w) if (pack and not anatomical and not nest) else None
    used_pack = packed is not None
    if nest:
        # A part the runners cannot hold from two sides gets more room and the nest is laid again,
        # until every part is held or the tries run out (then the build says which parts are weak).
        # Each part named in `upright` is offered its reading turn first (`_spin_flat`), so the nest
        # keeps a head face up and a limb hanging wherever that costs little space.
        reads = {}
        if upright:
            seat_rot = {r["part"]: np.asarray(r["matrix"], float)[:3, :3] for r in seat_log}
            for n, mode in upright.items():
                if n in parts:
                    ref = seat_rot.get(n, np.eye(3)) @ np.array([0.0, 0.0, 1.0])
                    reads[n] = float(_spin_flat(parts[n], (mode, ref))[1])
        room = {}
        # The same goes for a part whose number tag found no place nearer it than any other part.
        # Each try reshuffles the whole nest, so a later one can be worse; the best is kept: fewest
        # weak parts, then fewest crowded tags, then fewest parts off their reading turn, then the
        # shortest card.
        # Parts of one shape (`same_shape`) get the room together. The nest lays them out alike, so
        # room given to one of four identical wheels only hands the crowded place to the next wheel,
        # and the tries run out one wheel at a time.
        numbers = reading_numbers(parts, rows)
        twins = same_shape(parts)
        tries = []
        for _try in range(NEST_TRIES):
            if nest_pairs:
                placed, moved, (W, H) = nest_mirror(parts, nest_pairs, nest_width,
                                                    top=PLATE_H if plate else 0.0, corridor=dict(room),
                                                    prefer=reads)
            else:
                placed, moved, (W, H) = nest_outlines(parts, nest_width, top=PLATE_H if plate else 0.0,
                                                      corridor=dict(room), prefer=reads, near=nest_near)
            plate_poly, plate_text = name_plate(plate, W, H) if plate else (None, [])
            net, holds, weak = web_runners(placed, W, H, extra=plate_poly, pairs=nest_pairs or None)
            outer = shapely_box(0.0, 0.0, W, H).buffer(-NEST_CORNER).buffer(NEST_CORNER)
            tags, untagged = number_tags(placed, numbers, net, shape=outer, pairs=nest_pairs or None,
                                         mid=W / 2.0 if nest_pairs else None)
            crowded = sorted(set(weak) | set(_unclear_tags(tags, placed)) | set(untagged))
            tries.append(((len(weak), len(crowded), len(off_reading(moved, reads)), H, _try),
                          (placed, moved, W, H, plate_poly, plate_text, net, holds, weak, outer, tags,
                           untagged)))
            if not crowded:
                break
            for n in sorted({m for c in crowded for m in twins.get(c, [c])}):
                room[n] = room.get(n, NEST_CORRIDOR) + 1.5
        key, kept = min(tries, key=lambda kv: kv[0])
        (placed, moved, W, H, plate_poly, plate_text, net, holds, weak, outer, tags, untagged) = kept
        unread = off_reading(moved, reads)
        if unread:
            notes.append(f"not at their reading turn, which would cost more than {NEST_UPRIGHT_SLACK:.0f} mm "
                         f"of nest: {', '.join(unread)}")
        if room:
            notes.append(f"nest laid {len(tries)} times, try {key[-1] + 1} kept, more room round "
                         f"{', '.join(sorted(room))}")
        shapes = {n: footprint(m) for n, m in placed.items()}
        at = None
    elif packed is not None:
        placed, shapes, (W, H), at, moved = packed
    elif anatomical:
        # Reading orientation. The caller names parts to stand the way they sit on the model, each
        # with a mode ("up" for a compact part, "long" for a limb that hangs). The direction that
        # should point up the card is the model's own up, carried through the seating turn into the
        # frame the layout sees, so a part laid flat for printing still reads the right way up.
        upright_ref = None
        if upright:
            seat_rot = {r["part"]: np.asarray(r["matrix"], float)[:3, :3] for r in seat_log}
            upright_ref = {}
            for n, mode in upright.items():
                if n in parts:
                    upright_ref[n] = (mode, seat_rot.get(n, np.eye(3)) @ np.array([0.0, 0.0, 1.0]))
        placed, shapes, (W, H), at, moved, own_bars = lay_out_anatomical(
            parts, inner_w, rows=rows, down=down, across=across, upright=upright_ref)
    else:
        placed, shapes, (W, H), at, moved = lay_out(parts, inner_w)

    if at is None:
        shelf_ys = []
    elif False:
        # Disabled. Density and runner access pull against each other. A dense MaxRects pack can
        # halve the card's area, but it leaves no full-width band for a bar to cross. Bars at a
        # fixed pitch run straight through parts and fuse them to the frame. Bars in the gaps
        # the packing left are what this branch would do. The routed runner replaced it.
        shelf_ys = [y - FRAME_W for y in _free_bands(placed, H)]
    else:
        shelf_ys = sorted({round(v[1], 3) for v in at.values()})
    # The bar must clear the parts by a margin. At 2.0 mm back it left 0.5 mm to the nearest part,
    # which is within the tolerance of a printed layer. A part touching its bar is fused to the
    # frame, and snipping its gates does not free it.
    # A layout that places its own bars returns them. The shelf packer's bars are inferred from
    # the row positions.
    bars = own_bars if own_bars is not None else [
        FRAME_W + y + GAP / 2 - BAR_BACK for y in shelf_ys]

    # Part numbers go on the runner, as on a model kit, so nothing is left on a piece after it is
    # snipped (`reading_numbers`). A nested card placed its tags with its runners.
    if not nest:
        numbers = reading_numbers(shapes, rows)
        holds, weak, tags, crowded = {}, [], {}, []
    if nest:
        flat = unary_union([net] + [q for q, _s in tags.values()])
        polys = flat.geoms if flat.geom_type == "MultiPolygon" else [flat]
        frame = [trimesh.creation.extrude_polygon(q, FRAME_T) for q in polys if q.area > 1e-3]
        frame += plate_text + [s_ for _q, s_ in tags.values()]
        if weak:
            notes.append(f"held at fewer than two points, or not from two sides: {', '.join(weak)}")
        if untagged:
            notes.append(f"no room for a number tag beside: {', '.join(untagged)}")
        # Measured on the very boxes the build returns, so `crowded` and `tag_clearance` on the
        # result can never disagree.
        boxes = {n: [round(v, 3) for v in _tag_box(s)] for n, (_q, s) in tags.items()}
        clear = tag_clearance(boxes, placed)
        crowded = crowded_tags(boxes, placed, numbers)
        unclear = [f"{n} (nearer {clear[n][2]})" for n in crowded if n in clear]
        if unclear:
            notes.append(f"number tag nearer another part than its own: {', '.join(unclear)}")
        bars = []
    frame = frame if nest else [trimesh.creation.box(extents=[W, FRAME_W, FRAME_T],
                                  transform=trimesh.transformations.translation_matrix(
                                      [W / 2, FRAME_W / 2, FRAME_T / 2])),
             trimesh.creation.box(extents=[W, FRAME_W, FRAME_T],
                                  transform=trimesh.transformations.translation_matrix(
                                      [W / 2, H - FRAME_W / 2, FRAME_T / 2])),
             trimesh.creation.box(extents=[FRAME_W, H, FRAME_T],
                                  transform=trimesh.transformations.translation_matrix(
                                      [FRAME_W / 2, H / 2, FRAME_T / 2])),
             trimesh.creation.box(extents=[FRAME_W, H, FRAME_T],
                                  transform=trimesh.transformations.translation_matrix(
                                      [W - FRAME_W / 2, H / 2, FRAME_T / 2]))]
    # Tangent is not joined. A bar spanning exactly from one rail's inner face to the other's
    # touches them without overlapping, so each bar unions into a separate body. The bars run the
    # full width so they overlap both rails.
    for by in ([] if nest else bars):
        frame.append(trimesh.creation.box(
            extents=[W, BAR_W, FRAME_T],
            transform=trimesh.transformations.translation_matrix(
                [W / 2, by, FRAME_T / 2])))

    # Vertical runners in the clear lanes, so the frame is a grid and a long part is held on more
    # than one side. Each segment overlaps the two horizontal lines it runs between, so it unions
    # into the one frame body rather than floating. `cross_bars` has refused any column that a part
    # sits in, so none of these fuses a part to the frame.
    if cross and anatomical and not nest:
        for x, y0, y1 in cross_bars(placed, bars, W, H):
            frame.append(trimesh.creation.box(
                extents=[BAR_W, y1 - y0, FRAME_T],
                transform=trimesh.transformations.translation_matrix(
                    [x, (y0 + y1) / 2.0, FRAME_T / 2])))

    # On a bar frame the number is stamped on the bar under its part. A nested card carries its own
    # number tags (`number_tags`).
    marks = []
    for n, i in ({} if nest else numbers).items():
        # With a branching runner there may be no bars to be nearest to. This is only used to
        # place the number (`_gates_for` aims at the frame mesh by geometry), so it is optional.
        lowest, xlo, xhi = low_edge(placed[n])
        bar = min(bars, key=lambda b: abs(b - lowest)) if bars else lowest
        # The stamp is sunk into the frame. Sitting it on the frame's top face leaves the two
        # touching without overlap, which unions as a separate body.
        # It also stays off the gates. Gates leave the bar on the side facing the part, so a
        # number centred on the bar can merge with a gate and survive the snip, holding the part
        # on. The far side of the bar is empty by construction.
        stamp = number_stamp(str(i), [(xlo + xhi) / 2, bar - 1.5 - MARK_H, FRAME_T - MARK_SINK],
                             depth=MARK_DEPTH + MARK_SINK)
        if stamp is not None:
            marks.append(stamp)
            if bars:
                # The number hangs over the bar's edge, so it gets a plate of its own to stand on,
                # which reaches the bar. No margin toward the row below, which is only 0.8 mm away.
                x0, y0, x1, _y1 = _tag_box(stamp)
                marks.append(trimesh.creation.box(bounds=[[x0, y0 + 0.8, 0.0], [x1, bar, FRAME_T]]))

    # A dense pack is gated from a branching runner. There is no full-width band left for a bar,
    # so the runner branches in between the parts, as an injection-moulded sprue does. A branch
    # that would clip a part it is not serving is refused.
    unreached = []
    if used_pack:
        branches, unreached = routed_runner(placed, trimesh.util.concatenate(frame), W, H)
        frame.extend(branches)
        if unreached:
            notes.append(f"runner could not reach: {', '.join(unreached)}")

    # A gate aims at the bars and never at a number. A number's plate stands closer to the row below
    # than its bar does, and a gate drawn to it crosses the part's corner at its full thickness.
    bars_mesh = trimesh.util.concatenate(frame)
    frame = frame + marks
    frame_mesh = trimesh.util.concatenate(frame)
    seat_m = {r["part"]: np.asarray(r["matrix"], float) for r in seat_log + orient_log}
    gates, gate_solids, gate_axes = [], [], []
    try:
        _scene = trimesh.util.concatenate([m for m in assembled.values()])
    except Exception:
        _scene = None
    for n in shapes:
        # Gates run from where the frame actually is to where the part actually is. Assuming the
        # part's lowest point sits directly above the nearest bar fails for a leaning part and
        # leaves it unattached. Closest point to closest point cannot miss.
        # The part's own joints are carried into the card frame so gates can avoid them. Each is a
        # sphere around the joint point, large enough to cover the post and the cutter's bite.
        # A joint has to be found where it ended up, not where it was modelled. A part reaches the
        # card by two moves (the seating turn, then the layout move), and applying only one puts
        # the keep-out sphere far from the post it protects.
        keep_out = []
        M = seat_m.get(n, np.eye(4))
        L = moved.get(n, np.eye(4))
        for j in made:
            if n not in (j["child"], j["parent"]):
                continue
            p = np.asarray(j["at"], float)
            p = (L @ M @ np.append(p, 1.0))[:3]
            keep_out.append((p, float(j["size"]) * 0.5 + GATE * 1.2))
        _home = np.linalg.inv(L @ M)

        def _seen(pp, nn, _home=_home):
            ph = trimesh.transform_points(np.asarray(pp, float), _home)
            nh = np.asarray(nn, float) @ _home[:3, :3].T
            nh = nh / np.maximum(np.linalg.norm(nh, axis=1, keepdims=True), 1e-9)
            return visibility(_scene, ph, nh)
        made_gates = (_gates_at(placed[n], bars_mesh, holds.get(n, []), keep_out=keep_out) if nest
                      else _gates_for(placed[n], bars_mesh, keep_out=keep_out,
                                      seen=_seen if _scene is not None else None))
        for g, span, ends in made_gates:
            gate_solids.append(g)
            gate_axes.append(ends)
            gates.append((n,) + span)

    got_gates = {n: sum(1 for g in gates if g[0] == n) for n in shapes}
    for n in shapes:
        if got_gates[n] < (2 if nest else 1):
            if n not in weak:
                weak.append(n)
            notes.append(f"{n} is held by {got_gates[n]} gate(s)")
    # "Not all meshes are volumes!" does not say which mesh. If the union fails, the report names
    # every input that is not a volume, or says that all inputs are volumes.
    named = ([(n, m) for n, m in placed.items()]
             + [(f"frame[{i}]", m) for i, m in enumerate(frame)]
             + [(f"gate[{i}] on {gates[i][0]}", m) for i, m in enumerate(gate_solids)])
    try:
        card = trimesh.boolean.union([m for _n, m in named])
    except Exception as e:
        rotten = [n for n, m in named if not m.is_volume]
        card = trimesh.util.concatenate([m for _n, m in named])
        notes.append(f"card union failed ({e}); parts left loose"
                     + (f", not a volume: {', '.join(rotten)}" if rotten
                        else ", every input IS a volume, so the union itself failed"))

    # Count bodies only after dropping slivers. The union leaves tiny shells of zero or negative
    # volume at the seams, and counting them makes a fully connected card look like several bodies.
    card = _despeckle(card)
    # The plate is the floor. Lifting the gates fixes the usual cause, and this trim is the guarantee,
    # because anything that dips below z=0 makes the slicer lift the whole card off the plate.
    if float(card.bounds[0][2]) < -1e-6:
        cut = card.slice_plane(plane_origin=[0, 0, 0], plane_normal=[0, 0, 1], cap=True)
        if cut is not None and len(cut.faces):
            card = _despeckle(cut)
            notes.append("trimmed material that hung below the plate")
    card.apply_translation([0, 0, -float(card.bounds[0][2])])
    # Heal last, after the trim. Healing first and then slicing at z=0 can break the mesh again.
    # A few broken faces are invisible to every other measurement here and stop a boolean.
    if not card.is_volume:
        card = heal(card)
    if not card.is_volume:
        notes.append(f"THE CARD IS NOT A SOLID: watertight={card.is_watertight}, "
                     f"winding={card.is_winding_consistent}, no gate can be cut")
    # How much of the card touches the plate on layer one. A card that rests only on gate nubs
    # (a few mm2 out of a card hundreds of millimetres across) prints in the air.
    first_layer = bed_area(card)
    # The frame lies flat on the plate whatever its size, so a card that sits right lays down at
    # least about its frame. A small card's frame is under 2000 mm2.
    flat_frame = unary_union([q for p in frame if float(p.bounds[0][2]) < 1e-6 for q in _first_layer(p)]).area
    first_layer_min = min(FIRST_LAYER_MIN, 0.8 * float(flat_frame))
    if first_layer < first_layer_min:
        notes.append(f"FIRST LAYER IS ONLY {first_layer:.0f} mm2, the card is not sitting on the "
                     f"plate and will print in the air")
    tall = float(card.bounds[1][2] - card.bounds[0][2])
    # The bed check measures the built card, not the plan. `W` and `H` from the layout are an
    # accumulation of row heights and say whether the layout fits, not whether the built card
    # does. Anything that reaches past the frame (number stamps, for example) can make the built
    # card larger than planned. One measured case was 17.8 mm longer than its plan.
    # That error can stay hidden while the card still fits, and only show once an unrelated change
    # moves the parts. The plan is kept beside the measurement so a divergence is reported.
    planned = (float(W), float(H))
    W = float(card.bounds[1][0] - card.bounds[0][0])
    H = float(card.bounds[1][1] - card.bounds[0][1])
    if abs(W - planned[0]) > 0.5 or abs(H - planned[1]) > 0.5:
        notes.append(f"the card came back {W:.1f} x {H:.1f} mm where the layout planned "
                     f"{planned[0]:.1f} x {planned[1]:.1f}, something reaches past the frame")
    bed = sprue.BED if bed is None else bed
    fits = W <= bed[0] and H <= bed[1] and (len(bed) < 3 or tall <= bed[2])
    bodies = len(card.split(only_watertight=False))
    if verbose:
        print(f"  {len(placed)} parts on a card {W:.1f} x {H:.1f} x {tall:.1f} mm, "
              f"{len(gates)} gates, {bodies} body(ies)")
        print(f"  first layer on the plate: {first_layer:.0f} mm2")
        print(f"  fits the bed {' x '.join(str(b) for b in bed)}: {fits}")
        print(f"  mass {card.volume * S.PLA_DENSITY / 1e6:.1f} g")
        for x in notes:
            print(f"  ! {x}")
    return {"card": card, "parts": placed, "gates": gates, "gate_solids": gate_solids,
            "gate_axes": gate_axes, "frame": frame_mesh, "numbers": numbers,
            "tags": {n: [round(v, 3) for v in _tag_box(s)] for n, (_q, s) in tags.items()},
            "crowded_tags": crowded,
            "size": (W, H, tall), "fits_bed": bool(fits), "bodies": bodies,
            "first_layer_mm2": float(first_layer), "first_layer_min_mm2": first_layer_min,
            "notes": notes, "joints": made, "orient": orient_log, "seat": seat_log,
            # a nested card's hold points per part, and the parts held from fewer than two sides
            "holds": holds, "weak": weak, "reads": reads if nest else {},
            "off_reading": unread if nest else [],
            # The layout's own record of where each part went, kept by `_slide`. Re-deriving the
            # move from a placed part's corner, and detecting a spin by comparing bounding-box
            # extents, fails for a part with a round footprint: a spun disc has the same extents,
            # so it is mapped back to the wrong place.
            "moved": moved,
            # Where each part went, from the world to the card, in one matrix: the seat (the part
            # turned onto its rest face and dropped to the plate) and then the layout's moves.
            # `moved` alone starts from the seated part, and a world point mapped through it alone
            # lands tens of millimetres from the part.
            "to_card": {n: (np.asarray(moved[n], float) @ seat_m.get(n, np.eye(4))).tolist()
                        for n in placed},
            # The card as a slicer will read it: written as an STL and read back. One closed body in
            # memory can be several pieces with holes in the file, because a boolean can keep
            # vertices apart only by their index and a 32-bit file welds them.
            "as_written": _as_written(card),
            "packed": used_pack}


NIPPER = 1.35            # how much wider than the gate the cutter is: a real nipper's bite


OVERSHOOT = 1.6          # mm the nippers reach past each end of the gate
VOL_TOL = 0.18           # a snipped part loses its gate stubs, and this is what that costs
BBOX_TOL = 4.0           # and the nipper bites GATE*NIPPER wide plus the overshoot
# The volume tolerance scales with part size, as `roundtrip.py` already does for area. A gate stub
# is the same size whatever it is attached to, so a flat fraction passes every large part and
# fails every small one. A part's volume goes as the cube of its scale while its stub does not:
# scaling a model down to 0.92 raised the stub's share by about a third, and four identical small
# parts recovered at 14.7% to 19.4% off, either side of a flat 18% bar.
# This does not hide a fused part. A part that never comes off stays inside the frame body, so it
# fails on identity before any tolerance is consulted.
SMALL_VOL_MM3 = 60.0     # below this a part is mostly gate stub by volume
SMALL_VOL_TOL = 0.35     # the same allowance `roundtrip.SMALL_AREA_TOL` makes, for the same reason


def vol_tol_for(part_volume):
    """How far a recovered piece may differ from its part, given how small that part is."""
    return SMALL_VOL_TOL if float(part_volume) < SMALL_VOL_MM3 else VOL_TOL


def snip(card, gate_solids, gate_axes=None, parts=None, owners=None):
    """Cut every gate, overshooting at the frame end, the way nippers would.

    The shared `roundtrip.snip` cannot do this. It builds each cutter as a box running in Y at a
    fixed x, because on a flat card every gate hangs straight down from a shelf bar. These gates
    are aimed by geometry and run at angles, so a Y-aligned box would miss them.

    Scaling the gate about its centre is not enough either. A proportional scale extends a short
    gate by very little, which can leave a part welded to the frame by a fraction of a millimetre
    at each end. A fixed overshoot does not depend on the gate's length.
    """
    cutters = []
    for i, g in enumerate(gate_solids):
        if gate_axes and i < len(gate_axes):
            p0, p1 = (np.asarray(v, float) for v in gate_axes[i])
            d = p1 - p0
            L = float(np.linalg.norm(d))
            if L > 1e-6:
                u = d / L
                # The cutter is round. `align_vectors` fixes the axis but not the roll around it,
                # so a square cutter and a square gate can sit turned relative to each other. A
                # 1.8 mm square turned 45 degrees needs 2.55 mm of clearance, and corners left
                # behind form hairline webs that hold a part on the frame and are invisible to
                # distance and overlap checks. A round cutter has no roll.
                # The cutter must not cut into the part. The gate already reaches GATE_BITE into
                # the part, so an overshoot at that end goes deep inside it and can split a small
                # part with a bore through it. A flush cutter stops at the part's surface and
                # takes its overshoot only at the frame end, where there is nothing to damage.
                surface = p1 - u * GATE_BITE          # where the gate meets the part
                start = p0 - u * OVERSHOOT            # and well inside the frame
                end = surface + u * 0.25              # a whisker past the skin, no more
                span = float(np.linalg.norm(end - start))
                if span < 1e-6:
                    continue
                # The cutter radius needs real margin. A 1.8 mm square gate has a half diagonal
                # of 1.273 mm. A radius of 0.72 x 1.8 = 1.296 mm clears it on paper but not in
                # floating point, and the corners survive as webs. 0.85 x 1.8 = 1.53 mm gives a
                # real margin.
                # The cut follows the part's own surface, the way a flush cutter is used. A cutter
                # that stops square to the gate meets a curved part at an angle, so one side of
                # the gate stands proud as a small cube and the other side bites a notch into the
                # part. Stopping square can only trade one defect for the other.
                # So when the part is known, the cutter reaches deep into the part and the part
                # itself is subtracted from the cutter. Everything of the gate outside the part is
                # removed and nothing of the part is. The gate's buried root stays inside the
                # part, where it cannot be seen.
                own = None
                if parts is not None and owners is not None and i < len(owners):
                    own = parts.get(owners[i])
                if own is not None:
                    end = surface + u * (GATE_BITE + 0.4)
                    span = float(np.linalg.norm(end - start))
                c = trimesh.creation.cylinder(radius=GATE * 0.85, height=span, sections=32)
                c.apply_transform(trimesh.geometry.align_vectors([0.0, 0.0, 1.0], u))
                c.apply_translation((start + end) / 2.0)
                if own is not None:
                    try:
                        cc = c.difference(own)
                        if cc is not None and not cc.is_empty and len(cc.faces):
                            c = cc
                        else:
                            c = None
                    except Exception:
                        c = None
                    if c is None:              # fall back to the square stop
                        end = surface + u * 0.25
                        span = float(np.linalg.norm(end - start))
                        c = trimesh.creation.cylinder(radius=GATE * 0.85, height=span, sections=32)
                        c.apply_transform(trimesh.geometry.align_vectors([0.0, 0.0, 1.0], u))
                        c.apply_translation((start + end) / 2.0)
                cutters.append(c)
                continue
        c = g.copy()
        c.apply_transform(trimesh.transformations.scale_matrix(NIPPER, c.bounds.mean(axis=0)))
        cutters.append(c)
    # `trimesh.util.concatenate` is not a boolean union. It merges face lists and nothing else.
    # Two gates on one part can sit closer together than a cutter is wide, so their cutters
    # overlap, and concatenating them gives a self-intersecting solid. A difference against that
    # is undefined in the overlap and can leave a thin web that holds the part on the card.
    # The cutters are unioned properly, with a fallback of cutting one at a time, which is slower
    # but always correct.
    try:
        tool = trimesh.boolean.union(cutters)
    except Exception:
        tool = None
    if tool is None or tool.is_empty or not len(tool.faces):
        opened = card
        for c in cutters:
            try:
                opened = opened.difference(c)
            except Exception:
                continue
    else:
        opened = card.difference(tool)
    return [p for p in opened.split(only_watertight=False) if abs(p.volume) >= SLIVER_MM3]


def round_trip(got, verbose=True):
    """Snip the whole card and match every recovered piece back to its part, by shape.

    Matching is global, not greedy. Giving each piece its own closest part is first come, first
    served: one piece that takes the wrong part leaves the rightful piece with nothing, and the
    report then says a part never came off the card. Matching is an assignment problem (n pieces,
    n parts, one pairing that minimises the total mismatch), and solving it as one is both correct
    and cheap.

    `ok` needs every part back, in shape, from a card that is one body: a part no gate holds also
    comes back whole. A card that is not a solid cannot be cut, so it fails, and `missing` names the
    parts that are not solids themselves (all of them when every part is one).
    """
    if not got["card"].is_volume:
        holed = [n for n, m in got["parts"].items() if not m.is_volume]
        rep = {"recovered": 0, "matched": 0, "missing": holed or list(got["parts"]), "wrong": [], "ok": False}
        if verbose:
            print(f"  the card is not a solid, so no gate can be cut"
                  f"{', not a solid: ' + ', '.join(holed) if holed else ''}")
            print("  ROUND TRIP DOES NOT HOLD")
        return rep
    pieces = snip(got["card"], got["gate_solids"], got.get("gate_axes"),
                  parts=got.get("parts"), owners=[g[0] for g in got.get("gates", [])])
    want = {n: (float(m.volume), m.bounds[1] - m.bounds[0]) for n, m in got["parts"].items()}
    frame_i = max(range(len(pieces)), key=lambda i: pieces[i].bounds[1][0] - pieces[i].bounds[0][0])
    loose = [p for i, p in enumerate(pieces) if i != frame_i]
    # Cutting debris is removed before matching. A global assignment uses every piece it is given,
    # so a small crumb takes a slot and pushes a real part onto the wrong name. Anything far
    # smaller than the smallest real part is debris.
    if want:
        crumb = min(v for v, _e in want.values()) * 0.25
        swarf = [p for p in loose if abs(p.volume) < crumb]
        loose = [p for p in loose if abs(p.volume) >= crumb]
        if swarf and verbose:
            print(f"  ignored {len(swarf)} crumb(s) of cutting debris under {crumb:.0f} mm3: "
                  f"{', '.join(f'{abs(p.volume):.1f}' for p in swarf)}")

    names = list(want)
    cost = np.zeros((len(loose), len(names)))
    for i, p in enumerate(loose):
        v, e = float(p.volume), p.bounds[1] - p.bounds[0]
        for j, n in enumerate(names):
            wv, we = want[n]
            cost[i, j] = abs(v - wv) / max(wv, 1e-6) + float(np.max(np.abs(e - we))) / 10.0

    from scipy.optimize import linear_sum_assignment
    rows, cols = linear_sum_assignment(cost)

    matched, wrong = {}, []
    taken = set()
    for i, j in zip(rows, cols):
        n = names[j]
        v, e = float(loose[i].volume), loose[i].bounds[1] - loose[i].bounds[0]
        wv, we = want[n]
        # a snipped part loses its gate stubs and takes a nipper's bite, so it comes back a little
        # smaller and a little shorter than the part as modelled
        if abs(v - wv) / max(wv, 1e-6) <= vol_tol_for(wv) and float(np.max(np.abs(e - we))) <= BBOX_TOL:
            matched[n] = (round(v, 1), [round(float(x), 1) for x in e])
            taken.add(n)
        else:
            wrong.append((n, round(v, 1), round(float(np.max(np.abs(e - we))), 2)))
    missing = [n for n in names if n not in taken]
    rep = {"recovered": len(loose), "matched": len(matched), "missing": missing,
           "wrong": wrong, "ok": not missing and not wrong and got.get("bodies", 1) == 1}
    if verbose:
        print(f"  snipped {len(got['gate_solids'])} gates -> {len(loose)} parts came off")
        print(f"  matched {len(matched)}/{len(want)}"
              f"{', missing ' + ', '.join(missing) if missing else ''}"
              f"{', wrong ' + str(wrong) if wrong else ''}")
        print(f"  ROUND TRIP {'HOLDS' if rep['ok'] else 'DOES NOT HOLD'}")
    return rep


def best_card(verbose=True, **kw):
    """Build the card with each layout option and return the first that passes its own checks.

    Orienting parts so their posts print lying down makes the joints stronger and the card
    flatter, but on some geometry it has left parts attached to the frame after snipping. Rather
    than choose in advance, each combination is built and the checks decide. If the oriented card
    passes, it is used.

    Returns (build result, round trip report).
    """
    # Seating replaces orienting, so trying both values of `orient` under it would build the same
    # card twice and report a choice that was never made.
    seat = kw.pop("seat", True)
    combos = (((False, True), (False, False)) if seat else
              ((True, True), (False, True), (True, False), (False, False)))
    tried = []
    for orient, pack in combos:
        got = build(verbose=False, orient=orient, pack=pack, seat=seat, **kw)
        rep = round_trip(got, verbose=False)
        # The round trip alone is not an acceptance test. A card whose parts were never attached
        # to the frame passes it, because nothing was holding them. A card must be one piece
        # before snipping and come apart into all its parts after.
        # It also has to sit on the plate. A card can pass the round trip and be one body and
        # still fail to print if layer one puts down almost nothing.
        ok = rep["ok"] and got["bodies"] == 1 and got["first_layer_mm2"] >= got["first_layer_min_mm2"]
        tried.append((orient, got, rep))
        if ok:
            if verbose:
                # Report what was used, not what was asked for. `pack` is the request, and the
                # dense layout is not always the one built.
                print(f"  seated on the plate: {seat}, oriented for printing: {orient}, "
                      f"tightly packed: {got['packed']}  "
                      f"({rep['matched']}/{len(got['parts'])} parts off the frame)")
                if len(tried) > 1 and tried[0][2]["ok"] is False:
                    print(f"  ! the first layout was built and REJECTED: "
                          f"{', '.join(tried[0][2]['missing']) or 'not one body'}")
            return got, rep
    got, rep = tried[-1][1], tried[-1][2]
    if verbose:
        print("  ! no layout gave one solid card that comes apart into all its parts")
    return got, rep


def export(out=OUT, name="card.stl", **kw):
    out = pathlib.Path(out)
    out.mkdir(exist_ok=True)
    got = build(**kw)
    f = out / name
    got["card"].export(f)
    return got, f



# ------------------------------------------------------------------------------ a real packer
# Shelves waste space. `sprue.shelf_nest` puts parts in rows, and each row is as tall as its
# tallest part, so small parts beside a tall one leave the rest of the row empty. On one card this
# left 84% of the area empty, which at volume is print time paid on every unit.
#
# Rows are still useful because a kit card is read as much as it is cut, and tidy rows look like a
# model kit. So MaxRects is an alternative, not a replacement.
def maxrects(sizes, width, height, allow_rot=True):
    """Best-short-side-fit MaxRects. Returns the placement, or None if the parts do not fit.

    Every free area is kept as an explicit rectangle. Placing a part splits the ones it overlaps
    and the contained ones are pruned. It is the standard answer to this problem and beats rows by
    a wide margin on a set of very unequal parts.
    """
    free = [(0.0, 0.0, width, height)]
    place, order = {}, sorted(sizes, key=lambda k: -max(sizes[k]))
    for k in order:
        w, h = sizes[k]
        best = None
        for (fx, fy, fw, fh) in free:
            for ww, hh, rot in ((w, h, False),) + (((h, w, True),) if allow_rot else ()):
                if ww > fw or hh > fh:
                    continue
                short = min(fw - ww, fh - hh)
                long_ = max(fw - ww, fh - hh)
                if best is None or (short, long_) < (best[0], best[1]):
                    best = (short, long_, fx, fy, ww, hh, rot)
        if best is None:
            return None
        _s, _l, x, y, ww, hh, rot = best
        place[k] = (x, y, rot)
        used = (x, y, ww, hh)
        nxt = []
        for r in free:
            nxt.extend(_split(r, used))
        free = _prune(nxt)
    return place


def _split(free, used):
    fx, fy, fw, fh = free
    ux, uy, uw, uh = used
    if ux >= fx + fw or ux + uw <= fx or uy >= fy + fh or uy + uh <= fy:
        return [free]
    out = []
    if uy > fy:
        out.append((fx, fy, fw, uy - fy))
    if uy + uh < fy + fh:
        out.append((fx, uy + uh, fw, fy + fh - (uy + uh)))
    if ux > fx:
        out.append((fx, fy, ux - fx, fh))
    if ux + uw < fx + fw:
        out.append((ux + uw, fy, fx + fw - (ux + uw), fh))
    return [r for r in out if r[2] > 1e-6 and r[3] > 1e-6]


def _prune(rects):
    out = []
    for i, a in enumerate(rects):
        if any(i != j and _inside(a, b) for j, b in enumerate(rects)):
            continue
        out.append(a)
    return out


def _inside(a, b):
    return (a[0] >= b[0] and a[1] >= b[1]
            and a[0] + a[2] <= b[0] + b[2] and a[1] + a[3] <= b[1] + b[3])



# ------------------------------------------------------------------------- a branching runner
# A dense pack leaves parts at every height and no full-width band for a bar, so the runner has to
# reach in between the parts instead of crossing the card. That is the shape of an injection
# sprue: a tree, not a ladder.
#
# Every branch is checked against every part before it is accepted. A branch that clips a part
# fuses it to the frame, and snipping its gates does not free it.
RUNNER_W = 3.4           # the branch bar, wide enough to hold a part and to carry heat
RUNNER_CLEAR = 1.2       # how far a branch must stay off any part it is not serving
RUNNER_STOP = 3.0        # how far short of its part a branch stops, leaving room for the gate


def _near(a, b, n=1500):
    """Closest point between two meshes, and the distance."""
    pts = _surface_points(a, n)
    close, dist, _t = trimesh.proximity.closest_point(b, pts)
    i = int(np.argmin(dist))
    return np.asarray(pts[i], float), np.asarray(close[i], float), float(dist[i])


def _branch(p0, p1, z0, z1, grow=RUNNER_W):
    """One runner bar between two points, lying in the frame's own plane.

    Segments that meet at a corner only touch. Two boxes sharing an endpoint are tangent and union
    into two bodies, not one, so the elbow of an L-shaped route comes apart. Each segment is grown
    by a bar's width so consecutive ones overlap, and so the first one bites into the runner it
    leaves.
    """
    a = np.array([p0[0], p0[1], (z0 + z1) / 2])
    b = np.array([p1[0], p1[1], (z0 + z1) / 2])
    d = b - a
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        return None
    bar = trimesh.creation.box(extents=[RUNNER_W, L + grow, z1 - z0])
    ang = np.arctan2(d[1], d[0]) - np.pi / 2
    bar.apply_transform(trimesh.transformations.rotation_matrix(ang, [0, 0, 1]))
    bar.apply_translation((a + b) / 2)
    return bar


def runner_tree(placed, frame_mesh, verbose=False):
    """Branches grown outward from the frame until every part has one beside it.

    A tree built between parts does not connect to itself. Joining each part to its nearest
    neighbour at their closest 3D points places bars wherever the surfaces happen to be nearest,
    often well above the frame, so a bar drawn at frame level meets neither part. Growing outward
    from the frame means every new branch starts on the runner that already exists, so the whole
    runner is one piece by construction.

    Each branch stops short of the part it serves. The gate bridges that last gap, which is what
    makes the part snippable. A branch that runs into a part is a weld, not a gate.
    """
    runner = frame_mesh
    todo = set(placed)
    bars, missed = [], []
    while todo:
        best = None
        for n in todo:
            m = placed[n]
            c = np.asarray(m.bounds.mean(axis=0), float)
            probe = trimesh.creation.icosphere(subdivisions=1, radius=0.4)
            probe.apply_translation([c[0], c[1], FRAME_T / 2])
            pa, pb, d = _near(probe, runner)
            if best is None or d < best[0]:
                best = (d, n, np.asarray(pb, float), np.asarray(pa, float))
        d, n, on_runner, toward = best
        m = placed[n]
        v = toward[:2] - on_runner[:2]
        L = float(np.linalg.norm(v))
        if L < 1e-6:
            todo.discard(n)
            continue
        u = v / L
        stop = max(L - RUNNER_STOP, RUNNER_W)          # stop short, the gate covers the rest
        a0 = np.array([on_runner[0], on_runner[1], FRAME_T / 2])
        a1 = np.array([on_runner[0] + u[0] * stop, on_runner[1] + u[1] * stop, FRAME_T / 2])

        # Route around a clash rather than give up on the part. A straight branch is tried first.
        # When it would clip a third part, the two L-shaped routes to the same end are tried next.
        # Skipping instead would leave the part with nothing to gate to.
        routes = [[a0, a1]]
        corner_a = np.array([a1[0], a0[1], FRAME_T / 2])
        corner_b = np.array([a0[0], a1[1], FRAME_T / 2])
        routes.append([a0, corner_a, a1])
        routes.append([a0, corner_b, a1])

        chosen = None
        for route in routes:
            segs = [_branch(route[i], route[i + 1], 0.0, FRAME_T) for i in range(len(route) - 1)]
            segs = [s for s in segs if s is not None]
            if not segs:
                continue
            if all(not _clips(s, placed, n) for s in segs):
                chosen = segs
                break
        if chosen:
            bars.extend(chosen)
            runner = trimesh.util.concatenate([runner] + chosen)
        else:
            missed.append(n)
        todo.discard(n)
    if verbose:
        print(f"  runner: {len(bars)} branches for {len(placed)} parts, "
              f"unreached {missed or 'none'}")
    return bars, missed


def _clips(bar, placed, serving):
    """Does this branch run into a part it is not there to serve?"""
    for other, om in placed.items():
        if other == serving:
            continue
        lo = np.maximum(bar.bounds[0], om.bounds[0] - RUNNER_CLEAR)
        hi = np.minimum(bar.bounds[1], om.bounds[1] + RUNNER_CLEAR)
        if not np.all(hi > lo):
            continue
        try:
            if bar.intersection(om).volume > 0.2:
                return True
        except Exception:
            return True
    return False



# ----------------------------------------------------------------- routing the runner properly
# Getting a runner from the frame to every part through a dense packing is a path planning
# problem. A straight line can be blocked, an L can be blocked, and adding special cases does not
# end. An occupancy grid answers it directly: mark where the parts are, search the free space
# breadth first, and the path found is clear and connected to where it started.
#
# There is one grid, and each routed branch is painted into it as runner cells, so the next branch
# can start from it rather than from the frame. That makes the runner a tree instead of a fan, and
# the branches get shorter as routing proceeds.
GRID_MM = 1.5            # routing resolution, finer finds more paths and costs time


def _grid(placed, W, H, clear=None, cell=GRID_MM):
    """Where a branch may not go, and which part owns each blocked cell.

    The part is blocked, not its bounding box. A box around a round part also blocks its corners,
    so a branch routed to the edge of the box can stop up to 20 mm from the surface it serves, too
    far for a gate. The footprint is rasterised instead, so the free cells beside a part really
    are beside it.
    """
    clear = RUNNER_CLEAR if clear is None else clear
    nx, ny = int(np.ceil(W / cell)), int(np.ceil(H / cell))
    blocked = np.zeros((ny, nx), bool)
    owner = {}
    pad = clear + RUNNER_W / 2
    for n, m in placed.items():
        try:
            # Block what the part occupies at frame level, not its whole shadow. A branch is only
            # FRAME_T tall, so it can run under an overhang. A rounded part's shadow is widest
            # half way up, while at frame level it touches over a small patch, so routing to the
            # shadow's edge stops a branch 8 to 16 mm from any material a gate can reach. A section
            # at the gate's own height asks the question the gate asks.
            sec = m.section(plane_origin=[0, 0, min(FRAME_T, m.bounds[1][2] * 0.9)],
                            plane_normal=[0, 0, 1])
            flat, _T2 = sec.to_2D()
            g = max(flat.polygons_full, key=lambda q: q.area).buffer(pad)
            if g is None or g.is_empty:
                raise ValueError
            if g.geom_type == "MultiPolygon":
                g = max(g.geoms, key=lambda q: q.area)
        except Exception:
            b = m.bounds
            g = shapely_box(b[0][0] - pad, b[0][1] - pad, b[1][0] + pad, b[1][1] + pad)
        mine = np.zeros((ny, nx), bool)
        bx0, by0, bx1, by1 = g.bounds
        for r in range(max(int(by0 / cell), 0), min(int(np.ceil(by1 / cell)), ny)):
            for c in range(max(int(bx0 / cell), 0), min(int(np.ceil(bx1 / cell)), nx)):
                if g.contains(Point((c + 0.5) * cell, (r + 0.5) * cell)):
                    mine[r, c] = True
        owner[n] = mine
        blocked |= mine
    return blocked, cell, owner


def _route(blocked, sources, targets):
    """Breadth-first from every runner cell at once to the nearest target. Returns the path."""
    ny, nx = blocked.shape
    prev = -np.ones((ny, nx, 2), int)
    seen = np.zeros((ny, nx), bool)
    from collections import deque
    q = deque()
    for (r, c) in sources:
        if 0 <= r < ny and 0 <= c < nx and not seen[r, c]:
            seen[r, c] = True
            q.append((r, c))
    tset = {(r, c) for (r, c) in targets if 0 <= r < ny and 0 <= c < nx}
    while q:
        r, c = q.popleft()
        if (r, c) in tset:
            path, cur = [], (r, c)
            while cur[0] >= 0:
                path.append(cur)
                p = prev[cur[0], cur[1]]
                if p[0] < 0:
                    break
                cur = (p[0], p[1])
            return path[::-1]
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            r2, c2 = r + dr, c + dc
            if 0 <= r2 < ny and 0 <= c2 < nx and not seen[r2, c2] and not blocked[r2, c2]:
                seen[r2, c2] = True
                prev[r2, c2] = (r, c)
                q.append((r2, c2))
    return None


def _simplify(path):
    """Collapse a grid path to its corners, so a run of cells becomes one bar."""
    if not path or len(path) < 2:
        return path
    out = [path[0]]
    for i in range(1, len(path) - 1):
        a, b, c = path[i - 1], path[i], path[i + 1]
        if (b[0] - a[0], b[1] - a[1]) != (c[0] - b[0], c[1] - b[1]):
            out.append(b)
    out.append(path[-1])
    return out


def routed_runner(placed, frame_mesh, W, H, verbose=False):
    """Branches routed through the free space, reaching every part. Returns bars and any misses."""
    blocked, cell, owner = _grid(placed, W, H)
    ny, nx = blocked.shape

    runner_cells = set()
    fb = frame_mesh.bounds
    for r in range(ny):
        for c in range(nx):
            x, y = (c + 0.5) * cell, (r + 0.5) * cell
            if (x < FRAME_W or x > W - FRAME_W or y < FRAME_W or y > H - FRAME_W):
                runner_cells.add((r, c))

    bars, missed = [], []
    # Smallest parts first. Routing large parts first means routing them while the runner is still
    # only the frame, so their branches cross the whole card and stop wherever they first find
    # space. Small parts thread into the tight gaps early, and the runner they leave is then near
    # the large parts, whose long perimeters are easy to reach.
    order = sorted(placed, key=lambda n: float(np.prod(
        placed[n].bounds[1][:2] - placed[n].bounds[0][:2])))
    for n in order:
        # a branch should end in a free cell touching this part's own clearance ring, which is
        # 2.9 mm from its surface and well within what a gate can bridge
        mine = owner[n]
        ring = np.zeros_like(mine)
        ring[1:, :] |= mine[:-1, :]
        ring[:-1, :] |= mine[1:, :]
        ring[:, 1:] |= mine[:, :-1]
        ring[:, :-1] |= mine[:, 1:]
        targets = [(int(r), int(c)) for r, c in zip(*np.nonzero(ring & ~blocked))]
        if not targets:
            missed.append(n)
            continue
        path = _route(blocked, runner_cells, targets)
        if not path:
            missed.append(n)
            continue
        pts = _simplify(path)
        for i in range(len(pts) - 1):
            a = np.array([(pts[i][1] + 0.5) * cell, (pts[i][0] + 0.5) * cell, FRAME_T / 2])
            z = np.array([(pts[i + 1][1] + 0.5) * cell, (pts[i + 1][0] + 0.5) * cell, FRAME_T / 2])
            bar = _branch(a, z, 0.0, FRAME_T)
            if bar is not None:
                bars.append(bar)
        for (r, c) in path:
            runner_cells.add((r, c))
    if verbose:
        print(f"  routed runner: {len(bars)} bars, unreached {missed or 'none'}")
    return bars, missed


def why_stuck(got, names=None, verbose=True):
    """For each part that will not come off the card, say what is holding it.

    A round trip count such as "14 of 19" is a symptom, not a diagnosis. Four things can hold a
    part to a card, and they need different fixes:
      - it touches the frame directly, so no gate needs cutting for it to stay
      - it touches another part, and the two come off as one lump
      - one of its own gates was not fully severed by the nipper
      - a gate belonging to a different part lands on it
    """
    # The exact version of this check is too slow to be useful. Sampling many points and querying
    # `closest_point` against every other part costs O(points x faces), and on parts with tens of
    # thousands of faces it can run for many minutes. So this uses few points, one reusable query
    # per part, and bounding boxes to reject pairs that cannot touch before doing any real work.
    card, parts, frame = got["card"], got["parts"], got["frame"]
    names = names or sorted(parts)
    TOUCH = 0.05
    q_frame = trimesh.proximity.ProximityQuery(frame)
    queries = {}
    out = {}
    for n in names:
        m = parts[n]
        why = []
        pts = _surface_points(m, 220)
        d = float(np.min(np.abs(q_frame.signed_distance(pts))))
        if d < TOUCH:
            why.append(f"touches the frame directly ({d:.3f} mm)")
        for other, om in parts.items():
            if other == n:
                continue
            lo = np.maximum(m.bounds[0], om.bounds[0])
            hi = np.minimum(m.bounds[1], om.bounds[1])
            if not np.all(hi > lo):
                continue
            if other not in queries:
                queries[other] = trimesh.proximity.ProximityQuery(om)
            dd = float(np.min(np.abs(queries[other].signed_distance(pts))))
            if dd < TOUCH:
                why.append(f"touches {other} ({dd:.3f} mm)")
        mine = [i for i, g in enumerate(got["gates"]) if g[0] == n]
        why.append(f"{len(mine)} own gate(s)")
        # a foreign gate landing on a part is a bounding-box question first, and only the survivors
        # are worth a real test: one point per gate centre against this part's own surface
        foreign = []
        for i, g in enumerate(got["gate_solids"]):
            if got["gates"][i][0] == n:
                continue
            lo = np.maximum(m.bounds[0], g.bounds[0])
            hi = np.minimum(m.bounds[1], g.bounds[1])
            if not np.all(hi > lo):
                continue
            inside = m.contains(np.atleast_2d(g.bounds.mean(axis=0)))
            if bool(inside[0]):
                foreign.append(got["gates"][i][0])
        if foreign:
            why.append(f"gates belonging to {', '.join(sorted(set(foreign)))} land on it")
        out[n] = why
        if verbose:
            print(f"  {n:20s} {'; '.join(why)}")
    return out


