"""nest_mirror lays a card out symmetrically, and mirror_report measures how symmetric it is."""
import numpy as np
import pytest
import trimesh
from shapely.geometry import Polygon

from card3d import tosprue as T


def prism(xy, h=3.0):
    """A flat part with the outline `xy` (counter-clockwise), standing on z = 0."""
    return trimesh.creation.extrude_polygon(Polygon(xy), h)


def ell(flip=False):
    """An L, 20 by 12 mm, with its foot to the right, or to the left when `flip`."""
    xy = [(0, 0), (12, 0), (12, 4), (4, 4), (4, 20), (0, 20)]
    if flip:
        xy = [(-x, y) for x, y in reversed(xy)]
    return prism(xy)


def turned(m, deg):
    m = m.copy()
    m.apply_transform(trimesh.transformations.rotation_matrix(np.radians(deg), [0, 0, 1], m.bounds.mean(0)))
    return m


def kit():
    return {
        "body": trimesh.creation.cylinder(radius=9.0, height=6.0).apply_translation([0, 0, 3.0]),
        "board": prism([(0, 0), (60, 0), (60, 14), (0, 14)]),
        "arm_l": turned(ell(), 17), "arm_r": turned(ell(flip=True), -40),
        "stick_l": turned(prism([(0, 0), (3, 0), (3, 25), (0, 25)]), 33),
        "stick_r": turned(prism([(0, 0), (3, 0), (3, 25), (0, 25)]), 71),
        "wheel_a": trimesh.creation.cylinder(radius=4.0, height=5.0).apply_translation([0, 0, 2.5]),
        "wheel_b": trimesh.creation.cylinder(radius=4.0, height=5.0).apply_translation([0, 0, 2.5]),
    }


PAIRS = [("arm_l", "arm_r"), ("stick_l", "stick_r"), ("wheel_a", "wheel_b")]


def test_pairs_mirror_and_centre_parts_stand_on_the_line():
    placed, _moved, (W, H) = T.nest_mirror(kit(), PAIRS, width=90.0)
    rep = T.mirror_report(placed, PAIRS, W)
    for p in rep["pairs"]:
        assert abs(p["off_mm"][0]) <= 0.6 and abs(p["off_mm"][1]) <= 0.01, p      # one raster step
        assert p["shape"] < 0.05, p
    for c in rep["centre"]:
        assert abs(c["centre_off_mm"]) <= 0.6, c
    assert rep["whole"] < 0.05, rep


def test_parts_lie_straight_and_apart():
    placed, _moved, _wh = T.nest_mirror(kit(), PAIRS, width=90.0)
    for n in ("board", "stick_l", "stick_r"):
        ex = placed[n].extents
        assert min(ex[0], ex[1]) < min(14.0, 3.0 if "stick" in n else 14.0) + 0.05, (n, ex)   # axis aligned
    names = list(placed)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            gap = T._outline(placed[a]).distance(T._outline(placed[b]))
            assert gap >= 2 * T.NEST_CORRIDOR - 2 * T.NEST_STEP, (a, b, gap)


def test_the_report_tells_a_lopsided_card_from_a_mirrored_one():
    # near miss: the same parts laid by the ordinary nest, which packs from one corner
    placed, _moved, (W, _H) = T.nest_outlines(kit(), width=90.0)
    rep = T.mirror_report(placed, PAIRS, W)
    assert rep["whole"] > 0.2, rep
    assert max(abs(p["off_mm"][0]) + abs(p["off_mm"][1]) for p in rep["pairs"]) > 5.0, rep


def test_a_mirror_pair_is_found_among_four_turns():
    placed, _moved, (W, _H) = T.nest_mirror(kit(), [("arm_l", "arm_r")], width=90.0)
    rep = T.mirror_report(placed, [("arm_l", "arm_r")], W)
    assert rep["pairs"][0]["shape"] < 0.05, rep        # the flipped L, not the same L, faces it


def test_extra_room_goes_to_both_halves():
    placed, _moved, (W, _H) = T.nest_mirror(kit(), PAIRS, width=90.0, corridor={"arm_l": 4.0})
    rep = T.mirror_report(placed, PAIRS, W)
    assert all(abs(p["off_mm"][0]) <= 0.6 for p in rep["pairs"]), rep


def test_refuses_a_pair_that_is_not_a_part():
    with pytest.raises(ValueError, match="not a part"):
        T.nest_mirror(kit(), [("arm_l", "leg")], width=90.0)


def test_the_runners_mirror_too():
    placed, _moved, (W, H) = T.nest_mirror(kit(), PAIRS, width=90.0)
    from shapely import affinity
    net, holds, weak = T.web_runners(placed, W, H, pairs=PAIRS)
    mirrored = affinity.scale(net, xfact=-1.0, origin=(W / 2.0, 0.0))
    assert net.symmetric_difference(mirrored).area < 0.01 * net.area, net.symmetric_difference(mirrored).area
    assert net.geom_type == "Polygon" or len(net.geoms) == 1        # one connected web
    for a, b in PAIRS:
        assert len(holds[a]) == len(holds[b]) >= 1
    for n in ("body", "board"):
        xs = sorted(x for x, _y in holds[n])
        assert xs and xs[0] < W / 2.0 < xs[-1], (n, holds[n])        # held from both sides
    # near miss: the ordinary runners on the same mirrored layout are not symmetric
    plain, _h, _w = T.web_runners(placed, W, H)
    pm = affinity.scale(plain, xfact=-1.0, origin=(W / 2.0, 0.0))
    assert plain.symmetric_difference(pm).area > 0.05 * plain.area


def bumped(side):
    """A 3 by 25 mm stick with a 4 mm bump on one side near its top: a twin that is not an exact
    mirror image of the plain stick, the way a right leg bent a little more than the left is."""
    x0, x1 = (3, 7) if side == "right" else (-4, 0)
    if side == "right":
        xy = [(0, 0), (3, 0), (3, 18), (7, 18), (7, 22), (3, 22), (3, 25), (0, 25)]
    else:
        xy = [(0, 0), (3, 0), (3, 25), (0, 25), (0, 22), (-4, 22), (-4, 18), (0, 18)]
    return prism(xy)


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("turn", [0, 90])
def test_runners_clear_a_twin_that_is_not_an_exact_mirror(side, turn):
    parts = kit()
    parts["stick_l"] = turned(prism([(0, 0), (3, 0), (3, 25), (0, 25)]), turn)
    parts["stick_r"] = turned(bumped(side), turn)
    placed, _moved, (W, H) = T.nest_mirror(parts, PAIRS, width=90.0)
    net, holds, _weak = T.web_runners(placed, W, H, pairs=PAIRS)
    assert net.geom_type == "Polygon", [round(g.area, 1) for g in net.geoms]     # one web, nothing hangs free
    for n, m in placed.items():
        fp = T._outline(m)
        # a runner inside a part's gap fuses it to the frame, and no snip can free it
        assert net.intersection(fp.buffer(T.NEST_GAP * 0.5)).area < 1e-6, (n, side, turn)
        ring = fp.buffer(T.NEST_GAP).exterior
        for x, y in holds[n]:
            # every hold is on its own part's gap ring, so its gate runs from the frame to the part
            assert ring.distance(__import__("shapely").geometry.Point(x, y)) < 0.05, (n, x, y)


def test_number_tags_mirror_with_their_parts():
    placed, _moved, (W, H) = T.nest_mirror(kit(), PAIRS, width=90.0)
    net, _holds, _weak = T.web_runners(placed, W, H, pairs=PAIRS)
    numbers = T.reading_numbers(placed, rows=[sorted(placed)])
    outer = T.shapely_box(0.0, 0.0, W, H).buffer(-T.NEST_CORNER).buffer(T.NEST_CORNER)
    tags, missing = T.number_tags(placed, numbers, net, shape=outer, pairs=PAIRS, mid=W / 2.0)
    assert not missing
    centre = lambda n: np.asarray(tags[n][0].centroid.coords[0])
    for a, b in PAIRS:
        ca, cb = centre(a), centre(b)
        assert abs(ca[0] + cb[0] - W) < 0.01 and abs(ca[1] - cb[1]) < 0.01, (a, b, ca, cb)
    # near miss: the same card tagged without the pairs puts at least one pair's tags off mirror
    plain, _m = T.number_tags(placed, numbers, net, shape=outer)
    off = [abs(plain[a][0].centroid.x + plain[b][0].centroid.x - W) + abs(plain[a][0].centroid.y
           - plain[b][0].centroid.y) for a, b in PAIRS]
    assert max(off) > 0.5, off


def test_a_twin_is_seated_like_its_pair(monkeypatch):
    # The left L is told to stand on its edge (as a pose picked for one of a pair is), the right L is
    # not named. Seated alone, the right one lies flat by its score; seated as a twin, it stands too.
    monkeypatch.setattr(T, "REST", {"l": [[0.0, -1.0, 0.0]]})
    parts = {"l": ell(), "r": turned(ell(flip=True), 30)}
    alone, _log = T.seated(dict(parts), [])
    paired, _log2 = T.seated(dict(parts), [], twins={"r": "l"})
    sig = T._seat_sig
    assert np.abs(sig(alone["r"]) - sig(alone["l"])).sum() > 5.0, (sig(alone["r"]), sig(alone["l"]))
    assert np.abs(sig(paired["r"]) - sig(paired["l"])).sum() < 0.5, (sig(paired["r"]), sig(paired["l"]))
    assert list(paired) == ["l", "r"]


def finned():
    """A 12 mm square plate with a tall fin along one edge: every quarter turn has the same outline,
    and only the height shows which way it is turned."""
    plate = trimesh.creation.box([12.0, 12.0, 2.0]).apply_translation([6.0, 6.0, 1.0])
    fin = trimesh.creation.box([1.5, 12.0, 8.0]).apply_translation([0.75, 6.0, 4.0])
    return trimesh.boolean.union([plate, fin])


def test_a_twin_is_turned_by_its_shape_not_only_its_outline():
    left = finned()
    right = left.copy()
    right.apply_transform(trimesh.transformations.reflection_matrix([0, 0, 0], [1, 0, 0]))
    right.invert()
    right = turned(right, 90)                     # the mirror image, given a quarter turn off
    parts = kit()
    parts["wheel_a"], parts["wheel_b"] = left, right
    placed, _moved, (W, H) = T.nest_mirror(parts, PAIRS, width=90.0)

    def fin_side(m):
        v = np.asarray(m.vertices)
        top = v[v[:, 2] > v[:, 2].max() - 0.5]
        c = m.bounds.mean(0)
        return np.round(top[:, :2].mean(0) - c[:2], 1)
    fa, fb = fin_side(placed["wheel_a"]), fin_side(placed["wheel_b"])
    # the fins stand at mirror places: x opposite, y the same
    assert abs(fa[0] + fb[0]) < 0.5 and abs(fa[1] - fb[1]) < 0.5, (fa, fb)


def grooved():
    """A 12 by 12 by 3 mm plate with a 1 mm groove in its top face near one edge. On either face it
    is 3 mm high with the same outline, so only its height map shows which face is down."""
    plate = trimesh.creation.box([12.0, 12.0, 3.0]).apply_translation([6.0, 6.0, 1.5])
    groove = trimesh.creation.box([1.5, 14.0, 2.0]).apply_translation([2.5, 6.0, 3.0])
    return trimesh.boolean.difference([plate, groove])


def test_a_twin_is_seated_on_its_pairs_face_when_both_faces_look_alike(monkeypatch):
    left = grooved()
    right = left.copy()
    right.apply_transform(trimesh.transformations.reflection_matrix([0, 0, 0], [1, 0, 0]))
    right.invert()
    # the left plate is told to lie groove down, the right one may lie on either face
    monkeypatch.setattr(T, "REST", {"l": [[0.0, 0.0, 1.0]], "r": [[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]]})
    parts = {"l": left, "r": right}

    def groove_up(m):
        # the groove's floor is 1 mm under the top when it faces up, 1 mm over the plate when down
        z = np.asarray(m.vertices)[:, 2] - m.bounds[0][2]
        top = float(m.bounds[1][2] - m.bounds[0][2])
        up, down = np.any(np.abs(z - (top - 1.0)) < 0.1), np.any(np.abs(z - 1.0) < 0.1)
        assert up != down, (up, down)
        return bool(up)
    alone, _ = T.seated(dict(parts), [])
    paired, _ = T.seated(dict(parts), [], twins={"r": "l"})
    assert not groove_up(paired["l"])
    assert groove_up(alone["r"])                  # near miss: by its own score it lies groove up
    assert not groove_up(paired["r"])             # as a twin it lies like its pair


def test_a_part_keeps_its_reading_turn_when_it_costs_little():
    # an 8 by 16 mm part that reads standing up (prefer turn 0). Lying down it would sit 8 mm lower,
    # less than NEST_UPRIGHT_SLACK, so it stays standing, as nest_outlines keeps it.
    parts = kit()
    parts["face"] = prism([(0, 0), (8, 0), (8, 16), (0, 16)])
    prefer = {"face": 0.0}
    placed, moved, (W, H) = T.nest_mirror(parts, PAIRS, width=90.0, prefer=prefer)
    ex = placed["face"].extents
    assert ex[1] > ex[0], ex
    assert T.off_reading(moved, prefer) == []
