"""Cards the layout got wrong before 0.23.0. Each test names what a person would have met."""
import numpy as np
import pytest
import trimesh

from card3d import tosprue as T


def box(x, y, z, at=(0, 0, 0)):
    return trimesh.creation.box(extents=(x, y, z), transform=trimesh.transformations.translation_matrix(at))


def source(parts, made=(), notes=None):
    kept = [] if notes is None else notes
    return lambda: ({n: m.copy() for n, m in parts.items()}, list(made), kept)


def gates_on(got, name):
    return sum(1 for g in got["gates"] if g[0] == name)


def wheel_kit():
    """A 6 mm wheel whose 3 mm axle leaves no edge far enough from the joint, beside a plate."""
    wheel = trimesh.creation.cylinder(radius=3.0, height=3.0, sections=48)
    wheel.apply_translation((50, 0, 1.5))
    made = [{"type": "axle", "size": 3.0, "axis": (0, 0, 1), "at": (50, 0, 1.5), "child": "x", "parent": "wheel"}]
    return {"plate": box(30, 20, 5), "wheel": wheel}, made


def test_the_part_numbers_stand_on_the_frame():
    parts = {f"p{i}": box(24, 20, 8) for i in range(4)}
    got = T.build(verbose=False, source=source(parts), rows=[["p0", "p1"], ["p2", "p3"]])
    pieces = got["frame"].split(only_watertight=False)
    stamps = [p for p in pieces if abs(p.bounds[0][2] - (T.FRAME_T - T.MARK_SINK)) < 1e-6]
    flat = trimesh.boolean.union([p for p in pieces if p.bounds[0][2] < 1e-6])
    assert len(stamps) >= 4
    for s in stamps:
        under = s.copy()
        under.apply_translation([0, 0, -1.0])
        assert under.intersection(flat).volume > 0.99 * under.volume
    assert got["bodies"] == 1 and T.round_trip(got, verbose=False)["ok"]     # and it welds no part to the frame


def test_no_gate_meets_a_part_at_its_full_thickness():
    # a gate drawn to a number's plate, which stands nearer than the bar, came in across the corner
    parts = {"a": box(40, 24, 10, (0, 0, 5)), "b": box(20, 20, 10, (60, 0, 5)), "c": box(30, 16, 14, (0, 60, 7))}
    got = T.build(verbose=False, source=source(parts), rows=[["a", "b"], ["c"]])
    for (n, *_), gate, (p0, p1) in zip(got["gates"], got["gate_solids"], got["gate_axes"]):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        way = (p1 - p0) / np.linalg.norm(p1 - p0)
        steps = np.arange(0.0, np.linalg.norm(p1 - p0), 0.05)
        enters = steps[np.argmax(got["parts"][n].contains(p0 + steps[:, None] * way))]
        cut = gate.section(plane_origin=p0 + way * (enters - 0.15), plane_normal=way)
        assert sum(q.area for q in cut.to_2D()[0].polygons_full) < T.NECK_W * T.NECK_H * 1.3, n


def test_a_row_that_wraps_still_reads_from_the_top():
    names = [f"part{i}" for i in range(1, 9)]
    placed = T.lay_out_anatomical({n: box(40, 12, 6) for n in names}, 140.0, rows=[names])[0]
    order = sorted(names, key=lambda n: (-round(float(placed[n].bounds[0][1]), 1), float(placed[n].bounds[0][0])))
    assert order == names


@pytest.mark.parametrize("nest", [False, True])
def test_a_small_wheel_round_its_axle_is_held(nest):
    parts, made = wheel_kit()
    got = T.build(verbose=False, source=source(parts, made), **({"nest": True, "nest_width": 60.0} if nest else {}))
    assert gates_on(got, "wheel") >= 1 and got["bodies"] == 1


def test_a_thin_tag_is_held_inside_its_thickness():
    got = T.build(verbose=False, source=source({"body": box(60, 40, 12), "tag": box(30, 20, 0.8)}))
    assert got["bodies"] == 1 and got["as_written"]["loose_mm3"] < 0.5


def test_a_card_in_two_pieces_is_not_ok():
    parts = {"body": box(60, 40, 12), "tag": box(30, 20, 6)}
    got = T.build(verbose=False, source=source(parts))
    assert T.round_trip(got, verbose=False)["ok"]
    # the same card with the tag cut free before the round trip
    keep = [i for i, g in enumerate(got["gates"]) if g[0] != "tag"]
    card = trimesh.boolean.union(list(got["frame"].split(only_watertight=False)) + [got["gate_solids"][i] for i in keep]
                                 + [got["parts"]["body"], got["parts"]["tag"]])
    loose = dict(got, card=card, bodies=len(card.split(only_watertight=False)),
                 gates=[got["gates"][i] for i in keep], gate_solids=[got["gate_solids"][i] for i in keep],
                 gate_axes=[got["gate_axes"][i] for i in keep])
    assert loose["bodies"] == 2 and not T.round_trip(loose, verbose=False)["ok"]


def test_a_nested_part_with_one_gate_is_named_weak():
    parts = {"plate": box(30, 20, 5), "cube4": box(4, 4, 4), "cube7": box(7, 7, 7)}
    got = T.build(verbose=False, source=source(parts), nest=True, nest_width=60.0)
    few = [n for n in parts if gates_on(got, n) < 2]
    assert few and set(few) == set(got["weak"])
    assert all(any(n in note for note in got["notes"]) for n in few)


@pytest.mark.parametrize("wide", [195.9, 199.0])
def test_a_wide_part_keeps_clear_of_both_rails(wide):
    got = T.build(verbose=False, source=source({"bar": box(wide, 14, 8), "b": box(20, 14, 8)}), rows=[["bar"], ["b"]])
    lo, hi = got["parts"]["bar"].bounds[:, 0]
    assert lo - T.FRAME_W >= T.BAR_CLEAR and got["size"][0] - T.FRAME_W - hi >= T.BAR_CLEAR
    assert got["bodies"] == 1


@pytest.mark.parametrize("kw", [{}, {"nest": True, "nest_width": 50.0}])
def test_a_small_card_that_lies_flat_is_accepted(kw):
    parts = {"a": box(12, 10, 5), "b": box(10, 10, 5)} if kw else {"cube": box(10, 10, 10)}
    got, rep = T.best_card(verbose=False, source=source(parts), **kw)
    assert rep["ok"] and got["first_layer_mm2"] < 2000.0
    assert got["first_layer_mm2"] >= got["first_layer_min_mm2"]
    assert not any("FIRST LAYER" in n for n in got["notes"])


def test_a_card_lifted_off_the_plate_is_still_refused(monkeypatch):
    # what a gate a hair below the plate did: only its nub touches, and the frame hangs above it
    monkeypatch.setattr(T, "bed_area", lambda mesh, layer=0.2: 6.0 if len(mesh.faces) > 200 else 100.0)
    got = T.build(verbose=False, source=source({"cube": box(10, 10, 10), "ball": trimesh.creation.icosphere(radius=8)}))
    assert got["first_layer_mm2"] < got["first_layer_min_mm2"]
    assert any("FIRST LAYER" in n for n in got["notes"])


def test_to_card_follows_a_part_laid_down_for_printing():
    rod = trimesh.boolean.union([box(4, 4, 30, (0, 0, 15)), box(8, 4, 5, (0, 0, 2.5))])
    made = [{"type": "peg", "size": 3.0, "axis": (0, 0, 1), "at": (0, 0, 30), "child": "rod", "parent": "block"}]
    got = T.build(verbose=False, source=source({"rod": rod, "block": box(20, 14, 10, (40, 0, 5))}, made),
                  seat=False, orient=True)
    said = trimesh.transform_points(rod.vertices, np.asarray(got["to_card"]["rod"], float))
    assert np.allclose([said.min(axis=0), said.max(axis=0)], got["parts"]["rod"].bounds, atol=1e-3)


def test_a_part_with_a_hole_in_its_mesh_is_named_not_a_crash():
    ball = trimesh.creation.icosphere(subdivisions=2, radius=10)
    keep = np.ones(len(ball.faces), bool)
    keep[np.argsort(-ball.triangles_center[:, 2])[:40]] = False
    ball.update_faces(keep)
    got, rep = T.best_card(verbose=False, source=source({"body": box(60, 40, 12), "ball": ball}))
    assert not rep["ok"] and rep["missing"] == ["ball"]
    assert any("ball" in n for n in got["notes"])


def test_the_seat_log_tells_the_cut_that_was_made(monkeypatch):
    # two balls joined by a low bridge: a cut deeper than 0.6 mm splits them, so 0.6 is the last sound one
    def ball(x):
        s = trimesh.creation.icosphere(subdivisions=3, radius=3)
        s.apply_translation((x, 0, 3))
        return s
    pair = trimesh.boolean.union([ball(-6), ball(6), box(8, 0.8, 0.8, (0, 0, 0.45))])
    monkeypatch.setattr(T, "REST", {"pair": [[0, 0, -1]]})
    out, log = T.seated({"pair": pair}, [])
    lowest = trimesh.transform_points(pair.vertices, np.asarray(log[0]["matrix"]))[:, 2].min()
    assert log[0]["sole_mm"] == pytest.approx(-lowest, abs=1e-3) and log[0]["sole_mm"] > 0
    assert log[0]["bed_mm2"] == pytest.approx(T.bed_area(out["pair"]), abs=0.2)


def test_the_height_is_checked_when_the_bed_has_one():
    parts = {"tower": box(20, 20, 60), "b": box(20, 20, 5)}
    assert not T.build(verbose=False, source=source(parts), bed=(200.0, 200.0, 4.0))["fits_bed"]
    assert T.build(verbose=False, source=source(parts), bed=(200.0, 200.0, 100.0))["fits_bed"]


def test_a_second_build_does_not_repeat_the_notes_of_the_first():
    notes = ["mine"]
    parts = {"plate": box(30, 20, 5), "cube4": box(4, 4, 4)}
    first = T.build(verbose=False, source=source(parts, notes=notes), nest=True, nest_width=60.0)
    assert notes == ["mine"] and first["notes"][0] == "mine" and len(first["notes"]) > 1
