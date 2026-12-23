import numpy as np
import pytest
import trimesh

from card3d import cutout as C
from card3d import slicecheck as SC


def _ring(cx, cy, r, feature, n=24):
    pts = [(cx + r * np.cos(2 * np.pi * k / n), cy + r * np.sin(2 * np.pi * k / n)) for k in range(n + 1)]
    out = [f"; FEATURE: {feature}", f"G0 X{pts[0][0]:.3f} Y{pts[0][1]:.3f} F12000"]
    out += [f"G1 X{x:.3f} Y{y:.3f} E0.0300 F3000" for x, y in pts[1:]]
    return out


def _gcode(rings_by_layer):
    """rings_by_layer: one list per layer of (cx, cy, r, feature)."""
    g = ["M83"]
    for i, rings in enumerate(rings_by_layer):
        g += ["; CHANGE_LAYER", f"; Z_HEIGHT: {0.2 * (i + 1):.1f}"]
        for cx, cy, r, feat in rings:
            g += _ring(cx, cy, r, feat)
    return "\n".join(g) + "\n"


def _every(gcode):
    every, feats = {}, {}
    SC.toolpath(gcode, every=every, features=feats)
    return every, feats


# a socket at (20, 20): two walls round it on each layer, and a far part elsewhere on the card
CARD = [[(20, 20, 3.0, "Outer wall"), (20, 20, 2.5, "Inner wall"), (60, 60, 4.0, "Outer wall")]] * 4
BOX = (14, 14, 26, 26)


def test_the_same_lines_moved_on_the_plate_match():
    full, _ = _every(_gcode(CARD))
    moved = [[(cx + 100, cy + 5, r, f) for cx, cy, r, f in layer if cx < 40] for layer in CARD]
    piece, _ = _every(_gcode(moved))
    got = C.region_match(full, piece, BOX, shift=(100, 5))
    assert got["ok"] and got["layers"] == 4 and got["worst"][1] < 0.01


def test_a_socket_a_little_wider_on_one_layer_is_found():
    # the near miss: one layer's socket wall 0.2 mm wider, all else the same
    full, _ = _every(_gcode(CARD))
    changed = [list(layer) for layer in CARD]
    changed[2] = [(20, 20, 3.2, "Outer wall"), (20, 20, 2.7, "Inner wall")]
    piece, _ = _every(_gcode(changed))
    got = C.region_match(full, piece, BOX)
    assert not got["ok"]
    assert got["worst"][0] == pytest.approx(0.6) and got["worst"][1] > 0.05
    assert all(v < 0.01 for z, v in got["per_layer"] if z != pytest.approx(0.6))


def test_the_wall_round_a_cut_face_is_left_out():
    full, _ = _every(_gcode(CARD))
    # the cut block prints a square wall along its own edge, which the card does not have
    cut = []
    for layer in CARD:
        rows = [r for r in layer if r[0] < 40]
        cut.append(rows)
    g = _gcode(cut).replace("; CHANGE_LAYER", "; CHANGE_LAYER", 1)
    lines = g.splitlines()
    out = []
    for ln in lines:
        out.append(ln)
        if ln.startswith("; Z_HEIGHT"):
            out += ["; FEATURE: Outer wall", "G0 X14.2 Y14.2", "G1 X25.8 Y14.2 E0.1", "G1 X25.8 Y25.8 E0.1",
                    "G1 X14.2 Y25.8 E0.1", "G1 X14.2 Y14.2 E0.1"]
    piece, _ = _every("\n".join(out) + "\n")
    assert C.region_match(full, piece, BOX, margin=1.2)["ok"]
    assert not C.region_match(full, piece, BOX, margin=0.0)["ok"]


def test_a_layer_printed_only_on_the_card_fails():
    full, _ = _every(_gcode(CARD))
    piece, _ = _every(_gcode([[r for r in layer if r[0] < 40] for layer in CARD[:3]]))
    got = C.region_match(full, piece, BOX)
    assert not got["ok"] and got["only_full"] == [pytest.approx(0.8)]


def test_features_can_be_compared_apart():
    card = [[(20, 20, 3.0, "Outer wall"), (20, 20, 1.0, "Sparse infill")]] * 2
    shifted = [[(20, 20, 3.0, "Outer wall"), (20.6, 20, 1.0, "Sparse infill")]] * 2
    full, ff = _every(_gcode(card))
    piece, pf = _every(_gcode(shifted))
    assert not C.region_match(full, piece, BOX)["ok"]
    assert C.region_match(full, piece, BOX, full_features=ff, piece_features=pf, only=C.WALLS)["ok"]


def test_column_keeps_heights_and_drops_what_is_outside():
    a = trimesh.creation.box(extents=[10, 10, 6]); a.apply_translation([5, 5, 3])
    b = trimesh.creation.box(extents=[4, 4, 4]); b.apply_translation([50, 50, 2])
    got = C.column({"a": a, "b": b}, (2, 2, 6, 6))
    assert set(got) == {"a"}
    assert np.allclose(got["a"].bounds, [[2, 2, 0], [6, 6, 6]])


def test_layer_seconds_reads_lengths_and_feed_rates():
    g = "\n".join(["; CHANGE_LAYER", "; Z_HEIGHT: 0.2", "G0 X0 Y0 F6000", "G1 X60 Y0 E1 F3000",
                   "; CHANGE_LAYER", "; Z_HEIGHT: 0.4", "G1 X0 Y0 E1 F1200",
                   "; CHANGE_LAYER", "; Z_HEIGHT: 0.6", "G2 X0 Y0 I10 J0 E1 F6000"]) + "\n"
    got = C.layer_seconds(g)
    assert got[0.2] == pytest.approx(1.2)          # 60 mm at 50 mm/s
    assert got[0.4] == pytest.approx(3.0)          # 60 mm at 20 mm/s
    assert got[0.6] == pytest.approx(2 * np.pi * 10 / 100, abs=0.01)   # a full circle, not a dot


def test_column_takes_a_card_whose_parts_touch_along_an_edge():
    # two boxes meeting along one edge: that edge has four faces, so the mesh is not a volume
    a = trimesh.creation.box(bounds=[[0, 0, 0], [5, 5, 3]])
    b = trimesh.creation.box(bounds=[[5, 5, 0], [10, 10, 3]])
    card = trimesh.util.concatenate([a, b])
    card.merge_vertices()
    assert not card.is_volume
    got = C.column({"card": card}, (2, 2, 8, 8))["card"]
    assert got.volume == pytest.approx(2 * 3 * 3 * 3, rel=1e-6)


def test_best_shift_finds_a_small_misreading_of_the_plate_move():
    full, ff = _every(_gcode(CARD))
    moved = [[(cx + 100.07, cy + 4.96, r, f) for cx, cy, r, f in layer if cx < 40] for layer in CARD]
    piece, pf = _every(_gcode(moved))
    assert not C.region_match(full, piece, BOX, shift=(100, 5))["ok"]
    dx, dy, m = C.best_shift(full, piece, [BOX], (100, 5))
    assert dx == pytest.approx(100.07, abs=0.02) and dy == pytest.approx(4.96, abs=0.02) and m < 0.02


def test_a_region_leaves_a_neighbour_cut_at_the_edge_out():
    import shapely
    card = [[(20, 20, 3.0, "Outer wall"), (25.5, 20, 1.5, "Outer wall")]] * 2
    # the neighbour at x 25.5 is cut by the block's edge and prints as a sliver
    cut = [[(20, 20, 3.0, "Outer wall"), (25.5, 20, 0.6, "Outer wall")]] * 2
    full, _ = _every(_gcode(card))
    piece, _ = _every(_gcode(cut))
    assert not C.region_match(full, piece, BOX)["ok"]
    assert C.region_match(full, piece, BOX, region=shapely.Point(20, 20).buffer(3.6))["ok"]


def test_column_refuses_a_mesh_with_a_hole_in_it_by_name():
    a = trimesh.creation.box(bounds=[[0, 0, 0], [10, 10, 6]])
    open_a = trimesh.Trimesh(a.vertices, np.delete(a.faces, 0, axis=0), process=False)
    with pytest.raises(ValueError, match="head is not a closed solid"):
        C.column({"head": open_a}, (2, 2, 6, 6))


def test_column_cuts_a_mesh_whose_corners_were_never_merged():
    a = trimesh.creation.box(bounds=[[0, 0, 0], [10, 10, 6]])
    loose = trimesh.Trimesh(a.triangles.reshape(-1, 3), np.arange(36).reshape(-1, 3), process=False)
    assert C.column({"head": loose}, (2, 2, 6, 6))["head"].volume == pytest.approx(96.0)
