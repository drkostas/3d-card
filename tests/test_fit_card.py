import numpy as np

from base3d.nozzle import Nozzle

from card3d import labels as LB
from card3d.coupons import fit_card as FC

SPEC = FC.FitCardSpec(ball_sizes=(5.0,), tube_bores={"T1": 5.0, "T2": 5.3})


def test_every_piece_is_one_watertight_solid_and_named_by_what_it_varies():
    pieces, info = FC.build(SPEC)
    assert sorted(pieces) == sorted(
        ["socket 5A", "socket 5B", "socket 5C", "ball 5-1", "ball 5-2", "ball 5-3",
         "peg P1", "peg P2", "peg P3", "hole H1", "hole H2", "hole H3", "tube T1", "tube T2"])
    for name, m in pieces.items():
        assert m.is_watertight and len(m.split(only_watertight=False)) == 1, name
    # the sockets differ only in fit and the balls only in neck
    assert [info[f"socket 5{k}"]["gap"] for k in "ABC"] == [0.20, 0.28, 0.36]
    necks = [info[f"ball 5-{n}"]["neck"] for n in "123"]
    assert necks == sorted(necks) and necks[2] - necks[0] > 1.0


def test_the_layout_is_a_row_per_ball_size_then_pegs_and_holes_then_tubes():
    pieces, _ = FC.build(SPEC)
    placed = FC.layout(pieces, SPEC)
    y = {n: float(m.bounds[0][1]) for n, m in placed.items()}
    assert y["socket 5A"] == y["ball 5-3"] < y["peg P1"] == y["hole H3"] < y["tube T1"]
    assert all(abs(float(m.bounds[0][2])) < 1e-6 for m in placed.values())


def test_labels_print_as_two_lines_of_the_nozzle():
    for nozzle in (Nozzle(0.4), Nozzle(0.2, layer=0.1)):
        h = LB.fit_height("5-3", nozzle, FC.FitCardSpec().label_height)
        assert LB.stroke_width("5-3", height=h) >= nozzle.wall - 0.01


def test_no_tubes_when_none_are_asked_for():
    pieces, _ = FC.build(FC.FitCardSpec(ball_sizes=(4.0,)))
    assert not any(n.startswith("tube") for n in pieces)


def test_a_medium_socket_takes_its_thinnest_ball_holds_it_and_lets_it_turn():
    r = FC.check_pair(SPEC, 5.0, "B", "1")
    assert r["ok"] and r["turns_deg"] >= 30, r


def test_a_rim_grip_in_mm_is_the_same_for_every_ball_size():
    spec = FC.FitCardSpec(ball_sizes=(4.0, 6.0), fits={"D": (0.36, 0.07), "F": (0.36, 0.03)}, grip_mm=True,
                          necks={"2": 0.6}, pegs={}, holes={})
    assert FC.grip_of(spec, 4.0, "D") == FC.grip_of(spec, 6.0, "D") == 0.07
    _blk, _at, _axis, _r, info = FC.socket_geometry(spec, 6.0, "F")
    assert info["grip"] == 0.03 and info["gap"] == 0.36
    # the default reads its share of the joint's grip, which grows with the ball
    plain = FC.FitCardSpec()
    assert FC.grip_of(plain, 6.0, "C") > FC.grip_of(plain, 4.0, "C")


def test_a_piece_the_project_adds_gets_a_last_row():
    import trimesh
    pieces, _ = FC.build(SPEC)
    pieces["axle demo"] = trimesh.creation.box(extents=(20, 4, 4))
    placed = FC.layout(pieces, SPEC)
    assert float(placed["axle demo"].bounds[0][1]) > max(float(m.bounds[0][1]) for n, m in placed.items() if n != "axle demo")


def test_ridges_stand_in_from_the_cavity_wall_and_rub_the_ball():
    import numpy as np
    import trimesh
    spec = FC.FitCardSpec(ball_sizes=(5.0,), fits={"X": (0.20, 0.12, 0.30), "P": (0.20, 0.12)}, grip_mm=True,
                          necks={"2": 0.6}, pegs={}, holes={})
    ridged, at, axis, _r, info = FC.socket_geometry(spec, 5.0, "X")
    plain, *_ = FC.socket_geometry(spec, 5.0, "P")
    assert info["ridge"] == 0.30 and ridged.is_watertight and len(ridged.split(only_watertight=False)) == 1
    assert ridged.volume > plain.volume
    # a ball seated in the ridged socket meets the ridges, and in the plain one it does not
    c = at + axis * FC.J.ball_reach(5.0)
    ball = trimesh.creation.icosphere(subdivisions=4, radius=2.5)
    ball.apply_translation(c)
    assert ridged.intersection(ball).volume > 0.01
    assert plain.intersection(ball).volume < 1e-3


def test_a_row_too_wide_for_the_plate_wraps():
    spec = FC.FitCardSpec(ball_sizes=(4.0,), necks={"2": 0.6}, pegs={}, holes={},
                          tube_bores={f"T{h}": 5.0 + h / 100 for h in range(21, 31)})
    pieces, _ = FC.build(spec)
    placed = FC.layout(pieces, spec, max_width=120.0)
    import trimesh
    card = trimesh.util.concatenate(list(placed.values()))
    assert card.extents[0] <= 120.0 + 1e-6
    rows = {round(float(placed[f"tube T{h}"].bounds[0][1]), 3) for h in range(21, 31)}
    assert len(rows) >= 2


def test_a_lying_bore_can_be_narrower_than_it_is_tall():
    spec = FC.FitCardSpec(ball_sizes=(), fits={}, necks={}, pegs={}, holes={},
                          tube_bores={"W": (5.1, 5.2), "R": 5.2})
    pieces, info = FC.build(spec)
    assert info["tube W"]["bore"] == (5.1, 5.2) and info["tube R"]["bore"] == 5.2
    for name in ("tube W", "tube R"):
        m = pieces[name]
        assert m.is_watertight and len(m.split(only_watertight=False)) == 1, name
    # the hole read from a cut across the tube's middle: as wide and as tall as asked
    m = pieces["tube W"]
    cut = m.section(plane_origin=[0.0, 0.0, 3.0], plane_normal=[0, 1, 0])
    loops = sorted(cut.discrete, key=lambda v: float(np.ptp(v[:, 0])))
    hole = loops[0]
    assert abs(float(np.ptp(hole[:, 0])) - 5.1) < 0.02
    assert abs(float(np.ptp(hole[:, 2])) - 5.2) < 0.02


def test_a_bore_must_have_a_size():
    import pytest
    with pytest.raises(ValueError):
        FC.bore_size((5.1, 0.0))


def _dir_spec(**kw):
    return FC.FitCardSpec(ball_sizes=(5.0,), fits={"A": (0.10, 0.07)}, grip_mm=True, necks={"2": 0.6},
                          pegs={"1": 5.0}, holes={"1": 0.4}, **kw)


def test_each_direction_prints_as_one_watertight_solid_on_the_plate():
    for kw in ({}, {"socket_dir": "side", "ball_dir": "standing", "peg_dir": "lying", "hole_dir": "side"}):
        pieces, info = FC.build(_dir_spec(**kw))
        for n, m in pieces.items():
            assert m.is_watertight and len(m.split(only_watertight=False)) == 1, (kw, n)
            assert abs(float(m.bounds[0][2])) < 1e-6, (kw, n)
        assert info["socket 5A"]["direction"] == kw.get("socket_dir", "up")
        assert info["ball 5-2"]["direction"] == kw.get("ball_dir", "lying")


def test_a_side_socket_opens_along_the_plate_and_a_standing_ball_points_up():
    spec = _dir_spec(socket_dir="side", ball_dir="standing")
    pieces, _info = FC.build(spec)
    s = pieces["socket 5A"]
    # the mouth faces +y at the block's far end, so a line along y through the cavity's centre is open there
    blk, _at, _axis, r, _i = FC.socket_geometry(spec, 5.0, "A")
    far = float(blk.bounds[1][2])
    assert not s.contains([[0.0, far - 0.2, r]])[0]          # in the mouth
    assert s.contains([[r - 0.4, far - 0.2, r]])[0]           # in the wall beside it
    b = pieces["ball 5-2"]
    top = float(b.bounds[1][2])
    assert top > spec.stub_length + 4.0                       # the ball sits on top of the stub
    assert b.contains([[0.0, 0.0, top - 2.5]])[0]             # the ball's centre is above the stub's axis


def test_an_unknown_direction_is_refused():
    import pytest
    with pytest.raises(ValueError, match="socket_dir"):
        FC.build(_dir_spec(socket_dir="down"))
