"""A part with a hollow sealed inside it is one body, on the card and off it."""
import numpy as np
import trimesh

from card3d import tosprue as T


def box(x, y, z, at=(0, 0, 0)):
    return trimesh.creation.box(extents=(x, y, z), transform=trimesh.transformations.translation_matrix(at))


def hollow_box(at=(0, 0, 0)):
    m = trimesh.boolean.difference([box(24, 24, 24), box(16, 16, 16)])
    m.apply_translation(at)
    return m


def test_a_part_with_a_sealed_hollow_passes_the_round_trip():
    parts = {"plate": box(40, 30, 8), "hollow": hollow_box()}
    got = T.build(verbose=False, source=lambda: ({n: m.copy() for n, m in parts.items()}, [], []))
    rep = T.round_trip(got, verbose=False)
    assert got["bodies"] == 1 and rep["ok"] and rep["matched"] == 2, rep


def test_a_part_that_no_gate_holds_still_counts_when_it_is_hollow():
    parts = {"plate": box(40, 30, 8), "hollow": hollow_box()}
    got = T.build(verbose=False, source=lambda: ({n: m.copy() for n, m in parts.items()}, [], []))
    loose = hollow_box((got["size"][0] + 40, 0, 12))
    assert len(T.bodies_of(trimesh.util.concatenate([got["card"], loose]))) == 2


def test_bodies_keep_their_own_hollows_and_a_body_inside_a_hollow_is_its_own():
    a, b = hollow_box(), hollow_box((60, 0, 0))
    got = T.bodies_of(trimesh.util.concatenate([a, b, box(8, 8, 8)]))
    assert sorted(round(p.volume) for p in got) == [512, 9728, 9728]
    assert all(np.isclose(p.extents, 24).all() for p in got if p.volume > 600)


def test_a_part_that_is_inside_out_is_not_hidden():
    wrong = box(10, 10, 10, (50, 0, 0))
    wrong.invert()
    assert len(T.bodies_of(trimesh.util.concatenate([box(10, 10, 10), wrong]))) == 2
