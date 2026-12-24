import numpy as np
import trimesh

from card3d import footing as F


def _rod_on_its_flat(r=2.55, length=17.0, cut=0.222):
    """A round rod lying along x with its underside cut flat, as a snap axle prints."""
    rod = trimesh.creation.cylinder(radius=r, height=length, sections=96)
    rod.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    rod.apply_translation([0, 0, r])
    floor = trimesh.creation.box(extents=[length + 10, 20, 10])
    floor.apply_translation([0, 0, cut - 5.0])
    rod = rod.difference(floor)
    rod.apply_translation([0, 0, -rod.bounds[0][2]])
    return rod


def test_a_rod_on_a_thin_flat_is_a_narrow_strip_even_with_a_fair_area():
    f = F.footing(_rod_on_its_flat())
    # read half a layer up, where the round rod is already a little wider than its flat
    assert f["width_mm"] < F.FOOT_MIN_W and f["length_mm"] > 16
    assert f["area_mm2"] > 14            # what bed_area alone would have passed
    assert f["narrow"] and "strip" in f["why"]


def test_a_block_stands():
    f = F.footing(trimesh.creation.box(extents=(10, 10, 5)))
    assert not f["narrow"] and abs(f["width_mm"] - 10) < 0.2


def test_a_keel_three_lines_wide_is_not_flagged_for_being_long():
    keel = trimesh.creation.box(extents=(14, 3.2, 2))
    assert not F.footing(keel)["narrow"]


def test_ears_are_one_layer_and_mostly_beyond_the_part():
    rod = _rod_on_its_flat()
    eared = F.ears(rod)
    assert abs(F.EAR_H - 0.2) < 1e-9
    # the eared first layer reaches past both tips by most of an ear
    reach = (eared.extents[0] - rod.extents[0]) / 2.0
    assert abs(reach - (F.EAR_D - F.EAR_OVERLAP)) < 0.2


def test_ears_hold_the_rod_and_leave_its_shape():
    rod = _rod_on_its_flat()
    eared = F.ears(rod)
    f = F.footing(eared)
    assert not f["narrow"] and f["area_mm2"] > 2 * F.footing(rod)["area_mm2"]
    assert eared.is_watertight and len(eared.split(only_watertight=False)) == 1
    # above the ears the rod is untouched
    assert abs(eared.bounds[1][2] - rod.bounds[1][2]) < 1e-6
    # the ears add at most two discs (less where they overlap the rod's own bottom), and above them
    # the rod's cross-section is the same
    discs = 2 * np.pi * (F.EAR_D / 2) ** 2 * F.EAR_H
    assert 0 < eared.volume - rod.volume <= discs + 1e-6
    for z in (1.0, 2.5):
        assert abs(F._section(eared, z).area - F._section(rod, z).area) < 0.05


def test_ears_sit_on_the_ends_of_a_curved_first_layer():
    import numpy as np
    import trimesh
    from shapely.geometry import LineString
    from card3d import footing
    # a thin arc lying on the plate, like an arm on its side: its ends are far off the middle line
    a = np.linspace(-1.0, 1.0, 40)
    arc = LineString(np.c_[20 * np.sin(a), 20 * (1 - np.cos(a))]).buffer(0.7)
    m = trimesh.creation.extrude_polygon(arc, 1.5)
    eared = footing.ears(m)
    disc_area = np.pi * (footing.EAR_D / 2.0) ** 2
    first = footing._section(eared, 0.1).area
    # both discs touch the part, so the first layer gained close to two whole discs, not one
    assert first > footing._section(m, 0.1).area + 1.6 * disc_area
    assert len(eared.split(only_watertight=False)) == 1


def _round_rod(r=2.0, length=30.0):
    """A plain round rod lying along x on the plate, the shape of a limb on a card."""
    rod = trimesh.creation.cylinder(radius=r, height=length, sections=96)
    rod.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    rod.apply_translation([0, 0, r - 0.15])          # a slight flat, as a part seated on a card has
    floor = trimesh.creation.box(extents=[length + 10, 20, 10])
    floor.apply_translation([0, 0, -5.0])
    return rod.difference(floor)


def _ring(at=(25.0, 0.0), r_out=4.0, r_in=2.0, h=3.0):
    ring = trimesh.creation.annulus(r_min=r_in, r_max=r_out, height=h, sections=96)
    ring.apply_translation([at[0], at[1], h / 2.0])
    return ring


def _ball(at=(-25.0, 0.0), r=2.5):
    ball = trimesh.creation.icosphere(subdivisions=4, radius=r)
    ball.apply_translation([at[0], at[1], r - 0.2])
    floor = trimesh.creation.box(extents=[20, 20, 10])
    floor.apply_translation([at[0], at[1], -5.0])
    return ball.difference(floor)


def _parts():
    return {"rod": _round_rod(), "ring": _ring(), "ball": _ball()}


def _frame():
    """A frame round the parts, lying on the plate, with a gate to each part at mid height."""
    outer = trimesh.creation.box(extents=(70, 20, 2))
    inner = trimesh.creation.box(extents=(66, 16, 4))
    frame = outer.difference(inner)
    frame.apply_translation([0, 0, 1.0])
    gates = []
    for x, reach in ((0.0, 6.5), (25.0, 4.5), (-25.0, 6.0)):     # each runs 0.5 mm into its part
        g = trimesh.creation.box(extents=(1.2, reach, 1.0))
        g.apply_translation([x, -8.0 + reach / 2.0, 1.4])
        gates.append(g)
    return trimesh.boolean.union([frame] + gates)


def _card():
    return trimesh.boolean.union([_frame()] + list(_parts().values()))


def test_the_sheet_is_one_layer_and_one_piece_with_the_frame():
    c = _card()
    s, (t,), info = F.sheet([c], parts=list(_parts().values()))
    assert abs(s.extents[2] - F.SHEET_H) < 1e-6 and abs(s.bounds[0][2]) < 1e-6
    assert len(trimesh.boolean.union([s, t]).split(only_watertight=False)) == 1
    assert info["area_mm2"] > 100


def test_the_sheet_keeps_clear_of_every_part_and_joins_the_frame():
    c, parts = _card(), list(_parts().values())
    s, _t, _i = F.sheet([c], parts=parts)
    under = F._cut(s, 0.1)
    for p in parts:
        assert under.distance(F._cut(p, 0.1)) > 0.25          # 0.3 mm drawn, so nothing welds it to a part
    assert under.intersection(F._cut(_frame(), 0.1)).area > 1.0


def test_the_round_sides_stand_over_the_sheet():
    c, parts = _card(), list(_parts().values())
    s, _t, _i = F.sheet([c], parts=parts)
    for p in parts:
        sides = F._cut(p, 0.6).difference(F._cut(p, 0.1).buffer(F.SHEET_GAP_XY))
        if sides.area > 0.5:
            assert sides.intersection(F._cut(s, 0.1)).area > 0.95 * sides.area


def test_the_card_is_empty_for_one_layer_over_the_sheet_and_untouched_above():
    c, parts = _card(), list(_parts().values())
    s, (t,), info = F.sheet([c], parts=parts)
    gap_mid = F.SHEET_H + F.SHEET_GAP_Z / 2.0
    over = F._cut(s, 0.1).difference(F._cut(_frame(), 0.1).buffer(0.05))
    assert F._cut(t, gap_mid).intersection(over).area < 0.05
    # the frame keeps its second layer, the first layer is the card's own, above nothing changed
    assert abs(F._cut(t, gap_mid).intersection(F._cut(_frame(), gap_mid)).area -
               F._cut(_frame(), gap_mid).area) < 0.05
    assert abs(F._cut(t, 0.1).area - F._cut(c, 0.1).area) < 0.05
    for z in (0.6, 1.5, 2.5):
        assert abs(F._cut(t, z).area - F._cut(c, z).area) < 0.05
    assert info["taken_mm3"][0] > 0


def test_a_scrap_inside_a_ring_is_left_out_and_reported():
    c, parts = _card(), list(_parts().values())
    s, _t, info = F.sheet([c], parts=parts)
    hole = trimesh.creation.cylinder(radius=1.5, height=1)
    hole.apply_translation([25, 0, 0.5])
    assert info["left_out_mm2"] > 0
    assert not F._cut(s, 0.1).intersects(F._cut(hole, 0.1))


def test_a_body_in_a_second_colour_is_kept_clear_of_too():
    c, parts = _card(), list(_parts().values())
    inlay = trimesh.creation.box(extents=(4, 4, 0.6))
    inlay.apply_translation([12.0, 0, 0.3])
    s, (t, b), _i = F.sheet([c, inlay], parts=parts + [inlay])
    assert F._cut(s, 0.1).distance(F._cut(inlay, 0.1)) > 0.25          # 0.3 mm drawn, so nothing welds it to a part
    assert abs(b.bounds[1][2] - inlay.bounds[1][2]) < 1e-6


def test_without_parts_everything_is_kept_clear_of_and_the_largest_piece_kept():
    rod = _round_rod()
    s, (t,), info = F.sheet([rod])
    assert len(s.split(only_watertight=False)) == 1
    assert F._cut(s, 0.1).distance(F._cut(rod, 0.1)) > 0.25          # 0.3 mm drawn, so nothing welds it to a part


def test_the_sheet_stays_inside_the_frame():
    c, parts = _card(), list(_parts().values())
    s, _t, _i = F.sheet([c], parts=parts)
    assert s.bounds[0][0] >= c.bounds[0][0] - 1e-6 and s.bounds[1][0] <= c.bounds[1][0] + 1e-6
    assert s.bounds[0][1] >= c.bounds[0][1] - 1e-6 and s.bounds[1][1] <= c.bounds[1][1] + 1e-6


def _tube_on_a_wall(bottom=6.4):
    wall = trimesh.creation.box(extents=[2, 20, 16])
    wall.apply_translation([0, 0, 8])
    ring = trimesh.creation.annulus(r_min=2.6, r_max=3.9, height=9)
    ring.apply_translation([4.9, 0, bottom + 4.5])
    return trimesh.boolean.union([wall, ring])


def test_a_tube_that_starts_in_mid_air_gets_a_prop_one_layer_short_of_it():
    body = _tube_on_a_wall()
    ps, info = F.props([body])
    assert len(ps) == 1 and info[0]["held_mm2"] > 0.9 * info[0]["area_mm2"], info
    p = ps[0]
    assert abs(float(p.bounds[0][2])) < 1e-6 and abs(float(p.bounds[1][2]) - (6.4 - F.SHEET_GAP_Z)) < 1e-6
    # it keeps clear of the wall it does not hold up
    assert float(p.bounds[0][0]) >= 1.0 + F.PROP_GAP_XY - 1e-6
    assert trimesh.boolean.intersection([p, body]).volume < 1e-6


def test_a_prop_stops_one_whole_layer_under_where_the_part_first_prints():
    # a slicer cuts each 0.2 mm layer at its middle, so a part whose underside is at 6.30 mm first
    # prints in the layer from 6.4 to 6.6, and a part at 6.22 mm in the layer from 6.2 to 6.4
    assert abs(F._prop_top(6.4, 0.2, 0.2) - 6.2) < 1e-9
    assert abs(F._prop_top(6.302, 0.2, 0.2) - 6.2) < 1e-9
    assert abs(F._prop_top(6.22, 0.2, 0.2) - 6.0) < 1e-9
    assert abs(F._prop_top(6.302, 0.4, 0.2) - 6.0) < 1e-9          # two empty layers when asked


def test_each_underside_takes_its_own_height_not_its_bands():
    # a tube 6.30 mm up and, on another part of the same card, a ledge whose underside slopes
    # gently from 6.22 mm: the faces of both fall in one band, and the tube's prop must stop one empty layer under the
    # tube, not under the low corner of the ledge
    tube = _tube_on_a_wall(bottom=6.302)
    post = trimesh.creation.box(extents=[3, 3, 10])
    post.apply_translation([40, 0, 5])
    x0, x1 = 41.5, 44.5
    pts = [[x, y, z] for x, zb in ((x0, 6.22), (x1, 6.5)) for y in (-1.5, 1.5) for z in (zb, 8.5)]
    ledge = trimesh.convex.convex_hull(np.array(pts, float))
    card = trimesh.boolean.union([tube, post, ledge])         # one mesh, as a card is
    ps, info = F.props([card])
    tops = sorted(round(float(p.bounds[1][2]), 3) for p in ps if float(p.bounds[1][0]) < 20)
    assert tops == [6.2], (tops, info)


def test_a_ceiling_inside_a_closed_hollow_is_reported_and_gets_no_prop():
    outer = trimesh.creation.cylinder(radius=4, height=6)
    outer.apply_translation([0, 0, 3])
    hollow = trimesh.creation.cylinder(radius=3, height=4)
    hollow.apply_translation([0, 0, 3.5])
    cup = trimesh.boolean.difference([outer, hollow])
    ps, info = F.props([cup])
    assert ps == [] and info and info[0]["held_mm2"] == 0.0 and info[0]["z_mm"] > 5


def test_low_undersides_are_left_to_the_sheet_and_a_flat_part_gets_nothing():
    ball = trimesh.creation.icosphere(subdivisions=4, radius=8)
    ball.apply_translation([0, 0, 8])
    slab = trimesh.creation.box(extents=[20, 20, 3])
    slab.apply_translation([30, 0, 1.5])
    ps, _info = F.props([ball, slab])
    assert ps == []


def test_a_roof_inside_a_bore_open_to_the_plate_is_a_bridge_and_gets_no_prop():
    # a wheel lying with its bore open downward: a ring with a roof 4 mm up
    outer = trimesh.creation.cylinder(radius=5, height=6)
    outer.apply_translation([0, 0, 3])
    bore = trimesh.creation.cylinder(radius=3.5, height=4)
    bore.apply_translation([0, 0, 2 - 0.01])
    wheel = trimesh.boolean.difference([outer, bore])
    ps, info = F.props([wheel])
    assert ps == [], info
    roof = [r for r in info if abs(r["z_mm"] - 4.0) < 0.3]
    assert roof and roof[0].get("bridged", 0) >= F.PROP_BRIDGED, info


def test_a_sliver_too_thin_to_print_gets_no_prop():
    wall = trimesh.creation.box(extents=[2, 20, 16])
    wall.apply_translation([0, 0, 8])
    lip = trimesh.creation.box(extents=[0.6, 10, 2])        # 0.6 mm wide, starting 6 mm up
    lip.apply_translation([1.3 + F.PROP_GAP_XY, 0, 7])
    body = trimesh.boolean.union([wall, lip])
    ps, _info = F.props([body])
    assert all(min(p.extents[:2]) >= F.PROP_MIN_LINES * 0.42 - 1e-6 for p in ps), [p.extents for p in ps]


def test_a_roof_and_a_floating_tube_at_one_height_are_judged_apart():
    outer = trimesh.creation.cylinder(radius=5, height=6.4 + 2)
    outer.apply_translation([30, 0, (6.4 + 2) / 2])
    bore = trimesh.creation.cylinder(radius=3.5, height=6.4)
    bore.apply_translation([30, 0, 3.2 - 0.01])
    cup = trimesh.boolean.difference([outer, bore])          # its roof is 6.4 mm up, held at its edge
    tube = _tube_on_a_wall()                                  # its bottom is 6.4 mm up, in mid air
    ps, info = F.props([tube, cup])
    assert len(ps) == 1 and float(ps[0].bounds[1][0]) < 20, [p.bounds for p in ps]
    assert any(r.get("bridged") for r in info if r["mesh"] == 1), info


def test_a_prop_too_slender_to_stand_is_left_out_and_reported():
    wall = trimesh.creation.box(extents=[2, 20, 20])
    wall.apply_translation([0, 0, 10])
    ledge = trimesh.creation.box(extents=[1.4, 3, 2])        # 1.4 mm wide, 14 mm up
    ledge.apply_translation([1.0 + 0.7, 0, 15])
    body = trimesh.boolean.union([wall, ledge])
    ps, info = F.props([body], gap_xy=0.0)
    assert ps == [] and any(r.get("too_slender") for r in info), info
    # the same ledge 4 mm up is short enough to prop
    low = trimesh.creation.box(extents=[1.4, 3, 2])
    low.apply_translation([1.0 + 0.7, 0, 5])
    ps, info = F.props([trimesh.boolean.union([wall, low])], gap_xy=0.0, above=2.0)
    assert len(ps) == 1, info


def test_a_prop_does_not_go_through_a_plate_thinner_than_two_layers():
    block = trimesh.creation.box(bounds=[[0, 0, 0], [10, 10, 12]])
    ledge = trimesh.boolean.union([block, trimesh.creation.box(bounds=[[9, 0, 6], [18, 10, 8]])])
    assert len(F.props([ledge])[0]) == 1                          # the ledge does want a prop
    for low in np.arange(1.95, 3.0, 0.1):
        plate = trimesh.boolean.union([trimesh.creation.box(bounds=[[11, 1, low], [17, 9, low + 0.3]]),
                                       trimesh.creation.box(bounds=[[16, 8, 0], [17, 9, low + 0.1]])])
        for p in F.props([ledge, plate])[0]:
            assert trimesh.boolean.intersection([p, plate]).volume < 1e-3, low


def test_two_bodies_that_overlap_in_one_mesh_stand_on_both():
    a, b = (trimesh.creation.box(bounds=[[x, 0, 0], [x + 10, 10, 4]]) for x in (0, 4))
    assert F.footing(trimesh.util.concatenate([a, b]))["area_mm2"] == 140.0
    ring = trimesh.creation.annulus(r_min=6.0, r_max=9.0, height=4.0)
    pin = trimesh.creation.cylinder(radius=2.0, height=4.0)
    both = F.footing(trimesh.util.concatenate([ring, pin]))["area_mm2"]      # a hole stays a hole, and a pin in it stands
    assert abs(both - np.pi * (81 - 36 + 4)) < 2.0


def test_a_pin_inside_a_block_is_not_read_as_a_hole():
    block = trimesh.creation.box(bounds=[[0, 0, 0], [20, 20, 5]])
    pin = trimesh.creation.cylinder(radius=3.0, height=5.0)
    pin.apply_translation((10, 10, 2.5))
    alone = F.footing(block)
    assert F.footing(trimesh.util.concatenate([block, pin])) == alone
    assert (alone["area_mm2"], alone["width_mm"]) == (400.0, 20.0)
    inside_out = trimesh.creation.annulus(r_min=6.0, r_max=9.0, height=4.0)
    want = F.footing(inside_out)["area_mm2"]
    inside_out.invert()
    assert F.footing(inside_out)["area_mm2"] == want                        # its hole is still a hole


def _bored(x, y):
    return trimesh.boolean.difference([trimesh.creation.box((x, y, 10)),
                                       trimesh.creation.cylinder(3, 40, sections=64)])


def test_walls_that_cross_or_lie_on_each_other_are_read_piece_by_piece():
    pin = trimesh.creation.cylinder(3, 10, sections=64)
    bore = F._cut(pin, 0.4).area
    turned = pin.copy().apply_transform(trimesh.transformations.rotation_matrix(0.05, [0, 0, 1]))
    crossed = trimesh.util.concatenate([_bored(40, 10), _bored(10, 40)])
    inside_out = crossed.copy()
    inside_out.invert()
    solid = trimesh.creation.box((10, 40, 10))
    for name, mesh, want in (
            ("two bars with one bore", crossed, 700 - bore),
            ("the same, inside out", inside_out, 700 - bore),
            ("a bar over the bore of another", trimesh.util.concatenate([_bored(40, 10), solid]), 700),
            ("a pin that fills its bore", trimesh.util.concatenate([_bored(20, 20), pin]), 400),
            ("a filling pin, turned a little", trimesh.util.concatenate([_bored(20, 20), turned]), 400),
            ("one body twice", trimesh.util.concatenate([_bored(20, 20), _bored(20, 20)]), 400 - bore)):
        assert abs(F._cut(mesh, 0.4).area - want) < 0.05, name


def test_rings_that_touch_in_a_row_keep_their_holes():
    rings = [trimesh.creation.annulus(1 + 0.05 * i, 3, 4, sections=128).apply_translation((6 * i - 27, -8, 0))
             for i in range(10)]
    want = sum(F._cut(r, -1.0).area for r in rings)
    assert abs(F._cut(trimesh.util.concatenate(rings), -1.0).area - want) < 0.05


def test_a_hollow_with_a_ball_in_it_is_cut_as_a_ring_and_a_disc():
    wall = trimesh.creation.box((20, 20, 20))
    hollow = trimesh.creation.box((10, 10, 10))
    hollow.invert()
    ball = trimesh.creation.box((4, 4, 4))
    assert abs(F._cut(trimesh.util.concatenate([wall, hollow, ball]), 0.5).area - (400 - 100 + 16)) < 1e-6
