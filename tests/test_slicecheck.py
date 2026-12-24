import zipfile

import numpy as np
import pytest
import trimesh

from card3d import slicecheck as SC


def _square(x0, y0, x1, y1, feature):
    """Extrusion moves round a rectangle, as G-code lines under a feature tag."""
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    out = [f"; FEATURE: {feature}", f"G0 X{pts[0][0]:.3f} Y{pts[0][1]:.3f}"]
    out += [f"G1 X{x:.3f} Y{y:.3f} E{0.05 * 10:.4f}" for x, y in pts[1:]]
    return out


def _gcode(rect, settings, layers=3, brim=True):
    """A small sliced card: a settings block, a brim and a wall on layer 1, thinner layers above."""
    x0, y0, x1, y1 = rect
    g = [f"; {k} = {v}" for k, v in settings.items()] + ["M83"]
    for i in range(layers):
        g += ["; CHANGE_LAYER", f"; Z_HEIGHT: {0.2 * (i + 1):.1f}"]
        if i == 0:
            if brim:
                for k in (0.3, 3):                          # a brim starts at the outline and runs out
                    g += _square(x0 - k, y0 - k, x1 + k, y1 + k, "Brim")
            g += _square(x0 + 0.2, y0 + 0.2, x1 - 0.2, y1 - 0.2, "Outer wall")
            g += _square(x0 + 0.6, y0 + 0.6, x1 - 0.6, y1 - 0.6, "Inner wall")
        else:
            g += _square(x0 + 0.2, y0 + 0.2, x1 - 0.2, y1 - 0.2, "Outer wall")
    return "\n".join(g) + "\n"


def _card():
    return trimesh.creation.box(bounds=[[0.0, 0.0, 0.0], [30.0, 12.0, 2.0]])


SETTINGS = {"brim_width": "5", "enable_support": "0", "curr_bed_type": "Textured PEI Plate"}


def test_toolpath_reads_layers_and_the_first_layer_moves():
    layers, segs = SC.toolpath(_gcode((100, 50, 130, 62), SETTINGS))
    assert len(layers) == 3
    assert layers[0][1] > layers[1][1]                     # the first layer carries the most filament
    assert {f for *_xy, f in segs} == {"Brim", "Outer wall", "Inner wall"}


def test_a_full_circle_arc_has_its_length():
    # one G3 that ends where it starts, centre 5 mm to the right: a full circle of radius 5
    g = "M83\n; CHANGE_LAYER\n; Z_HEIGHT: 0.2\n; FEATURE: Outer wall\nG0 X10 Y10\nG3 X10 Y10 I5 J0 E1.0\n"
    _layers, segs = SC.toolpath(g)
    length = sum(np.hypot(c - a, d - b) for a, b, c, d, _f in segs)
    assert abs(length - 2 * np.pi * 5) < 0.2


def test_the_settings_block_is_read():
    s = SC.settings_in(_gcode((0, 0, 30, 12), SETTINGS))
    assert s["brim_width"] == "5" and s["curr_bed_type"] == "Textured PEI Plate"


def test_a_card_the_slicer_moved_passes():
    sliced = {"gcode": _gcode((100, 50, 130, 62), SETTINGS), "slice_info": "", "plate_png": None}
    card, turns = SC.placed_as_sliced(_card(), sliced)
    rep = SC.check(sliced, card, overrides={"brim_width": "5", "enable_support": "0"},
                   bed_type="Textured PEI Plate")
    assert turns == 0 and rep["lined_up"] and rep["ok"], rep
    assert rep["islands"][0]["brim"] and rep["islands"][0]["first_layer_moves"] > 0


def test_a_setting_the_slicer_dropped_fails_the_check():
    sliced = {"gcode": _gcode((100, 50, 130, 62), SETTINGS), "slice_info": "", "plate_png": None}
    card, _turns = SC.placed_as_sliced(_card(), sliced)
    rep = SC.check(sliced, card, overrides={"brim_width": "8"})
    assert not rep["ok"] and not rep["settings"]["brim_width"]["ok"]


def test_a_card_the_slicer_turned_a_quarter_is_found():
    # the 30 x 12 card printed as 12 x 30: a move alone cannot line it up
    sliced = {"gcode": _gcode((100, 50, 112, 80), SETTINGS), "slice_info": "", "plate_png": None}
    moved_only = SC.check(sliced, _card())
    assert not moved_only["lined_up"]
    card, turns = SC.placed_as_sliced(_card(), sliced)
    rep = SC.check(sliced, card, overrides={"brim_width": "5"})
    assert turns in (1, 3) and rep["lined_up"] and rep["ok"], rep


def test_read_3mf_reads_the_plate_gcode(tmp_path):
    f = tmp_path / "card.gcode.3mf"
    with zipfile.ZipFile(f, "w") as z:
        z.writestr("Metadata/plate_1.gcode", _gcode((0, 0, 30, 12), SETTINGS))
        z.writestr("Metadata/slice_info.config", '<plate><metadata key="prediction" value="600"/></plate>')
    sliced = SC.read_3mf(f)
    assert "CHANGE_LAYER" in sliced["gcode"] and "prediction" in sliced["slice_info"]
    assert sliced["plate_png"] is None


def test_parts_are_placed_where_the_slicer_put_the_card_and_named_by_a_spot():
    # a card of two pads, 30 x 12 in its own frame, printed turned a quarter as 12 x 30
    left = trimesh.creation.box(bounds=[[0.0, 0.0, 0.0], [10.0, 12.0, 2.0]])
    right = trimesh.creation.box(bounds=[[20.0, 0.0, 0.0], [30.0, 12.0, 2.0]])
    card = trimesh.util.concatenate([left, right])
    sliced = {"gcode": _gcode((100, 50, 112, 80), SETTINGS), "slice_info": "", "plate_png": None}
    matrix, turns = SC.plate_transform(card, sliced)
    assert turns in (1, 3) and matrix.shape == (4, 4)
    placed = SC.parts_as_sliced({"left": left, "right": right}, card, sliced)
    (x0, y0, _), (x1, y1, _) = np.vstack([m.bounds for m in placed.values()]).min(0), \
        np.vstack([m.bounds for m in placed.values()]).max(0)
    assert abs(x0 - 100) < 0.5 and abs(x1 - 112) < 0.5 and abs(y0 - 50) < 0.5 and abs(y1 - 80) < 0.5
    for name, m in placed.items():
        cx, cy = m.bounds.mean(axis=0)[:2]
        assert SC.part_at(placed, cx, cy) == (name, 0.0)
    # the gap between the pads is 10 mm wide, so its middle is 5 mm from either pad
    gap_x, gap_y = 106.0, 65.0
    name, far = SC.part_at(placed, gap_x, gap_y)
    assert abs(far - 5.0) < 0.01, (name, far)


def test_a_card_that_cannot_be_lined_up_places_no_parts():
    sliced = {"gcode": _gcode((100, 50, 160, 90), SETTINGS), "slice_info": "", "plate_png": None}
    assert SC.plate_transform(_card(), sliced) == (None, 0)
    assert SC.parts_as_sliced({"card": _card()}, _card(), sliced) == {}
    assert SC.part_at({}, 0.0, 0.0) == (None, float("inf"))


def test_a_setting_per_extruder_is_compared_as_a_list():
    # a dual-nozzle printer writes one value per extruder, joined by commas
    assert SC._same(["Standard", "Standard"], "Standard,Standard")
    assert not SC._same(["Standard", "Standard"], "Standard")
    assert not SC._same(["Standard", "Standard"], "Standard,High Flow")
    assert SC._same([0.4, 0.4], "0.4,0.4")


def _outline(x0, y0, side=10.0, e=0.5):
    """G-code for one square outline at (x0, y0), started from a travel to its corner."""
    pts = [(x0, y0), (x0 + side, y0), (x0 + side, y0 + side), (x0, y0 + side), (x0, y0)]
    out = [f"G1 X{pts[0][0]} Y{pts[0][1]} F12000", "G1 E.8"]
    out += [f"G1 X{x} Y{y} E{e}" for x, y in pts[1:]]
    out.append("G1 E-.8")
    return out


def _two_layers(*squares):
    g = ["M83"]
    for z in (0.2, 0.4):
        g += ["; CHANGE_LAYER", f"; Z_HEIGHT: {z}"]
        for x0, y0 in squares:
            g += _outline(x0, y0)
    return "\n".join(g) + "\n"


def test_a_jump_between_two_parts_is_a_crossing_and_a_move_over_one_part_is_not():
    apart = SC.travels(_two_layers((0, 0), (40, 0)))
    # the jump from one square to the other runs 30 mm over nothing: once on the first layer, and on
    # the second also the jump back from where the first layer ended
    assert [p["crossings"] for p in apart["layers"]] == [1, 2]
    assert 28 < apart["layers"][0]["air_mm"] < 31 and 56 < apart["layers"][1]["air_mm"] < 61
    assert apart["retracts"] == 4 and apart["crossings"] == 3
    # one square: the only travel is onto its own corner, which its lines cover
    alone = SC.travels(_two_layers((0, 0)))
    assert alone["crossings"] == 0 and alone["air_mm"] < 0.5


def test_more_parts_means_more_crossings():
    few = SC.travels(_two_layers((0, 0), (40, 0)))
    many = SC.travels(_two_layers((0, 0), (40, 0), (80, 0), (0, 40)))
    assert many["crossings"] > few["crossings"] and many["air_mm"] > few["air_mm"]


def _lying(bore_layers, width, length=10.0):
    """Layers of a tube lying along x: sole and roof across the hole, two walls beside it."""
    every, wall = {}, 2.0
    total = bore_layers + 2 * 5
    for i in range(total):
        z = round(0.2 * (i + 1), 3)
        if 5 <= i < 5 + bore_layers:
            every[z] = [(0, -width / 2 - 0.21, length, -width / 2 - 0.21),
                        (0, width / 2 + 0.21, length, width / 2 + 0.21),
                        (0, -width / 2 - wall, length, -width / 2 - wall),
                        (0, width / 2 + wall, length, width / 2 + wall)]
        else:
            every[z] = [(0, y / 5, length, y / 5) for y in range(-20, 21)]
    return every, (0.0, -width / 2 - wall, 0.0), (length, width / 2 + wall, 0.2 * total)


def test_lying_hole_reads_height_in_whole_layers_and_width():
    every, lo, hi = _lying(26, 5.2)
    h = SC.lying_hole(every, lo, hi)
    assert h["open_layers"] == 26
    assert abs(h["height"] - 5.2) < 1e-6
    assert abs(h["width"] - 5.2) < 0.01


def test_standing_hole_reads_diameter_less_half_a_line():
    every, r = {}, 2.75 + 0.21
    pts = [(10 + r * np.cos(a), 10 + r * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 97)]
    every[5.0] = [(*p, *q) for p, q in zip(pts[:-1], pts[1:])]
    h = SC.standing_hole(every, (6.0, 6.0, 0.0), (14.0, 14.0, 10.0), 5.0)
    assert abs(h["diameter"] - 5.5) < 0.01


def test_same_print_names_variants_the_printer_cannot_tell_apart():
    # Tubes stepped 0.04 mm: one height, widths within 0.11 mm. Neighbours print alike.
    alike = {"T16": (5.2, 5.19), "T20": (5.2, 5.22), "T24": (5.2, 5.26), "T28": (5.2, 5.30)}
    assert SC.same_print(alike) == [("T16", "T20"), ("T16", "T24"), ("T20", "T24"),
                                    ("T20", "T28"), ("T24", "T28")]
    # Tubes stepped a whole layer differ in height, and a bare number works too.
    apart = {"L50": (5.0, 4.98), "L52": (5.2, 5.19), "L54": (5.4, 5.40)}
    assert SC.same_print(apart) == []
    assert SC.same_print({"S51": 5.07, "S53": 5.27, "S55": 5.47}) == []


def test_nozzles_used_reads_the_moves_not_the_setting():
    from card3d import slicecheck as SC
    g = "\n".join([
        "; filament_map = 2,1",                       # what was asked, which the slicer ignored
        "; physical_extruder_map = 1,0",
        "    M620.17 T0 S{nozzle_temperature_initial_layer[x]} L{first}",   # template text in settings
        "    M620.17 T0 S220 L1",
        "    M620.17 T1 S220 L0",
    ])
    assert SC.nozzles_used(g) == {1: 1, 2: 2}


def test_nozzles_used_skips_an_unused_nozzle():
    from card3d import slicecheck as SC
    g = "; physical_extruder_map = 1,0\nM620.17 T1 S220 L0\nM620.17 T0 S220 L-1\n"
    assert SC.nozzles_used(g) == {1: 1}


def test_the_prime_tower_is_not_read_as_the_card():
    from card3d import slicecheck as SC
    g = "\n".join([
        "; CHANGE_LAYER", "; Z_HEIGHT: 0.2", "M83",
        "; FEATURE: Outer wall", "G1 X0 Y0", "G1 X10 Y0 E1.0",
        "; FEATURE: Prime tower", "G1 X100 Y100", "G1 X130 Y100 E5.0",
        "; CHANGE_LAYER", "; Z_HEIGHT: 0.4",
        "; FEATURE: Prime tower", "G1 X100 Y100", "G1 X130 Y100 E9.0",
        "; FEATURE: Outer wall", "G1 X0 Y0", "G1 X10 Y0 E0.5",
    ])
    layers, segs = SC.toolpath(g)
    assert [round(f, 3) for _z, f in layers] == [1.0, 0.5]
    assert all(s[4] != "Prime tower" for s in segs) and len(segs) == 1


def test_a_reprime_at_the_prime_tower_is_not_read_as_the_card():
    # After the card's last line on a layer the slicer travels to the prime tower and pushes the
    # retracted filament back with no move, before it writes the tower's feature tag. That push still
    # carries the card's feature. Read as a line it put a dot of the card 40 mm to its left, and the
    # card could not be lined up with its slice.
    g = _gcode((100, 50, 130, 62), SETTINGS).splitlines()
    at = g.index("; Z_HEIGHT: 0.2") + 1 + 12               # after layer 1's brim and outer wall
    g[at:at] = ["G1 E-.8", "G1 X60 Y56", "G1 E.4 F1800",
                "; FEATURE: Prime tower", "G1 X60 Y56", "G1 X70 Y56 E1.0", "; FEATURE: Inner wall"]
    sliced = {"gcode": "\n".join(g) + "\n", "slice_info": "", "plate_png": None}
    _layers, segs = SC.toolpath(sliced["gcode"])
    assert min(min(a, c) for a, _b, c, _d, _f in segs) > 90
    card, turns = SC.placed_as_sliced(_card(), sliced)
    rep = SC.check(sliced, card, overrides={"brim_width": "5"})
    assert turns == 0 and rep["lined_up"] and rep["ok"], rep
    assert np.allclose(card.bounds[0][:2], [100, 50], atol=0.01), card.bounds


def test_a_push_with_no_move_is_not_counted_as_filament():
    g = "M83\n; CHANGE_LAYER\n; Z_HEIGHT: 0.2\n; FEATURE: Outer wall\nG0 X0 Y0\nG1 E.4\nG1 X10 Y0 E1.0\n"
    layers, segs = SC.toolpath(g)
    assert [round(f, 3) for _z, f in layers] == [1.0] and len(segs) == 1


def _no_brim_gcode(brim=False, settings=None):
    """A card printed with no brim whose second layer carries more filament than its first."""
    settings = settings or {**SETTINGS, "brim_type": "no_brim"}
    g = _gcode((100, 50, 130, 62), settings, brim=brim).splitlines()
    at = g.index("; Z_HEIGHT: 0.4") + 1
    g[at:at] = _square(100.6, 50.6, 129.4, 61.4, "Sparse infill") + _square(101, 51, 129, 61, "Sparse infill")
    return {"gcode": "\n".join(g) + "\n", "slice_info": "", "plate_png": None}


def test_a_card_printed_with_no_brim_passes_when_no_brim_was_asked_for():
    asked = [({"brim_type": "no_brim"}, {"overrides": {"brim_type": "no_brim"}}),
             ({"brim_width": "0"}, {"overrides": {"brim_width": "0"}}),
             ({"brim_width": "0"}, {"brim_width": 0})]
    for settings, kw in asked:
        sliced = _no_brim_gcode(settings={**SETTINGS, **settings})
        card, _turns = SC.placed_as_sliced(_card(), sliced)
        rep = SC.check(sliced, card, **kw)
        assert rep["ok"] and rep["lined_up"] and not rep["brim_wanted"], (kw, rep)
        assert rep["brim_lines"] == 0 and not rep["islands"][0]["brim"]
        # the largest layer is still read and reported, it only does not decide `ok`
        assert not rep["first_layer_is_largest"] and rep["largest_layer_mm"] > rep["first_layer_mm"]


def test_the_same_card_fails_when_a_brim_was_wanted():
    sliced = _no_brim_gcode()
    card, _turns = SC.placed_as_sliced(_card(), sliced)
    rep = SC.check(sliced, card, overrides={"brim_width": "5"})
    assert rep["brim_wanted"] and not rep["ok"] and not rep["islands"][0]["brim"]


def test_a_brim_printed_when_none_was_asked_for_fails():
    sliced = _no_brim_gcode(brim=True)
    card, _turns = SC.placed_as_sliced(_card(), sliced)
    rep = SC.check(sliced, card, overrides={"brim_type": "no_brim"})
    assert rep["lined_up"] and rep["brim_lines"] > 0 and not rep["ok"], rep


def _filled(x0, y0, x1, y1, feature="Inner wall", step=0.4):
    """G-code lines filling a rectangle with lines `step` apart, as one feature."""
    g = [f"; FEATURE: {feature}"]
    y = y0
    while y <= y1 + 1e-9:
        g += [f"G0 X{x0:.2f} Y{y:.2f}", f"G1 X{x1:.2f} Y{y:.2f} E0.1"]
        y += step
    return g


def _stack(*layers):
    g = ["M83"]
    for i, body in enumerate(layers):
        g += ["; CHANGE_LAYER", f"; Z_HEIGHT: {0.2 * (i + 1):.1f}"] + body
    return "\n".join(g) + "\n"


def test_in_air_reads_a_side_that_grows_past_the_first_layer():
    # a 2 mm strip on the plate, then a layer 6 mm wide over it: 4 mm of it has nothing under it
    g = _stack(_filled(0, 0, 20, 2), _filled(0, -2, 20, 4))
    r = SC.in_air(g)
    assert 40 < r["per_layer_mm2"][0] < 90 and r["where"]


def test_in_air_reads_nothing_for_a_straight_wall():
    g = _stack(_filled(0, 0, 20, 6), _filled(0, 0, 20, 6), _filled(0, 0, 20, 6))
    assert SC.in_air(g)["total_mm2"] < 1.0


def test_in_air_leaves_out_bridges_and_the_tower():
    g = _stack(_filled(0, 0, 4, 4) + _filled(16, 0, 20, 4),
               _filled(0, 0, 20, 4, feature="Bridge") + _filled(40, 0, 50, 10, feature="Prime tower"))
    assert SC.in_air(g)["total_mm2"] < 1.0


def test_in_air_counts_what_stands_on_a_sheet_one_layer_down_as_held():
    # the sheet is the first layer, the card's side prints on the third, the second is left empty
    g = _stack(_filled(0, -3, 20, 5), _filled(0, 0, 20, 2), _filled(0, -2, 20, 4))
    assert SC.in_air(g)["total_mm2"] < 1.0


def _ring(cx, cy, r_in, r_out, feature="Outer wall", step=0.4):
    """G-code circles filling a ring, one per `step`, as one feature."""
    g = [f"; FEATURE: {feature}"]
    r = r_in
    while r <= r_out + 1e-9:
        pts = [(cx + r * np.cos(t), cy + r * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 48)]
        g.append(f"G0 X{pts[0][0]:.3f} Y{pts[0][1]:.3f}")
        g += [f"G1 X{x:.3f} Y{y:.3f} E0.02" for x, y in pts[1:]]
        r += step
    return g


def test_overhangs_find_a_ledge_over_a_hollow_high_in_a_part():
    # a cup 8 mm across with a hollow 6 mm across, 30 layers up; at layer 25 a ledge narrows the
    # hollow to 3 mm with nothing in the layers just under it (the cup's floor is 24 layers down)
    floor = [_ring(10, 10, 0.2, 4.0)]
    wall = [_ring(10, 10, 3.0, 4.0)] * 23
    ledge = [_ring(10, 10, 1.5, 4.0)] * 6
    g = _stack(*(floor + wall + ledge))
    found = SC.overhangs(g)
    assert found and found[0]["mm2"] > 4.0, found
    assert abs(found[0]["z"] - 0.2 * 25) < 0.01 and abs(found[0]["x"] - 10) < 1 and abs(found[0]["y"] - 10) < 1
    # the old first-layers reading cannot see it, which is why this one exists
    assert SC.in_air(g)["total_mm2"] < 1.0


def test_overhangs_find_a_tube_that_starts_in_mid_air():
    beside = [_filled(0, 0, 4, 20)] * 40
    tube = [[]] * 30 + [_ring(12, 10, 1.5, 3.0)] * 10
    g = _stack(*[b + t for b, t in zip(beside, tube)])
    found = SC.overhangs(g)
    assert found and abs(found[0]["z"] - 0.2 * 31) < 0.01 and found[0]["mm2"] > 10, found


def test_overhangs_hold_a_part_one_empty_layer_over_a_sheet():
    g = _stack(_filled(0, -3, 20, 5), [], _filled(0, 0, 20, 2), _filled(0, 0, 20, 2))
    assert SC.overhangs(g) == []


def test_overhangs_leave_a_45_degree_slope_alone():
    layers = [_filled(0, 0, 10 + 0.2 * k, 6) for k in range(20)]
    assert SC.overhangs(_stack(*layers)) == []


def test_overhangs_leave_a_bridge_over_a_hollow_alone():
    floor = [_ring(10, 10, 0.2, 4.0)]
    wall = [_ring(10, 10, 3.0, 4.0)] * 23
    roof = [_ring(10, 10, 3.0, 4.0) + _filled(6.5, 6.5, 13.5, 13.5, feature="Bridge")]
    assert SC.overhangs(_stack(*(floor + wall + roof))) == []


def test_overhangs_leave_a_straight_hollow_alone():
    g = _stack(*([_ring(10, 10, 0.2, 4.0)] + [_ring(10, 10, 3.0, 4.0)] * 29))
    assert SC.overhangs(g) == []


def test_check_fails_a_slice_with_an_overhang_over_the_bar(monkeypatch):
    sliced = _no_brim_gcode()
    card, _turns = SC.placed_as_sliced(_card(), sliced)
    good = SC.check(sliced, card, overrides={"brim_type": "no_brim"}, overhang_max_mm2=2.0)
    assert good["ok"] and good["overhangs"]["ok"], good["overhangs"]
    monkeypatch.setattr(SC, "overhangs", lambda g, **k: [{"x": 1.0, "y": 2.0, "z": 5.0, "mm2": 17.0}])
    bad = SC.check(sliced, card, overrides={"brim_type": "no_brim"}, overhang_max_mm2=2.0)
    assert not bad["ok"] and not bad["overhangs"]["ok"] and bad["overhangs"]["over_bar"][0]["z"] == 5.0
    unasked = SC.check(sliced, card, overrides={"brim_type": "no_brim"})
    assert unasked["ok"] and unasked["overhangs"] is None
def _two_tools(cross: bool):
    """A white block 20 mm square, then the second nozzle starting 20 mm to its right and moving
    left along y = 10 (straight across the block) or y = -10 (below it)."""
    y = 10 if cross else -10
    g = ["M83", "; CHANGE_LAYER", "; Z_HEIGHT: 0.2", "T0"] + _filled(10, 0, 30, 20)
    g += ["G0 X50 Y30", "T1", f"G0 X50 Y{y}", f"G0 X0 Y{y}", "; FEATURE: Outer wall", f"G1 X-2 Y{y} E0.1"]
    return "\n".join(g) + "\n"


def test_cross_travel_measures_the_second_nozzle_crossing_the_first_colour():
    r = SC.cross_travel(_two_tools(cross=True))
    assert 18.0 < r[1]["over_other_mm"] < 23.0 and r[1]["travel_mm"] >= 38.0, r
    assert r[1]["worst_layers"][0][0] == 0.2


def test_cross_travel_reads_nothing_for_a_move_round_the_first_colour():
    r = SC.cross_travel(_two_tools(cross=False))
    assert r[1]["over_other_mm"] == 0.0 and r[1]["travel_mm"] >= 38.0, r


def test_cross_travel_leaves_a_move_beside_the_other_colours_wall_alone():
    """A move 0.5 mm from the edge of a white block, inside a black detail beside it, passes over
    no white line (the white line is 0.42 mm wide, so it reaches 0.21 mm past its centre), while
    one 0.1 mm from that centre does pass over it. A grid of 1 mm cells read both as crossing."""
    def g(y):
        t = ["M83", "; CHANGE_LAYER", "; Z_HEIGHT: 0.2", "; LINE_WIDTH: 0.42", "T0"] + _filled(10, 0, 30, 20)
        t += ["G0 X50 Y40", "T1", f"G0 X12 Y{y}", f"G0 X28 Y{y}", "; FEATURE: Outer wall", f"G1 X28 Y{y + 1} E0.1"]
        return "\n".join(t) + "\n"
    beside = SC.cross_travel(g(20.5))
    over = SC.cross_travel(g(20.1))
    assert beside[1]["over_other_mm"] < 0.5, beside
    assert 15.0 < over[1]["over_other_mm"] < 17.0, over


def _disc_then_a_crossing(arcs: bool):
    """A white disc of radius 10 at (20, 20) in rings, drawn as full-circle arcs or as short straight
    lines, then the second nozzle travelling straight across its middle."""
    g = ["M83", "; CHANGE_LAYER", "; Z_HEIGHT: 0.2", "; LINE_WIDTH: 0.42", "T0", "; FEATURE: Outer wall"]
    for r in np.arange(0.4, 10.01, 0.4):
        g.append(f"G0 X{20 + r:.3f} Y20.000")
        if arcs:
            g.append(f"G3 X{20 + r:.3f} Y20.000 I{-r:.3f} J0 E1.0")
        else:
            t = np.linspace(0, 2 * np.pi, max(24, int(2 * np.pi * r / 0.5)))[1:]
            g += [f"G1 X{20 + r * np.cos(a):.3f} Y{20 + r * np.sin(a):.3f} E0.02" for a in t]
    g += ["G0 X50 Y20", "T1", "G0 X50 Y20.1", "G0 X-5 Y20.1", "; FEATURE: Outer wall", "G1 X-7 Y20.1 E0.1"]
    return "\n".join(g) + "\n"


def test_cross_travel_reads_a_round_wall_drawn_as_an_arc():
    chords = SC.cross_travel(_disc_then_a_crossing(arcs=False))[1]["over_other_mm"]
    arcs = SC.cross_travel(_disc_then_a_crossing(arcs=True))[1]["over_other_mm"]
    assert 19.0 < chords < 22.0 and abs(arcs - chords) < 0.5, (arcs, chords)


def test_cross_travel_starts_the_move_after_an_arc_where_the_arc_ends():
    g = "\n".join(["M83", "; CHANGE_LAYER", "; Z_HEIGHT: 0.2", "T0", "; FEATURE: Outer wall", "G0 X60 Y60",
                   "T1", "G0 X0 Y60", "G3 X60 Y60 I30 J0 E3", "G0 X70 Y60"]) + "\n"
    assert SC.cross_travel(g)[1]["travel_mm"] == 70.0          # 60 to the arc's start and 10 after its end


#: the purge line a printer's start code draws at the edge of the plate before the first layer
PURGE = ["; FEATURE: Custom", "G1 X18.0 Y1.0 Z0.8 F18000", "G1 Z0.2", "G0 X240 E15 F4800", "G0 Y11 E0.7",
         "G0 X239.5", "G0 Y1.5 E0.7", "G0 X18 E15 F4800"]


def test_a_purge_line_before_the_first_layer_is_not_read_as_the_card():
    block = _stack(*[_filled(100, 100, 130, 112)] * 4)
    purged = block.replace("; CHANGE_LAYER", "\n".join(PURGE) + "\n; CHANGE_LAYER", 1)
    assert SC.in_air(block)["total_mm2"] == 0.0
    every = {}
    SC.toolpath(purged, every)
    assert min(every) > 0 and SC.in_air(purged)["total_mm2"] == 0.0 and not SC.overhangs(purged)


def _two_pads(gap, second_has_a_brim, object_gap=0.0):
    """Two 20 mm pads `gap` apart. The first has a 5 mm brim, the second only when asked."""
    a, b = (100, 100, 120, 120), (120 + gap, 100, 140 + gap, 120)
    g = ["; brim_width = 5", f"; brim_object_gap = {object_gap}", "M83", "; CHANGE_LAYER", "; Z_HEIGHT: 0.2"]
    for (x0, y0, x1, y1), on in ((a, True), (b, second_has_a_brim)):
        for k in np.arange(object_gap + 0.325, object_gap + 5.0, 0.45) if on else ():
            g += _square(x0 - k, y0 - k, x1 + k, y1 + k, "Brim")
    walls = [ln for x0, y0, x1, y1 in (a, b) for ln in _square(x0 + 0.2, y0 + 0.2, x1 - 0.2, y1 - 0.2, "Outer wall")]
    g += walls + ["; CHANGE_LAYER", "; Z_HEIGHT: 0.4"] + walls
    card = trimesh.util.concatenate([trimesh.creation.box(bounds=[[p[0], p[1], 0], [p[2], p[3], 0.4]]) for p in (a, b)])
    return {"gcode": "\n".join(g) + "\n", "slice_info": "", "plate_png": None}, card


def test_an_island_with_no_brim_does_not_pass_on_its_neighbours():
    for object_gap in (0.0, 1.5):
        apart = 8 + 2 * object_gap                      # the neighbour's brim ends 3 to 4.5 mm short
        sliced, card = _two_pads(apart, True, object_gap)
        assert SC.check(sliced, card, overrides={"brim_width": "5"})["ok"]
        sliced, card = _two_pads(apart, False, object_gap)
        rep = SC.check(sliced, card, overrides={"brim_width": "5"})
        assert not rep["ok"] and sorted(i["brim"] for i in rep["islands"]) == [False, True]


def test_coverage_finds_a_dropped_piece_that_is_the_tallest():
    """A plate 2 mm tall with a fin thinner than a line up to 8 mm, which the slicer leaves out."""
    def sliced(height):
        layers = [_filled(0, 0, 20, 10)] * int(round(height / 0.2))
        return {"gcode": _stack(*layers), "slice_info": "", "plate_png": None}
    plate = trimesh.creation.box(bounds=[[0, 0, 0], [20, 10, 2]])
    fin = trimesh.creation.box(bounds=[[5, 5, 1.9], [15, 5.25, 8]])
    low = SC.coverage(trimesh.boolean.union([plate, fin]), sliced(2.0), (0.0, 0.0))
    assert low and all(r["covered"] == 0.0 and r["z"] > 2.0 for r in low), low
    assert SC.coverage(plate, sliced(2.0), (0.0, 0.0)) == []


def _block_with_a_bore(infill, half=8.0, hole=3.0, layers=30, bore=10, length=20.0):
    """A block lying along x with a hole `hole` wide through the middle `bore` layers, two walls round
    every face and one sparse line every `infill` mm between them. Returns the lines, their features
    and the block's corners. The true hole is `bore` layers high."""
    every, feats = {}, {}
    for i in range(layers):
        z, s, f = round(0.2 * (i + 1), 3), [], []
        opened = (layers - bore) // 2 <= i < (layers + bore) // 2
        edges = [(half - 0.21, "Outer wall"), (half - 0.63, "Inner wall")]
        if opened:
            edges += [(hole / 2 + 0.21, "Outer wall"), (hole / 2 + 0.63, "Inner wall")]
        inner = [(y, "Sparse infill") for y in np.arange((hole / 2 + 0.84 if opened else 0.0) + infill / 2, half - 0.84, infill)]
        if i < 3 or i >= layers - 3:
            inner = [(y, "Internal solid infill") for y in np.arange(0.21, half - 0.84, 0.42)]
        for y, name in edges + inner:
            s += [(0.0, sg * y, length, sg * y) for sg in (-1, 1)]
            f += [name, name]
        every[z], feats[z] = s, f
    return every, feats, (0.0, -half, 0.0), (length, half, 0.2 * layers)


def test_lying_hole_does_not_read_the_space_between_infill_lines_as_a_hole():
    for infill in (2.0, 4.0, 5.0):
        every, feats, lo, hi = _block_with_a_bore(infill)
        h = SC.lying_hole(every, lo, hi, features=feats)
        assert h == {"open_layers": 10, "height": 2.0, "width": 3.0}, (infill, h)


def test_lying_hole_closed_by_a_line_that_crosses_its_axis():
    every, lo, hi = _lying(26, 5.2)
    z = sorted(every)[15]
    every[z] = every[z] + [(2.0, -0.6, 6.0, 2.6)]         # its middle is a millimetre off the axis
    assert SC.lying_hole(every, lo, hi)["open_layers"] == 25


def test_standing_hole_covered_by_long_lines_reads_as_closed():
    lines = [(6.2, y, 13.8, y) for y in np.arange(6.4, 13.7, 0.42)]
    assert SC.standing_hole({5.0: lines}, (6.0, 6.0, 0.0), (14.0, 14.0, 10.0), 5.0)["diameter"] == 0.0


def _ledge(absolute, reset=True):
    """A 10 mm block whose last four layers reach 14 mm out over nothing, with relative (M83) or
    absolute (M82) extrusion. Slicers reset the running total at each layer (`G92 E0`)."""
    e, g = 0.0, ["M82" if absolute else "M83"]
    for i in range(12):
        g += ["; CHANGE_LAYER", f"; Z_HEIGHT: {0.2 * (i + 1):.1f}", "; FEATURE: Outer wall"]
        if absolute and reset:
            g, e = g + ["G92 E0"], 0.0
        w = 10 if i < 8 else 24
        for y in np.arange(0.0, 10.0, 0.4):
            e += w * 0.03
            g += [f"G1 X0 Y{y:.1f} F12000", f"G1 X{w} Y{y:.1f} E{e if absolute else w * 0.03:.4f}"]
    return "\n".join(g) + "\n"


def test_absolute_extrusion_reads_the_same_as_relative():
    want = _ledge(False)
    fed = [mm for _z, mm in SC.toolpath(want)[0]]
    assert SC.overhangs(want)[0]["mm2"] > 100
    for reset in (True, False):
        got = _ledge(True, reset)
        assert SC.overhangs(got) == SC.overhangs(want) and SC.in_air(got) == SC.in_air(want)
        assert np.allclose([mm for _z, mm in SC.toolpath(got)[0]], fed, atol=0.01)
        assert SC.travels(got) == SC.travels(want)
    drawn = _disc_then_a_crossing(arcs=True)
    total, g = 0.0, []
    for ln in drawn.replace("M83", "M82").splitlines():
        code, _e, push = ln.partition(" E")
        total += float(push) if push else 0.0
        g.append(f"{code} E{total:.4f}" if push else ln)
    assert SC.cross_travel("\n".join(g) + "\n") == SC.cross_travel(drawn)


def test_gcode_with_other_layer_comments_is_refused_and_not_read_as_clean():
    other = _ledge(False).replace("; CHANGE_LAYER", ";LAYER_CHANGE").replace("; Z_HEIGHT: ", ";Z:")
    for read in (SC.toolpath, SC.in_air, SC.overhangs, SC.travels, SC.cross_travel):
        with pytest.raises(ValueError, match="CHANGE_LAYER"):
            read(other)


def test_gcode_that_lays_no_line_is_refused_and_not_read_as_clean():
    from card3d import cutout
    for text in ("", "; header\n; nothing\n", "G1 X1 Y1\nG0 X5 Y5\n",
                 "; CHANGE_LAYER\n; Z_HEIGHT: 0.2\nG1 X1 Y1\nG1 E-0.8 F1800\nG1 E0\n"):
        for read in (SC.toolpath, SC.in_air, SC.overhangs, SC.travels, cutout.layer_seconds):
            with pytest.raises(ValueError, match="lays a line"):
                read(text)


def test_empty_layers_after_a_purge_line_are_refused_and_not_read_as_clean():
    from card3d import cutout
    empty = "G1 X0 Y0\nG1 X50 E9\n; CHANGE_LAYER\n; Z_HEIGHT: 0.2\nG1 X1 Y1\nG1 E0.8 F1800\n" \
            "; CHANGE_LAYER\n; Z_HEIGHT: 0.4\nG1 X3 Y1\n"
    for read in (SC.toolpath, SC.in_air, SC.overhangs, SC.travels, SC.cross_travel, cutout.layer_seconds):
        with pytest.raises(ValueError, match="every layer of this G-code is empty"):
            read(empty)
    assert SC.toolpath(empty + "G1 X9 Y1 E.4\n")[0][-1][0] == 0.4                # one line is enough


def test_a_reset_with_no_letters_sets_the_running_total_to_zero():
    head = "M82\nG92 E0\n; CHANGE_LAYER\n; Z_HEIGHT: 0.2\n; FEATURE: Outer wall\nG1 X0 Y0\nG1 X10 Y0 E1\n"
    whole = SC.toolpath(head + "G1 X10 Y10 E2\nG1 X0 Y10 E3\n")
    assert whole[0] == [(0.2, 3.0)]
    assert SC.toolpath(head + "G92 ; all axes\nG1 X10 Y10 E1\nG1 X0 Y10 E2\n") == whole


def test_lying_hole_refuses_features_that_were_not_filled():
    every = {0.2: [(0, 0, 10, 0)]}
    with pytest.raises(ValueError, match="same toolpath call"):
        SC.lying_hole(every, (0, -2, 0), (10, 2, 1), features={})
