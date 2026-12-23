---
name: 3d-card
description: Use when turning a set of 3D parts into one printable kit card or sprue (parts gated to a flat frame, printed together, snipped free and assembled), when designing push-fit or pose-holding joints (pegs, axles, pivots, ball joints, tabs, laps) and measuring the printer's clearances with coupons, when checking that a part or card will print (first layer, overhangs, orientation), and when a kit card does not release its parts, a part breaks on the cut, or a card print fails on the plate. Python package `3d-card`, imported as `card3d`.
---

# 3d-card, from designed parts to a kit that prints and assembles

A kit card is a flat frame with the parts attached by small gates, like the sprue of a plastic model kit. The whole card prints in one job, each gate is cut with flush nippers, and the parts are assembled by hand. The frame is not decoration. It is a brim for every small part, because its long continuous walls hold the small parts to the plate. A card only works if the frame itself prints on layer 1.

This skill is the procedure that produced a working card, in order, with the mistakes that were made on the way and how each one was caught. Follow the order. Every step has a check that can fail, and a step is done only when its check passed and you read the number yourself.

## The rules that come before everything

- Never start a print without the user's explicit go-ahead for that print. A model that is still changing must not be printed, even when the card passes every check.
- Before a print, show the user four things built from the same code path, namely the card as printed (with the brim), the card alone, the parts as they come out of the card (the pieces recovered by the cut, not the input parts), and the assembled model. A card approved from one picture of the finished model failed on the plate.
- Measure, do not read pictures for contact. A render is reliable about shape and about absence (is there a hand, is the limb straight). It is unreliable about contact and overlap (do two parts touch, does a part hang over an edge). Every "they touch" reading from a render that was not measured was wrong. Render a part in world orientation when the question is where it sits, and in its own axes when the question is what it is.
- A check must be able to go red. Several checks in this work passed while the defect was present (one compared against a part the pipeline added later, one measured a bounding box that included a post meant to sit inside another part). When you add a check, break the thing once on purpose and confirm the check fails.
- When a number does not move after a change, stop editing. The changed code is not on the path that ran, or the value is overwritten later. Probe which code runs before changing anything else. This happened five times in a row with `oriented()`, which `build` never calls while `seat=True`.

## Step 1. Measure the clearances on your printer

The joint geometry in `card3d.joints` is cut from three measured numbers, all from one printer in PLA at 0.2 mm layers with a 0.4 mm nozzle.

```python
from card3d import joints
joints.CLEAR        # 0.30 mm diametral, push fits (peg, tab, lap); axles add joints.AXLE_PLAY = 0.45
joints.PIVOT_CLEAR  # 0.20 mm diametral, a pivot that turns by hand and holds a pose
joints.BALL_CLEAR   # equals PIVOT_CLEAR, per side in the ball socket cavity
```

Print the coupons before the card. They cost minutes and the card costs hours.

```bash
python -m card3d.coupons.fit_coupon     # writes fit-coupon2.stl and .step in the current folder
python -m card3d.coupons.ball_coupon    # geometry check of ball sockets at 3, 4, 5 and 6 mm
```

The fit coupon is a strip of five sockets for a 3.00 mm peg at 0.10, 0.15, 0.20, 0.25 and 0.30 mm, with one to five notches under each socket so the strip can still be read later, and five loose pegs printed lying down. Mark every coupon on the part itself. Six identical holes in a row tell you nothing an hour after the print.

How to read it. Ask the person holding it, hole by hole, how the peg went in (normally, with some pressure, with a lot of pressure, not at all), and explain first what a coupon and a socket are, because the words are not obvious to someone who has not designed one. On the reference printer the 0.30 hole took the peg normally, 0.25 needed extra pressure, 0.20 a lot of pressure, and 0.15 and 0.10 did not accept it. The answer sat at the end of the range, so a second coupon for pivots used a wider range (0.15 to 0.40 in steps of 0.05, six levers on 3.0 mm posts, 6 mm deep) and the second hole, 0.20, was the one that turned under finger pressure and held its position.

If your result differs, change the constant once and every joint refits, because each female feature is the male feature plus the clearance.

```python
joints.CLEAR = 0.35        # before building any part
joints.PIVOT_CLEAR = 0.25
```

What was learned about clearances.

- A published clearance only transfers if the assembly method matches. Print-in-place figures say a pose-holding gap of 0.20 mm welds shut, because both faces print against each other. A joint printed apart and pushed together cannot fuse, and there 0.20 holds a pose. The two problems use the same units and are different problems.
- FDM holes print undersize, because the printer pushes material into the hole. Laser cutting is the opposite (the kerf makes holes oversize), so laser clearances do not transfer.
- Elephant-foot compensation in the slicer is a fit setting, not a cosmetic one. A squashed first layer fattens a post until it no longer enters its hole.
- Strings and blobs come from moves in the air between parts. Read them before printing with `slicecheck.travels(sliced["gcode"])` (crossings and air per layer), and compare two layouts or two settings by that number. A card whose parts sit on connected runners crosses less open plate than loose parts.
- Before a kit with ball joints, pegs or axles is printed, print a fit card (`card3d.coupons.fit_card`): sockets that differ only in fit and balls that differ only in neck, so any ball tries any socket of its size and the fit and the strength are found separately, plus pegs and holes and axle tubes. The first printed kit of one figure failed on fits a board of green checks had passed. Print each joint in the direction the kit's card will print it (`socket_dir`, `ball_dir`, `peg_dir`, `hole_dir`): a fit found with sockets opening up and balls lying holds only there, because a socket opening to the side crosses the layers and a ball standing on its neck has its layer lines across the stem. Read each joint's direction on the built card first, and test every direction that appears.
- A hole lying on its side prints its height in whole layers (5.0, 5.2, 5.4 mm at 0.2 mm), and its width as drawn. When the fit you want falls between two layers, give the tube `(width, height)`: the height a layer count can print, and the width you want.
- Before printing any test that varies a size, slice it and read the sizes back from the G-code (`slicecheck.lying_hole`, `slicecheck.standing_hole`), giving `lying_hole` the `features` that `toolpath` fills when the part is thick enough to have sparse infill, then run `slicecheck.same_print` on them. An empty list means the variants really differ. A hole lying down changes height only in whole layers, so step a lying hole by the layer height, and step a standing hole by at least 0.1 mm. Tubes stepped 0.04 mm or less printed as the same hole twice, and each time the print could not answer its question.
- A part printed loose (not held by runners) needs a footing, not just area. Read `footing.footing(part)`; when it is `narrow` (a strip under 3 mm wide, long or under a part that spreads above it, like a rod on a thin flat), add `footing.ears(part)` and cut the ears off after printing. `tosprue.bed_area` alone passed a rod with 19 mm2 of first layer that peeled.
- A card printed with no brim needs something under the round sides of its parts. A part lying on its round side (a rod, a ball, a curved limb) grows past its first layer over the next millimetre with nothing under it, and those sides droop, curl and are caught by the nozzle. A full card printed this way turned its limbs into strings by layer 9, while the same parts with a 5 mm brim printed through. `footing.sheet([card, ...], parts=[...])` gives a one-layer sheet under the parts' sides, welded to the frame and runners and kept `SHEET_GAP_XY` 0.3 mm from every part's first layer, with the card emptied for `SHEET_GAP_Z` 0.2 mm above it. The sides rest on it without being welded to it, the sheet lifts off the plate with the card in one piece, and it stays on the frame when the parts are cut free. Slice it as its own body beside the card. A scrap of sheet that cannot reach the frame (inside a ring) is left out and reported in `left_out_mm2`.
- Text that is printed needs strokes of two lines. Bold 4 mm text has 0.44 to 0.51 mm strokes, one line of a 0.4 mm nozzle, and prints as wavy single lines. Make printed labels with `labels.number(text, nozzle=base3d.Nozzle(0.4))`, which grows the text to fit (about 7 mm for a 0.4 mm nozzle), and measure any text with `labels.stroke_width`.
- The slicer can fuse or drop features with no warning. Surfaces closer than the slice gap closing radius (often 0.049 mm by default) are merged into one body, so set it to 0.01 mm. With the Arachne wall generator a feature under about 25% of the nozzle (0.10 mm) is dropped, so a gate drawn too thin does not print and its part is loose. Keep at least 0.6 mm of air between parts that must stay separate.

## Step 2. Build the joints into the parts

Each joint is a template with one free dimension, `size`, and everything else is derived. `joints.TEMPLATES` lists them with their size ranges. `male` is what sticks out and is unioned into the child part, `female` is the cutter subtracted from the parent.

```python
from card3d import joints as J
at, axis = (12.0, 0.0, 6.0), (1, 0, 0)
parent = parent.difference(J.female("pivot", 3.4, axis, at))
child = child.union(J.male("pivot", 3.4, axis, at))
made = [{"type": "pivot", "size": 3.4, "axis": axis, "at": at, "child": "arm", "parent": "body"}]
```

Keep the `made` list. The card needs it to keep gates and sole cuts away from every post and socket.

Which joint to use.

- `peg` holds still. The socket is `SOCKET_DEPTH` (1.15 mm) deeper than the peg so it always bottoms out.
- `axle` spins freely, with `AXLE_PLAY` added. Check a turning part with `J.spins(size, hole_wall_mm, board_gap_mm)`, which refuses an axle under 1.6 mm, less than 0.8 mm of wall around the hole, or a part that rubs its support.
- `pivot` turns by hand and holds a pose. It is deeper than a peg (2.6 x size against 2.2 x size), because a short post in a round hole wobbles and a joint that wobbles does not hold a pose.
- `ball` gives two degrees of freedom, for parts that must be twisted in any direction. Use a pivot where one axis is enough.
- `tab` and `lap` are for flat plates of `PLATE` thickness.

What went wrong with joints and is now built in.

- `male` extends the post `BACKSET` (3.5 mm) back into its own part. A post starting exactly at the joint point floats in the gap between two parts that do not touch, and the union leaves two bodies. On a rounded limb end even 3.5 mm did not reach material, so measure that the post is buried, and pass a longer `backset` where it is not.
- A ball socket that is a closed spherical cavity cannot be assembled, because the only opening is narrower than the ball. The socket is a cup that wraps past the equator, with four slits (`BALL_SLITS`, `BALL_SLIT_W` 0.55 mm, wider than a nozzle so the slicer draws them) so the mouth springs over the ball. A solid cup with a mouth smaller than the ball splits or refuses the ball.
- The ball has to reach the rim before the rim can grip it. Below the rim the cut is a lead-in, a short chamfer out to a channel `BALL_LEAD` wider than the cavity, so a ball pushed in along its axis meets only the slit rim. A cut that narrows toward the outside passes every retention check and still keeps the ball out of a socket seated deeper than its own radius. `J.push_in(part, size, axis, at, length)` pushes the ball in and returns the largest squeeze per side and where it happened; on a sound socket it is about `J.ball_grip(size)`, near the seat.
- The grip is the input and the cup depth is derived (`J.ball_depth`, `J.ball_grip`). A fixed depth gave a 3 mm ball 0.014 mm of grip, under one layer. The least grip is `BALL_GRIP_MM` 0.12 mm or `BALL_GRIP_FRAC` of the radius.
- A printed ball is truncated at both poles (`BALL_TRUNC_DEG` 70) and never split at the equator. A first layer flares 0.15 to 0.25 mm per side, which is the whole clearance budget, and an equator split puts that flare on the band the socket grips.
- Slits can break through a thin part. Turn them with `slit_phase` (0 to pi/2), find where they reach with `J.slit_tips`, and require the part to clear `J.socket_reach(size)`, which is the slit corner's distance and larger than the radius alone (a 2.70 mm radius reaches 3.41 mm).
- Combine cutters with a real boolean union. `trimesh.util.concatenate` only appends faces, the overlapping shells leave walls inside the socket, and the result still reports watertight. Measured on one socket as 46 mm3 of phantom interference.

Check every joint before it reaches a card.

```python
from card3d import simulator as S
ok, worst_mm3, at_mm = S.insertion_sweep(child_post, parent, axis, travel=10.0)
```

A final-pose check misses a collision on the way in. `insertion_sweep` slides the child along its axis from clear to seated. Sweep the post with `backset=0`, because the buried root never passes through the hole. For ball joints, `card3d.coupons.ball_coupon.check(size)` measures five things (one sound solid with no sealed void, rim narrower than the ball, interference when the ball is withdrawn, at least 30 degrees of free tilt all round, and a push-in that meets nothing harder than the rim). Print the sizes you use and turn them by hand. A ball's neck is never under `BALL_NECK_MIN` (2.0 mm): a 3 mm ball with a 1 mm neck snapped off on a printed kit, and with a 2 mm neck it tilts only 15 degrees, so use 4 mm or more where the joint has to turn. To find the fit on a new printer, print one size in several fits: `female` and `check` take `gap`, `grip` and `wall`, and `male` takes `neck`.

## Step 3. Write the source and build the first card

`build` and `best_card` take a callable that returns `(parts, made, notes)`, with parts as named trimesh meshes in their assembled positions.

```python
from card3d import tosprue

def source():
    return parts, made, []

got, report = tosprue.best_card(
    source=source,
    rows=[["head"], ["arm_left", "body", "arm_right"], ["leg_left", "leg_right"]],
    down=["arm_left", "arm_right", "leg_left", "leg_right"],
    across=["head"],
    bed=(235.5, 256.0),
)
got["card"].export("card.stl")
```

A nested card (`nest=True`, with `nest_width` for the inside width and `plate` for a name) fits the parts by their real outlines instead of rows, and holds every part with thin straight runners from two to four sides, one gate at each runner end. A part held at one point can pivot on its gate and snap it in handling, so `weak` must be empty (it names every part with fewer than two gates): a part the runners cannot reach from two sides gets more room and the nest is laid again. Each part's number tag sits on a runner at least `NEST_TAG_OWN` (2 mm) nearer its own part than any other, and at least `NEST_TAG_APART` (3 mm) from any other tag, since a 5 beside a 2 reads as 52. When no place on a runner passes, the tag stands in the open beside its part on a stub at most `NEST_TAG_STUB` (8 mm) long. A part whose tag still finds no place also gets more room, and of the up to `NEST_TRIES` nests the best is kept, because more room round one part reshuffles the whole nest and can crowd another. Parts of one shape (`same_shape`: the same volume, area and principal moments, so four wheels made from one mesh) get the room together, since room given to one wheel only hands its crowded place to the next identical wheel. A crowded tag can still be left after the last try, and then the build names it in `notes` and in `crowded_tags`, the parts whose tag breaks the rule or that have no tag. A card is only right when `crowded_tags` and `weak` are both empty. Check `off_reading` too: a part named in `upright` that lost its reading turn in a reshuffle is named there, and a mirrored pair read as a pair only when both keep it. `build` returns the tags as `tags` ({name: [x0, y0, x1, y1]}), and `tag_clearance` measures them. Measured on moulded frames, the parts take 26 to 34 percent of the frame. A nest of rounded parts reaches about 30, rows over bars about 11.

`best_card` builds, runs the round trip, and accepts a card only when the round trip holds, the card is one body, and its first layer is at least `first_layer_min_mm2` (80% of the card's own frame, at most 2000 mm2). A part no gate holds comes back whole, so `round_trip` says `ok` only for a card that is one body. To also try the dense MaxRects layout with a routed runner, pass `anatomical=False`, otherwise both of its attempts use the reading-order layout. `export(out="card", name="card.stl", **kw)` builds once and writes the file.

What `build` does, and the numbers behind it.

1. `seated` turns each part onto one of its convex hull's faces (`REST_FACES` 60 candidates) and shaves a flat sole in `SOLE_STEPS` (0.0, 0.2, 0.3, 0.6, 0.9, 1.2, 1.5 mm) until the first layer reaches `MIN_BED` 30 mm2, never closer than `SOLE_CLEAR` 0.4 mm to a post or socket. The sole is the published practice for printed figures (flat-sided ball joints print without supports), and it costs 0.2 to 12 percent of a part's volume.
   A score sees bed area, supports and post angles, and nothing about what a face is for. A wheel scores almost the same on its tread as on its side, and the tread then gets the sole cut and stops rolling. A face laid on the plate gets a flat where an eye was. Name the faces such a part may rest on in `REST` (`{part: [outward normal, ...]}` in the frame of the parts passed in), and `seated` uses only those.
   A clip, a C-ring or any part cut from a plate prints on its flat side, with the arms that flex running along the layers. Stood on its edge, the arms are split across the layer lines and snap when the part is pushed on. The score cannot see this and can lay one of a mirrored pair flat and the other on its edge, so name them with `REST[name] = tosprue.flat_sides(mesh)`.
2. The layout places rows top to bottom so the card reads like the model and can be assembled without instructions. Parts not named go into a last row. Every part of one kind belongs in `down` or `across`, or an unlisted one keeps its angle and can set the card's width alone.
   `upright={part: "up" | "long"}` turns a part to read the way it sits on the model, and wins over `down`/`across`. "up" turns the model's up (carried through the seating turn) toward the top of the card, for compact parts such as a head. "long" stands the long axis down the card with the end nearer the model's up at the top, for limbs that hang. A part whose up points straight at the viewer is left as it lies. Standing limbs makes their row taller, so check the bed fit. Parts that go together (a hand beside its arm, a shoe beside its leg) can share a row to win the height back.
3. Runner bars `BAR_W` 3.0 mm wide run under each row, at least `BAR_CLEAR` 3.0 mm from every part. With `cross=True`, vertical runners fill the clear lanes between bars (about every `BAR_PITCH` 34 mm), each only where it clears every part by `BAR_CLEAR`. The frame is `FRAME_W` 6.0 mm wide and `FRAME_T` 2.4 mm thick (12 layers at 0.2).
4. Gates are `GATE` 1.8 mm square from the frame and end in a neck, `NECK_W` 1.0 mm wide and `NECK_H` 0.8 mm tall (four whole layers), for the last `NECK_L` 1.0 mm before the part and on into it. Printed kit cards neck their gates to about 0.8 mm at whole layers (Rego Kit Card), and a gate as thick as the part it holds is too strong and tears on removal (Nakozen). The neck is where the cutter takes it, so the mark left on the part is small. Gates are at most `GATE_MAX` 6.0 mm long, reach `GATE_BITE` 2.0 mm into the part and `GATE_ROOT` 1.6 mm into the frame, and stay at frame level (the part point must be under 3.2 mm high). Two per part, at least `sprue.MIN_GATE_SEP` 4.5 mm apart in the plane, chosen where the assembled model hides the mark best, never within half a joint's size plus 2.16 mm of a joint, and away from sections thinner than 3.9 mm along the cut.
5. Numbers are stamped on the frame on the far side of the bar, so nothing marks a part and no number can merge with a gate. They follow the reading order in `rows` (top row first, then left to right), with any part no row names after, in alphabetical order, and `build` returns them as `numbers`.
6. Everything is unioned, slivers under `SLIVER_MM3` are dropped, anything below z=0 is trimmed, the card is healed if it is not a volume, and the first layer, size and bed fit are measured on the built card, not the plan.

Sampling is seeded (`seed=11`), so the same design always gets the same gates. With random sampling two builds of one design differed, one freed every part and the next did not.

## Step 4. Read the build output

With `verbose=True` (the default for `build` and `export`), read every line. `best_card` builds quietly, so after it print `got["notes"]`, or call `build` once with the same options to see the full output.

```
  15 parts on a card 111.1 x 233.5 x 38.5 mm, 30 gates, 1 body(ies)
  first layer on the plate: 6464 mm2
  fits the bed 235.5 x 256.0: True
```

- More than one body means something is loose before any cut. Find what with `tosprue.why_stuck(got)` and the notes.
- The first layer is the card's grip on the plate. Thousands of mm2 is normal. A card resting on a gate nub had 9.5 mm2.
- The bed check is against the built card. Pass `bed=(width, depth)`, or `bed=(width, depth, height)`, or set `card3d.sprue.BED`.

The notes, prefixed with `!`, and what to do about each.

- `FIRST LAYER IS ONLY ... mm2` means the card is not on the plate and will print in the air. Find the lowest point (`got["card"].bounds[0]`) and which part or gate reaches it. Do not print.
- `trimmed material that hung below the plate` means something dipped under z=0. The trim is a safety net, and a trim can open holes, so read the next lines for a card that is not a solid.
- `THE CARD IS NOT A SOLID` means no gate can be cut. Heal or rebuild the offending part. One bad input fails the whole union.
- `card union failed (...); parts left loose` names every input that is not a volume, or says that all inputs are volumes and the union itself failed. Check each part with `is_volume` before the card.
- `seating left ... not a volume` means the turn and trim broke a part. Repair that part's mesh at its source.
- `the card came back W x H mm where the layout planned ...` means something reaches past the frame. One case was 17.8 mm longer than planned and stayed hidden until an unrelated change pushed the card off the bed.
- `runner could not reach` (dense layout only) means a part has no branch and therefore no gate.

Read the per-part seating log too, because the card total hides a starved part.

```python
for r in sorted(got["seat"], key=lambda r: r["bed_mm2"]):
    print(r["part"], r["bed_mm2"], r["sole_mm"], r["post_off_plate_deg"], r["lost_pct"])
```

Parts under about 14 mm2 are scored as starved. A part with under about 5 mm2 detaches in the first layers and the nozzle drags it across the plate. Use `tosprue.bed_area(mesh)` for this number, never `simulator.overhang_report(mesh)["bed_area"]`, which counts downward faces near the lowest point and reported 11 mm2 for a part whose real first layer was 0.27 mm2. Posts should lie within about 20 degrees of the plate, because PLA is weak between layers and a post standing in Z shears along them at roughly half its strength.

## Step 5. Read the round trip

```python
report = tosprue.round_trip(got)
```

```
  snipped 30 gates -> 15 parts came off
  matched 15/15
  ROUND TRIP HOLDS
```

The round trip cuts every gate the way flush nippers do (a round cutter of radius 0.85 x GATE, overshooting `OVERSHOOT` 1.6 mm into the frame and stopping at the part's own surface), splits the card, drops crumbs under a quarter of the smallest part's volume, and matches pieces to parts by a global assignment on volume and size. A piece may differ from its part by `VOL_TOL` 0.18 of volume (0.35 under `SMALL_VOL_MM3` 60 mm3, where the gate stub is a large share) and by `BBOX_TOL` 4.0 mm in size.

- `missing X` means X never separated from the frame or from another part. Run `tosprue.why_stuck(got, names=["X"])`, which reports whether X touches the frame, touches another part, how many gates it owns, and whether another part's gate lands on it.
- `wrong (X, volume, size error)` means a piece was recovered but does not match. A large size error with the right volume is a whisker (a gate that was too long, or square gate corners that survived the cut). A small volume is a part the cut broke.
- `ignored N crumb(s)` is normal cutting debris. Debris is filtered because one crumb once took a slot in the assignment and pushed a real part onto the wrong name.

## Step 6. Diagnose a card that does not release its parts

| Symptom | Cause found | How it was caught | Fix |
|---|---|---|---|
| Part missing, touches the frame | A bar 2.0 mm behind the row left 0.5 mm to a part, within one printed layer | `why_stuck` says touches the frame | Bars keep `BAR_CLEAR` 3.0 mm, rows never reach the side rails |
| Small part destroyed on the cut | Two gates 1.67 mm apart on a 7 mm wheel acted as one wide gate | Recovered volume far under the part's | `MIN_GATE_SEP` 4.5 mm, measured in the plane and not in 3D |
| Post cut away with the gate | A 2.8 mm post against a 3.06 mm cutter, the gate landed on the post | Part came back as a 77 mm3 stub of 458 | List every joint in `made` so gates keep clear of it |
| Thin part cut in half | The cutter went 3.6 mm into a 6.94 mm wheel through its thinnest ring | Two pieces where one was expected | Flush cut that stops at the part surface, thickness rule on gate points |
| Piece 10 mm too long | Gate grew to 10.7 mm while chasing thick material | Right volume, wrong length, matched to the wrong name | `GATE_MAX` 6.0 mm. A wider cutter did not help and cut thin parts again |
| Part held by a hairline web | Cutters concatenated rather than unioned, so overlaps cut nothing | Gate showed as 94 percent removed, which is not severed | Union the cutters, one at a time as fallback |
| Part held by gate corners | Cutter radius 1.296 mm against a gate half diagonal of 1.273 mm | Round trip stuck one part short | Radius 0.85 x GATE, 1.53 mm |
| Part held by its number | Stamp centred on the bar merged with a gate | Stuck part with all its gates cut | Stamps on the far side of the bar, sunk 0.4 mm into it |
| Two parts fused | Nesting by a low slice of the outline let a part sit 810 mm3 inside another | `why_stuck` says touches the other part | Nest by the whole shadow (`footprint`), aim gates by outline |
| Nest wastes room round some parts | The exact merge of a fine mesh's triangles failed (GEOS topology error, or broken pieces) and `footprint` fell back to the bounding box, up to three times the real shadow | Draw `footprint` against the part from above | `footprint` merges the triangles on a 0.001 mm grid |
| A number sends the reader to the wrong part | A tag scored only by its distance to its own part sat between two parts, or nearer another one | `got["crowded_tags"]`, or `tag_clearance(got["tags"], got["parts"])` | A tag must sit `NEST_TAG_OWN` nearer its own part than any other, and a part whose tag cannot gets more room in the nest, together with every part of the same shape |
| Card in several bodies | Boxes that only touch (bar end on a rail, L-shaped runner elbows) union as separate bodies | Body count above 1 before any cut | Overlap every joining box by its width |
| Parts left on the frame after orienting | Unknown, seen only with `orient=True` | Two parts missing, every other check clean | Off by default. `best_card` tries options and keeps the passing one |
| Wheels and discs will not release | The nearest point to the frame is a tangent on a curve, the worst place for a gate | Round trip fell from 15/15 to 14/19 when wheels were added | The flat sole gives the part a face near the frame, and the flush cut stops at its surface |

The general pattern behind most of these was a correct idea with no room in it (5 microns of gate below the plate, 23 microns of cutter margin, 0.1 mm of post against its socket, a 7.8 mm3 crumb). When a check fails by a hair, look for the missing margin before a new theory.

## Step 7. Layout size and the bed

- The card is as tall as its tallest part. Pass `bed=(width, depth, height)` and `fits_bed` checks the height too.
- Margins must not be counted twice. When both the packer and the layout added a full gap, a card was 84 percent empty (412 cm2 of bed for 67 cm2 of parts). The layout margin is now `GAP` 2.0 mm on top of `sprue.GAP` 7.0 mm only in the dense layout.
- Do not turn each part to its narrowest angle to save width. A narrower part is a taller one, the rows grow, and one card went from 235.6 mm to 265.4 mm long (off a 256 mm bed) with no gain in width. Use `down` and `across` instead.
- If the reading-order card does not fit, wrap a row by listing fewer parts in it, or try `anatomical=False` for the dense layout.

## Step 8. Slice, then verify the slice before printing

- `card3d.slicecheck` does the checks below on the G-code 3MF the slicer writes. `read_3mf` reads it, `placed_as_sliced` finds where the slicer put the card (it may move it and turn it a quarter to fit the plate, and a card lined up by a move alone lies across its own toolpath), `parts_as_sliced` puts each part there too and `part_at(placed, x, y)` names the part at a spot on the plate (use it to read a camera picture of the finished print before calling a part failed), `check(sliced, card, overrides=..., bed_type=...)` reports the settings that landed, the plate, the filament per layer and each island's first-layer lines and brim (pass `brim_type` `no_brim` in the overrides for a card printed with no brim, and then an island needs only its first-layer lines and `brim_lines` must be 0), and `coverage` lists the pieces whose walls the slicer drew less than 60%. `in_air(gcode)` reads how much of the first 12 layers prints with nothing under it (bridges left out), with the largest patches and where they are; `check` always reports it as `in_air`, and fails the slice above `air_max_mm2` when you pass it. On a full card that failed it read 343 mm2, against 107 mm2 on the same parts printed with a brim. `overhangs(gcode)` reads every layer against the two layers under it and lists each patch printed over air with its height, which is what finds a ledge inside a bore or a tube that starts in mid air; `check` fails the slice when any patch is larger than `overhang_max_mm2`. Read `lined_up` first. When it is false, no other number in the report means anything. For a card in two colours, write the white card and the black details as parts of one object with `card3d.threemf.write` and slice that file. A part can also be a modifier (`{"kind": "modifier", "settings": {"sparse_infill_density": "100%"}}` prints a region solid, round a socket whose slits would sit on loose infill) or a support enforcer or blocker. Pack the parts with the second colour along one edge with `build(nest_near=[...])` and put the prime tower on that side, then read `cross_travel` (or pass `cross_max_mm` to `check`): it measures how far each nozzle travels over the other colour's parts, which is where drops of the second colour land. On a two-nozzle printer, check each filament's nozzle with `nozzles_used(sliced["gcode"])`, never with the `filament_map` setting, which can say one map while the moves use another.
- Slice for the plate that is actually on the printer. A job sliced for a smooth cool plate on a textured plate was refused as an incompatible plate, and the bed temperature differs (about 35 against 55 degrees C for PLA).
- Use a brim of about 5 mm, outer only, and confirm in the G-code that it rings every island. The first time it ringed one island, and that was the clue that only one island touched layer 1.
- Dump extruded length per layer from the G-code. With a brim, layer 1 should be the largest layer of the card. A card printed with no brim can be wider above its first layer, so there `check` reports the largest layer and leaves the reading to you. In the failed print layers 1 to 3 laid down 13, 2.1 and 2.1 mm of filament and layer 4 laid down 894 mm, so the whole card started in the air.
- Confirm every setting you passed actually landed in the G-code. A slicer API silently dropped unknown override keys.
- Print with no supports. Supports scar mating faces and change a fit by about `simulator.SCAR` 0.15 mm, and the frame already holds the parts.

## Step 9. The first physical print

1. Get the user's go-ahead for this exact file.
2. Look at a current camera picture of the plate before starting or clearing anything. Marking a plate clear lets a queued job start, and a job started on an occupied plate prints onto the last object. Queue jobs with manual start so nothing begins on its own.
3. Clean the plate (dish soap and water, then isopropyl alcohol, handle it by the edges). Finger oil is the most common reason PLA does not stick.
4. Watch the first ten layers. A failure caught there costs minutes instead of hours.
5. If it fails, stop the job and look at the photo before forming a theory. In the failed card only the pieces with a large footprint (the frame rails) were still stuck and every small part was in the nest, which pointed at layer 1 and not at the parts.
6. When it finishes, remove the card, cut each gate with flush nippers with the flat face against the part, and never twist a part free. Trim the remaining nub with a blade, not the nippers, which concentrate force and crack small parts.
7. Assemble and record each joint by name as fits and turns, too tight, or too loose. Compare against the coupon result and change `CLEAR` or `PIVOT_CLEAR` only from printed evidence.

## Diagnosing a failed print

| Symptom | Likely cause | Check | Fix |
|---|---|---|---|
| Nest of filament, frame still on the plate, small parts loose | The card started above layer 1 | Per-layer extrusion in the G-code, `got["first_layer_mm2"]` | Find what hangs below z=0, rebuild, confirm the first layer note is gone |
| Single small parts detach and are dragged | Part first layer under about 5 to 14 mm2 | The `seat` log, `bed_area` per part | More sole, a different resting face, a brim |
| Round parts turn to strings in the first few millimetres, no brim | Their sides grow past the first layer with nothing under them | `slicecheck.in_air` and its `where` | `footing.sheet`, or a brim |
| Loose loops inside a bore or under a tube, higher up the part | A ledge or a start in mid air, which `in_air` cannot see | `slicecheck.overhangs` and each patch's `z` | rest the part on another face, or prop it from the plate with `footing.props` |
| Dark dots along the edges of a white card printed in two colours | The second nozzle travels over white parts to reach details spread over the card | `slicecheck.cross_travel` | `build(nest_near=...)` with the prime tower on that side |
| Print stops in the first layer with no hardware error | The printer's first-layer inspection judged the layer bad | Printer state and error code | Clean the plate, level the bed, then retry |
| Peg will not enter its socket | Elephant foot, support scar, or a clearance from another printer | Coupon result, `insertion_sweep` with `strip_supports` | Elephant-foot compensation, no supports on mating faces, measured clearance |
| Pivot flops under the model's weight | Clearance too large for a pose-holding joint | Pivot coupon | Smaller `PIVOT_CLEAR` |
| Two parts printed as one | Slicer gap closing radius larger than the gap | The parts in the sliced preview | Set it to 0.01 mm, keep 0.6 mm of air |
| A gate missing from the print | Feature under the slicer's minimum size | Sliced preview at the gate | Keep `GATE` at or above two line widths |

## Other tools in the package

- Flat kit cards of uniform thickness. `sprue.make_card(parts, thickness, inner_w=195.0)` returns a build123d part, the card size, the placement and the gates. Export it with build123d's `export_stl`, load it as a trimesh, and check it with `roundtrip.check(parts, card_mesh, gates, plate)`. A flat gate is `sprue.GATE_W` 1.6 mm (four extrusion widths) and the round trip cuts `roundtrip.GATE_CUT` 2.2 mm.
- Orientation and overhangs. `simulator.best_orientation(mesh, peg_axes)` scores bed contact first, then support, then peg angle. `simulator.overhang_report` flags faces past `OVERHANG_DEG` 45 that need support. `simulator.strip_supports` models a scarred surface standing proud by 0.15 mm.
- Will the assembled model stand. With the `sim` extra, `simulator.convex_pieces(mesh, name, out_dir)` decomposes the assembled model and `simulator.stand_test(pieces, out_dir, nudge=(0.05, 0, 0))` drops it in MuJoCo and reports `standing` (up axis within 25 degrees) and `tilt_deg`. A single convex hull stands on anything, which is why the model is decomposed. If it topples, build with `with_base=True` and a `base_for(parts)` callable returning the base mesh and a spec with `size_mm`, `tip_deg` and `com_mm`.
- Numbers for pictures. `labels.beside`, `labels.reading_order` and `labels.spread` number parts in two views so the same part can be found in both. They are scene meshes and are never added to the printed card. When the card is built by `build`, number the pictures with its `numbers`, not with `reading_order`. The card stamps its own numbers, and a picture numbered another way gives one part two numbers in the same view.

## Before you call a card done

- `got["bodies"] == 1`, `report["ok"]`, `got["first_layer_mm2"] >= got["first_layer_min_mm2"]`, `got["fits_bed"]`, and no `!` note left unexplained.
- Every part in the seating log has a real first layer and its posts near the plate.
- Every joint passed `insertion_sweep`, and the clearances come from coupons printed on this printer.
- The four views (as printed, card, recovered parts, assembled) were rebuilt from the current code and looked at, from several sides, after the last change.
- The user said to print this file.
