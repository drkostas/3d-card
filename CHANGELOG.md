# Changelog

## 0.22.0

- **`threemf.write` refuses parts of different filaments that fill the same space.** A slicer prints one colour where two parts overlap and says nothing, so an inlay whose room was filled again (by joining the whole part back onto the card after the cut, say) comes out the wrong colour. `threemf.overlaps(parts)` lists each pair of printed parts with different filaments sharing more than `OVERLAP_MM3` (0.05 mm3), and `write` refuses such a file, naming the pairs, unless `allow_overlap=True`. Parts that only touch, parts of one filament and modifiers are left alone. On a card with four filled inlays it named all four (22.1 mm3 each) in about 2 s, and passed the card once their rooms were cut.
- **`slicecheck.cross_travel` measures against strips as wide as the printed lines.** It counted a move as over the other colour when it passed a 1 mm grid cell that a line's centre touched, so one slice read 3.4, 2.7 or 1.8 m depending on the cell size, and a move inside a detail beside the other colour's wall read as crossing it. Each line is now a strip as wide as the G-code's `; LINE_WIDTH:`, and a move counts only the length it spends over the other colour. That slice reads 2.43 m. `cell` is accepted and ignored.
- **`nest_outlines(near=...)` gathers the group as one block in the card's lower left corner.** Each near part took the leftmost free place, so a large group made a strip up the whole left edge and the second nozzle crossed it on every layer. Each now takes the place whose middle is nearest the corner.
- **Fix: a prop stops one whole layer under where its part first prints.** `footing.props` took an underside's height from its band, and on a card, which is one mesh, the lowest face in a band can belong to another part. It also stopped the column at `z - gap_z`, though a slicer cuts each layer at its middle height, so an underside in the upper half of a layer first prints a layer later. A tube at 6.30 mm got a column cut for 6.22 mm and printed over two empty layers, which `slicecheck.overhangs` reported as 26 mm2 in the air. Each underside now takes its own lowest face, and the column stops on a layer boundary, `gap_z` in whole layers below the first layer the part prints in.

## 0.21.1

- **Fix: `footing.props` leaves a roof alone, and props only what can stand.** On a card whose wheels lie with their bore open to the plate, the roof inside each bore could be reached from below and got a column, which would have filled the bore for good. An underside whose edge sits on material just below it for `PROP_BRIDGED` (70%) of its length is held at its edge, so the slicer lays it as a bridge; it gets no prop and is reported as `bridged`. Each separate underside is judged on its own, since a roof in one part and a ledge beside another can share a height. A column narrower than `PROP_MIN_LINES` (two lines of the nozzle) or taller than `PROP_MAX_SLENDER` (8) times its narrowest width is left out (`too_slender`), and so is one that is not a closed solid. On that card the props went from 15 columns (four inside wheel bores, two slivers 0.6 to 1.2 mm wide, four that were not closed solids) to the two under the tubes that started in mid air.

## 0.21.0

- **The fit card prints each piece in the direction a kit's card will print it.** A fit holds only in the direction it was found in. A socket opening up has its rim inside one layer, drawn to about 0.01 mm. A socket opening to the side crosses the layers, which step by a whole layer height (0.2 mm, about three times a 0.07 mm rim grip). A ball standing on its neck has its layer lines across the stem, the weakest way to print a stem. On one full card only 3 of 12 joints printed the way the fit card had printed them, and the others came out loose or broke. `FitCardSpec` takes `socket_dir` ("up" or "side"), `ball_dir` ("lying" or "standing"), `peg_dir` ("standing" or "lying") and `hole_dir` ("up" or "side"), each defaulting to the direction it printed in before. A side socket uses a square block, so it rests on a flat face. A standing ball sits on an upright stub with a disc under it. A lying peg comes out of the side of a low block on a flat sole. Each piece's info says its direction, and an unknown direction is refused.

## 0.20.0

- **`threemf.write` takes modifier and support shapes.** A part can carry a fourth item, `{"kind": ..., "settings": {...}}`. A "modifier" changes slicer settings inside its shape, so `{"sparse_infill_density": "100%"}` prints a region solid (a socket whose slits would otherwise sit on loose infill, say). "support_enforcer" and "support_blocker" are written as well, though a slicer builds support in an enforcer only when support is on for the whole object. Only parts of kind "part" print and decide where the object sits on the plate. Sliced in a block with a 100% modifier sphere, the layer through the sphere's middle printed solid infill inside it and sparse infill outside it.
- **`footing.props` holds up a part that starts in mid air.** A tube on the side of a part lying down, or a ledge sticking out, lays its first layer over nothing and sags into loose loops. `props(meshes)` finds each flat underside more than `PROP_ABOVE` (2 mm) over the plate that has open air below it, and returns a column shaped like it, from the plate to one empty layer short of it, kept `PROP_GAP_XY` from every other body, so the part prints on it the way it prints on a support and the column breaks away. An underside nothing can reach from the plate (a ceiling inside a hollow) gets no column and is reported with `held_mm2` 0, so it is not left in the air silently.
- **`nest_outlines(near=...)` and `build(nest_near=...)` gather parts along the card's left edge.** The named parts are placed first, each at the leftmost place and then the lowest, and the rest fill round them. On a card in two colours this keeps the parts with a second colour beside that nozzle's prime tower, so the nozzle does not cross the card, and parts in the first colour, to reach them.
- **`slicecheck.cross_travel` measures each nozzle's travel over the other colour.** A nozzle moving over parts printed in another filament can leave drops of its colour on them. `cross_travel(gcode)` reads every move that lays no line, by the filament active at the time, and returns how far each filament's nozzle travelled and how much of that passed over another filament's lines on the same or the layer below, with the worst layers. `check` reports it as `cross_travel` and fails a slice above `cross_max_mm` when it is given.

## 0.19.0

- **Fix: `footing.sheet` works with manifold3d 4.** manifold3d 4.0.0 removed `FillRule`, and the sheet asked for the even-odd rule by name, so every sheet failed with an ImportError. Each outline is now turned counter-clockwise and each hole clockwise before the cross-section is made, which the positive rule (the only one in 4, and the default in 3) fills the same way. Checked on 3.5.3 and 4.0.0: a 10 mm square with a 4 mm hole extrudes to the same closed 168 mm3 on both.
- **`slicecheck.overhangs` reads every layer for lines printed over air.** `in_air` reads the first 12 layers for a card's footing, and it counts a line as held when any lower layer printed near it at any height. So a ledge over a hollow passed, because the hollow's floor was printed earlier, and a ledge above layer 12 was never read. `overhangs(gcode)` compares each layer only with the two layers right under it, over every layer, and returns each patch of at least 1 mm2 with its place and height, largest first. Two layers is the default, so a part one empty layer over a `footing.sheet` still counts as held. Bridges are left out, as in `in_air`. On a two-colour card it found the ledge inside four wheels at 4.0 mm (about 17 mm2 each) and two tubes that started 6.6 mm up with nothing under them (about 26 mm2 each), all of which printed loose loops, while `in_air` read nothing there. `check` reports it as `overhangs` when `overhang_max_mm2` is given, and fails the slice when any one patch is larger.

## 0.18.0

- **`footing.sheet` gives a card printed with no brim a sheet to rest on.** A part lying on its round side (a rod, a ball, a curved limb) stands on a narrow first layer, and over the next millimetre its sides grow past it with nothing underneath. Without a brim those sides droop and curl, the nozzle catches them, and the part is torn off the plate. A brim holds them but is welded to every part. `sheet([card, ...], parts=[...])` returns a one-layer sheet under the parts' sides and gates, welded to the frame and runners, kept `SHEET_GAP_XY` (0.3 mm) from each part's first layer, and the card's meshes with one empty layer (`SHEET_GAP_Z`, 0.2 mm) above the sheet. The sides rest on the sheet the way a part rests on a support, so it is not welded to them. It lifts off the plate with the card and stays on the frame when the parts are cut free. A piece of sheet that cannot reach the frame, inside a ring for example, would stay on the plate, so it is left out and its area reported. Without `parts`, everything on the plate is kept clear of and the largest piece is kept.
- **`slicecheck.in_air` reads what the first layers print with nothing under them.** Each line of the first 12 layers is laid on a grid, and a line counts as in the air when no line of a lower layer lies within one line width of it. Bridges are left out of the count. It returns the area per layer, the total and the largest patches with their place on the plate. `check` reports it as `in_air` and fails a slice above `air_max_mm2` when it is given. On a full card whose limbs turned to strings it read 343 mm2, against 107 mm2 for the same parts with a brim.
- `toolpath` takes a `features` dict, filled with each segment's feature in the same order as `every`.

## 0.17.2

- **Fix: `card3d.__version__` names the installed release.** It was written by hand beside the version in pyproject.toml, and in 0.17.1 it still said 0.17.0, so `3d-card --version` named the wrong release. `__version__` now reads the version from the installed package's metadata with `importlib.metadata`, so pyproject.toml is the only place the version is written. A source tree that was never installed reads `0+unknown`. An editable install keeps the version it had when it was installed, so run `pip install -e .` again after changing the version. A new test checks that `__version__` matches pyproject.toml.

## 0.17.1

- **A nested card builds faster, and the card is the same.** A nested build asked for the outline of each part again in every nest try and in every tag pass, and each outline merges thousands of triangles. `footprint` now keeps each outline under a fingerprint of the mesh's vertices, faces and face normals, and gives it back when the same mesh asks again. Only an exact match is reused, so a part moved, turned or edited gets a fresh outline, and the placements, gates, tags and notes are the ones the build gave before. On a nested card of 19 parts, `best_card` took 179 s where it took 388 s and returned the same card, byte for byte. On a 15-part test kit the build projected 69 outlines where it projected 465. `OUTLINE_CACHE` sets how many outlines are kept (0 keeps none) and `clear_outline_cache()` forgets them.

## 0.17.0

- **Fix: a nested card no longer leaves a part's number beside an identical part when more room would cure it.** When a part's tag found no place nearer it than any other part, the nest was laid again with more room round that part alone. With identical parts (four wheels from one mesh) the nest lays them out alike, so the next try put another wheel in the same crowded place, the tries ran out one wheel at a time, and a wheel's number could end up nearer another wheel than its own. Parts of one shape now get the room together. On a small test kit of six identical wheels the nest settles in 3 tries where it needed 6.
- `build` returns `crowded_tags`, the parts whose number tag is less than `NEST_TAG_OWN` nearer its own part than any other, or that got no tag. It is measured on the same boxes as `tags`, so it always agrees with `tag_clearance` on the result. A crowded tag can still be left after `NEST_TRIES` nests, and then it is named here and in `notes`.
- `same_shape(parts)` groups the parts that are the same shape, by volume, surface area and principal moments of inertia, which do not change when a part is moved or turned.
- `crowded_tags(tags, placed, numbers=None)` gives the parts whose tag breaks the rule, for any card's `tags` and `parts`.

## 0.16.0

- **`slicecheck.check` passes a card printed with no brim.** It asked every island for a brim ring and the first layer to be the largest layer, which holds only when a brim is printed. With `brim_type` `no_brim` in the overrides, or a brim width of 0, an island needs only its first-layer lines, the largest-layer reading is reported but does not decide `ok`, and any brim line in the G-code fails the check. The report has two new keys, `brim_wanted` and `brim_lines` (the number of brim lines on the first layer). With a brim wanted the check is as before.
- **Fix: a card sliced with a prime tower lines up with its slice again.** The slicer travels to the prime tower and pushes the retracted filament back with no move before it writes the tower's feature tag, so that push carried the card's feature. `toolpath` read it as a dot of the card beside the tower, the card's outline on layer 1 came out wider than the card, no quarter turn matched it, and `lined_up` was false. A push with no move now counts as neither a line nor filament. The filament per layer drops by those pushes too, so `first_layer_mm` and `per_layer_mm` read a little lower than before on any slice with retractions.

## 0.15.2

- **Fix: `footing.ears` puts each ear at the first layer's own end.** It centred the ears on the centre line of the first layer's bounding rectangle, so on a curved part (an arm lying on its side) an ear could land beside the part and hold nothing. Each ear now sits beyond the farthest point of the first layer along its long axis, reaching `EAR_OVERLAP` under it.

## 0.15.1

- **Fix: the prime tower is not read as part of the card.** `slicecheck.toolpath` leaves out the extrusion of the `Prime tower` and `Wipe tower` features. On a slice in two colours the tower pulled `placed_as_sliced` off the card, and each colour change purges into it, so a layer with a change read as the largest and `first_layer_is_largest` failed.

## 0.15.0

- `threemf.write(path, [(mesh, filament, name), ...], nozzles=[1, 2])` writes one object whose parts each print with their own filament, for a card in two colours (a white card with black details inlaid flush). The plate's manual filament map says which nozzle each filament uses, and a plain plate thumbnail is included. `threemf.filaments(path)` reads both back. The file names no slicer as its author, because a 3MF that does is read as that slicer's project and needs a full settings file.

## 0.14.0

- `slicecheck.nozzles_used(gcode)` reads which nozzle prints each filament from the G-code's own `M620.17` lines, as `{filament: extruder}` counted from 1. On a two-nozzle printer a slicer can write the `filament_map` you asked for into the file and still slice with another map, so the setting is not proof of where a filament prints.

## 0.13.0

- A fit card's tube bore can be `(width, height)` in mm as well as one diameter. A lying hole's height prints only in whole layers, while its width does not, so `(5.1, 5.2)` gives a hole that 0.2 mm layers can print and that is still 5.1 mm across. `fit_card.bore_size` reads either form.

## 0.12.0

- `slicecheck.lying_hole(every, lo, hi)` and `slicecheck.standing_hole(every, lo, hi, z)` read a hole as the G-code prints it, from the layers `toolpath(gcode, every=...)` collects. A lying hole gives its open layers, height and width, and a standing hole gives its diameter.
- `slicecheck.same_print(readings, step=0.1)` names the pairs of test variants that are closer than `step` mm in every printed size. On a real slice, tubes modelled 0.04 mm apart came back as one height and widths within 0.09 mm for three of the four bores, and tubes stepped one whole layer came back with no pair.

## 0.11.0

- `fit_card.layout(..., max_width=240.0)` wraps a row wider than `max_width` mm onto the next line, so a fit card with many tubes or sockets still fits the plate. Ten axle tubes in one row made a card 269 mm wide.

## 0.10.0

- **Fix: a ball socket is cut with the gap it is given.** `joints.female` set `gap` to the general running clearance `CLEAR` (0.30 mm) before its ball branch, so every ball cavity was the ball plus 0.30 mm whatever `gap` was passed, and the documented default `BALL_CLEAR` (0.20 mm) never applied. The rim grip was computed with the same 0.30 mm, so rims came out as asked. Default ball sockets are now 0.10 mm closer round the ball than before, and fit cards that vary the cavity now vary it. A peg, axle or pivot given a `gap` now uses it too.
- `fit_card` sockets can carry friction ridges: a third number in a fit, `(gap, grip, ridge)`, adds `RIDGES` (4) ridges `RIDGE_W` (0.8 mm) wide standing `ridge` mm in from the cavity wall, midway between the slits and up to `RIDGE_TOP` of the radius above the ball's centre. A ridge taller than the gap rubs the ball, for a joint that should hold a pose in a clean print. `fit_card.ridges(...)` builds them.
- `footing.ears` makes ears that come off: one layer (`EAR_H` 0.2 mm, was 0.4) reaching only `EAR_OVERLAP` (1.5 mm) under each tip, the rest of the disc beyond the part. Two-layer ears wholly under the ends of a printed axle could not be removed by hand.

## 0.9.0

- `card3d.footing` judges whether a loose part stays on the plate by the shape of its first layer, not only its area. `footing(mesh)` gives the first layer's area, its widest solid spot (`width_mm`, the diameter of the largest circle inside it), its length, and how much the part grows in the first millimetre up (`growth`), and calls it `narrow` when the widest spot is under `FOOT_MIN_W` (3 mm) and it is either more than `FOOT_MAX_ASPECT` (4) times as long or under a part that grows past `FOOT_MAX_GROWTH` (2) times. A printed snap axle laid on its flat had 19.3 mm2 of first layer, above the area where parts are starved, as one strip under 2 mm wide and 16 mm long under a body nearly three times as wide a millimetre up, and it came loose and was dragged. `ears(mesh)` adds a thin disc (`EAR_D` 7 mm, `EAR_H` 0.4 mm) under each end of the first layer's long axis, the mouse ears that are cut off after printing, and leaves the part above them unchanged; with them the same axle printed and stayed down.

## 0.8.0

- `FitCardSpec(grip_mm=True)` reads the second number of each fit as the rim's grip in mm per side, the same for every ball size, and `fit_card.grip_of(spec, size, letter)` gives it either way. On a printed fit card the fit followed the rim's grip in mm and not the ball size: sockets with 0.07 mm of grip took their ball at 4, 5 and 6 mm, and from 0.088 mm none went in easily, while the default grip, a share of `joints.ball_grip`, grows with the ball.
- `fit_card.layout` puts any piece a project adds to the card (an axle to try in the tubes, say) in a last row, where before it was left off the card.

## 0.7.0

- `card3d.coupons.fit_card` builds one print that finds a kit's fits by hand before the kit is printed. For each ball size it prints sockets that differ only in fit (letters A, B, C: gap in the cavity and share of the rim grip) and balls that differ only in neck thickness (numbers 1, 2, 3), and any ball goes into any socket of its size, so fit and strength are read apart. Beside them it prints pegs of several heights with holes of several clearances, and short tubes of several bores for an axle. `FitCardSpec` holds every size, `build` gives the pieces named by what they vary, `layout` lays them as a table, and `checks` measures each socket with its thinnest and thickest neck (goes in past only the rim, holds when pulled, turns 30 degrees all round). Labels are sized for the nozzle (`labels.number(..., nozzle=)`), and every piece is one watertight solid.

## 0.6.0

- `slicecheck.travels(gcode, line_w=0.42)` reads how much the nozzle moves without printing, layer by layer: the pull-backs of the filament (`retracts`), the moves that print nothing (`travels`, `travel_mm`), the part of them over no line printed in that layer (`air_mm`), and the moves with more than `AIR_MIN_MM` (1 mm) of air (`crossings`), with totals and the worst layer. Each crossing is a chance for a string or a blob on a plate of many parts, so two slices can be compared by number before either prints. The layer's lines are laid on a grid of cells a third of a line wide and each move is read at points every `AIR_STEP_MM` (0.2 mm), which stays within a few percent of cutting each move against the merged lines and runs about 25 times faster (a 186-layer kit card in about 8 s). A 39-piece test card read 2501 pull-backs and 1908 crossings, and the strings on its print sat between the pieces.

## 0.5.0

- A label that is printed follows the nozzle. `labels.number(text, height, depth, nozzle=Nozzle(...))` makes the text tall enough that its thinnest stroke is two of the nozzle's lines (`fit_height`), and at least two layers deep. `labels.stroke_width(text, height)` measures the thinnest stroke, as the widest brush whose opening keeps all but 2% of the text's area. Bold 4 mm text has strokes of 0.44 to 0.51 mm, one line of a 0.4 mm nozzle, so it prints as single wavy lines; at the nozzle it needs about 7 mm. `Nozzle` is 3d-base's, which 3d-card now needs at 0.5.0 or later.
- `BALL_NECK_MIN` says why it stays 2.0 mm with any nozzle. It is a floor for strength in PLA, and tied to the nozzle's lines a 0.2 mm nozzle would give the 1 mm neck that snapped.

## 0.4.1

- `slicecheck.check` compares an override given as a list (one value per extruder or filament, such as `nozzle_volume_type` on a dual-nozzle printer) with the comma-joined value the slicer writes. It compared the list's text and failed every such setting.

## 0.4.0

- A ball's neck is never thinner than `BALL_NECK_MIN` (2.0 mm, five lines of a 0.4 mm nozzle). As a fraction of the ball alone (`BALL_NECK`, 0.34), a 3 mm ball had a 1.02 mm neck, and on a printed kit those balls snapped off at the neck as they were pushed into their sockets. `ball_neck(size)` gives the diameter. A small ball now tilts less before its neck meets the rim, and `ball_coupon` reports it (a 3 mm ball turns 15 degrees, 4 to 6 mm balls 30).
- `female("ball", ...)` and `ball_depth` take `gap` (per side, in the cavity), `grip` (per side, at the rim) and `wall`, `male` takes `neck`, and `socket_reach` takes `gap` and `wall`. `ball_coupon.socket_block` and `ball_coupon.check` pass the same values, so a coupon can print and check one ball size in several fits.

## 0.3.0

- `card3d.slicecheck.parts_as_sliced(parts, card, sliced)` places each part of a card where the slicer printed it, and `part_at(placed, x, y)` names the part nearest a spot on the plate with its distance in mm (0 over the part). Together they tell which part a spot on a camera picture of a finished print is. `plate_transform(card, sliced)` gives the turn and move as one matrix, and `placed_as_sliced` now uses it.

## 0.2.0

- A gate ends in a neck where it meets the part, `NECK_W` 1.0 mm wide and `NECK_H` 0.8 mm tall (four whole layers of 0.2 mm), for the last `NECK_L` 1.0 mm, after the bar of `GATE` 1.8 mm square from the frame. It was the full 1.8 mm square into the part, which printed kit cards avoid (Rego Kit Card necks its gates to about 0.8 mm at whole layers, and a gate as thick as the part tears on removal). The cutter takes the gate at the neck, so the mark on the part is small. `_gate_solid(p0, p1)` builds one.
- `card3d.slicecheck` reads a sliced plate back and checks it against the card, for the settings that landed (`settings_in`), the plate, the filament per layer, each first-layer island's lines and brim (`check`), the walls of every few layers (`coverage`), and a picture of the first layer (`picture`). `placed_as_sliced` finds the card where the slicer put it, including a quarter turn. `read_3mf` reads the G-code 3MF Bambu Studio and OrcaSlicer write, and `toolpath` reads arcs.
- `sprue` and `slicecheck` use trimesh's `to_2D` in place of the deprecated `to_planar`.
- `NEST_UPRIGHT_SLACK` is 10 mm (was 5). With real outlines a C-shaped part often nests lower turned, and at 5 mm one of a mirrored pair of hands came out a quarter turned. `build` returns `reads` (each part's reading turn) and `off_reading` (the parts not at it, also named in the notes, see `off_reading(moved, reads)`), and the nest prefers a try that keeps them.
- `footprint` merges a part's upward-facing triangles on a 0.001 mm grid. The exact merge it used before failed on some fine meshes (a GEOS topology error, or a few broken pieces), and the bounding box took its place, up to three times the part's real shadow, so a nested card was packed round boxes. On one kit five of nineteen parts were nested as boxes, and one shadow came back as a third of its area.
- A number tag on a nested card sits at least `NEST_TAG_OWN` (2 mm) nearer its own part than any other part, so the number cannot send a reader to the wrong part. Two tags keep at least `NEST_TAG_APART` (3 mm) apart, so two numbers never read as one. When no place on the runners passes, the tag stands in the open beside its part on a stub of runner at most `NEST_TAG_STUB` (8 mm) long, as on many moulded frames. A part whose tag still finds no place gets more room and the nest is laid again, as for a part the runners cannot hold, up to `NEST_TRIES` (6) times, and the best try is kept (fewest weak parts, then fewest unclear tags, then the shortest card). Each try reshuffles the whole nest, so the last one was not always the best. `build` returns the tag plates as `tags`, `tag_clearance(tags, parts)` measures them, and a tag that is still unclear is named in the notes.
- `reading_numbers(names, rows)` gives the numbers `build` stamps.
- The numbers stamped on a card follow the reading order given in `rows` (top row first, then left to right), also on a nested card, whose layout has no rows. Parts no row names come after, in alphabetical order. Before, the numbers were alphabetical whatever `rows` said.
- A nested card keeps each part named in `upright` at its reading turn (a head face up, a limb hanging) unless another quarter turn sits more than `NEST_UPRIGHT_SLACK` (10 mm) lower in the nest. `nest_outlines` takes it as `prefer`, a turn per part.
- `build(nest=True)` makes a nested card, the way most printed kit cards are drawn. `nest_outlines` fits the parts close by their real outlines, each tried in four quarter turns, inside a thin frame with round corners. `web_runners` holds every part with two to four thin straight runners from different sides (a straight runner along an axis where one fits, an L of two where a part is boxed in, a 45 degree or shortest runner as the last resort), so the card can be shaken and nothing swings or drops. A part that cannot be held from two sides gets more room and the nest is laid again. Each runner end carries a gate (`_gates_at`), and the result reports `holds` and `weak`.
- `build(plate="NAME")` puts the name on a plate along the top edge of a nested card (`name_plate`).
- `number_tags` gives each part of a nested card a small number tag on a runner near it, as moulded frames do.
- `lay_out_anatomical` takes `frame_w`, `clear` and `lane`, the frame width, the clearance to it and the room between rows, with the old values as defaults.
- `build` and `best_card` take `upright={part: "up" | "long"}`, so a part reads on the card the way it sits on the model. "up" turns the model's up toward the top of the card (a head reads face up). "long" stands a limb's long axis down the card with its joint end at the top. The model's up is carried through the seating turn, so a part laid flat for printing still reads the right way up. It wins over `down` and `across`.
- `build` and `best_card` take `cross=True`, which adds vertical runners in the clear lanes between the horizontal bars, so the frame is a grid and a long part is held on more than one side. A runner is placed only where it clears every part by `BAR_CLEAR`, so it never fuses a part to the frame. `cross_bars` returns the segments.
- `tosprue.flat_sides(mesh)` returns the two flat sides of a part cut from a plate, for `REST`. A clip or C-ring printed on its flat side has its flexing arms along the layers. Stood on its edge, they are split across the layer lines. The score alone could lay one of a mirrored pair flat and stand the other on its edge.
- `build` and `best_card` return `as_written`, the card written as an STL and read back (3d-base's `as_written`): pieces, holes, touching edges and loose volume. One closed body in memory can be several pieces with holes in the file. Needs 3d-base 0.3.
- `build` and `best_card` return `to_card`, one matrix per part from the world to the card (the seat and then the layout's moves), so a world point such as a joint's centre can be found on the card. `moved` alone starts from the seated part.
- Ball sockets can now be assembled when the ball sits deep in the part. The cut below the rim used to narrow toward the outside, so a ball seated more than about its own radius under the surface met solid material on the way in. It is now a lead-in a little wider than the ball, and the slit rim is the only squeeze.
- `joints.push_in` measures how hard a ball is to push home into a socket in any part, and the ball coupon checks it as its fifth check.
- `tosprue.REST` names the faces a part may rest on, by part name, for what a score cannot judge: a wheel stood on its tread has its sole cut into the tread and no longer rolls. A named part is seated only on those faces, and the seat log records `rest` as `named` or `scored`. Parts not named are seated as before.

## 0.1.0

First release.

- `tosprue.build`, `best_card`, `export`, `snip` and `round_trip` make a model-kit card from 3D parts and check it comes apart
- Reading-order layouts through `rows`, `down` and `across`, and the printer bed as a setting
- `sprue` and `roundtrip` for flat kit cards
- `joints` for pegs, axles, pivots, ball joints, tabs and cross laps, with test-print coupons
- `simulator` for overhangs, insertion sweeps, print orientation and a MuJoCo stand-up test
- `labels` for small 3D numbers
- A Claude Code skill, installed with `3d-card skill`
