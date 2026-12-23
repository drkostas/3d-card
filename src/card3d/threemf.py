"""Write a 3MF in which each part of one object prints with its own filament.

This is how a kit card prints in two colours on a printer with two nozzles or a filament changer: a
white card, and black details inlaid flush in it as separate bodies.

    from card3d import threemf
    threemf.write("card.3mf", [(white, 1, "card"), (black, 2, "details")], nozzles=[1, 2])

- Each part's filament is its 1-based FILAMENT slot, the position in the slicer's list of filament
  presets. It is not the nozzle.
- `nozzles` gives the nozzle for each filament slot (1 left, 2 right on a two-nozzle printer), written
  as the plate's manual filament map. Slicers read it from the file when nothing on their command
  line overrides it, so check what you got in the G-code (`slicecheck.nozzles_used`).
- The file carries no `Application` metadata and no `project_settings.config`. A file that names
  Bambu Studio or OrcaSlicer as its author is read as that slicer's own project, which needs a full
  settings file whose per-filament lists match the filament count; without one some versions crash.
- The parts keep their positions relative to each other. The object is dropped to z = 0 with its
  XY centre at `at`.
- `thumbnail` adds a plain plate thumbnail, so a tool that would otherwise draw one from the model
  (slow for a large model) does not need to.
- A part can carry a fourth item, a dict with `kind` and `settings`. `kind` is "part" (the default),
  "modifier" (a shape that changes settings inside it, such as `{"sparse_infill_density": "100%"}`
  to print a region solid), "support_enforcer" or "support_blocker". `settings` are slicer settings
  for that part, written as its own metadata. Only parts of kind "part" are printed, and only they
  decide where the object sits on the plate and carry their filament slot. A modifier keeps the
  filament of what is inside it, unless its `settings` name one (`{"extruder": "2"}`).
"""
from __future__ import annotations

import io
import zipfile

import numpy as np
import trimesh

CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
 <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
 <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
 <Default Extension="png" ContentType="image/png"/>
</Types>
"""

ROOT_RELS = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
 <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
"""


def _mesh_xml(mesh) -> str:
    v = "\n".join(f'     <vertex x="{x:.6f}" y="{y:.6f}" z="{z:.6f}"/>' for x, y, z in mesh.vertices)
    t = "\n".join(f'     <triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in mesh.faces)
    return f"   <mesh>\n    <vertices>\n{v}\n    </vertices>\n    <triangles>\n{t}\n    </triangles>\n   </mesh>\n"


def _esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")


def _png(size, colour=(235, 235, 230)) -> bytes:
    """A plain PNG of one colour, written with the standard library."""
    import struct
    import zlib
    w, h = size
    row = b"\x00" + bytes(colour) * w
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(row * h, 9)) + chunk(b"IEND", b""))


#: a part's `kind` and the subtype the slicers read for it
KINDS = {"part": "normal_part", "modifier": "modifier_part", "support_enforcer": "support_enforcer",
         "support_blocker": "support_blocker"}


def _opts(p):
    o = dict(p[3]) if len(p) > 3 and p[3] else {}
    kind = o.get("kind", "part")
    if kind not in KINDS:
        raise ValueError(f"a part's kind is one of {sorted(KINDS)}, not {kind!r}")
    return kind, dict(o.get("settings") or {})


#: the most two printed parts of different filaments may share, in mm3, before `write` refuses
OVERLAP_MM3 = 0.05


def as_solid(mesh, name):
    """`mesh` with its corners merged, or a `ValueError` naming it when a boolean cannot read it.

    A boolean asked not to check its input answers "nothing" for a mesh with a hole in it, a doubled
    face or a face turned over, and that answer reads the same as "these two share no space". A mesh
    whose edges are shared by four faces (two bodies touching along a line) is read correctly, so it
    passes here."""
    import manifold3d
    m = mesh.copy()
    m.merge_vertices()
    try:
        got = manifold3d.Manifold(manifold3d.Mesh(np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32)))
        why = None if got.status() == manifold3d.Error.NoError else got.status().name
    except getattr(manifold3d, "ManifoldError", ()) as e:      # newer releases raise where older ones gave a status
        why = str(e)
    if why:
        raise ValueError(f"{name} is not a closed solid ({why}), so what it shares with another body "
                         "cannot be read. Repair the mesh first")
    return m


def overlaps(parts, tol_mm3: float = OVERLAP_MM3) -> list:
    """Every pair of printed parts with different filaments that fill the same space.

    A slicer gives a shared space to one of the two parts and says nothing, so a detail meant to be
    black can print white (or white over black) with no warning. This happens when a room cut for
    a detail is filled again later, for example by joining the whole part back onto the card after
    the cut. Returns `[(name_a, name_b, mm3)]` for each pair sharing more than `tol_mm3`; parts that
    only touch share nothing. Modifiers and other volumes that are not printed are left out. A part
    that is not a closed solid cannot be compared, so it raises `ValueError` once its box meets another's.
    """
    printed = [p for p in parts if _opts(p)[0] == "part"]
    out, solid = [], {}

    def read(k):
        if k not in solid:
            solid[k] = as_solid(printed[k][0], printed[k][2])
        return solid[k]

    for i, a in enumerate(printed):
        for j, b in enumerate(printed[i + 1:], start=i + 1):
            if int(a[1]) == int(b[1]):
                continue
            lo = np.maximum(a[0].bounds[0], b[0].bounds[0])
            hi = np.minimum(a[0].bounds[1], b[0].bounds[1])
            if np.any(hi - lo <= 0):
                continue
            both = trimesh.boolean.intersection([read(i), read(j)], check_volume=False)
            v = 0.0 if both is None or both.is_empty else abs(float(both.volume))
            if v > tol_mm3:
                out.append((str(a[2]), str(b[2]), round(v, 3)))
    return out


def write(path, parts, nozzles=None, name="object", at=(128.0, 128.0), thumbnail=True,
          allow_overlap=False):
    """Write `parts`, a list of (mesh, filament slot from 1, part name), as one object in a 3MF.

    `nozzles` is the nozzle (1 or 2) for each filament slot 1..N, or None to leave the choice to the
    slicer. Returns `path`.

    Printed parts of different filaments must not fill the same space (`overlaps`): the slicer
    would pick one colour there without a word, so `write` refuses them unless `allow_overlap`.
    """
    if not parts:
        raise ValueError("no parts to write")
    slots = sorted({int(p[1]) for p in parts})
    if slots[0] < 1:
        raise ValueError("filament slots start at 1")
    if nozzles is not None:
        if any(int(n) not in (1, 2) for n in nozzles):
            raise ValueError("a nozzle is 1 (left) or 2 (right)")
        if len(nozzles) < slots[-1]:
            raise ValueError(f"{len(nozzles)} nozzle(s) given for filament slots up to {slots[-1]}")
    printed = [p for p in parts if _opts(p)[0] == "part"]
    if not printed:
        raise ValueError("no part of kind 'part' to print")
    if not allow_overlap:
        shared = overlaps(parts)
        if shared:
            raise ValueError("parts of different filaments fill the same space, so the slicer would "
                             "print one colour there: " + "; ".join(f"{a} and {b} share {v} mm3"
                                                                   for a, b, v in shared))
    lo = np.min([np.asarray(p[0].bounds[0], float) for p in printed], axis=0)
    hi = np.max([np.asarray(p[0].bounds[1], float) for p in printed], axis=0)
    shift = np.array([-(lo[0] + hi[0]) / 2.0, -(lo[1] + hi[1]) / 2.0, -lo[2]])
    wrapper = len(parts) + 1
    objs = []
    for i, p in enumerate(parts, start=1):
        m = p[0].copy()
        m.apply_translation(shift)
        objs.append(f'  <object id="{i}" type="model">\n{_mesh_xml(m)}  </object>\n')
    comps = "".join(f'    <component objectid="{i}"/>\n' for i in range(1, len(parts) + 1))
    model = ('<?xml version="1.0" encoding="UTF-8"?>\n'
             '<model unit="millimeter" xml:lang="en-US" '
             'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
             ' <resources>\n' + "".join(objs) +
             f'  <object id="{wrapper}" type="model">\n   <components>\n{comps}   </components>\n  </object>\n'
             ' </resources>\n <build>\n'
             f'  <item objectid="{wrapper}" transform="1 0 0 0 1 0 0 0 1 {at[0]:.4f} {at[1]:.4f} 0"/>\n'
             ' </build>\n</model>\n')
    part_xml = ""
    for i, p in enumerate(parts, start=1):
        kind, settings = _opts(p)
        extra = "".join(f'      <metadata key="{_esc(k)}" value="{_esc(v)}"/>\n' for k, v in settings.items())
        # A filament on a modifier replaces the filament of every part inside it, so a zone that only
        # asks for solid infill would recolour a detail it reaches into. Only printed parts carry one.
        fil = f'      <metadata key="extruder" value="{int(p[1])}"/>\n' if kind == "part" else ""
        part_xml += (f'    <part id="{i}" subtype="{KINDS[kind]}">\n'
                     f'      <metadata key="name" value="{_esc(p[2])}"/>\n'
                     f'{fil}{extra}    </part>\n')
    plate_map = ""
    if nozzles is not None:
        plate_map = ('    <metadata key="filament_map_mode" value="Manual"/>\n'
                     f'    <metadata key="filament_maps" value="{" ".join(str(int(n)) for n in nozzles)}"/>\n')
    settings = ('<?xml version="1.0" encoding="UTF-8"?>\n<config>\n'
                f'  <object id="{wrapper}">\n'
                f'    <metadata key="name" value="{_esc(name)}"/>\n'
                f'    <metadata key="extruder" value="{int(printed[0][1])}"/>\n'
                f'{part_xml}  </object>\n'
                '  <plate>\n    <metadata key="plater_id" value="1"/>\n'
                f'{plate_map}'
                f'    <model_instance>\n      <metadata key="object_id" value="{wrapper}"/>\n'
                '      <metadata key="instance_id" value="0"/>\n    </model_instance>\n'
                '  </plate>\n</config>\n')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("_rels/.rels", ROOT_RELS)
        z.writestr("3D/3dmodel.model", model)
        z.writestr("Metadata/model_settings.config", settings)
        if thumbnail:
            z.writestr("Metadata/plate_1.png", _png((512, 512)))
            z.writestr("Metadata/plate_1_small.png", _png((128, 128)))
    return path


def filaments(path) -> dict:
    """{part name: filament slot} and the plate's filament map, read back from a 3MF `write` made."""
    import html
    import re
    with zipfile.ZipFile(path) as z:
        s = z.read("Metadata/model_settings.config").decode()
    out = {}
    for part in re.findall(r"<part .*?</part>", s, re.S):
        nm = re.search(r'key="name" value="([^"]*)"', part)
        ex = re.search(r'key="extruder" value="(\d+)"', part)
        if nm and ex:
            out[html.unescape(nm.group(1))] = int(ex.group(1))
    m = re.search(r'key="filament_maps" value="([^"]*)"', s)
    return {"parts": out, "nozzles": [int(x) for x in m.group(1).split()] if m else None}
