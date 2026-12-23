import zipfile

import numpy as np
import pytest
import trimesh

from card3d import threemf


def _plate_and_inlay():
    plate = trimesh.creation.box(extents=(20, 20, 2))
    plate.apply_translation((0, 0, 1))
    cutter = trimesh.creation.box(extents=(10, 10, 1.0))
    cutter.apply_translation((0, 0, 1.9))
    inlay = trimesh.creation.box(extents=(10, 10, 0.6))
    inlay.apply_translation((0, 0, 1.7))
    return plate.difference(cutter), inlay


def test_each_part_keeps_its_filament_and_the_plate_its_map(tmp_path):
    body, inlay = _plate_and_inlay()
    p = threemf.write(tmp_path / "two.3mf", [(body, 1, "white body"), (inlay, 2, "black inlay")], nozzles=[1, 2])
    got = threemf.filaments(p)
    assert got == {"parts": {"white body": 1, "black inlay": 2}, "nozzles": [1, 2]}
    names = zipfile.ZipFile(p).namelist()
    assert "Metadata/project_settings.config" not in names
    assert "Metadata/plate_1.png" in names


def _objects(path):
    import xml.etree.ElementTree as ET
    ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
    root = ET.fromstring(zipfile.ZipFile(path).read("3D/3dmodel.model"))
    item = root.find("m:build/m:item", ns)
    shift = np.array([float(x) for x in item.get("transform").split()[9:12]])
    out = []
    for ob in root.findall("m:resources/m:object", ns):
        mesh = ob.find("m:mesh", ns)
        if mesh is None:
            continue
        v = np.array([[float(e.get(k)) for k in "xyz"] for e in mesh.find("m:vertices", ns)])
        f = np.array([[int(e.get(k)) for k in ("v1", "v2", "v3")] for e in mesh.find("m:triangles", ns)])
        out.append(trimesh.Trimesh(v + shift, f, process=False))
    return out


def test_the_bodies_keep_their_places_and_sizes(tmp_path):
    body, inlay = _plate_and_inlay()
    p = threemf.write(tmp_path / "two.3mf", [(body, 1, "a"), (inlay, 2, "b")], at=(100.0, 50.0))
    got = _objects(p)
    assert sorted(round(float(g.volume), 3) for g in got) == sorted(
        [round(float(body.volume), 3), round(float(inlay.volume), 3)])
    allv = np.vstack([g.vertices for g in got])
    assert np.allclose(allv.min(axis=0), [90.0, 40.0, 0.0], atol=1e-4)
    # the inlay still sits flush in the top of the plate
    top = max(float(g.vertices[:, 2].max()) for g in got)
    assert all(abs(float(g.vertices[:, 2].max()) - top) < 1e-6 for g in got)


def test_a_wrong_nozzle_list_is_refused(tmp_path):
    body, inlay = _plate_and_inlay()
    with pytest.raises(ValueError):
        threemf.write(tmp_path / "x.3mf", [(body, 1, "a"), (inlay, 2, "b")], nozzles=[1, 3])
    with pytest.raises(ValueError):
        threemf.write(tmp_path / "x.3mf", [(body, 1, "a"), (inlay, 2, "b")], nozzles=[1])


def test_a_modifier_and_an_enforcer_are_written_with_their_kind_and_settings(tmp_path):
    body, _inlay = _plate_and_inlay()
    zone = trimesh.creation.icosphere(radius=3)
    zone.apply_translation((0, 0, 1))
    prop = trimesh.creation.box(extents=(4, 4, 6))
    prop.apply_translation((30, 0, 3))
    p = threemf.write(tmp_path / "kinds.3mf", [
        (body, 1, "body"),
        (zone, 1, "solid zone", {"kind": "modifier", "settings": {"sparse_infill_density": "100%"}}),
        (prop, 1, "support here", {"kind": "support_enforcer"})])
    s = zipfile.ZipFile(p).read("Metadata/model_settings.config").decode()
    assert 'subtype="normal_part"' in s and 'subtype="modifier_part"' in s and 'subtype="support_enforcer"' in s
    zone_xml = s[s.index('value="solid zone"') - 200:s.index('value="solid zone"') + 300]
    assert 'key="sparse_infill_density" value="100%"' in zone_xml
    assert s.count('key="sparse_infill_density"') == 1
    # a filament on a modifier would replace the filament of every part it reaches into
    assert s[:s.index("<part ")].count('key="extruder"') == 1 and s.count('key="extruder"') == 2


def test_only_printed_parts_decide_where_the_object_sits(tmp_path):
    body, _inlay = _plate_and_inlay()
    far = trimesh.creation.box(extents=(2, 2, 2))
    far.apply_translation((100, 0, 1))
    alone = _objects(threemf.write(tmp_path / "a.3mf", [(body, 1, "body")]))
    both = _objects(threemf.write(tmp_path / "b.3mf", [(body, 1, "body"),
                                                       (far, 1, "zone", {"kind": "modifier"})]))
    assert np.allclose(alone[0].bounds, both[0].bounds)


def test_an_unknown_kind_or_no_printed_part_is_refused(tmp_path):
    body, _inlay = _plate_and_inlay()
    with pytest.raises(ValueError, match="kind"):
        threemf.write(tmp_path / "x.3mf", [(body, 1, "body", {"kind": "glue"})])
    with pytest.raises(ValueError, match="no part"):
        threemf.write(tmp_path / "y.3mf", [(body, 1, "zone", {"kind": "modifier"})])


def test_an_inlay_whose_room_was_filled_again_is_refused(tmp_path):
    plate, inlay = _plate_and_inlay()
    full = trimesh.creation.box(extents=(20, 20, 2))
    full.apply_translation((0, 0, 1))                     # the room cut, then filled again
    with pytest.raises(ValueError, match="fill the same space"):
        threemf.write(tmp_path / "a.3mf", [(full, 1, "plate"), (inlay, 2, "inlay")])
    assert threemf.overlaps([(full, 1, "plate"), (inlay, 2, "inlay")])[0][:2] == ("plate", "inlay")
    # the same inlay in its room only touches the plate, and one filament may overlap itself
    assert threemf.overlaps([(plate, 1, "plate"), (inlay, 2, "inlay")]) == []
    assert threemf.overlaps([(full, 1, "plate"), (inlay, 1, "inlay")]) == []
    threemf.write(tmp_path / "b.3mf", [(full, 1, "plate"), (inlay, 2, "inlay")], allow_overlap=True)


def test_a_part_that_is_not_closed_is_refused_and_not_read_as_sharing_nothing(tmp_path):
    _plate, inlay = _plate_and_inlay()
    full = trimesh.creation.box(extents=(20, 20, 2))
    full.apply_translation((0, 0, 1))
    f = full.faces
    broken = {"a triangle missing": np.delete(f, 0, axis=0), "one doubled": np.vstack([f, f[:1]]),
              "one turned over": np.vstack([f[:1, ::-1], f[1:]])}
    for how, faces in broken.items():
        bad = trimesh.Trimesh(full.vertices, faces, process=False)
        with pytest.raises(ValueError, match="plate is not a closed solid"):
            threemf.write(tmp_path / "a.3mf", [(bad, 1, "plate"), (inlay, 2, "inlay")])
            pytest.fail(how)
    # corners that were never merged are the same solid, and it still overlaps
    loose = trimesh.Trimesh(full.triangles.reshape(-1, 3), np.arange(len(f) * 3).reshape(-1, 3), process=False)
    assert threemf.overlaps([(loose, 1, "plate"), (inlay, 2, "inlay")])
    # and a part that meets no other is written as before
    away = inlay.copy()
    away.apply_translation((50, 0, 0))
    threemf.write(tmp_path / "b.3mf", [(bad, 1, "plate"), (away, 2, "inlay")])


def test_a_part_name_reads_back_as_it_was_written(tmp_path):
    body = trimesh.creation.box(extents=(5, 5, 2))
    threemf.write(tmp_path / "n.3mf", [(body, 1, 'nuts & "bolts" <M3>')])
    assert threemf.filaments(tmp_path / "n.3mf")["parts"] == {'nuts & "bolts" <M3>': 1}
