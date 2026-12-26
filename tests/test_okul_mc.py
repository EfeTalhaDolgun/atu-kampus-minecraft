import gzip
import json
import io
import os
import sys

import numpy as np
import pytest
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from okul_mc import anvil, campus, nbt, schem, world  # noqa: E402
from okul_mc.blocks import QUARTZ, WINDOW, COLUMN  # noqa: E402,F401
from okul_mc.nbt import Byte, Int, Long, List  # noqa: E402


def read_nbt(raw):
    f = io.BytesIO(raw)
    assert f.read(1) == b"\x0a"
    schem._tag(f, 8)
    return schem._tag(f, 10)


# ---------------------------------------------------------------- NBT


def test_nbt_roundtrip():
    root = {
        "a": Byte(-3),
        "b": Int(123456),
        "c": Long(-(2**40)),
        "s": "çğüş",
        "nested": {"x": Int(1), "list": nbt.strings(["p", "q"])},
        "longs": nbt.LongArray([1, -1, 2**62]),
        "empty": nbt.compounds([]),
        "comps": nbt.compounds([{"k": "v"}, {"k": "w"}]),
    }
    d = read_nbt(nbt.dumps(root))
    assert d["a"] == -3 and d["b"] == 123456 and d["c"] == -(2**40)
    assert d["s"] == "çğüş"
    assert d["nested"]["list"] == ["p", "q"]
    assert d["longs"] == [1, -1, 2**62]
    assert d["empty"] == []
    assert [c["k"] for c in d["comps"]] == ["v", "w"]


def test_nbt_rejects_mixed_list():
    with pytest.raises(TypeError):
        nbt.dumps({"l": List(nbt.TAG_STRING, ["a", Int(1)])})


# ---------------------------------------------------------------- packing


@pytest.mark.parametrize("plen", [2, 16, 17, 33, 300])
def test_pack_roundtrip(plen):
    rng = np.random.default_rng(plen)
    idx = rng.integers(0, plen, 4096)
    longs, bits = anvil.pack_indices(idx, plen)
    assert bits == max(4, (plen - 1).bit_length())
    assert len(longs) == -(-4096 // (64 // bits))
    np.testing.assert_array_equal(anvil.unpack_indices(longs, plen), idx)


def test_pack_known_layout():
    longs, bits = anvil.pack_indices(np.r_[1, 2, np.zeros(4094, int)], 17)
    assert bits == 5 and len(longs) == 342
    assert int(longs[0]) == 1 | (2 << 5)


# ---------------------------------------------------------------- chunks/regions


def test_build_chunk_skips_air_and_single_state():
    blk = np.zeros((48, 16, 16), np.uint8)  # Y -64..-17
    blk[0] = 1  # bedrock layer only
    blk[16:32] = 2  # one full stone section
    ch = anvil.build_chunk(3, -2, blk, -64, world.STATES)
    secs = ch["sections"].items
    assert [s["Y"].v for s in secs] == [-4, -3]  # all-air section omitted
    assert "data" in secs[0]["block_states"]
    assert "data" not in secs[1]["block_states"]


def test_region_roundtrip(tmp_path):
    rw = anvil.RegionWriter(str(tmp_path))
    blk = np.zeros((16, 16, 16), np.uint8)
    blk[0, 0, 0] = 4
    coords = [(0, 0), (31, 31), (5, 7), (32, 0)]
    for cx, cz in coords:
        rw.add_chunk(cx, cz, anvil.build_chunk(cx, cz, blk, 0, world.STATES))
    paths = rw.flush_all()
    assert sorted(os.path.basename(p) for p in paths) == ["r.0.0.mca", "r.1.0.mca"]
    for p in paths:
        assert os.path.getsize(p) % 4096 == 0
    for cx, cz in coords:
        raw = anvil.read_chunk_raw(
            str(tmp_path / f"r.{cx >> 5}.{cz >> 5}.mca"), cx & 31, cz & 31
        )
        d = read_nbt(raw)
        assert (d["xPos"], d["zPos"]) == (cx, cz)
        assert d["DataVersion"] == anvil.DATA_VERSION
        pal = d["sections"][0]["block_states"]["palette"]
        assert {p["Name"] for p in pal} == {"minecraft:air", "minecraft:grass_block"}
    assert anvil.read_chunk_raw(str(tmp_path / "r.0.0.mca"), 1, 1) is None


# ---------------------------------------------------------------- campus model

PALETTE = [
    "minecraft:air",
    "minecraft:dirt",
    "minecraft:grass_block[snowy=false]",
    "minecraft:smooth_stone",
    "minecraft:white_concrete",
    "minecraft:light_gray_concrete",
    "minecraft:glass",
]


def _add_building(a, mask, floor_y=6, top_y=15):
    a[floor_y][mask] = 3
    edge = mask & ~ndimage.binary_erosion(mask, np.ones((3, 3)))
    for y in range(floor_y + 1, top_y):
        a[y][edge] = 4
    a[top_y][mask] = 5


@pytest.fixture(scope="module")
def model():
    H, L, W = 20, 80, 90
    a = np.zeros((H, L, W), np.uint8)
    a[0:5] = 1
    a[5] = 2
    rect = np.zeros((L, W), bool)
    rect[10:22, 10:25] = True
    _add_building(a, rect)
    zz, xx = np.mgrid[0:L, 0:W]  # diagonal-edged second building
    diag = (
        (zz > 40) & (zz < 70) & (xx > 40) & (xx < 80) & (xx - zz > -5) & (xx + zz < 130)
    )
    _add_building(a, diag)
    return campus.build(a, PALETTE, scale=3)


def _blocks(c, ylo, yhi):
    Z, X = c.shape
    out = np.zeros((yhi - ylo, -(-Z // 16) * 16, -(-X // 16) * 16), np.uint8)
    for z0 in range(0, Z, 16):
        for x0 in range(0, X, 16):
            out[:, z0 : z0 + 16, x0 : x0 + 16] = world.column_blocks(
                c, z0, x0, ylo, yhi
            )
    return out[:, :Z, :X]


def test_two_buildings_with_doors_and_ladders(model):
    assert model.comp.max() == 2
    for cid in (1, 2):
        m = model.comp == cid
        assert (model.door & m).sum() >= 1
        assert (model.ladder[m] > 0).sum() == 1


def test_doors_open_at_ground_level(model):
    g, fp = model.ground, model.comp > 0
    for z, x in zip(*np.nonzero(model.door)):
        outs = [
            g[z + dz, x + dx]
            for dz, dx in ((1, 0), (-1, 0), (0, 1), (0, -1))
            if not fp[z + dz, x + dx]
        ]
        assert outs and all(o == model.floor[z, x] - 1 for o in outs)


def test_walls_closed_except_door(model):
    for cid in (1, 2):
        m = model.comp == cid
        fl = int(model.floor[m][0])
        blk = _blocks(model, fl + 1, fl + 2)[0]  # ground-floor walking layer
        passable = blk == world.AIR
        outside = ~ndimage.binary_dilation(m, campus.CROSS)
        reach = ndimage.binary_propagation(
            outside & passable, campus.CROSS, mask=passable
        )
        interior = m & ~model.door & passable
        assert reach[model.door & m].any(), "door not reachable"
        assert reach[interior].any(), "interior not reachable through door"
        # with doors closed, nothing inside is reachable (no diagonal leaks)
        closed = passable & ~model.door
        reach2 = ndimage.binary_propagation(outside & closed, campus.CROSS, mask=closed)
        assert not reach2[interior].any(), "wall leaks"


def test_floors_roof_and_parapet(model):
    m = model.comp == 1
    fl, top = int(model.floor[m][0]), int(model.top[m].max())
    assert (top - fl) % campus.STOREY == 0
    blk = _blocks(model, fl, top + 2)
    inner = m & (model.low >= model.top) & (model.ladder == 0)
    for k in range(0, top - fl, campus.STOREY):
        assert np.all(blk[k][inner] == world.SMOOTH)
    assert np.all(blk[top - fl][m] == world.GRAY)
    edge = m & (model.low < model.top)
    assert np.all(blk[top - fl + 1][edge] == world.QUARTZ)  # parapet
    used = np.unique(blk[:, edge])
    assert world.WINDOW in used and world.COLUMN in used  # photo facade: windows + columns


def test_ladder_backed_by_solid_wall(model):
    for z, x in zip(*np.nonzero(model.ladder)):
        facing = campus.LADDER_FACINGS[model.ladder[z, x] - 1]
        dz, dx = campus.LADDER_DIRS[facing]
        fl, top = int(model.floor[z, x]), int(model.top[z, x])
        blk = _blocks(model, fl + 1, top)
        col = blk[:, z, x]
        assert np.all(col == world.LADDER0 + model.ladder[z, x] - 1)
        assert np.all(np.isin(blk[:, z + dz, x + dx], (world.WHITE, world.QUARTZ)))  # no window
        # facing points away from the wall
        away = {"north": (-1, 0), "south": (1, 0), "west": (0, -1), "east": (0, 1)}[
            facing
        ]
        assert away == (-dz, -dx)


def test_terrain_walkable(model):
    g = model.ground.astype(int)
    free = model.comp == 0
    for ax in (0, 1):
        d = np.abs(np.diff(g, axis=ax))
        pair = (free[1:] & free[:-1]) if ax == 0 else (free[:, 1:] & free[:, :-1])
        assert d[pair].max() <= 1


# ---------------------------------------------------------------- slope limiter


def test_limit_slope_properties():
    rng = np.random.default_rng(0)
    h = rng.integers(0, 30, (40, 50)).astype(np.int32)
    fixed = np.zeros_like(h, bool)
    fixed[10:15, 10:20] = True
    out = campus.limit_slope(h, fixed)
    assert np.all(out >= h)
    np.testing.assert_array_equal(out[fixed], h[fixed])
    nmax = ndimage.maximum_filter(out, footprint=campus.CROSS, mode="nearest")
    assert np.all((out >= nmax - 1)[~fixed])


# ---------------------------------------------------------------- level.dat / world


def test_level_dat():
    d = read_nbt(gzip.decompress(world.level_dat("Test", (5, 70, 6))))["Data"]
    assert d["DataVersion"] == 3465
    dims = d["WorldGenSettings"]["dimensions"]
    assert set(dims) == {
        "minecraft:overworld",
        "minecraft:the_nether",
        "minecraft:the_end",
    }
    gen = dims["minecraft:overworld"]["generator"]
    assert gen["type"] == "minecraft:flat"
    layers = gen["settings"]["layers"]
    assert layers[-1]["block"] == "minecraft:grass_block"
    assert anvil.MIN_Y + sum(l["height"] for l in layers) - 1 == campus.FLAT_SURFACE
    assert (d["SpawnX"], d["SpawnY"], d["SpawnZ"]) == (5, 70, 6)


def test_write_world_end_to_end(model, tmp_path):
    world.write_world(model, str(tmp_path))
    assert (tmp_path / "level.dat").exists()
    Z, X = model.shape
    regions = list((tmp_path / "region").glob("*.mca"))
    assert regions
    sx, sy, sz = model.spawn
    raw = anvil.read_chunk_raw(
        str(tmp_path / "region" / f"r.{sx >> 9}.{sz >> 9}.mca"),
        (sx >> 4) & 31,
        (sz >> 4) & 31,
    )
    d = read_nbt(raw)
    names = {p["Name"] for s in d["sections"] for p in s["block_states"]["palette"]}
    assert "minecraft:grass_block" in names


# ---------------------------------------------------------------- facade / ground cover

def test_facade_coordinate_runs_along_diagonal_wall():
    Z = X = 60
    zz, xx = np.mgrid[0:Z, 0:X]
    inside = (xx - zz > -10) & (xx - zz < 10)          # diagonal strip
    s = campus.facade_coordinate(inside, zz, xx)
    edge = inside & ~ndimage.binary_erosion(inside)
    zs, xs = np.nonzero(edge & (xx - zz == 9) & (zz > 5) & (xx < X - 6))  # straight diagonal wall, away from borders
    order = np.argsort(zs)
    steps = np.abs(np.diff(s[zs[order], xs[order]]))
    assert steps.max() <= 2                               # coordinate advances smoothly


def test_facade_bands():
    r = np.arange(campus.STOREY)
    blk = world._facade(np.full_like(r, 1), r, np.full_like(r, -10))
    assert blk[0] == world.QUARTZ
    assert world.WINDOW in blk
    col = world._facade(np.zeros_like(r), r, np.full_like(r, -10))
    assert world.COLUMN in col


def test_classify_cover_layers():
    from okul_mc import ground as G, landscape as Lnd, blocks as Bk
    Z = X = 40
    rgb = np.full((Z, X, 3), 100, np.uint8)
    rgb[:, :] = (110, 130, 80)                            # greenish -> grass
    cls = np.zeros((Z, X), np.uint8)
    cls[:, 5:8] = Lnd.ROAD
    cls[:, 20:23] = Lnd.PATH
    rgb[10:20, 30:40] = (180, 60, 40)                     # clay court
    top, _ = G.classify_cover(rgb, cls, np.zeros((Z, X), bool))
    assert np.all(top[:, 5:8] == Bk.idx("gray_concrete"))
    assert np.all(top[:, 20:23] == Bk.idx("cobbled_deepslate"))
    assert top[15, 35] == Bk.idx("red_terracotta")
    assert top[30, 12] == Bk.GRASS


# ---------------------------------------------------------------- Overture footprints

def _square_feature(fid, cx_m, cz_m, half_m, floors=None):
    from okul_mc import footprints as F
    mlat, mlon = F._metres_per_degree(F.ORIGIN[0])
    ring = []
    for dx, dz in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)):
        X, Z = cx_m + dx * half_m, cz_m + dz * half_m
        ring.append([F.ORIGIN[1] + X / mlon, F.ORIGIN[0] - Z / mlat])
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {"id": fid, "num_floors": floors, "names": {"primary": fid}}}


def test_footprints_project_and_rasterize(tmp_path):
    from okul_mc import footprints as F, glb as Gm
    X, Z = F.project(F.ORIGIN[1], F.ORIGIN[0])
    assert abs(X) < 1e-9 and abs(Z) < 1e-9
    gj = {"type": "FeatureCollection", "features": [
        _square_feature("big", 0, 0, 20), _square_feature("small", 60, 0, 4),
        _square_feature("tall", -60, 0, 10, floors=7)]}
    p = tmp_path / "b.geojson"; p.write_text(json.dumps(gj), encoding="utf-8")
    grid = Gm.Grid(-100, -100, 1.0, 200, 200)
    comp, bl = F.load(str(p), grid)
    by = {b.id: (i + 1, b) for i, b in enumerate(bl)}
    i_big, big = by["big"]
    assert abs((comp == i_big).sum() - 40 * 40) < 120       # ~40 m square at 1 m cells
    assert comp[100, 100] == i_big                           # origin is inside "big"
    assert comp[100, 160] == by["small"][0]                  # +X is east (column grows)
    assert big.floors == 4 and by["small"][1].floors == 1 and by["tall"][1].floors == 7


def test_footprints_override(tmp_path):
    from okul_mc import footprints as F, glb as Gm
    gj = {"type": "FeatureCollection", "features": [_square_feature("a", 0, 0, 20)]}
    p = tmp_path / "b.geojson"; p.write_text(json.dumps(gj), encoding="utf-8")
    ov = tmp_path / "o.json"; ov.write_text(json.dumps([{"id": "a", "floors": 2}]), encoding="utf-8")
    _, bl = F.load(str(p), Gm.Grid(-50, -50, 1.0, 100, 100), str(ov))
    assert bl[0].floors == 2


def test_guess_floors_rules():
    from okul_mc.footprints import guess_floors
    assert guess_floors(5000, 20, None, "Spor Salonu") == 2
    assert guess_floors(1500, 2, None, "", "roof") == 1
    assert guess_floors(3000, 15, 3, "M1 Bina") == 3           # data wins
    assert guess_floors(100, 5, None) == 1 and guess_floors(400, 8, None) == 2
    assert guess_floors(2000, 15, None) == 4


# ---------------------------------------------------------------- infrastructure

def _infra_scene():
    from okul_mc import landscape as Lnd, blocks as Bk
    Z = X = 80
    top = np.full((Z, X), Bk.GRASS, np.uint8)
    cls = np.zeros((Z, X), np.uint8)
    cls[:, 38:44] = Lnd.ROAD                          # north-south road
    top[:, 38:44] = Bk.idx("gray_concrete")
    comp = np.zeros((Z, X), np.int32)
    ground = np.full((Z, X), 70, np.int32)
    return top, cls, comp, ground


def test_infra_parking_and_crossing():
    from okul_mc import infra as I, blocks as Bk, landscape as Lnd
    top, cls, comp, ground = _infra_scene()
    shapes = {"parking": [[(5, 5), (30, 5), (30, 15), (5, 15)]], "crossing": [(41, 40)],
              "bus_stop": [], "gate": [], "hedge": []}
    counts = I.apply_surfaces(shapes, top, cls, comp)
    assert counts["otopark"] == 1 and counts["yaya geçidi"] == 1
    lot = top[6:15, 6:30]
    assert set(np.unique(lot)) <= {Bk.idx("gray_concrete"), Bk.WHITE}
    assert (lot == Bk.WHITE).any() and (lot == Bk.idx("gray_concrete")).any()
    assert np.all(cls[6:15, 6:30] == Lnd.ROAD)           # no trees on the lot
    zebra = top[35:46, 38:44] == Bk.WHITE
    assert zebra.any()
    # bars run along the road (north-south): each white column segment is continuous
    assert (top[38:43, 38:44] == Bk.WHITE).any(axis=0).sum() >= 2
    assert not (top[:, :38] == Bk.WHITE)[30:50].any()    # nothing painted off the road


def test_infra_bus_stop_and_gate():
    from okul_mc import infra as I, blocks as Bk
    top, cls, comp, ground = _infra_scene()
    feat = {}
    shapes = {"parking": [], "crossing": [], "bus_stop": [(43, 40)], "gate": [(30, 20)],
              "hedge": [[(10, 60), (30, 60)]]}
    counts = I.apply_structures(shapes, top, cls, comp, ground, feat)
    assert counts == {"durak": 1, "bariyer": 1, "çit": 1}
    vals = set(feat.values())
    assert {Bk.CANOPY, Bk.COLUMN, Bk.WINDOW, Bk.idx("dark_oak_slab")} <= vals
    assert all(cls[z, x] == 0 for (x, y, z), b in feat.items() if b == Bk.CANOPY)  # off the road
    assert feat[(30, 71, 20)] == Bk.idx("red_concrete")
    assert any(b == Bk.LEAVES and z == 60 for (x, y, z), b in feat.items())
