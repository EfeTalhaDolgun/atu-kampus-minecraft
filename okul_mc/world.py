"""Write a Campus model as a playable Java Edition world folder."""

import gzip
import os
import time
import numpy as np

from . import anvil, nbt
from . import blocks as B
from .blocks import (STATES, AIR, BEDROCK, STONE, DIRT, GRASS, SMOOTH, WHITE, GRAY, GLASS,
                     LOG, LEAVES, LADDER0, WINDOW, QUARTZ, COLUMN, CANOPY, WATER)
from .campus import Campus, STOREY, FLAT_SURFACE
from .nbt import Byte, Int, Long, Float

BIOME = "minecraft:savanna"   # dry olive-green grass like the photos
LEAF_SET = {LEAVES, B.idx("dark_oak_leaves"), B.idx("azalea_leaves")} | B.PLANTS
FACADE_PERIOD = 12            # column, then 3 x (2 windows + fin) ... per period


def _facade(coord, r, rel_top):
    """Facade block per exposed wall cell from the photos: white floor bands, dark
    windows separated by white fins, a grey concrete column every FACADE_PERIOD."""
    p = np.mod(coord, FACADE_PERIOD)
    in_window_rows = (r >= 2) & (r <= 5)
    col = p == 0
    fin = (p == 3) | (p == 6) | (p == 9)
    blk = np.where(in_window_rows, np.where(col, COLUMN, np.where(fin, WHITE, WINDOW)), WHITE)
    blk = np.where(r == 0, QUARTZ, blk)                    # projecting slab band
    blk = np.where(rel_top >= -1, QUARTZ, blk)             # thick cornice under the roof
    return blk


def column_blocks(c: Campus, z0, x0, ylo, yhi):
    """Blocks for the 16x16 columns at (z0, x0) over world Y [ylo, yhi). Returns [Y,16,16]."""
    Z, X = c.shape
    zs = slice(z0, min(z0 + 16, Z))
    xs = slice(x0, min(x0 + 16, X))
    nz, nx = zs.stop - zs.start, xs.stop - xs.start
    ys = np.arange(ylo, yhi)[:, None, None]
    out = np.zeros((yhi - ylo, 16, 16), np.uint8)

    # flat world outside the map (columns beyond the map edge)
    flat = np.where(ys == anvil.MIN_Y, BEDROCK,
                    np.where(ys < FLAT_SURFACE - 3, STONE,
                             np.where(ys < FLAT_SURFACE, DIRT,
                                      np.where(ys == FLAT_SURFACE, GRASS, AIR))))
    out[:] = flat
    if nz <= 0 or nx <= 0:
        return out

    g = c.ground[zs, xs][None]
    comp = c.comp[zs, xs][None] > 0
    topb = (c.top_block[zs, xs] if c.top_block is not None else
            np.where(c.comp[zs, xs] > 0, DIRT, GRASS))[None]
    sub = np.where(ys == anvil.MIN_Y, BEDROCK,
                   np.where(ys <= g - 4, STONE,
                            np.where(ys < g, DIRT, np.where(ys == g, topb, AIR)))).astype(np.uint8)
    if c.water_top is not None:
        wt = c.water_top[zs, xs][None]
        sub = np.where((wt > 0) & (ys > g) & (ys <= wt), WATER, sub)

    fl = c.floor[zs, xs][None]
    tp = c.top[zs, xs][None]
    low = c.low[zs, xs][None]
    rel = ys - fl
    r = np.mod(rel, STOREY)
    inside = comp & (ys > fl) & (ys < tp)
    exposed = inside & (ys > low)
    coord = c.win_coord[zs, xs][None]
    wall = _facade(coord, r, ys - tp)
    wall = np.where(c.no_window[zs, xs][None] & (wall != QUARTZ), WHITE, wall)
    room = np.where(r == 0, SMOOTH, AIR)
    bld = np.where(exposed, wall, room)
    door = c.door[zs, xs][None] & (rel >= 1) & (rel <= 4)
    bld = np.where(door, AIR, bld)
    lad = c.ladder[zs, xs][None]
    bld = np.where((lad > 0) & ~exposed, LADDER0 + lad.astype(np.int32) - 1, bld)
    if c.open_struct is not None:
        op = c.open_struct[zs, xs][None]
        pillar = exposed & (np.mod(coord, 6) == 0)
        bld = np.where(op, np.where(pillar, WHITE, AIR), bld)
    sub = np.where(inside, bld, sub)
    sub = np.where(comp & (ys == fl), SMOOTH, sub)
    sub = np.where(comp & (ys == tp), GRAY, sub)
    parapet = comp & (ys == tp + 1) & (low < tp)
    if c.open_struct is not None:
        parapet &= ~c.open_struct[zs, xs][None]
    sub = np.where(parapet, QUARTZ, sub)
    if c.canopy is not None:
        cy = c.canopy[zs, xs][None]
        sub = np.where((cy > 0) & ~comp & (ys == cy), CANOPY, sub)
    out[:, :nz, :nx] = sub
    return out


def chunk_trees(c: Campus):
    """Group tree blocks by chunk: {(cx, cz): [(x, y, z, block)]}."""
    by = {}
    for (x, y, z), kind in c.trees.items():
        by.setdefault((x >> 4, z >> 4), []).append((x, y, z, int(kind)))
    return by


def level_dat(name, spawn, seed=20261214):
    sx, sy, sz = spawn
    flat_layers = nbt.compounds(
        [
            {"block": "minecraft:bedrock", "height": Int(1)},
            {
                "block": "minecraft:stone",
                "height": Int(FLAT_SURFACE - 3 - anvil.MIN_Y - 1),
            },
            {"block": "minecraft:dirt", "height": Int(3)},
            {"block": "minecraft:grass_block", "height": Int(1)},
        ]
    )
    dims = {
        "minecraft:overworld": {
            "type": "minecraft:overworld",
            "generator": {
                "type": "minecraft:flat",
                "settings": {
                    "biome": BIOME,
                    "features": Byte(0),
                    "lakes": Byte(0),
                    "layers": flat_layers,
                },
            },
        },
        "minecraft:the_nether": {
            "type": "minecraft:the_nether",
            "generator": {
                "type": "minecraft:noise",
                "settings": "minecraft:nether",
                "biome_source": {
                    "type": "minecraft:multi_noise",
                    "preset": "minecraft:nether",
                },
            },
        },
        "minecraft:the_end": {
            "type": "minecraft:the_end",
            "generator": {
                "type": "minecraft:noise",
                "settings": "minecraft:end",
                "biome_source": {"type": "minecraft:the_end"},
            },
        },
    }
    rules = {
        "doMobSpawning": "false",
        "doDaylightCycle": "true",
        "doWeatherCycle": "false",
        "spawnRadius": "0",
        "doFireTick": "false",
        "mobGriefing": "false",
    }
    data = {
        "DataVersion": Int(anvil.DATA_VERSION),
        "version": Int(19133),
        "Version": {
            "Id": Int(anvil.DATA_VERSION),
            "Name": "1.20.1",
            "Series": "main",
            "Snapshot": Byte(0),
        },
        "LevelName": name,
        "GameType": Int(1),
        "Difficulty": Byte(1),
        "allowCommands": Byte(1),
        "hardcore": Byte(0),
        "initialized": Byte(1),
        "SpawnX": Int(sx),
        "SpawnY": Int(sy),
        "SpawnZ": Int(sz),
        "SpawnAngle": Float(0.0),
        "Time": Long(0),
        "DayTime": Long(6000),
        "LastPlayed": Long(int(time.time() * 1000)),
        "raining": Byte(0),
        "rainTime": Int(0),
        "thundering": Byte(0),
        "thunderTime": Int(0),
        "clearWeatherTime": Int(0),
        "WasModded": Byte(0),
        "ServerBrands": nbt.strings(["vanilla"]),
        "GameRules": rules,
        "DataPacks": {"Enabled": nbt.strings(["vanilla"]), "Disabled": nbt.strings([])},
        "WorldGenSettings": {
            "seed": Long(seed),
            "generate_features": Byte(0),
            "bonus_chest": Byte(0),
            "dimensions": dims,
        },
    }
    return gzip.compress(nbt.dumps({"Data": data}))


def write_world(c: Campus, out_dir, name="ATU Kampus x3", icon=None, progress=None):
    os.makedirs(out_dir, exist_ok=True)
    region_dir = os.path.join(out_dir, "region")
    rw = anvil.RegionWriter(region_dir)
    Z, X = c.shape
    trees = chunk_trees(c)
    ylo = anvil.MIN_Y
    top_all = int(
        max(c.ground.max(), c.top.max() + 1, max((p[1] for p in c.trees), default=0))
    )
    yhi = min(anvil.MAX_Y, ((top_all + 1 + 15) // 16) * 16)
    # include a 1-chunk ring of flat world around the map
    ncx, ncz = -(-X // 16), -(-Z // 16)
    total = ncx * ncz
    done = 0
    for rz in range(0, -(-ncz // 32)):
        for rx in range(0, -(-ncx // 32)):
            for cz in range(rz * 32, min(ncz, rz * 32 + 32)):
                for cx in range(rx * 32, min(ncx, rx * 32 + 32)):
                    blk = column_blocks(c, cz * 16, cx * 16, ylo, yhi)
                    for x, y, z, b in trees.get((cx, cz), ()):
                        if ylo <= y < yhi and 0 <= z < Z and 0 <= x < X and c.comp[z, x] == 0:
                            cur = blk[y - ylo, z & 15, x & 15]
                            if cur == AIR or (b == LOG and cur in LEAF_SET):
                                blk[y - ylo, z & 15, x & 15] = b
                    rw.add_chunk(cx, cz, anvil.build_chunk(cx, cz, blk, ylo, STATES, biome=BIOME))
                    done += 1
            rw.flush_region(rx, rz)
            if progress:
                progress(done, total)
    with open(os.path.join(out_dir, "level.dat"), "wb") as f:
        f.write(level_dat(name, c.spawn))
    if icon is not None:
        icon.save(os.path.join(out_dir, "icon.png"))
    return region_dir
