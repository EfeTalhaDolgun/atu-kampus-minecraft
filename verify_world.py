"""Read a generated world back from its region files and render an isometric view.

Kullanım: python verify_world.py <dunya_klasoru> <cikti.png> [--box x0 z0 x1 z1] [--ylo Y] [--yhi Y]
"""

import argparse
import gzip
import io
import os
import numpy as np
from PIL import Image

from okul_mc import anvil, schem

COLORS = {
    "air": None,
    "bedrock": (60, 60, 60),
    "stone": (125, 125, 125),
    "dirt": (134, 96, 67),
    "grass_block": (150, 150, 80),
    "smooth_stone": (160, 160, 160),
    "white_concrete": (225, 228, 230),
    "light_gray_concrete": (150, 150, 145),
    "glass": (150, 200, 225),
    "oak_log": (105, 80, 50),
    "oak_leaves": (60, 120, 40),
    "ladder": (160, 120, 70),
    "gray_stained_glass": (75, 80, 88), "smooth_quartz": (236, 230, 223),
    "polished_andesite": (132, 135, 134), "gray_concrete": (55, 58, 62),
    "smooth_sandstone": (216, 203, 155), "sandstone": (210, 195, 145), "packed_mud": (142, 106, 79),
    "cobbled_deepslate": (77, 77, 80), "dirt_path": (148, 121, 65), "coarse_dirt": (119, 85, 59),
    "water": (50, 80, 200), "red_terracotta": (143, 61, 47), "light_blue_terracotta": (113, 108, 137),
    "moss_block": (89, 109, 45), "stone_bricks": (122, 121, 122), "grass": (120, 140, 60),
    "dead_bush": (107, 79, 41), "dark_oak_leaves": (45, 85, 30), "azalea_leaves": (90, 115, 45),
    "smooth_quartz_slab": (236, 230, 223), "light_gray_concrete_powder": (154, 154, 148),
}


def _nbt(raw):
    f = io.BytesIO(raw)
    f.read(1)
    schem._tag(f, 8)
    return schem._tag(f, 10)


def read_box(world, x0, z0, x1, z1, ylo, yhi):
    """Return (names, ids[Y,Z,X]) for the box, decoded from region files."""
    names = ["air"]
    lut = {"air": 0}
    out = np.zeros((yhi - ylo, z1 - z0, x1 - x0), np.uint8)
    for cz in range(z0 >> 4, ((z1 - 1) >> 4) + 1):
        for cx in range(x0 >> 4, ((x1 - 1) >> 4) + 1):
            path = os.path.join(world, "region", f"r.{cx >> 5}.{cz >> 5}.mca")
            if not os.path.exists(path):
                continue
            raw = anvil.read_chunk_raw(path, cx & 31, cz & 31)
            if raw is None:
                continue
            ch = _nbt(raw)
            assert ch["xPos"] == cx and ch["zPos"] == cz, (cx, cz)
            for sec in ch["sections"]:
                sy = sec["Y"]
                pal = sec["block_states"]["palette"]
                ids = []
                for p in pal:
                    n = p["Name"].replace("minecraft:", "")
                    if n not in lut:
                        lut[n] = len(names)
                        names.append(n)
                    ids.append(lut[n])
                ids = np.array(ids, np.uint8)
                if "data" in sec["block_states"]:
                    idx = anvil.unpack_indices(
                        np.array(sec["block_states"]["data"], np.int64), len(pal)
                    )
                else:
                    idx = np.zeros(4096, np.int64)
                blk = ids[idx].reshape(16, 16, 16)
                # place into output
                wy0 = sy * 16
                wx0 = cx * 16
                wz0 = cz * 16
                ys = slice(max(wy0, ylo), min(wy0 + 16, yhi))
                zs = slice(max(wz0, z0), min(wz0 + 16, z1))
                xs = slice(max(wx0, x0), min(wx0 + 16, x1))
                if ys.start >= ys.stop or zs.start >= zs.stop or xs.start >= xs.stop:
                    continue
                out[
                    ys.start - ylo : ys.stop - ylo,
                    zs.start - z0 : zs.stop - z0,
                    xs.start - x0 : xs.stop - x0,
                ] = blk[
                    ys.start - wy0 : ys.stop - wy0,
                    zs.start - wz0 : zs.stop - wz0,
                    xs.start - wx0 : xs.stop - wx0,
                ]
    return names, out


def render_iso(names, vox, scale=2):
    """Isometric view from the south-east; each block becomes a small 2:1 diamond."""
    Y, Z, X = vox.shape
    solid = vox != 0
    glass_id = names.index("glass") if "glass" in names else -1
    see_through = (~solid) | (vox == glass_id)
    exp_top = np.ones_like(solid)
    exp_top[:-1] = see_through[1:]
    exp_x = np.ones_like(solid)
    exp_x[:, :, :-1] = see_through[:, :, 1:]
    exp_z = np.ones_like(solid)
    exp_z[:, :-1, :] = see_through[:, 1:, :]
    vis = solid & (exp_top | exp_x | exp_z)
    y, z, x = np.nonzero(vis)
    ids = vox[y, z, x]
    order = np.argsort(x + z + y, kind="stable")
    y, z, x, ids = y[order], z[order], x[order], ids[order]
    pal = np.array([COLORS.get(n) or (255, 0, 255) for n in names], np.float64)
    col = pal[ids]
    shade = np.where(exp_top[y, z, x], 1.0, np.where(exp_x[y, z, x], 0.8, 0.65))
    col = col * shade[:, None]
    u = (x - z) + Z
    v = (x + z) // 2 - y + Y
    W = X + Z + 2
    H = (X + Z) // 2 + Y + 3
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (170, 205, 235)
    for dv in (0, 1):
        img[v + dv, u] = col.astype(np.uint8)
        img[v + dv, np.minimum(u + 1, W - 1)] = col.astype(np.uint8)
    im = Image.fromarray(img)
    return (
        im.resize(
            (im.width * scale // 2 * 2, im.height * scale // 2 * 2), Image.NEAREST
        )
        if scale != 1
        else im
    )


def level_info(world):
    with gzip.open(os.path.join(world, "level.dat")) as f:
        raw = f.read()
    return _nbt(raw)["Data"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("world")
    ap.add_argument("out")
    ap.add_argument("--box", type=int, nargs=4)
    ap.add_argument("--ylo", type=int, default=56)
    ap.add_argument("--yhi", type=int, default=176)
    args = ap.parse_args()
    d = level_info(args.world)
    print(
        "level:",
        d["LevelName"],
        "DataVersion",
        d["DataVersion"],
        "spawn",
        (d["SpawnX"], d["SpawnY"], d["SpawnZ"]),
    )
    x0, z0, x1, z1 = args.box
    names, vox = read_box(args.world, x0, z0, x1, z1, args.ylo, args.yhi)
    counts = {n: int((vox == i).sum()) for i, n in enumerate(names)}
    print("blocks:", counts)
    render_iso(names, vox, scale=1).save(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
