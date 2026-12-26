"""ATÜ kampüs schematic'ini x3 ölçekli, oynanabilir bir Minecraft dünyasına çevirir.

Kullanım:
    python build_world.py <okul_kampus.schem> <cikti_klasoru> [--scale 3] [--crop z0 z1 x0 x1]
"""

import argparse
import os
import sys
import time

import numpy as np
from PIL import Image

from okul_mc import schem, campus, world


BLOCK_COLORS = {
    "grass_block": (140, 150, 80), "dirt": (134, 96, 67), "coarse_dirt": (119, 85, 59),
    "smooth_stone": (160, 160, 160), "gray_concrete": (55, 58, 62),
    "smooth_sandstone": (216, 203, 155), "sandstone": (210, 195, 145), "packed_mud": (142, 106, 79),
    "cobbled_deepslate": (77, 77, 80), "dirt_path": (148, 121, 65), "red_terracotta": (143, 61, 47),
    "light_blue_terracotta": (113, 108, 137), "moss_block": (89, 109, 45),
    "stone_bricks": (122, 121, 122), "light_gray_concrete_powder": (154, 154, 148),
    "water": (50, 80, 200),
}


def render_top(c, path=None, size=None):
    """Kuşbakışı renkli önizleme (yüzey blokları, binalar, ağaçlar, gölge)."""
    from okul_mc import blocks as B
    Z, X = c.shape
    h = np.where(c.comp > 0, c.top, c.ground).astype(np.float64)
    shade = np.clip(1.0 + (np.roll(h, 1, 1) - h) * 0.08, 0.6, 1.3)
    names = [st["Name"].replace("minecraft:", "") for st in B.STATES]
    lut = np.array([BLOCK_COLORS.get(n, (95, 160, 70)) for n in names], np.float64)
    tb = c.top_block if c.top_block is not None else np.full((Z, X), B.GRASS, np.uint8)
    img = lut[tb]
    if c.water_top is not None:
        img[c.water_top > 0] = BLOCK_COLORS["water"]
    roof = c.comp > 0
    img[roof] = (190, 190, 195)
    img[roof & (c.low < c.top)] = (245, 245, 245)
    img[c.door] = (120, 70, 30)
    img *= shade[..., None]
    for (x, y, z), k in c.trees.items():
        if 0 <= z < Z and 0 <= x < X and k not in B.PLANTS:
            img[z, x] = (100, 70, 40) if k == B.LOG else (40, 100, 35)
    sx, _, sz = c.spawn
    img[max(0, sz - 3):sz + 4, max(0, sx - 3):sx + 4] = (220, 30, 30)
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    if size:
        im = im.resize(size, Image.LANCZOS)
    if path:
        im.save(path)
    return im


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("schem")
    ap.add_argument("out")
    ap.add_argument("--scale", type=int, default=3)
    ap.add_argument("--crop", type=int, nargs=4, metavar=("Z0", "Z1", "X0", "X1"))
    ap.add_argument("--name", default="ATU Kampus x3")
    ap.add_argument("--glb", help="OpenGeoWorld GLB: zemin, yollar, ağaçlar, uydu rengi")
    ap.add_argument("--buildings", help="Overture GeoJSON bina sınırları (--glb gerekir)")
    ap.add_argument("--infra", help="Overture GeoJSON altyapı: otopark, durak, geçit (--glb gerekir)")
    ap.add_argument("--floors", default="binalar.json",
                    help="kat sayısı düzeltme dosyası (yoksa oluşturulur)")
    args = ap.parse_args(argv)

    t0 = time.time()
    a, pal, _ = schem.load(args.schem)
    if args.crop:
        z0, z1, x0, x1 = args.crop
        a = a[:, z0:z1, x0:x1]
    print(f"schematic {a.shape[2]}x{a.shape[1]} (h {a.shape[0]}) yüklendi", flush=True)
    surface = None
    if args.glb:
        if args.crop:
            sys.exit("--glb ile --crop birlikte kullanılamaz")
        from okul_mc import landscape
        grid = landscape.world_grid(a.shape[2], a.shape[1], args.scale)
        print("GLB raster'lanıyor...", flush=True)
        surface = landscape.from_glb(args.glb, grid)
    buildings = None
    if args.buildings:
        if surface is None:
            sys.exit("--buildings için --glb gerekir")
        from okul_mc import footprints
        comp, blist = footprints.load(args.buildings, grid, args.floors)
        if not os.path.exists(args.floors):
            footprints.write_overrides(args.floors, blist)
            print(f"kat listesi yazıldı: {args.floors}", flush=True)
        print(f"Overture: {len(blist)} bina", flush=True)
        buildings = (comp, blist)
    infra = None
    if args.infra:
        if surface is None:
            sys.exit("--infra için --glb gerekir")
        from okul_mc import infra as infra_mod
        infra = infra_mod.load(args.infra, grid)
    c = campus.build(a, pal, scale=args.scale, surface=surface, buildings=buildings, infra=infra)
    n_b = int(c.comp.max())
    print(
        f"model: {c.shape[1]}x{c.shape[0]} blok, {n_b} bina, {len(c.trees)} özellik bloğu, "
        f"kapı hücresi {int(c.door.sum())}, merdiven {int((c.ladder > 0).sum())}, "
        f"spawn {c.spawn}",
        flush=True,
    )
    os.makedirs(args.out, exist_ok=True)
    preview = render_top(c, os.path.join(args.out, "onizleme.png"))
    icon = preview.crop(_icon_box(c)).resize((64, 64), Image.LANCZOS)

    def prog(done, total):
        print(f"  chunk {done}/{total} ({time.time() - t0:.0f} sn)", flush=True)

    world.write_world(c, args.out, name=args.name, icon=icon, progress=prog)
    print(f"bitti: {args.out} ({time.time() - t0:.0f} sn)")
    return c


def _icon_box(c):
    zs, xs = np.nonzero(c.comp > 0)
    if len(zs) == 0:
        return (0, 0, c.shape[1], c.shape[0])
    cz, cx = int(zs.mean()), int(xs.mean())
    r = max(zs.max() - zs.min(), xs.max() - xs.min()) // 2 + 20
    return (
        max(0, cx - r),
        max(0, cz - r),
        min(c.shape[1], cx + r),
        min(c.shape[0], cz + r),
    )


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
