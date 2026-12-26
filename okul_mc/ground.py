"""Ground cover, trees and plants from the GLB landscape layers and aerial colours."""

import numpy as np
from scipy import ndimage

from . import blocks as B
from . import landscape as L

H_SCALE_DEFAULT = 1.51  # blocks per metre horizontally (set by caller)


def _hash(z, x, salt=0):
    """Deterministic per-cell pseudo-random value in [0,1)."""
    h = (
        (z.astype(np.int64) * 73856093)
        ^ (x.astype(np.int64) * 19349663)
        ^ (salt * 83492791)
    )
    h = (h ^ (h >> 13)) * 1274126177
    return ((h ^ (h >> 16)) & 0xFFFF) / 65536.0


def classify_cover(rgb, cls, building, near_building_px=10):
    """Return top-block index per cell. Roads/paths/paved come from the GLB layers;
    everything else is classified from the (smoothed) aerial colour."""
    Z, X = cls.shape
    zz, xx = np.mgrid[0:Z, 0:X]
    sm = np.stack(
        [
            ndimage.median_filter(rgb[..., i].astype(np.float32), size=5)
            for i in range(3)
        ],
        -1,
    )
    r, g, b = sm[..., 0], sm[..., 1], sm[..., 2]
    v = sm.mean(-1)
    warm = r - b
    top = np.full((Z, X), B.GRASS, np.uint8)

    bare = (v > 150) & (warm > 25)
    top[bare] = B.idx("coarse_dirt")
    bright_gray = (v > 175) & (warm <= 25)
    top[bright_gray] = B.idx("light_gray_concrete_powder")
    red = (r - g > 35) & (v > 70) & (v < 190)
    top[red] = B.idx("red_terracotta")
    blue = (b - r > 15) & (v > 80)
    top[blue] = B.idx("light_blue_terracotta")
    turf = (g - r > 25) & (g - b > 30) & (v > 80)  # saturated sports turf only
    top[turf] = B.idx("moss_block")

    # dark = shadow next to buildings, vegetation elsewhere (stays grass, trees added later)
    dark = v < 45
    near = ndimage.binary_dilation(building, iterations=near_building_px)
    shadow = dark & near
    if shadow.any():
        idx = ndimage.distance_transform_edt(
            shadow, return_distances=False, return_indices=True
        )
        top = top[tuple(idx)]

    # GLB layers override aerial classification
    paved = cls == L.PAVED
    terrazzo = _hash(zz, xx, 1)
    pv = np.where(
        terrazzo < 0.65,
        B.idx("smooth_sandstone"),
        np.where(terrazzo < 0.85, B.idx("sandstone"), B.idx("packed_mud")),
    )
    top = np.where(paved & (warm > 15), pv, top)
    top = np.where(paved & (warm <= 15), B.SMOOTH, top)
    path = cls == L.PATH
    top = np.where(path & (warm > 30) & (v > 110), B.idx("dirt_path"), top)
    top = np.where(path & ~((warm > 30) & (v > 110)), B.idx("cobbled_deepslate"), top)
    top = np.where(cls == L.ROAD, B.idx("gray_concrete"), top)
    top = np.where(np.isin(cls, (L.BRIDGE, L.QUAY)), B.idx("stone_bricks"), top)
    return top.astype(np.uint8), dark & ~near


LEAF_KINDS = (B.LEAVES, B.idx("dark_oak_leaves"), B.idx("azalea_leaves"))


def _put_tree(feat, x, z, y0, trunk_h, cr_h, cr_v, leaves, salt):
    """Trunk + ellipsoid crown with a few random holes. Coordinates in blocks."""
    cy = y0 + trunk_h + cr_v * 0.6
    rh = int(np.ceil(cr_h))
    rv = int(np.ceil(cr_v))
    for dy in range(-rv, rv + 1):
        for dz in range(-rh, rh + 1):
            for dx in range(-rh, rh + 1):
                d = (
                    (dx / max(cr_h, 0.5)) ** 2
                    + (dz / max(cr_h, 0.5)) ** 2
                    + (dy / max(cr_v, 0.5)) ** 2
                )
                if d > 1.0:
                    continue
                if (
                    d > 0.6
                    and _hash(np.array(x + dx), np.array(z + dz + 7 * dy), salt) < 0.25
                ):
                    continue
                p = (x + dx, int(round(cy + dy)), z + dz)
                feat.setdefault(p, leaves)
    for k in range(int(trunk_h + cr_v * 0.6) + 1):
        feat[(x, y0 + k, z)] = B.LOG


def place_features(ground, top, comp, cls, trees, veg_dark, h_scale, to_cell, seed=7):
    """Trees (GLB + olive groves from dark aerial blobs), tree pits and plants.
    Returns {(x, y, z): state} and a possibly modified `top`."""
    Z, X = ground.shape
    feat = {}
    occupied = comp > 0
    # merge leaf blobs that belong to the same trunk position (within 1.5 m)
    pts = {}
    for t in trees:
        key = (round(t.x / 1.5), round(t.z / 1.5))
        if key in pts:
            o = pts[key]
            o.crown_lo = min(o.crown_lo, t.crown_lo)
            o.crown_hi = max(o.crown_hi, t.crown_hi)
            o.radius = max(o.radius, t.radius)
            o.base = min(o.base, t.base)
        else:
            pts[key] = t
    n_glb = 0
    for i, t in enumerate(pts.values()):
        z, x = to_cell(t.x, t.z)
        if not (2 <= z < Z - 2 and 2 <= x < X - 2) or occupied[z, x]:
            continue
        y0 = int(ground[z, x]) + 1
        trunk = max(2, int(round((t.crown_lo - t.base) * h_scale)))
        cr_v = max(1.5, (t.crown_hi - t.crown_lo) * h_scale / 2)
        cr_h = max(1.5, min(4.0, t.radius * h_scale))
        if (
            cls[z, x] == L.PAVED or cls[z, x] == L.PATH
        ):  # square tree pit like the courtyard
            for dz in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    top[z + dz, x + dx] = B.idx("coarse_dirt")
                    if (dz or dx) and _hash(
                        np.array(x + dx), np.array(z + dz), 3
                    ) < 0.5:
                        feat[(x + dx, y0, z + dz)] = (
                            B.idx("dead_bush")
                            if _hash(np.array(x), np.array(z + dz), 4) < 0.3
                            else B.idx("grass")
                        )
        _put_tree(feat, x, z, y0, trunk, cr_h, cr_v, LEAF_KINDS[t.kind % 3], i)
        n_glb += 1

    # olive groves / scrub: dark blobs away from buildings and paved surfaces
    natural = (cls == L.NATURAL) & ~ndimage.binary_dilation(occupied, iterations=4)
    lab, n = ndimage.label(veg_dark & natural)
    n_olive = 0
    if n:
        sizes = ndimage.sum(np.ones_like(lab), lab, range(1, n + 1))
        cents = ndimage.center_of_mass(np.ones_like(lab), lab, range(1, n + 1))
        for k, ((cz, cx), sz) in enumerate(zip(cents, sizes)):
            if sz < 6:
                continue
            spots = [(int(cz), int(cx))]
            if sz > 120:  # scrub patch: scatter bushes over it
                zs, xs = np.nonzero(lab == k + 1)
                sel = _hash(zs, xs, 11) < 1 / 30
                spots = list(zip(zs[sel], xs[sel]))
            for z, x in spots:
                if not (2 <= z < Z - 2 and 2 <= x < X - 2):
                    continue
                y0 = int(ground[z, x]) + 1
                small = sz > 120
                _put_tree(
                    feat,
                    x,
                    z,
                    y0,
                    1 if small else 2,
                    1.5 if small else 2.2,
                    1.2 if small else 1.8,
                    B.idx("azalea_leaves") if small else B.idx("dark_oak_leaves"),
                    k,
                )
                n_olive += 1

    # grass tufts and dry bushes on natural grass
    zz, xx = np.mgrid[0:Z, 0:X]
    hv = _hash(zz, xx, 21)
    tuft = (top == B.GRASS) & ~occupied & (hv < 0.12)
    dry = (top == B.idx("coarse_dirt")) & ~occupied & (hv < 0.02)
    for m, block in ((tuft, B.idx("grass")), (dry, B.idx("dead_bush"))):
        for z, x in zip(*np.nonzero(m)):
            feat.setdefault((int(x), int(ground[z, x]) + 1, int(z)), block)
    return feat, top, n_glb, n_olive
