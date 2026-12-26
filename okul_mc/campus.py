"""Turn the 1:1 campus schematic into a scaled, column-described world model.

Buildings are rebuilt (not voxel-upscaled): smoothed footprint, 1-block walls without
diagonal gaps, a floor every STOREY blocks, window bands, a door and a ladder shaft.
Terrain is smoothly interpolated so the scaled hills have no 3-block cliffs.
"""

from dataclasses import dataclass, field
import numpy as np
from scipy import ndimage

from . import blocks as B

STOREY = 7  # blocks per floor (photos: ground + 3 floors, ~4.5 m each at ~1.5 blocks/m)
FLOORS_PER_ORIG_BLOCK = 4 / 9  # a 9-block original building has 4 floors
TERRAIN_V = 0.5  # blocks per metre for GLB terrain heights (flattened 3x vs horizontal)
BASE_Y = 64  # world Y of the lowest original ground
FLAT_SURFACE = 63  # grass level of the flat world around the map
EDGE_FADE = 64  # blocks over which the map edge blends into the flat world
APRON = 24  # blocks over which terrain blends into building plinths

BUILDING_BLOCKS = ("white_concrete", "light_gray_concrete", "glass", "smooth_stone")
GROUND_BLOCKS = ("dirt", "grass_block")
TREE_BLOCKS = ("oak_log", "oak_leaves")

# direction -> (dz, dx) of the wall relative to the ladder, and ladder "facing"
LADDER_DIRS = {"south": (-1, 0), "north": (1, 0), "east": (0, -1), "west": (0, 1)}


def _base(name):
    return name.split("[")[0].replace("minecraft:", "")


@dataclass
class Campus:
    scale: int
    ground: np.ndarray  # [Z,X] int32 grass top Y
    comp: np.ndarray  # [Z,X] int32 building id (0 = none)
    floor: np.ndarray  # [Z,X] int32 ground-floor Y (valid where comp>0)
    top: np.ndarray  # [Z,X] int32 roof Y
    low: np.ndarray  # [Z,X] int32 wall is exposed for y > low
    win_coord: np.ndarray  # [Z,X] int32 coordinate along the wall (window pattern)
    no_window: np.ndarray  # [Z,X] bool
    door: np.ndarray  # [Z,X] bool
    ladder: np.ndarray  # [Z,X] int8 0 none, 1..4 index into LADDER_FACINGS
    trees: dict = field(default_factory=dict)  # (x,y,z) -> block state index
    spawn: tuple = (0, 0, 0)
    top_block: np.ndarray | None = None  # [Z,X] uint8 surface block (default grass)
    water_top: np.ndarray | None = None  # [Z,X] int32 water surface Y (0 = none)
    canopy: np.ndarray | None = (
        None  # [Z,X] int32 canopy slab Y outside doors (0 = none)
    )
    open_struct: np.ndarray | None = None  # [Z,X] bool roof on columns, no walls

    @property
    def shape(self):
        return self.ground.shape


LADDER_FACINGS = ("north", "south", "east", "west")


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def load_layers(a, palette):
    """Split the 1:1 schematic [Y,Z,X] into ground heights, building and tree data."""
    names = np.array([_base(p) for p in palette])
    H = a.shape[0]
    is_ground = np.isin(a, np.where(np.isin(names, GROUND_BLOCKS))[0])
    is_bld = np.isin(a, np.where(np.isin(names, BUILDING_BLOCKS))[0])
    is_tree = np.isin(a, np.where(np.isin(names, TREE_BLOCKS))[0])
    has_ground = is_ground.any(0)
    ground = np.where(has_ground, H - 1 - np.argmax(is_ground[::-1], axis=0), 0).astype(
        np.float64
    )
    if not has_ground.all():  # fill holes from nearest ground column
        idx = ndimage.distance_transform_edt(
            ~has_ground, return_distances=False, return_indices=True
        )
        ground = ground[tuple(idx)]
    fp = is_bld.any(0)
    bottom = np.argmax(is_bld, axis=0)
    roof = H - 1 - np.argmax(is_bld[::-1], axis=0)
    log_id = np.where(names == "oak_log")[0]
    tree_kind = np.where(np.isin(a, log_id), 1, 2) * is_tree
    return ground, fp, bottom, roof, tree_kind


def build(a, palette, scale=3, surface=None, buildings=None, infra=None, log=print):
    """surface: optional landscape.Surface on the world grid (GLB terrain, roads, trees).
    buildings: optional (comp [Z,X], [footprints.Building]) replacing the schematic's
    buildings; requires `surface` for floor levels."""
    ground1, fp1, bottom1, roof1, tree_kind = load_layers(a, palette)
    L, W = ground1.shape
    s = scale
    gmin = ground1.min()

    # ---- buildings at 1:1: components and per-component floor level ----
    lab1, n = ndimage.label(fp1, structure=np.ones((3, 3)))
    comp_ids = np.arange(1, n + 1)
    base1 = ndimage.median(bottom1, lab1, comp_ids) if n else np.array([])
    base1 = np.round(np.atleast_1d(base1)).astype(int)

    # ---- scale footprint smoothly ----
    fp_s = ndimage.zoom(fp1.astype(np.float32), s, order=1, mode="nearest") > 0.5
    lab_rep = np.repeat(np.repeat(lab1, s, 0), s, 1)
    Z, X = fp_s.shape
    lab_rep = lab_rep[:Z, :X]
    idx = None
    open_struct = None
    if buildings is not None:
        if surface is None:
            raise ValueError("buildings need a surface for floor levels")
        comp = buildings[0][:Z, :X].astype(np.int32)
        n = len(buildings[1])
        comp_ids = np.arange(1, n + 1)
    elif n:
        idx = ndimage.distance_transform_edt(
            lab_rep == 0, return_distances=False, return_indices=True
        )
        comp = np.where(fp_s, lab_rep[tuple(idx)], 0).astype(np.int32)
    else:
        comp = np.zeros((Z, X), np.int32)

    # ---- terrain: smooth upscale, x scale vertically ----
    if surface is not None:
        hm = ndimage.gaussian_filter(surface.height[:Z, :X], 4.0)
        terrain = BASE_Y + (hm - hm.min()) * TERRAIN_V
    else:
        g = ndimage.gaussian_filter(ground1, 1.0)
        g_s = ndimage.zoom(g, s, order=1, mode="nearest")[:Z, :X]
        terrain = BASE_Y + s * (g_s - gmin)

    # floor Y per component (floor block sits one above original ground)
    floor_of = np.zeros(n + 1, np.int32)
    if n and surface is not None:
        med = ndimage.median(terrain, comp, comp_ids)
        floor_of[1:] = np.round(np.atleast_1d(med)).astype(np.int32) + 1
    elif n:
        floor_of[1:] = BASE_Y + s * (base1 - 1 - gmin) + 1
    floor = floor_of[comp]

    # roof Y per cell: storeys from original roof height above component base
    if buildings is not None:
        storeys_of = np.array([0] + [b.floors for b in buildings[1]], np.int32)
        top = np.where(comp > 0, floor + storeys_of[comp] * STOREY, 0).astype(np.int32)
        open_of = np.array([False] + [getattr(b, "open", False) for b in buildings[1]])
        open_struct = open_of[comp]
        top = np.where(open_struct, floor + 5, top).astype(np.int32)
    else:
        top = _schem_top(comp, n, idx, roof1, base1, floor, s, Z, X)

    # ---- terrain blends into building plinths ----
    if n:
        dist, idx = ndimage.distance_transform_edt(comp == 0, return_indices=True)
        target = (floor[tuple(idx)] - 1).astype(np.float64)
        w = _smoothstep(dist / APRON)
        terrain = target + (terrain - target) * w

    # map edge fades into the flat world
    zz, xx = np.mgrid[0:Z, 0:X]
    edge = np.minimum(np.minimum(zz, Z - 1 - zz), np.minimum(xx, X - 1 - xx)).astype(
        np.float64
    )
    terrain = FLAT_SURFACE + (terrain - FLAT_SURFACE) * _smoothstep(edge / EDGE_FADE)
    ground = np.round(terrain).astype(np.int32)
    ground = np.where(comp > 0, floor - 1, ground)
    ground = limit_slope(ground, comp > 0)

    # ---- exposure: a wall is visible above the lowest neighbouring roof ----
    inside = comp > 0
    cmax = ndimage.maximum_filter(comp, size=3, mode="constant", cval=0)
    cmin = ndimage.minimum_filter(comp, size=3, mode="constant", cval=0)
    boundary = inside & ((cmax != comp) | (cmin != comp))
    top_in = np.where(inside, top, np.iinfo(np.int32).max)
    nmin = ndimage.minimum_filter(
        top_in, size=3, mode="constant", cval=np.iinfo(np.int32).max
    )
    low = np.where(boundary, floor, np.minimum(nmin, top))
    low = np.where(inside, np.maximum(low, floor), 0).astype(np.int32)

    win_coord = facade_coordinate(inside, zz, xx)

    door = np.zeros((Z, X), bool)
    ladder = np.zeros((Z, X), np.int8)
    no_window = np.zeros((Z, X), bool)
    full_wall = boundary  # exposed from the floor up
    spawn = (X // 2, int(ground[Z // 2, X // 2]) + 1, Z // 2)
    best_area = -1
    objs = ndimage.find_objects(comp)
    for cid, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        z0, x0 = sl[0].start, sl[1].start
        m = comp[sl] == cid
        fw = full_wall[sl] & m
        cz, cx = np.argwhere(m).mean(0)
        door_cell = _place_door(m, fw, cz, cx)
        if door_cell is not None:
            dz, dx, oz, ox = door_cell
            for k in (-1, 0, 1):
                zz_, xx_ = dz + k * abs(ox), dx + k * abs(oz)
                if 0 <= zz_ < m.shape[0] and 0 <= xx_ < m.shape[1] and fw[zz_, xx_]:
                    door[z0 + zz_, x0 + xx_] = True
            area = int(m.sum())
            if area > best_area:
                best_area = area
                sz, sx = z0 + dz + 4 * oz, x0 + dx + 4 * ox
                sz = int(np.clip(sz, 0, Z - 1))
                sx = int(np.clip(sx, 0, X - 1))
                spawn = (sx, int(ground[sz, sx]) + 1, sz)
        lad = _place_ladder(m, fw, door[sl], top[sl], floor[sl])
        if lad is not None:
            lz, lx, facing, wz, wx = lad
            ladder[z0 + lz, x0 + lx] = LADDER_FACINGS.index(facing) + 1
            no_window[z0 + wz, x0 + wx] = True

    canopy = np.zeros((Z, X), np.int32)
    for dz_, dx_ in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        for k in (1, 2):
            src = neighbor(door, -dz_ * k, -dx_ * k)  # door cell k steps behind
            out = src & ~inside
            canopy = np.where(
                out & (canopy == 0), neighbor(floor, -dz_ * k, -dx_ * k, 0) + 5, canopy
            )

    top_block = np.full((Z, X), B.GRASS, np.uint8)
    water_top = np.zeros((Z, X), np.int32)
    if surface is not None:
        from . import ground as G
        from . import landscape as Lnd

        cls = surface.cls[:Z, :X].copy()
        top_block, veg_dark = G.classify_cover(surface.rgb[:Z, :X], cls, inside)
        if infra is not None:
            from . import infra as I

            counts = I.apply_surfaces(infra, top_block, cls, comp)
        if surface.water_level is not None:
            wl = int(
                round(BASE_Y + (surface.water_level - surface.height.min()) * TERRAIN_V)
            )
            wet = (cls == Lnd.WATER) & ~inside
            water_top = np.where(wet, wl, 0).astype(np.int32)
            ground = np.where(wet, np.minimum(ground, wl - 2), ground)
            top_block = np.where(wet, B.DIRT, top_block).astype(np.uint8)
        top_block = np.where(inside, B.DIRT, top_block).astype(np.uint8)
        h_scale = 1.0 / surface.res
        trees, top_block, n_glb, n_olive = G.place_features(
            ground,
            top_block,
            comp,
            cls,
            surface.trees,
            veg_dark,
            h_scale,
            surface.to_cell,
        )
        log(f"  ağaç: {n_glb} GLB + {n_olive} zeytin/çalı, özellik bloğu {len(trees)}")
        if infra is not None:
            counts.update(I.apply_structures(infra, top_block, cls, comp, ground, trees))
            log("  altyapı: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    else:
        trees = {
            p: (B.LOG if k == "log" else B.LEAVES)
            for p, k in _scale_trees(tree_kind, ground1, ground, s).items()
        }

    return Campus(
        scale=s,
        ground=ground,
        comp=comp,
        floor=floor.astype(np.int32),
        top=top,
        low=low,
        win_coord=win_coord,
        no_window=no_window,
        door=door,
        ladder=ladder,
        trees=trees,
        spawn=spawn,
        top_block=top_block,
        water_top=water_top,
        canopy=canopy,
        open_struct=open_struct,
    )


def _schem_top(comp, n, idx, roof1, base1, floor, s, Z, X):
    """Roof Y from the schematic's original roof heights (storeys above the base)."""
    roof_rep = np.repeat(np.repeat(roof1, s, 0), s, 1)[:Z, :X]
    if n:  # cells added by footprint smoothing take the nearest original roof
        roof_rep = roof_rep[tuple(idx)]
    base_rep = np.zeros(n + 1, np.int32)
    if n:
        base_rep[1:] = base1
    storeys = np.maximum(
        1, np.round((roof_rep - base_rep[comp]) * FLOORS_PER_ORIG_BLOCK)
    ).astype(np.int32)
    return np.where(comp > 0, floor + storeys * STOREY, 0).astype(np.int32)


def neighbor(arr, dz, dx, fill=False):
    """out[z, x] = arr[z + dz, x + dx]; `fill` where that is outside the array."""
    out = np.full_like(arr, fill)
    H, W = arr.shape
    out[max(0, -dz) : H - max(0, dz), max(0, -dx) : W - max(0, dx)] = arr[
        max(0, dz) : H - max(0, -dz), max(0, dx) : W - max(0, -dx)
    ]
    return out


CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)


def facade_coordinate(inside, zz, xx, sigma=2.0):
    """Coordinate along the wall: position projected on the local wall tangent.

    The tangent comes from the gradient of the blurred footprint, so straight, diagonal
    and curved walls all get an evenly spaced window rhythm."""
    f = ndimage.gaussian_filter(inside.astype(np.float32), sigma)
    gz, gx = np.gradient(f)
    norm = np.hypot(gz, gx) + 1e-9
    tz, tx = gx / norm, -gz / norm
    return np.floor(zz * tz + xx * tx).astype(np.int32)


def limit_slope(h, fixed, max_iter=400):
    """Raise free cells until none is more than 1 below a 4-neighbour (walkable terrain).

    Fill-only, so it always converges (to the smallest such surface above h). Fixed
    cells (building plinths) are never changed.
    """
    h = h.astype(np.int32).copy()
    for _ in range(max_iter):
        hi = ndimage.maximum_filter(h, footprint=CROSS, mode="nearest") - 1
        new = np.where(fixed, h, np.maximum(h, hi))
        if np.array_equal(new, h):
            break
        h = new
    return h


def _place_door(m, fw, cz, cx):
    """Full-height wall cell with outside in front and floor space behind, nearest the
    centroid; south side preferred. Returns (z, x, out_dz, out_dx)."""
    room = m & ~fw
    for oz, ox in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        cand = fw & ~neighbor(m, oz, ox) & neighbor(room, -oz, -ox)
        pts = np.argwhere(cand)
        if len(pts) == 0:
            continue
        along = pts[:, 0] * oz + pts[:, 1] * ox
        pts = pts[along >= along.max() - 2]
        d = (pts[:, 0] - cz) ** 2 + (pts[:, 1] - cx) ** 2
        z, x = pts[np.argmin(d)]
        return int(z), int(x), oz, ox
    return None


def _place_ladder(m, fw, door, top, floor):
    """Interior cell of a multi-storey part, backed by a solid (non-door) wall."""
    interior = m & ~fw & ((top - floor) > STOREY)
    for facing, (dz, dx) in LADDER_DIRS.items():
        cand = np.argwhere(interior & neighbor(fw & ~door, dz, dx))
        if len(cand):
            z, x = cand[len(cand) // 2]
            return int(z), int(x), facing, int(z + dz), int(x + dx)
    return None


def _scale_trees(tree_kind, ground1, ground_s, s):
    trees = {}
    if not tree_kind.any():
        return trees
    lab, n = ndimage.label(tree_kind > 0, structure=np.ones((3, 3, 3)))
    for sl_i, sl in enumerate(ndimage.find_objects(lab), start=1):
        part = lab[sl] == sl_i
        ys, zs, xs = np.nonzero(part)
        ys += sl[0].start
        zs += sl[1].start
        xs += sl[2].start
        kinds = tree_kind[ys, zs, xs]
        logs = kinds == 1
        if logs.any():
            bz, bx = int(np.median(zs[logs])), int(np.median(xs[logs]))
            y0 = ys[logs].min()
        else:
            bz, bx = int(np.median(zs)), int(np.median(xs))
            y0 = ys.min()
        gz = min(bz * s + s // 2, ground_s.shape[0] - 1)
        gx = min(bx * s + s // 2, ground_s.shape[1] - 1)
        base = int(ground_s[gz, gx]) + 1
        for y, z, x, k in zip(ys, zs, xs, kinds):
            name = "log" if k == 1 else "leaves"
            for a in range(s):
                for b in range(s):
                    for c in range(s):
                        p = (x * s + c, base + (y - y0) * s + a, z * s + b)
                        if name == "log" or p not in trees:
                            trees[p] = name
    return trees
