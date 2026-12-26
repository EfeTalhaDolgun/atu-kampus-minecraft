"""Street furniture from Overture infrastructure: parking, crossings, bus stops, gates, hedges."""

import json

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from . import blocks as B
from . import landscape as L
from .footprints import project


def _px(grid, lon, lat):
    X, Z = project(lon, lat)
    return (X - grid.x0) / grid.res - 0.5, (Z - grid.z0) / grid.res - 0.5


def load(path, grid):
    """Parse the GeoJSON into grid-space shapes."""
    gj = json.load(open(path, encoding="utf-8"))
    out = {"parking": [], "bus_stop": [], "crossing": [], "gate": [], "hedge": []}
    for f in gj["features"]:
        p, g = f["properties"], f["geometry"]
        sub, cls = p.get("subtype"), p.get("class")
        if (
            g["type"] == "Polygon"
            and sub == "transit"
            and cls in ("parking", "motorcycle_parking", "bus_station")
        ):
            out["parking"].append([_px(grid, *c[:2]) for c in g["coordinates"][0]])
        elif g["type"] == "Point":
            pt = _px(grid, *g["coordinates"][:2])
            if cls == "bus_stop":
                out["bus_stop"].append(pt)
            elif cls == "crossing":
                out["crossing"].append(pt)
            elif cls in ("lift_gate", "barrier"):
                out["gate"].append(pt)
        elif g["type"] == "LineString" and cls == "hedge":
            out["hedge"].append([_px(grid, *c[:2]) for c in g["coordinates"]])
    return out


def _axis(mask):
    """Unit (dz, dx) of the longest direction of the cells in `mask`."""
    zs, xs = np.nonzero(mask)
    if len(zs) < 3:
        return np.array([0.0, 1.0])
    c = np.cov(np.vstack([zs, xs]))
    w, v = np.linalg.eigh(c)
    return v[:, np.argmax(w)]


def _local_road_dir(road, z, x, r=10):
    Z, X = road.shape
    z0, z1, x0, x1 = max(0, z - r), min(Z, z + r + 1), max(0, x - r), min(X, x + r + 1)
    return _axis(road[z0:z1, x0:x1])


def apply_surfaces(shapes, top, cls, comp):
    """Parking lots and zebra crossings into `top`/`cls` (in place)."""
    Z, X = top.shape
    road = cls == L.ROAD
    free = comp == 0
    counts = {}

    # parking: grey concrete with white bay lines across the lot's long axis
    n = 0
    for poly in shapes["parking"]:
        img = Image.new("1", (X, Z), 0)
        ImageDraw.Draw(img).polygon(poly, fill=1)
        m = np.asarray(img, dtype=bool) & free
        if m.sum() < 20:
            continue
        d = _axis(m)
        zz, xx = np.nonzero(m)
        along = np.floor(zz * d[0] + xx * d[1]).astype(int)
        top[zz, xx] = B.idx("gray_concrete")
        line = np.mod(along, 4) == 0
        top[zz[line], xx[line]] = B.WHITE
        cls[m] = L.ROAD  # no olive trees / tufts on the lot
        n += 1
    counts["otopark"] = n

    # zebra crossings: white bars parallel to traffic, stacked across the road
    n = 0
    for px, pz in shapes["crossing"]:
        z, x = int(round(pz)), int(round(px))
        if not (8 <= z < Z - 8 and 8 <= x < X - 8):
            continue
        win = road[z - 6 : z + 7, x - 6 : x + 7]
        if win.sum() < 10:
            continue
        d = _local_road_dir(road, z, x)
        nrm = np.array([-d[1], d[0]])
        zz, xx = np.mgrid[z - 8 : z + 9, x - 8 : x + 9]
        rz, rx = zz - z, xx - x
        a = rz * d[0] + rx * d[1]
        b = rz * nrm[0] + rx * nrm[1]
        bar = (np.abs(a) <= 2) & (np.mod(np.floor(b), 2) == 0) & road[zz, xx]
        top[zz[bar], xx[bar]] = B.WHITE
        n += 1
    counts["yaya geçidi"] = n
    return counts


def apply_structures(shapes, top, cls, comp, ground, feat):
    """Bus shelters, gate posts and hedges into `feat` (in place)."""
    Z, X = top.shape
    road = cls == L.ROAD
    free = comp == 0
    counts = {}

    # bus stops: shelter beside the road (posts, glass back, slab roof, bench)
    n = 0
    for px, pz in shapes["bus_stop"]:
        z, x = int(round(pz)), int(round(px))
        if not (10 <= z < Z - 10 and 10 <= x < X - 10):
            continue
        d = _local_road_dir(road, z, x)
        nrm = np.array([-d[1], d[0]])
        # step away from the road until on free, non-road ground
        best = None
        for k in range(0, 12):
            for s in (1, -1):
                cz, cx = int(round(z + s * k * nrm[0])), int(round(x + s * k * nrm[1]))
                if free[cz, cx] and not road[cz, cx]:
                    best = (cz, cx, s)
                    break
            if best:
                break
        if not best:
            continue
        cz, cx, s = best
        y0 = int(ground[cz, cx]) + 1
        back = np.array([s * nrm[0], s * nrm[1]])  # away from the road
        for i in range(-2, 3):
            for j in range(0, 3):
                bz = int(round(cz + i * d[0] + j * back[0]))
                bx = int(round(cx + i * d[1] + j * back[1]))
                if not (0 <= bz < Z and 0 <= bx < X):
                    continue
                top[bz, bx] = B.SMOOTH
                feat[(bx, y0 + 3, bz)] = B.CANOPY  # roof
                for h in range(3):
                    feat.pop((bx, y0 + h, bz), None)
                if abs(i) == 2 and j in (0, 2):
                    for h in range(3):
                        feat[(bx, y0 + h, bz)] = B.COLUMN  # posts
                elif j == 2:
                    for h in range(3):
                        feat[(bx, y0 + h, bz)] = B.WINDOW  # glass back wall
                elif j == 1 and abs(i) <= 1:
                    feat[(bx, y0, bz)] = B.idx("dark_oak_slab")  # bench
        n += 1
    counts["durak"] = n

    # gates: red/white posts
    n = 0
    for px, pz in shapes["gate"]:
        z, x = int(round(pz)), int(round(px))
        if 0 <= z < Z and 0 <= x < X and free[z, x]:
            y0 = int(ground[z, x]) + 1
            feat[(x, y0, z)] = B.idx("red_concrete")
            feat[(x, y0 + 1, z)] = B.WHITE
            feat[(x, y0 + 2, z)] = B.idx("red_concrete")
            n += 1
    counts["bariyer"] = n

    # hedges: two blocks of leaves along the line
    n = 0
    for line in shapes["hedge"]:
        img = Image.new("1", (X, Z), 0)
        ImageDraw.Draw(img).line(line, fill=1, width=2)
        m = np.asarray(img, dtype=bool) & free & ~road
        for z, x in zip(*np.nonzero(m)):
            y0 = int(ground[z, x]) + 1
            feat[(int(x), y0, int(z))] = B.LEAVES
            feat[(int(x), y0 + 1, int(z))] = B.LEAVES
        n += 1
    counts["çit"] = n
    return counts
