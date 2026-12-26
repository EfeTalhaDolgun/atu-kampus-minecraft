"""Building footprints from Overture Maps GeoJSON (OSM + Microsoft ML buildings).

Polygons are projected to the GLB frame (metres, X east, -Z north, origin = campus
centre) and rasterized onto the world grid. Floors come from the data where present,
otherwise from size; a JSON override file can set floors per building.
"""

import json
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ORIGIN = (37.04206168574166, 35.38600611024452)  # lat, lon of the GLB origin


@dataclass
class Building:
    id: str
    name: str
    cls: str
    floors: int
    source_floors: int | None
    area_m2: float
    open: bool = False  # canopy / covered walkway: roof on columns, no walls


def _metres_per_degree(lat):
    phi = np.radians(lat)
    mlat = 111132.92 - 559.82 * np.cos(2 * phi) + 1.175 * np.cos(4 * phi)
    mlon = 111412.84 * np.cos(phi) - 93.5 * np.cos(3 * phi)
    return mlat, mlon


def project(lon, lat, origin=ORIGIN):
    """lon/lat -> GLB metres (X east, Z south)."""
    mlat, mlon = _metres_per_degree(origin[0])
    return (lon - origin[1]) * mlon, -(lat - origin[0]) * mlat


def guess_floors(area_m2, half_width_m, source_floors, name="", cls=""):
    if source_floors:
        return int(source_floors)
    n = name.lower()
    if cls == "roof":
        return 1  # canopy
    if "spor" in n or "salon" in n:
        return 2  # tall single hall
    if "sığınak" in n or "siginak" in n or "kapı" in n or "kapisi" in n:
        return 1
    if half_width_m < 3.0 or area_m2 < 150:
        return 1  # kiosks, sheds, covered walkways
    if area_m2 < 600:
        return 2
    return 4  # campus blocks (photos: ground + 3 floors)


def load(geojson_path, grid, overrides_path=None):
    """Return (comp [nz,nx] int32, [Building]) with comp ids 1..n."""
    gj = json.load(open(geojson_path, encoding="utf-8"))
    overrides = {}
    if overrides_path and os.path.exists(overrides_path):
        for b in json.load(open(overrides_path, encoding="utf-8")):
            overrides[b["id"]] = b
    canvas = Image.new("I", (grid.nx, grid.nz), 0)
    draw = ImageDraw.Draw(canvas)
    feats = []
    for f in gj["features"]:
        g = f["geometry"]
        polys = (
            [g["coordinates"]]
            if g["type"] == "Polygon"
            else g["coordinates"]
            if g["type"] == "MultiPolygon"
            else []
        )
        if polys:
            feats.append((f, polys))

    # draw larger buildings first so small ones on top keep their own id
    def area(polys):
        tot = 0.0
        for poly in polys:
            xs, zs = zip(*(project(*c[:2]) for c in poly[0]))
            tot += 0.5 * abs(np.dot(xs, np.roll(zs, 1)) - np.dot(zs, np.roll(xs, 1)))
        return tot

    feats.sort(key=lambda fp: -area(fp[1]))
    out = []
    for i, (f, polys) in enumerate(feats, start=1):
        p = f["properties"]
        for poly in polys:
            for k, ring in enumerate(poly):
                pts = []
                for c in ring:
                    X, Z = project(*c[:2])
                    pts.append(
                        ((X - grid.x0) / grid.res - 0.5, (Z - grid.z0) / grid.res - 0.5)
                    )
                draw.polygon(pts, fill=i if k == 0 else 0)
        names = p.get("names") if isinstance(p.get("names"), dict) else {}
        out.append(
            Building(
                id=f.get("id") or p.get("id") or str(i),
                name=(names or {}).get("primary") or "",
                cls=p.get("class") or "",
                floors=0,
                source_floors=p.get("num_floors"),
                area_m2=area(polys),
            )
        )
    comp = np.asarray(canvas, dtype=np.int32).copy()
    # half-width per building (max inscribed radius) for the floor guess
    dist = ndimage.distance_transform_edt(comp > 0) * grid.res
    present = np.unique(comp[comp > 0])
    hw = ndimage.maximum(dist, comp, present) if len(present) else []
    hw_of = dict(zip(present.tolist(), np.atleast_1d(hw).tolist()))
    for i, b in enumerate(out, start=1):
        b.floors = guess_floors(
            b.area_m2, hw_of.get(i, 0.0), b.source_floors, b.name, b.cls
        )
        b.open = b.cls == "roof"
        if b.id in overrides and overrides[b.id].get("floors") is not None:
            b.floors = int(overrides[b.id]["floors"])  # 0 = building does not exist
    # drop ids with no cells or floors == 0 (removed by the user), renumber 1..n
    keep = [i for i in range(1, len(out) + 1) if i in hw_of and out[i - 1].floors > 0]
    remap = np.zeros(len(out) + 1, np.int32)
    remap[keep] = np.arange(1, len(keep) + 1)
    comp = remap[comp]
    return comp, [out[i - 1] for i in keep]


def write_overrides(path, buildings):
    """Editable list: change "floors" and rebuild."""
    buildings = sorted(buildings, key=lambda b: -b.area_m2)
    rows = [
        {
            "no": k,
            "id": b.id,
            "name": b.name,
            "class": b.cls,
            "area_m2": round(b.area_m2),
            "floors": b.floors,
            "data_floors": b.source_floors,
        }
        for k, b in enumerate(buildings, start=1)
    ]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
