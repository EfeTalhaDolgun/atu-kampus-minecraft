"""Landscape layers from an OpenGeoWorld GLB, rasterized onto the world grid.

The GLB frame is metres, X east, -Z north, origin at the campus centre. The campus
schematic covers [-EXTENT, EXTENT] in both axes (verified by footprint alignment).
"""

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import glb as glbmod

EXTENT = 715.0

# surface classes (painted in increasing priority)
NATURAL, PATH, PAVED, ROAD, BRIDGE, QUAY, WATER = range(7)
_MESH_CLASS = {
    "path": PATH,
    "paved": PAVED,
    "road": ROAD,
    "bridge": BRIDGE,
    "quay": QUAY,
}


@dataclass
class Tree:
    x: float  # metres
    z: float
    base: float  # ground height (m)
    crown_lo: float
    crown_hi: float
    radius: float
    kind: int  # leaves material index 0..2


@dataclass
class Surface:
    height: np.ndarray  # [Z,X] terrain height, metres
    cls: np.ndarray  # [Z,X] uint8 surface class
    rgb: np.ndarray  # [Z,X,3] uint8 aerial colour
    water_level: float | None
    trees: list = field(default_factory=list)
    res: float = 1.0
    x0: float = -EXTENT
    z0: float = -EXTENT

    def to_cell(self, xm, zm):
        return (int((zm - self.z0) / self.res), int((xm - self.x0) / self.res))


def world_grid(schem_w, schem_l, scale):
    res = 2 * EXTENT / (schem_w * scale)
    return glbmod.Grid(-EXTENT, -EXTENT, res, schem_l * scale, schem_w * scale)


def _components(tri, nverts):
    """Connected components of a triangle mesh (by shared vertices)."""
    rows = np.repeat(tri[:, 0], 2)
    cols = tri[:, 1:].ravel()
    m = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(nverts, nverts))
    _, lab = connected_components(m, directed=False)
    return lab


def _trees(prims):
    trunks = [p for p in prims if p.material == "tree-trunk"]
    leaves = [p for p in prims if p.material.startswith("tree-leaves")]
    trunk_pts = []
    for p in trunks:
        lab = _components(p.tri, len(p.pos))
        used = np.unique(p.tri)
        for c in np.unique(lab[used]):
            v = p.pos[lab == c]
            trunk_pts.append((v[:, 0].mean(), v[:, 2].mean(), v[:, 1].min()))
    trunk_pts = np.array(trunk_pts) if trunk_pts else np.zeros((0, 3))
    out = []
    for p in leaves:
        kind = int(p.material.rsplit("-", 1)[-1]) if p.material[-1].isdigit() else 0
        lab = _components(p.tri, len(p.pos))
        used = np.unique(p.tri)
        for c in np.unique(lab[used]):
            v = p.pos[lab == c]
            cx, cz = v[:, 0].mean(), v[:, 2].mean()
            r = float(np.sqrt(((v[:, 0] - cx) ** 2 + (v[:, 2] - cz) ** 2).max()))
            base = v[:, 1].min() - 2.0
            if len(trunk_pts):
                d = (trunk_pts[:, 0] - cx) ** 2 + (trunk_pts[:, 1] - cz) ** 2
                k = int(np.argmin(d))
                if d[k] < 4.0:
                    base = trunk_pts[k, 2]
            out.append(
                Tree(
                    cx,
                    cz,
                    float(base),
                    float(v[:, 1].min()),
                    float(v[:, 1].max()),
                    r,
                    kind,
                )
            )
    return out


def from_glb(path, grid: glbmod.Grid, log=print):
    g = glbmod.GLB(path)
    prims = list(g.prims())
    ex = g.origin()
    height = rgb = None
    cls = np.zeros((grid.nz, grid.nx), np.uint8)
    for p in prims:
        if p.node == "terrain":
            log(f"  zemin: {len(p.tri)} üçgen")
            H, UV, hit = grid.rasterize(p.pos, p.tri, values=p.uv)
            if not hit.all():  # fill gaps from nearest rasterized cell
                idx = ndimage.distance_transform_edt(
                    ~hit, return_distances=False, return_indices=True
                )
                H = H[tuple(idx)]
                UV = UV[tuple(idx)]
            height = H
            rgb = (
                glbmod.sample_texture(g.image(p.image), UV)
                if p.image is not None
                else np.full(H.shape + (3,), 110, np.uint8)
            )
    if height is None:
        raise ValueError("GLB has no terrain mesh")
    order = sorted(
        (p for p in prims if p.material in _MESH_CLASS or p.node == "quays"),
        key=lambda p: _MESH_CLASS.get(p.material, QUAY),
    )
    for p in order:
        c = _MESH_CLASS.get(p.material, QUAY)
        _, _, hit = grid.rasterize(p.pos, p.tri)
        cls[hit] = np.maximum(cls[hit], c)
        log(f"  {p.material}: {int(hit.sum())} hücre")
    water_level = None
    for p in prims:
        if p.node == "water":
            _, _, hit = grid.rasterize(p.pos, p.tri)
            cls[hit] = WATER
            water_level = float(p.pos[:, 1].mean())
    trees = _trees(prims)
    log(f"  ağaç: {len(trees)}")
    return Surface(
        height=height,
        cls=cls,
        rgb=rgb,
        water_level=water_level,
        trees=trees,
        res=grid.res,
        x0=grid.x0,
        z0=grid.z0,
    )
