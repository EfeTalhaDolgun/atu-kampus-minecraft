"""Read an OpenGeoWorld GLB (glTF Y-up, metres, X east, -Z north) and rasterize it top-down."""

import io
import json
import struct
from dataclasses import dataclass

import numpy as np
from PIL import Image

_CT = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


@dataclass
class Prim:
    node: str
    material: str
    pos: np.ndarray  # [N,3] float64 (x, y, z) metres
    tri: np.ndarray  # [T,3] int64
    uv: np.ndarray | None  # [N,2]
    image: int | None
    color: tuple | None


class GLB:
    def __init__(self, path):
        b = open(path, "rb").read()
        magic, _, _ = struct.unpack_from("<4sII", b, 0)
        if magic != b"glTF":
            raise ValueError("not a GLB file")
        clen = struct.unpack_from("<I", b, 12)[0]
        self.json = json.loads(b[20 : 20 + clen])
        off = 20 + clen
        blen = struct.unpack_from("<I", b, off)[0]
        self.bin = b[off + 8 : off + 8 + blen]
        self._images = {}

    def accessor(self, i):
        a = self.json["accessors"][i]
        bv = self.json["bufferViews"][a["bufferView"]]
        dt = np.dtype(_CT[a["componentType"]])
        nc = _NC[a["type"]]
        start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride", 0) or dt.itemsize * nc
        raw = np.frombuffer(
            self.bin,
            np.uint8,
            count=stride * (a["count"] - 1) + dt.itemsize * nc,
            offset=start,
        )
        if stride == dt.itemsize * nc:
            return raw.view(dt).reshape(a["count"], nc) if nc > 1 else raw.view(dt)
        out = np.lib.stride_tricks.as_strided(
            raw, (a["count"], dt.itemsize * nc), (stride, 1)
        )
        out = np.ascontiguousarray(out).view(dt)
        return out.reshape(a["count"], nc) if nc > 1 else out.ravel()

    def image(self, i):
        if i not in self._images:
            im = self.json["images"][i]
            bv = self.json["bufferViews"][im["bufferView"]]
            o = bv.get("byteOffset", 0)
            self._images[i] = np.asarray(
                Image.open(io.BytesIO(self.bin[o : o + bv["byteLength"]])).convert(
                    "RGB"
                )
            )
        return self._images[i]

    def prims(self):
        j = self.json
        for n in j["nodes"]:
            if "mesh" not in n:
                continue
            m = (
                n.get("matrix")
                or n.get("translation")
                or n.get("rotation")
                or n.get("scale")
            )
            if m:
                raise NotImplementedError("node transforms are not supported")
            for p in j["meshes"][n["mesh"]]["primitives"]:
                if p.get("mode", 4) != 4:
                    continue
                pos = self.accessor(p["attributes"]["POSITION"]).astype(np.float64)
                tri = (
                    self.accessor(p["indices"]).astype(np.int64).reshape(-1, 3)
                    if "indices" in p
                    else np.arange(len(pos)).reshape(-1, 3)
                )
                uv = (
                    self.accessor(p["attributes"]["TEXCOORD_0"]).astype(np.float64)
                    if "TEXCOORD_0" in p["attributes"]
                    else None
                )
                mat = j["materials"][p["material"]] if "material" in p else {}
                pbr = mat.get("pbrMetallicRoughness", {})
                tex = pbr.get("baseColorTexture", {}).get("index")
                img = j["textures"][tex]["source"] if tex is not None else None
                col = (
                    tuple(pbr["baseColorFactor"]) if "baseColorFactor" in pbr else None
                )
                yield Prim(
                    n.get("name", ""), mat.get("name", ""), pos, tri, uv, img, col
                )

    def origin(self):
        for n in self.json["nodes"]:
            ex = n.get("extras", {})
            if "origin" in ex:
                return ex
        return {}


class Grid:
    """Top-down raster: cell (row=z, col=x) centre maps to metres
    X = x0 + (col + 0.5) * res, Z = z0 + (row + 0.5) * res."""

    def __init__(self, x0, z0, res, nz, nx):
        self.x0, self.z0, self.res, self.nz, self.nx = x0, z0, res, nz, nx

    def rasterize(self, pos, tri, values=None, mode="max"):
        """Rasterize triangles (projected on XZ). Returns (height[nz,nx], value[nz,nx,k] or None, hit mask).

        For each cell the triangle with the highest interpolated Y wins (mode='max').
        `values` is an optional [N,k] per-vertex attribute interpolated the same way.
        """
        H = np.full((self.nz, self.nx), -np.inf)
        V = None if values is None else np.zeros((self.nz, self.nx, values.shape[1]))
        P = pos[tri]  # [T,3,3]
        cx = (P[:, :, 0] - self.x0) / self.res - 0.5  # continuous col coords
        cz = (P[:, :, 2] - self.z0) / self.res - 0.5
        c0 = np.clip(np.floor(cx.min(1)).astype(int), 0, self.nx - 1)
        c1 = np.clip(np.ceil(cx.max(1)).astype(int), 0, self.nx - 1)
        r0 = np.clip(np.floor(cz.min(1)).astype(int), 0, self.nz - 1)
        r1 = np.clip(np.ceil(cz.max(1)).astype(int), 0, self.nz - 1)
        keep = (
            (cx.max(1) >= 0)
            & (cx.min(1) <= self.nx - 1)
            & (cz.max(1) >= 0)
            & (cz.min(1) <= self.nz - 1)
        )
        for t in np.nonzero(keep)[0]:
            xs = np.arange(c0[t], c1[t] + 1)
            zs = np.arange(r0[t], r1[t] + 1)
            gx, gz = np.meshgrid(xs, zs)
            (ax, bx, qx), (az, bz, qz) = cx[t], cz[t]
            den = (bz - qz) * (ax - qx) + (qx - bx) * (az - qz)
            if abs(den) < 1e-12:
                continue
            w0 = ((bz - qz) * (gx - qx) + (qx - bx) * (gz - qz)) / den
            w1 = ((qz - az) * (gx - qx) + (ax - qx) * (gz - qz)) / den
            w2 = 1 - w0 - w1
            inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
            if not inside.any():
                continue
            y = w0 * P[t, 0, 1] + w1 * P[t, 1, 1] + w2 * P[t, 2, 1]
            gz_i, gx_i = gz[inside], gx[inside]
            y = y[inside]
            better = y > H[gz_i, gx_i]
            if not better.any():
                continue
            gz_i, gx_i, y = gz_i[better], gx_i[better], y[better]
            H[gz_i, gx_i] = y
            if V is not None:
                vv = values[tri[t]]  # [3,k]
                ww = np.stack(
                    [w0[inside][better], w1[inside][better], w2[inside][better]], 1
                )
                V[gz_i, gx_i] = ww @ vv
        return H, V, np.isfinite(H)


def sample_texture(img, uv):
    """Nearest-neighbour texture lookup; uv [...,2] in glTF convention (v down)."""
    h, w = img.shape[:2]
    u = np.mod(uv[..., 0], 1.0)
    v = np.mod(uv[..., 1], 1.0)
    px = np.clip((u * w).astype(int), 0, w - 1)
    py = np.clip((v * h).astype(int), 0, h - 1)
    return img[py, px]
