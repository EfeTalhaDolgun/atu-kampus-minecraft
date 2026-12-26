"""Minimal Sponge schematic (v2) reader."""

import gzip, struct, io
import numpy as np


def _tag(f, t):
    r = f.read
    if t == 1:
        return struct.unpack(">b", r(1))[0]
    if t == 2:
        return struct.unpack(">h", r(2))[0]
    if t == 3:
        return struct.unpack(">i", r(4))[0]
    if t == 4:
        return struct.unpack(">q", r(8))[0]
    if t == 5:
        return struct.unpack(">f", r(4))[0]
    if t == 6:
        return struct.unpack(">d", r(8))[0]
    if t == 7:
        n = _tag(f, 3)
        return r(n)
    if t == 8:
        n = struct.unpack(">H", r(2))[0]
        return r(n).decode("utf-8", "replace")
    if t == 9:
        et = r(1)[0]
        n = _tag(f, 3)
        return [_tag(f, et) for _ in range(n)]
    if t == 10:
        d = {}
        while True:
            et = r(1)[0]
            if et == 0:
                return d
            nm = _tag(f, 8)
            d[nm] = _tag(f, et)
    if t == 11:
        n = _tag(f, 3)
        return list(struct.unpack(">%di" % n, r(4 * n)))
    if t == 12:
        n = _tag(f, 3)
        return list(struct.unpack(">%dq" % n, r(8 * n)))
    raise ValueError(t)


def _varints(buf, count):
    b = np.frombuffer(buf, dtype=np.uint8)
    if len(b) == count and b.max() < 128:
        return b.astype(np.int32)
    out = np.empty(count, dtype=np.int32)
    i = j = 0
    while j < count:
        v = 0
        s = 0
        while True:
            x = buf[i]
            i += 1
            v |= (x & 0x7F) << s
            s += 7
            if not x & 0x80:
                break
        out[j] = v
        j += 1
    return out


def load(path):
    f = io.BytesIO(gzip.open(path).read())
    f.read(1)
    _tag(f, 8)
    d = _tag(f, 10)
    if "Schematic" in d and "Width" not in d:
        d = d["Schematic"]
    W, H, L = d["Width"], d["Height"], d["Length"]
    pal = [None] * len(d["Palette"])
    for k, v in d["Palette"].items():
        pal[v] = k
    a = _varints(d["BlockData"], W * H * L).reshape(H, L, W)  # [y][z][x]
    return a, pal, d
