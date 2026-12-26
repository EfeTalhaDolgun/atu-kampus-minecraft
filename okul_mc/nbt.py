"""Minimal NBT writer (big-endian, Java Edition)."""

import struct
import numpy as np


class _Num:
    __slots__ = ("v",)
    fmt = ""
    tid = 0

    def __init__(self, v):
        self.v = v

    def __eq__(self, other):
        return type(self) is type(other) and self.v == other.v

    def __repr__(self):
        return f"{type(self).__name__}({self.v!r})"


class Byte(_Num):
    fmt, tid = ">b", 1


class Short(_Num):
    fmt, tid = ">h", 2


class Int(_Num):
    fmt, tid = ">i", 3


class Long(_Num):
    fmt, tid = ">q", 4


class Float(_Num):
    fmt, tid = ">f", 5


class Double(_Num):
    fmt, tid = ">d", 6


class List:
    """Typed list. elem_tid is the NBT tag id of the elements (0 for empty)."""

    def __init__(self, elem_tid, items=()):
        self.elem_tid = elem_tid
        self.items = list(items)


class LongArray:
    def __init__(self, arr):
        self.arr = np.asarray(arr, dtype=np.int64)


class IntArray:
    def __init__(self, arr):
        self.arr = np.asarray(arr, dtype=np.int32)


TAG_END, TAG_STRING, TAG_LIST, TAG_COMPOUND, TAG_INT_ARRAY, TAG_LONG_ARRAY = (
    0,
    8,
    9,
    10,
    11,
    12,
)


def tag_id(v):
    if isinstance(v, _Num):
        return v.tid
    if isinstance(v, str):
        return TAG_STRING
    if isinstance(v, dict):
        return TAG_COMPOUND
    if isinstance(v, List):
        return TAG_LIST
    if isinstance(v, LongArray):
        return TAG_LONG_ARRAY
    if isinstance(v, IntArray):
        return TAG_INT_ARRAY
    if isinstance(v, bool):
        return 1
    if isinstance(v, int):
        return 3
    raise TypeError(f"unsupported NBT value {type(v)}")


def _str(s, out):
    b = s.encode("utf-8")
    out += struct.pack(">H", len(b))
    out += b


def _payload(v, out):
    if isinstance(v, _Num):
        out += struct.pack(v.fmt, v.v)
    elif isinstance(v, bool):
        out += struct.pack(">b", int(v))
    elif isinstance(v, int):
        out += struct.pack(">i", v)
    elif isinstance(v, str):
        _str(v, out)
    elif isinstance(v, dict):
        for k, x in v.items():
            out.append(tag_id(x))
            _str(k, out)
            _payload(x, out)
        out.append(TAG_END)
    elif isinstance(v, List):
        tid = v.elem_tid if v.items else (v.elem_tid or TAG_END)
        out.append(tid)
        out += struct.pack(">i", len(v.items))
        for x in v.items:
            if tag_id(x) != tid:
                raise TypeError("mixed list element types")
            _payload(x, out)
    elif isinstance(v, LongArray):
        out += struct.pack(">i", len(v.arr))
        out += v.arr.astype(">i8").tobytes()
    elif isinstance(v, IntArray):
        out += struct.pack(">i", len(v.arr))
        out += v.arr.astype(">i4").tobytes()
    else:
        raise TypeError(type(v))


def dumps(root: dict, name: str = "") -> bytes:
    out = bytearray([TAG_COMPOUND])
    _str(name, out)
    _payload(root, out)
    return bytes(out)


def strings(items):
    return List(TAG_STRING, items)


def compounds(items):
    return List(TAG_COMPOUND, items)
