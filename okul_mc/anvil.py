"""Anvil chunk/region writer for Java Edition 1.20.1 (DataVersion 3465).

Newer game versions upgrade these chunks automatically when the world is opened.
"""

import os
import struct
import time
import zlib
import numpy as np

from . import nbt
from .nbt import Byte, Int, Long, List, LongArray

DATA_VERSION = 3465  # 1.20.1
MIN_Y = -64
MAX_Y = 320
SECTION_MIN = MIN_Y // 16  # -4


def pack_indices(idx, palette_len):
    """Pack 4096 palette indices into the long array used by block_states.data.

    Entries never span two longs (format since 1.16). Bits per entry is at least 4.
    """
    idx = np.asarray(idx, dtype=np.uint64).ravel()
    assert idx.size == 4096
    bits = max(4, int(palette_len - 1).bit_length())
    per = 64 // bits
    n = -(-4096 // per)
    padded = np.zeros(n * per, dtype=np.uint64)
    padded[:4096] = idx
    padded = padded.reshape(n, per)
    shifts = np.arange(per, dtype=np.uint64) * np.uint64(bits)
    packed = np.bitwise_or.reduce(padded << shifts, axis=1)
    return packed.view(np.int64), bits


def unpack_indices(longs, palette_len):
    """Inverse of pack_indices (used by tests and verification)."""
    bits = max(4, int(palette_len - 1).bit_length())
    per = 64 // bits
    longs = np.asarray(longs, dtype=np.int64).view(np.uint64)
    shifts = np.arange(per, dtype=np.uint64) * np.uint64(bits)
    mask = np.uint64((1 << bits) - 1)
    vals = (longs[:, None] >> shifts) & mask
    return vals.ravel()[:4096].astype(np.int64)


def block_state(name, props=None):
    c = {"Name": name}
    if props:
        c["Properties"] = dict(props)
    return c


def build_section(sy, blocks, states, biome="minecraft:plains"):
    """blocks: int array [16(y),16(z),16(x)] of indices into `states` (global list)."""
    flat = blocks.reshape(-1)
    used, local = np.unique(flat, return_inverse=True)
    palette = nbt.compounds([states[i] for i in used])
    bs = {"palette": palette}
    if len(used) > 1:
        data, _ = pack_indices(local, len(used))
        bs["data"] = LongArray(data)
    return {
        "Y": Byte(sy),
        "block_states": bs,
        "biomes": {"palette": nbt.strings([biome])},
    }


def build_chunk(cx, cz, column_blocks, ylo, states, air_index=0, biome="minecraft:plains"):
    """column_blocks: int array [Y,16,16] covering world Y ylo..ylo+Y-1 (ylo multiple of 16).

    Sections outside the given range are written as all-air (omitted).
    """
    assert ylo % 16 == 0 and column_blocks.shape[0] % 16 == 0
    sections = []
    for i in range(column_blocks.shape[0] // 16):
        sub = column_blocks[i * 16 : (i + 1) * 16]
        sy = (ylo // 16) + i
        if sy < SECTION_MIN or sy >= MAX_Y // 16:
            continue
        if np.all(sub == air_index):
            continue
        sections.append(build_section(sy, sub, states, biome))
    return {
        "DataVersion": Int(DATA_VERSION),
        "xPos": Int(cx),
        "yPos": Int(SECTION_MIN),
        "zPos": Int(cz),
        "Status": "minecraft:full",
        "LastUpdate": Long(0),
        "InhabitedTime": Long(0),
        "isLightOn": Byte(0),
        "sections": nbt.compounds(sections),
        "block_entities": nbt.compounds([]),
        "block_ticks": nbt.compounds([]),
        "fluid_ticks": nbt.compounds([]),
        "PostProcessing": List(nbt.TAG_LIST, []),
        "structures": {"References": {}, "starts": {}},
    }


class RegionWriter:
    """Collects compressed chunks and writes r.X.Z.mca files."""

    def __init__(self, region_dir):
        self.dir = region_dir
        os.makedirs(region_dir, exist_ok=True)
        self.regions = {}

    def add_chunk(self, cx, cz, chunk_nbt):
        data = zlib.compress(nbt.dumps(chunk_nbt), 6)
        if len(data) + 5 > 255 * 4096:
            raise ValueError(f"chunk {cx},{cz} too large ({len(data)} bytes)")
        self.regions.setdefault((cx >> 5, cz >> 5), {})[(cx & 31, cz & 31)] = data

    def flush_region(self, rx, rz):
        chunks = self.regions.pop((rx, rz), None)
        if not chunks:
            return None
        header = bytearray(8192)
        body = bytearray()
        sector = 2
        now = int(time.time())
        for (lx, lz), data in sorted(
            chunks.items(), key=lambda kv: (kv[0][1], kv[0][0])
        ):
            payload = struct.pack(">IB", len(data) + 1, 2) + data
            pad = (-len(payload)) % 4096
            payload += b"\0" * pad
            count = len(payload) // 4096
            i = lx + lz * 32
            struct.pack_into(">I", header, i * 4, (sector << 8) | count)
            struct.pack_into(">I", header, 4096 + i * 4, now)
            body += payload
            sector += count
        path = os.path.join(self.dir, f"r.{rx}.{rz}.mca")
        with open(path, "wb") as f:
            f.write(header)
            f.write(body)
        return path

    def flush_all(self):
        return [self.flush_region(rx, rz) for rx, rz in list(self.regions)]


def read_chunk_raw(path, lx, lz):
    """Return decompressed NBT bytes of a chunk in a region file (for verification)."""
    with open(path, "rb") as f:
        buf = f.read()
    loc = struct.unpack_from(">I", buf, (lx + lz * 32) * 4)[0]
    if loc == 0:
        return None
    off = (loc >> 8) * 4096
    length, comp = struct.unpack_from(">IB", buf, off)
    assert comp == 2
    return zlib.decompress(buf[off + 5 : off + 4 + length])
