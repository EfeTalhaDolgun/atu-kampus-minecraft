"""Block-state registry shared by the model and the writer (1.20.1 names)."""

from .anvil import block_state as bs

LEAF = {"distance": "7", "persistent": "true", "waterlogged": "false"}
LADDER_FACINGS = ("north", "south", "east", "west")

_DEFS = (
    [
        ("air", None),
        ("bedrock", None),
        ("stone", None),
        ("dirt", None),
        ("grass_block", {"snowy": "false"}),
        ("smooth_stone", None),
        ("white_concrete", None),
        ("light_gray_concrete", None),
        ("glass", None),
        ("oak_log", {"axis": "y"}),
        ("oak_leaves", LEAF),
    ]
    + [("ladder", {"facing": f, "waterlogged": "false"}) for f in LADDER_FACINGS]
    + [
        ("gray_stained_glass", None),
        ("smooth_quartz", None),
        ("polished_andesite", None),
        ("gray_concrete", None),
        ("smooth_sandstone", None),
        ("sandstone", None),
        ("packed_mud", None),
        ("cobbled_deepslate", None),
        ("dirt_path", None),
        ("coarse_dirt", None),
        ("water", {"level": "0"}),
        ("red_terracotta", None),
        ("light_blue_terracotta", None),
        ("moss_block", None),
        ("stone_bricks", None),
        ("grass", None),
        ("dead_bush", None),
        ("dark_oak_leaves", LEAF),
        ("azalea_leaves", LEAF),
        ("smooth_quartz_slab", {"type": "bottom", "waterlogged": "false"}),
        ("light_gray_concrete_powder", None),
        ("dark_oak_slab", {"type": "bottom", "waterlogged": "false"}),
        ("red_concrete", None),
    ]
)

STATES = [bs("minecraft:" + n, p) for n, p in _DEFS]
_INDEX = {}
for i, (n, p) in enumerate(_DEFS):
    key = n if n != "ladder" else f"ladder_{p['facing']}"
    _INDEX[key] = i


def idx(name):
    return _INDEX[name]


AIR, BEDROCK, STONE, DIRT, GRASS, SMOOTH, WHITE, GRAY, GLASS, LOG, LEAVES = range(11)
LADDER0 = idx("ladder_north")
WINDOW = idx("gray_stained_glass")
QUARTZ = idx("smooth_quartz")
COLUMN = idx("polished_andesite")
CANOPY = idx("smooth_quartz_slab")
WATER = idx("water")
PLANTS = {idx("grass"), idx("dead_bush")}
