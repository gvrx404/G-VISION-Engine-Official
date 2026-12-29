"""Build the small, original rigged delivery character used by the sample project."""

from __future__ import annotations

import base64
import json
import math
import struct
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "Game-engine/Delivery-Slice/assets/meshes/delivery-character.gltf"
DATA = bytearray()
VIEWS: list[dict[str, int]] = []
ACCESSORS: list[dict[str, object]] = []


def accessor(values: bytes, component: int, count: int, kind: str, *, target: int | None = None,
             normalized: bool = False, bounds: tuple[list[float], list[float]] | None = None) -> int:
    while len(DATA) % 4:
        DATA.append(0)
    view: dict[str, int] = {"buffer": 0, "byteOffset": len(DATA), "byteLength": len(values)}
    if target is not None:
        view["target"] = target
    VIEWS.append(view)
    DATA.extend(values)
    result: dict[str, object] = {
        "bufferView": len(VIEWS) - 1,
        "componentType": component,
        "count": count,
        "type": kind,
    }
    if normalized:
        result["normalized"] = True
    if bounds:
        result["min"], result["max"] = bounds
    ACCESSORS.append(result)
    return len(ACCESSORS) - 1


POSITIONS: list[tuple[float, float, float]] = []
COLORS: list[tuple[float, float, float, float]] = []
JOINTS: list[tuple[int, int, int, int]] = []
WEIGHTS: list[tuple[int, int, int, int]] = []
INDICES: list[int] = []


def box(center: tuple[float, float, float], size: tuple[float, float, float],
        color: tuple[float, float, float], joint: int) -> None:
    cx, cy, cz = center
    sx, sy, sz = (component / 2.0 for component in size)
    faces = [
        ((0, 0, -1), [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1)]),
        ((0, 0, 1), [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]),
        ((-1, 0, 0), [(-1, -1, 1), (-1, -1, -1), (-1, 1, -1), (-1, 1, 1)]),
        ((1, 0, 0), [(1, -1, -1), (1, -1, 1), (1, 1, 1), (1, 1, -1)]),
        ((0, -1, 0), [(-1, -1, 1), (1, -1, 1), (1, -1, -1), (-1, -1, -1)]),
        ((0, 1, 0), [(-1, 1, -1), (1, 1, -1), (1, 1, 1), (-1, 1, 1)]),
    ]
    for _normal, corners in faces:
        first = len(POSITIONS)
        for x, y, z in corners:
            POSITIONS.append((cx + x * sx, cy + y * sy, cz + z * sz))
            COLORS.append((*color, 1.0))
            JOINTS.append((joint, 0, 0, 0))
            WEIGHTS.append((255, 0, 0, 0))
        INDICES.extend((first, first + 1, first + 2, first, first + 2, first + 3))


# Boots, legs, jacket, head, arms and a compact cargo pack.
box((-0.16, -0.84, 0.075), (0.20, 0.12, 0.31), (0.10, 0.12, 0.14), 3)
box((-0.16, -0.48, 0.0), (0.17, 0.40, 0.18), (0.20, 0.25, 0.28), 2)
box((-0.16, -0.23, 0.0), (0.20, 0.34, 0.20), (0.24, 0.29, 0.32), 1)
box((0.16, -0.84, 0.075), (0.20, 0.12, 0.31), (0.10, 0.12, 0.14), 6)
box((0.16, -0.48, 0.0), (0.17, 0.40, 0.18), (0.20, 0.25, 0.28), 5)
box((0.16, -0.23, 0.0), (0.20, 0.34, 0.20), (0.24, 0.29, 0.32), 4)
box((0.0, 0.35, 0.0), (0.48, 0.62, 0.28), (0.78, 0.28, 0.08), 8)
box((0.0, 0.79, 0.0), (0.29, 0.31, 0.29), (0.56, 0.36, 0.24), 9)
box((0.0, 0.35, -0.19), (0.32, 0.40, 0.13), (0.18, 0.24, 0.28), 8)
box((-0.36, 0.29, 0.0), (0.15, 0.48, 0.16), (0.72, 0.25, 0.07), 10)
box((0.36, 0.29, 0.0), (0.15, 0.48, 0.16), (0.72, 0.25, 0.07), 11)

positions = accessor(b"".join(struct.pack("<3f", *item) for item in POSITIONS), 5126, len(POSITIONS), "VEC3",
                    target=34962, bounds=([min(p[i] for p in POSITIONS) for i in range(3)],
                                          [max(p[i] for p in POSITIONS) for i in range(3)]))
colors = accessor(b"".join(struct.pack("<4f", *item) for item in COLORS), 5126, len(COLORS), "VEC4", target=34962)
joints = accessor(b"".join(struct.pack("<4B", *item) for item in JOINTS), 5121, len(JOINTS), "VEC4", target=34962)
weights = accessor(b"".join(struct.pack("<4B", *item) for item in WEIGHTS), 5121, len(WEIGHTS), "VEC4",
                   target=34962, normalized=True)
indices = accessor(b"".join(struct.pack("<H", item) for item in INDICES), 5123, len(INDICES), "SCALAR", target=34963)

translations = [
    (0.0, 0.0, 0.0), (-0.16, -0.18, 0.0), (0.0, -0.34, 0.0), (0.0, -0.34, 0.07),
    (0.16, -0.18, 0.0), (0.0, -0.34, 0.0), (0.0, -0.34, 0.07), (0.0, 0.08, 0.0),
    (0.0, 0.25, 0.0), (0.0, 0.42, 0.0), (-0.28, 0.12, 0.0), (0.28, 0.12, 0.0),
]
parents = [None, 0, 1, 2, 0, 4, 5, 0, 7, 8, 8, 8]
globals_: list[tuple[float, float, float]] = []
for index, translation in enumerate(translations):
    parent = parents[index]
    if parent is None:
        globals_.append(translation)
    else:
        before = globals_[parent]
        globals_.append(tuple(before[i] + translation[i] for i in range(3)))

inverse_bind = b"".join(struct.pack("<16f", 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0,
                                      -position[0], -position[1], -position[2], 1) for position in globals_)
inverse_accessor = accessor(inverse_bind, 5126, len(translations), "MAT4")
times = accessor(struct.pack("<3f", 0.0, 0.5, 1.0), 5126, 3, "SCALAR", bounds=([0.0], [1.0]))


def rotation_keys(degrees: tuple[float, float, float]) -> bytes:
    values = []
    for angle in degrees:
        half = math.radians(angle) / 2.0
        values.extend((math.sin(half), 0.0, 0.0, math.cos(half)))
    return struct.pack("<12f", *values)


animations = []
samplers = []
channels = []
for node, angles in [(1, (22.0, -22.0, 22.0)), (4, (-22.0, 22.0, -22.0)),
                     (10, (-16.0, 16.0, -16.0)), (11, (16.0, -16.0, 16.0))]:
    output = accessor(rotation_keys(angles), 5126, 3, "VEC4")
    sampler_index = len(samplers)
    samplers.append({"input": times, "output": output, "interpolation": "LINEAR"})
    channels.append({"sampler": sampler_index, "target": {"node": node, "path": "rotation"}})
animations.append({"name": "Steady Walk", "samplers": samplers, "channels": channels})

nodes = [
    {"name": "hips", "children": [1, 4, 7]},
    {"name": "leftUpperLeg", "translation": translations[1], "children": [2]},
    {"name": "leftLowerLeg", "translation": translations[2], "children": [3]},
    {"name": "leftFoot", "translation": translations[3]},
    {"name": "rightUpperLeg", "translation": translations[4], "children": [5]},
    {"name": "rightLowerLeg", "translation": translations[5], "children": [6]},
    {"name": "rightFoot", "translation": translations[6]},
    {"name": "spine", "translation": translations[7], "children": [8]},
    {"name": "chest", "translation": translations[8], "children": [9, 10, 11]},
    {"name": "head", "translation": translations[9]},
    {"name": "leftArm", "translation": translations[10]},
    {"name": "rightArm", "translation": translations[11]},
    {"name": "DeliveryCharacterMesh", "mesh": 0, "skin": 0},
]
document = {
    "asset": {"version": "2.0", "generator": "G-VISION delivery slice character builder"},
    "scene": 0,
    "scenes": [{"nodes": [0, 12]}],
    "nodes": nodes,
    "skins": [{"name": "DeliveryCharacterRig", "skeleton": 0, "joints": list(range(12)),
               "inverseBindMatrices": inverse_accessor}],
    "meshes": [{"name": "DeliveryCharacter", "primitives": [{"attributes": {
        "POSITION": positions, "COLOR_0": colors, "JOINTS_0": joints, "WEIGHTS_0": weights,
    }, "indices": indices, "material": 0}]}],
    "materials": [{"name": "Field Gear", "pbrMetallicRoughness": {
        "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.86,
    }}],
    "animations": animations,
    "buffers": [{"byteLength": len(DATA), "uri": "data:application/octet-stream;base64," + base64.b64encode(DATA).decode()}],
    "bufferViews": VIEWS,
    "accessors": ACCESSORS,
}
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(document, separators=(",", ":")) + "\n", encoding="utf-8")
print(f"Wrote {OUTPUT} ({len(DATA)} data bytes, {len(POSITIONS)} vertices)")
