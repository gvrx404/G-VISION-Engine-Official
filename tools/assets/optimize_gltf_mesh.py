#!/usr/bin/env python3
"""Build a deterministic glTF LOD while preserving materials and foliage cards."""

from __future__ import annotations

import argparse
import array
import copy
import json
import mmap
import struct
from pathlib import Path
from typing import Any


COMPONENTS = {5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4)}
SHAPES = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


class AccessorReader:
    def __init__(self, document: dict[str, Any], binary: mmap.mmap, accessor_index: int):
        accessor = document["accessors"][accessor_index]
        view = document["bufferViews"][accessor["bufferView"]]
        self.component_type = accessor["componentType"]
        if self.component_type not in COMPONENTS or accessor["type"] not in SHAPES:
            raise ValueError(f"unsupported accessor {accessor_index}")
        code, component_size = COMPONENTS[self.component_type]
        self.width = SHAPES[accessor["type"]]
        self.count = accessor["count"]
        self.stride = view.get("byteStride", component_size * self.width)
        self.start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        self.component_size = component_size
        self.unpacker = struct.Struct("<" + code * self.width)
        self.binary = binary

    def read(self, index: int) -> tuple[Any, ...]:
        if index < 0 or index >= self.count:
            raise ValueError("accessor index is outside its declared count")
        offset = self.start + index * self.stride
        if offset + self.component_size * self.width > len(self.binary):
            raise ValueError("accessor exceeds its source buffer")
        return self.unpacker.unpack_from(self.binary, offset)


def append_accessor(
    document: dict[str, Any], output: bytearray, values: list[tuple[Any, ...]], component_type: int, kind: str, target: int
) -> int:
    code, _ = COMPONENTS[component_type]
    width = SHAPES[kind]
    while len(output) % 4:
        output.append(0)
    offset = len(output)
    packer = struct.Struct("<" + code * width)
    for value in values:
        output.extend(packer.pack(*value))
    view_index = len(document["bufferViews"])
    document["bufferViews"].append({"buffer": 0, "byteOffset": offset, "byteLength": len(output) - offset, "target": target})
    accessor: dict[str, Any] = {
        "bufferView": view_index,
        "componentType": component_type,
        "count": len(values),
        "type": kind,
    }
    if component_type == 5126 and kind in ("VEC2", "VEC3", "VEC4") and values:
        accessor["min"] = [min(value[i] for value in values) for i in range(width)]
        accessor["max"] = [max(value[i] for value in values) for i in range(width)]
    index = len(document["accessors"])
    document["accessors"].append(accessor)
    return index


def optimize(
    source_path: Path,
    output_path: Path,
    mesh_index: int,
    triangle_cap: int,
    leaf_triangle_cap: int,
    branch_triangle_cap: int,
    keep_jpeg_color: bool,
) -> dict[str, int]:
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if len(source.get("buffers", [])) != 1 or source["buffers"][0].get("uri", "").startswith("data:"):
        raise ValueError("expected one external binary glTF buffer")
    binary_path = source_path.parent / source["buffers"][0]["uri"]
    binary_size = binary_path.stat().st_size
    if binary_size > 2 * 1024 * 1024 * 1024:
        raise ValueError("source buffer exceeds 2 GiB limit")
    with binary_path.open("rb") as binary_file:
        binary = mmap.mmap(binary_file.fileno(), 0, access=mmap.ACCESS_READ)
    if binary_size != source["buffers"][0]["byteLength"]:
        raise ValueError("source binary length does not match glTF")
    if mesh_index < 0 or mesh_index >= len(source.get("meshes", [])):
        raise ValueError("mesh index is outside the source document")
    output: dict[str, Any] = {
        "asset": source["asset"],
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": f"{source['meshes'][mesh_index].get('name', 'tree')}_optimized", "mesh": 0}],
        "meshes": [{"name": f"{source['meshes'][mesh_index].get('name', 'tree')}_optimized", "primitives": []}],
        "buffers": [{"uri": output_path.with_suffix(".bin").name, "byteLength": 0}],
        "bufferViews": [],
        "accessors": [],
    }
    for key in ("extensionsUsed", "extensionsRequired", "samplers", "images", "textures", "materials"):
        if key in source:
            output[key] = copy.deepcopy(source[key])
    for material in output.get("materials", []):
        material.get("pbrMetallicRoughness", {}).pop("metallicRoughnessTexture", None)
        texture_info = material.get("pbrMetallicRoughness", {}).get("baseColorTexture")
        if texture_info is None:
            continue
        texture = output.get("textures", [])[texture_info["index"]]
        image_index = texture["source"]
        image_uri = output.get("images", [])[image_index].get("uri", "")
        image_path = source_path.parent / image_uri
        alpha_png = image_path.with_suffix(".png")
        if not keep_jpeg_color and image_path.suffix.lower() in (".jpg", ".jpeg") and alpha_png.is_file():
            output["images"][image_index]["uri"] = alpha_png.relative_to(source_path.parent).as_posix()
            output["images"][image_index]["mimeType"] = "image/png"

    packed = bytearray()
    original_triangles = 0
    output_triangles = 0
    for primitive in source["meshes"][mesh_index]["primitives"]:
        if primitive.get("mode", 4) != 4:
            raise ValueError("only triangle-list primitives are supported")
        position_id = primitive.get("attributes", {}).get("POSITION")
        normal_id = primitive.get("attributes", {}).get("NORMAL")
        uv_attributes = {
            name: accessor_id
            for name, accessor_id in primitive.get("attributes", {}).items()
            if name.startswith("TEXCOORD_") and name.removeprefix("TEXCOORD_").isdigit()
        }
        index_id = primitive.get("indices")
        if None in (position_id, normal_id, index_id):
            raise ValueError("primitive must have indexed POSITION and NORMAL attributes")
        positions = AccessorReader(source, binary, position_id)
        normals = AccessorReader(source, binary, normal_id)
        uvs = {name: AccessorReader(source, binary, accessor_id) for name, accessor_id in uv_attributes.items()}
        indices = AccessorReader(source, binary, index_id)
        if (
            positions.component_type != 5126
            or normals.component_type != 5126
            or any(uv.component_type != 5126 or uv.width != 2 for uv in uvs.values())
            or indices.width != 1
        ):
            raise ValueError("primitive uses unsupported attribute component types")
        if indices.count % 3:
            raise ValueError("triangle index count is not divisible by three")
        triangle_count = indices.count // 3
        original_triangles += triangle_count
        material_name = source.get("materials", [{}])[primitive.get("material", 0)].get("name", "").lower()
        primitive_cap = (
            leaf_triangle_cap
            if any(name in material_name for name in ("leaf", "leav", "twig"))
            else branch_triangle_cap
            if any(name in material_name for name in ("branch", "bark"))
            else triangle_cap
        )
        keep_count = min(triangle_count, primitive_cap)
        is_foliage = any(name in material_name for name in ("leaf", "leav", "twig"))
        if is_foliage and keep_count < triangle_count:
            parent = array.array("I", range(positions.count))
            rank = bytearray(positions.count)

            def find(vertex: int) -> int:
                root = vertex
                while parent[root] != root:
                    root = parent[root]
                while parent[vertex] != vertex:
                    next_vertex = parent[vertex]
                    parent[vertex] = root
                    vertex = next_vertex
                return root

            def union(left: int, right: int) -> None:
                left_root, right_root = find(left), find(right)
                if left_root == right_root:
                    return
                if rank[left_root] < rank[right_root]:
                    left_root, right_root = right_root, left_root
                parent[right_root] = left_root
                if rank[left_root] == rank[right_root]:
                    rank[left_root] += 1

            first_vertices = array.array("I")
            for triangle in range(triangle_count):
                first, second, third = (int(indices.read(triangle * 3 + corner)[0]) for corner in range(3))
                if max(first, second, third) >= positions.count or max(first, second, third) >= normals.count:
                    raise ValueError("primitive index exceeds an attribute accessor")
                if any(max(first, second, third) >= uv.count for uv in uvs.values()):
                    raise ValueError("primitive index exceeds a UV accessor")
                first_vertices.append(first)
                union(first, second)
                union(first, third)

            component_sizes: dict[int, int] = {}
            for vertex in first_vertices:
                root = find(vertex)
                component_sizes[root] = component_sizes.get(root, 0) + 1
            component_sums: dict[int, list[float]] = {}
            for vertex in first_vertices:
                root = find(vertex)
                position = positions.read(int(vertex))
                total = component_sums.setdefault(root, [0.0, 0.0, 0.0, 0.0])
                total[0] += position[0]
                total[1] += position[1]
                total[2] += position[2]
                total[3] += 1.0
            component_centers = {
                root: tuple(total[axis] / total[3] for axis in range(3)) for root, total in component_sums.items()
            }
            minima = tuple(min(center[axis] for center in component_centers.values()) for axis in range(3))
            maxima = tuple(max(center[axis] for center in component_centers.values()) for axis in range(3))
            grid_size = 4
            cells: dict[tuple[int, int, int], list[int]] = {}
            for root, center in component_centers.items():
                cell = tuple(
                    min(grid_size - 1, int((center[axis] - minima[axis]) / max(maxima[axis] - minima[axis], 1e-9) * grid_size))
                    for axis in range(3)
                )
                cells.setdefault(cell, []).append(root)
            ordered_cells = sorted(
                cells,
                key=lambda cell: ((cell[0] * 73856093) ^ (cell[1] * 19349663) ^ (cell[2] * 83492791)) & 0xFFFFFFFF,
            )
            for roots in cells.values():
                roots.sort(key=lambda root: ((root + 0x9E3779B9) * 0x85EBCA6B & 0xFFFFFFFF, root))
            ordered_components: list[int] = []
            while ordered_cells:
                next_cells = []
                for cell in ordered_cells:
                    roots = cells[cell]
                    ordered_components.append(roots.pop())
                    if roots:
                        next_cells.append(cell)
                ordered_cells = next_cells
            selected_components: set[int] = set()
            selected_count = 0
            for component in ordered_components:
                size = component_sizes[component]
                if selected_count >= keep_count:
                    break
                if size > keep_count - selected_count:
                    continue
                selected_components.add(component)
                selected_count += size
            if selected_count:
                selected = [
                    triangle for triangle, vertex in enumerate(first_vertices) if find(vertex) in selected_components
                ]
            else:
                selected = [
                    min(triangle_count - 1, int((item + 0.5) * triangle_count / keep_count))
                    for item in range(keep_count)
                ]
        else:
            selected = [min(triangle_count - 1, int((item + 0.5) * triangle_count / keep_count)) for item in range(keep_count)]
        remap: dict[int, int] = {}
        used: list[int] = []
        reduced_indices: list[tuple[int]] = []
        for triangle in selected:
            for corner in range(3):
                source_index = int(indices.read(triangle * 3 + corner)[0])
                if source_index >= positions.count or source_index >= normals.count or any(
                    source_index >= uv.count for uv in uvs.values()
                ):
                    raise ValueError("primitive index exceeds an attribute accessor")
                target_index = remap.get(source_index)
                if target_index is None:
                    target_index = len(used)
                    remap[source_index] = target_index
                    used.append(source_index)
                reduced_indices.append((target_index,))
        reduced_positions = [positions.read(index) for index in used]
        reduced_normals = [normals.read(index) for index in used]
        new_index_type = 5123 if len(used) <= 65535 else 5125
        attributes = {
            "POSITION": append_accessor(output, packed, reduced_positions, 5126, "VEC3", 34962),
            "NORMAL": append_accessor(output, packed, reduced_normals, 5126, "VEC3", 34962),
        }
        if "TEXCOORD_0" not in uvs:
            attributes["TEXCOORD_0"] = append_accessor(output, packed, [(0.0, 0.0)] * len(used), 5126, "VEC2", 34962)
        for name, uv in uvs.items():
            attributes[name] = append_accessor(
                output, packed, [uv.read(index) for index in used], 5126, "VEC2", 34962
            )
        new_indices = append_accessor(output, packed, reduced_indices, new_index_type, "SCALAR", 34963)
        optimized_primitive: dict[str, Any] = {"attributes": attributes, "indices": new_indices, "mode": 4}
        if "material" in primitive:
            optimized_primitive["material"] = primitive["material"]
        output["meshes"][0]["primitives"].append(optimized_primitive)
        output_triangles += keep_count

    output["buffers"][0]["byteLength"] = len(packed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.with_suffix(".bin").write_bytes(packed)
    output_path.write_text(json.dumps(output, separators=(",", ":")) + "\n", encoding="utf-8")
    binary.close()
    return {"source_triangles": original_triangles, "lod_triangles": output_triangles, "binary_bytes": len(packed)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mesh", type=int, default=0, help="source mesh variant index")
    parser.add_argument("--triangles-per-primitive", type=int, default=100_000)
    parser.add_argument("--leaf-triangles-per-primitive", type=int, default=150_000)
    parser.add_argument("--branch-triangles-per-primitive", type=int, default=25_000)
    parser.add_argument("--keep-jpeg-color", action="store_true", help="leave base-color JPEGs as JPEG even when a same-name PNG exists")
    args = parser.parse_args()
    caps = (args.triangles_per_primitive, args.leaf_triangles_per_primitive, args.branch_triangles_per_primitive)
    if any(cap < 1 or cap > 2_000_000 for cap in caps):
        parser.error("triangle caps must be between 1 and 2,000,000")
    try:
        report = optimize(args.source, args.output, args.mesh, *caps, args.keep_jpeg_color)
    except (OSError, ValueError, KeyError, IndexError, json.JSONDecodeError, struct.error) as error:
        parser.exit(1, f"mesh optimization failed: {error}\n")
    print(json.dumps({"output": str(args.output), **report}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
