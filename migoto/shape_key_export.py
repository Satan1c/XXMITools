import re

import numpy
from bpy.types import Key, Mesh, ShapeKey
from numpy.typing import NDArray

from .data.hash_json import Component, Part, SubObj
from .datahandling import migoto_props

_KEY_NAME = re.compile(r"(DEFORM|CUSTOM)[ _\-.]?(\d{1,4})", re.IGNORECASE)

# ZZMI expects each sparse delta to contain a vertex index and three float3 vectors.
_DELTA_DTYPE = numpy.dtype([
    ("vertex", "<u4"),
    ("position", "<f4", 3),
    ("normal", "<f4", 3),
    ("tangent", "<f4", 3),
])
_IDENTITY_DTYPE = numpy.dtype([
    ("old_offset", "<u4"),
    ("old_count", "<u4"),
    ("offset", "<u4"),
    ("count", "<u4"),
])


def matching_keys(shape_keys: Key | None) -> dict[tuple[str, int], ShapeKey]:
    if shape_keys is None:
        return {}

    keys = {}
    for block in list(shape_keys.key_blocks)[1:]:
        match = _KEY_NAME.fullmatch(block.name)
        if match:
            keys.setdefault((match[1].upper(), int(match[2])), block)
    return keys


def has_matching_topology(original: Mesh, evaluated: Mesh) -> bool:
    if (
        len(original.vertices) != len(evaluated.vertices)
        or len(original.loops) != len(evaluated.loops)
    ):
        return False

    source = numpy.empty(len(original.loops), dtype=numpy.int32)
    result = numpy.empty_like(source)
    original.loops.foreach_get("vertex_index", source)
    evaluated.loops.foreach_get("vertex_index", result)
    return numpy.array_equal(source, result)


def _coordinates(block: ShapeKey) -> NDArray:
    coords = numpy.empty((len(block.data), 3), dtype=numpy.float32)
    block.data.foreach_get("co", coords.ravel())
    return coords


def _sparse_deltas(
    part: Part, entry: SubObj, block: ShapeKey, mirror_mesh: bool
) -> NDArray:
    delta = _coordinates(block) - _coordinates(block.relative_key)
    # One input vertex can occur more than once after the exporter splits UV seams.
    delta = delta[entry.vertex_ids]
    main = part.reference_obj
    assert main is not None
    if main != entry.obj:
        transform = main.matrix_world.inverted() @ entry.obj.matrix_world
        delta = delta @ numpy.asarray(transform.to_3x3(), dtype=numpy.float32).T
    if mirror_mesh:
        delta[:, 0] *= -1

    moved = numpy.flatnonzero((numpy.abs(delta) > 1e-6).any(axis=1))
    sparse = numpy.zeros(len(moved), dtype=_DELTA_DTYPE)
    sparse["vertex"] = moved + entry.vertex_offset
    sparse["position"] = delta[moved]
    return sparse


def _set_vanilla_ranges(
    component: Component, key_ids: list[tuple[str, int]], identity: NDArray
) -> None:
    vanilla_count = sum(kind == "DEFORM" for kind, _ in key_ids)
    if not vanilla_count:
        return

    for part in component.parts:
        for entry in part.objects:
            props = migoto_props(entry.obj)
            offsets = props.get("3DMigoto:SKOffsets", ())
            counts = props.get("3DMigoto:SKCounts", ())
            if len(offsets) == len(counts) == vanilla_count:
                identity["old_offset"][:vanilla_count] = offsets
                identity["old_count"][:vanilla_count] = counts
                return

    print(
        f"Warning: {component.fullname} is missing matching vanilla shape-key pool metadata."
    )


def _keyed_objects(
    component: Component,
) -> list[tuple[Part, SubObj, dict[tuple[str, int], ShapeKey]]]:
    keyed_objects = []
    for part in component.parts:
        for entry in part.objects:
            if entry.vertex_ids is None:
                continue
            keys = matching_keys(entry.obj.data.shape_keys)
            if keys:
                keyed_objects.append((part, entry, keys))
    return keyed_objects


def _ordered_key_ids(keyed_objects: list) -> list[tuple[str, int]]:
    key_ids = set()
    for _, _, keys in keyed_objects:
        key_ids.update(keys)
    return sorted(key_ids, key=lambda key: (key[0] != "DEFORM", key[1]))


def _pack_key(
    keyed_objects: list, key: tuple[str, int], mirror_mesh: bool
) -> tuple[float, list[NDArray]]:
    entries = [
        (part, entry, keys[key])
        for part, entry, keys in keyed_objects
        if key in keys
    ]
    block = entries[0][2]
    override = 0.0 if block.mute else float(block.value)

    sparse = [
        _sparse_deltas(part, entry, block, mirror_mesh)
        for part, entry, block in entries
    ]
    return override, sparse


def _store_results(
    component: Component,
    key_ids: list[tuple[str, int]],
    overrides: list[float],
    identity: NDArray,
    total: int,
) -> None:
    _set_vanilla_ranges(component, key_ids, identity)
    component.sk_overrides = overrides
    component.sk_count = len(key_ids)
    component.sk_deltas_count = total
    component.strides["skdeltas"] = _DELTA_DTYPE.itemsize


def build_buffers(component: Component, mirror_mesh: bool) -> dict[str, NDArray]:
    keyed_objects = _keyed_objects(component)
    ordered_ids = _ordered_key_ids(keyed_objects)
    if not ordered_ids:
        return {}

    identity = numpy.zeros(len(ordered_ids), dtype=_IDENTITY_DTYPE)
    overrides = []
    chunks = []
    offset = 0
    for i, key in enumerate(ordered_ids):
        override, sparse = _pack_key(keyed_objects, key, mirror_mesh)
        overrides.append(override)

        count = sum(map(len, sparse))
        identity["offset"][i] = offset
        identity["count"][i] = count
        offset += count
        chunks.extend(sparse)

    if not offset:
        return {}

    _store_results(component, ordered_ids, overrides, identity, offset)
    return {"SKDeltas": numpy.concatenate(chunks), "SKIdentity": identity}
