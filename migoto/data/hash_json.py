import json
from dataclasses import dataclass, field
from pathlib import Path
from bpy.types import Mesh, Object
from numpy.typing import NDArray

from ..datastructures import Fatal
from .byte_buffer import MigotoFormat


@dataclass
class SubObj:
    collection_name: str
    depth: int
    name: str
    obj: Object
    mesh: Mesh
    vertex_count: int = 0
    index_count: int = 0
    index_offset: int = 0
    vertex_offset: int = 0
    vertex_ids: NDArray | None = None


@dataclass
class TextureData:
    name: str
    extension: str
    hash: str
    fullname: str
    path: Path
    dhash: str = ""
    format: str = ""


@dataclass
class Part:
    name: str
    fullname: str
    objects: list[SubObj]
    textures: list[TextureData]
    first_index: int
    index_count: int = 0
    first_vertex: int = 0
    vertex_count: int = 0
    reference_obj: Object | None = None

    def __hash__(self):
        return hash(
            self.fullname
            + "".join(tex.hash for tex in self.textures)
            + str(self.first_index)
        )

    def get_texture_by_name(self, name: str) -> TextureData | None:
        return next((t for t in self.textures if t.name.lower() == "diffuse"), None)


@dataclass
class Component:
    name: str
    fullname: str
    parts: list[Part]
    root_vs: str
    draw_vb: str
    position_vb: str
    blend_vb: str
    texcoord_vb: str
    ib: str
    vertex_count: int = 0
    strides: dict[str, int] = field(default_factory=dict)
    sk_deltas_vb: str = ""
    sk_deltas_count: int = 0
    sk_count: int = 0
    sk_overrides: list[float] = field(default_factory=list)


class HashJsonData:
    def __init__(self, path: Path, data: list[dict] | None = None):
        self.path = path
        if data is None:
            with path.open() as file:
                data = json.load(file)
        self.components = self.parse_components(data, path.parent.stem)
        self.find_missing_textures()

    def find_missing_textures(self):
        texture_map: dict[str, Path] = {}
        missing_textures: list[TextureData] = []
        for comp in self.components:
            for part in comp.parts:
                for tex in part.textures:
                    if tex.path.exists():
                        texture_map[tex.hash] = tex.path
                    else:
                        missing_textures.append(tex)
        if missing_textures:
            print("Missing texture files:")
            for tex in missing_textures:
                if tex.hash in texture_map:
                    tex.path = texture_map[tex.hash]
                    print(
                        f"{tex.name}{tex.extension} (hash: {tex.hash}) - found at {tex.path}"
                    )
                else:
                    print(
                        f"{tex.name}{tex.extension} (hash: {tex.hash}) at {tex.path} - file not found"
                    )

    def parse_components(self, data: list[dict], name: str) -> list[Component]:
        comps: list[Component] = []
        for comp in data:
            parts = self.parse_parts(comp, name)
            comps.append(
                Component(
                    name=comp["component_name"],
                    fullname=name + comp["component_name"],
                    parts=parts,
                    root_vs=comp.get("root_vs", ""),
                    draw_vb=comp.get("draw_vb", ""),
                    position_vb=comp.get("position_vb", ""),
                    blend_vb=comp.get("blend_vb", ""),
                    texcoord_vb=comp.get("texcoord_vb", ""),
                    ib=comp.get("ib", ""),
                    sk_deltas_vb=comp.get("sk_deltas_vb", ""),
                )
            )
        return comps

    def parse_parts(self, comp: dict, name: str) -> list[Part]:
        parts = []
        index_counts = comp.get("object_index_counts")
        texture_metadata = comp.get("textures", {})
        fmt_path = self.path.parent / (name + comp["component_name"] + ".fmt")
        fmt_blocks: list[MigotoFormat] = []
        if index_counts is None and fmt_path.is_file():
            with open(fmt_path) as fmt_file:
                fmt_blocks = MigotoFormat.from_multi_fmt_file(fmt_file)
        for i, (tex_hashes, obj_index, obj_class) in enumerate(
            zip(
                comp["texture_hashes"],
                comp["object_indexes"],
                comp["object_classifications"],
            )
        ):
            part_fullname = name + comp["component_name"] + obj_class
            textures = self.parse_textures(tex_hashes, part_fullname, texture_metadata)
            if index_counts is not None:
                index_count, first_index = index_counts[i], obj_index
            elif fmt_path.is_file():
                if i >= len(fmt_blocks):
                    raise Fatal(
                        f"{fmt_path.name} has {len(fmt_blocks)} blocks, "
                        f"but hash.json lists part {part_fullname} as block {i}"
                    )
                fmt = fmt_blocks[i]
                index_count, first_index = fmt.index_count, fmt.first_index
            else:
                ib_path = self.path.parent.glob(part_fullname + "-ib" + "*.txt")
                ib_path = next(ib_path, None)
                index_count, first_index = self.parse_ib_metadata(ib_path)
            parts.append(
                Part(
                    name=obj_class,
                    fullname=part_fullname,
                    textures=textures,
                    first_index=first_index,
                    index_count=index_count,
                    objects=[],
                )
            )
        return parts

    def parse_ib_metadata(self, ib_path: Path | None) -> tuple[int, int]:
        if ib_path is None or not ib_path.exists():
            return 0, 0
        index_count = 0
        first_index = 0
        with open(ib_path, "r") as f:
            lines = f.readlines()
            for line in lines:
                if index_count != 0 and first_index != 0:
                    break
                if line.startswith("index count:"):
                    index_count = int(line.split(":")[1].strip())
                elif line.startswith("first index:"):
                    first_index = int(line.split(":")[1].strip())
        return index_count, first_index

    def parse_textures(
        self, tex_hashes: list[list], part_fullname: str, texture_metadata: dict
    ) -> list[TextureData]:
        textures = []
        for name, ext, texture_hash in tex_hashes:
            path = self.path.parent / (part_fullname + name + ext)
            metadata = texture_metadata.get(texture_hash, {})
            textures.append(
                TextureData(
                    name=name,
                    fullname=part_fullname + name,
                    extension=ext,
                    hash=texture_hash,
                    path=path,
                    dhash=metadata.get("dhash", ""),
                    format=metadata.get("format", ""),
                )
            )
        return textures

    def get_part_by_fullname(self, fullname: str) -> Part:
        for comp in self.components:
            for part in comp.parts:
                if part.fullname == fullname:
                    return part
        raise ValueError(f"Part with fullname {fullname} not found")

    def get_component_by_fullname(self, fullname: str) -> Component:
        for comp in self.components:
            if comp.fullname == fullname:
                return comp
        raise ValueError(f"Component with fullname {fullname} not found")
