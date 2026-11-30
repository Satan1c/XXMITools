import json
import shutil
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import bpy
import numpy
from bpy.types import Collection, Context, Depsgraph, Mesh, Object, Operator
from numpy.typing import NDArray

from .. import ADDON_VERSION
from ..libs.jinja2 import Environment, FileSystemLoader
from ..libs.jinja2.ext import ExprStmtExtension
from . import shape_key_export
from .data.byte_buffer import (
    AbstractSemantic,
    BufferLayout,
    BufferSemantic,
    NumpyBuffer,
    Semantic,
)
from .data.data_model import DataModelXXMI
from .data.hash_json import Component, HashJsonData, Part, SubObj
from .data.ini_format import INI_file
from .datahandling import mesh_triangulate, migoto_props
from .datastructures import Fatal, GameEnum


@dataclass
class ModFile:
    name: str
    components: list[Component]
    hash_data: list[dict]
    game: GameEnum
    credit: str = ""


@dataclass
class ModExporter:
    # Input
    context: Context
    operator: Operator
    dump_path: Path
    destination: Path
    credit: str
    game: GameEnum
    ignore_hidden: bool
    apply_modifiers: bool
    only_selected: bool
    copy_textures: bool
    normalize_weights: bool
    outline_optimization: bool
    no_ramps: bool
    ignore_duplicate_textures: bool
    write_buffers: bool
    write_ini: bool
    template: Path | None = None
    ignore_existing_textures: bool = True
    outline_rounding_precision: int = 8
    outline_gate_divergence: float = 14.0
    outline_custom_normals: bool = False
    export_shapekeys: bool = False
    # Output
    mod_name: str = ""
    hash_data: list[dict] = field(default_factory=list)
    mod_file: ModFile = field(init=False)
    files_to_write: dict[Path, str | NDArray] = field(init=False)
    files_to_copy: list[tuple[Path, Path]] = field(init=False)

    def __post_init__(self) -> None:
        self.export_shapekeys &= self.game == GameEnum.ZenlessZoneZero
        self._temporary_meshes: list[Mesh] = []
        self._mesh_owners: list[tuple[Object, Object]] = []
        self._depsgraph: Depsgraph = self.context.evaluated_depsgraph_get()
        self._selected = (
            set(self.context.selected_objects) if self.only_selected else None
        )
        self._resolve_paths()

        try:
            self.mod_file = self._prepare_components()
        except Exception:
            self.cleanup()
            raise

    def _resolve_paths(self) -> None:
        if self.dump_path == Path(""):
            raise Fatal("Dump path not set")
        if not self.dump_path.is_dir() or self.dump_path.suffix != "":
            self.dump_path = self.dump_path.parent

        self.mod_name = self.dump_path.stem

        if self.destination == Path(""):
            self.destination = self.dump_path.parent / f"{self.mod_name}Mod"
            self.operator.report(
                {"WARNING"},
                f"Destination path not set, defaulting to {self.destination}",
            )
        if self.destination.is_file():
            self.destination = self.destination.parent
        if self.destination.resolve() == self.dump_path.resolve():
            raise Fatal("Destination path can't be the same as Dump path")
        self.destination.mkdir(parents=True, exist_ok=True)

    def _prepare_components(self) -> ModFile:
        hash_path = self.dump_path / "hash.json"
        self.hash_data = self.load_hashes(hash_path)
        if not self.hash_data:
            raise Fatal("Hash data is empty or invalid.")

        components: list[Component] = []
        mod_file = ModFile(
            self.mod_name, components, self.hash_data, self.game, self.credit
        )
        geometry_needed = self.write_buffers or self.write_ini
        candidates = set()
        if geometry_needed:
            candidates = {
                obj
                for obj in self.context.scene.objects
                if obj.type == "MESH" and self._include_object(obj)
            }
        for component in HashJsonData(hash_path, self.hash_data).components:
            prepare_geometry = geometry_needed and bool(component.draw_vb)
            if prepare_geometry:
                part_collections = [
                    self._part_collection(part) for part in component.parts
                ]
                if not any(
                    obj.name.startswith(component.fullname) for obj in candidates
                ) and not any(
                    collection and candidates.intersection(collection.all_objects)
                    for collection in part_collections
                ):
                    continue

            for index, part in enumerate(component.parts):
                if not self.copy_textures:
                    part.textures.clear()
                if prepare_geometry:
                    self._prepare_part(
                        part,
                        part_collections[index],
                        candidates,
                        self._exports_shape_keys(component),
                    )
            components.append(component)

        return mod_file

    def _include_object(self, obj: Object) -> bool:
        return (
            (self._selected is None or obj in self._selected)
            and (not self.ignore_hidden or obj.visible_get())
        )

    def _exports_shape_keys(self, component: Component) -> bool:
        return self.export_shapekeys and bool(
            component.position_vb and component.blend_vb
        )

    def _part_collection(self, part: Part) -> Collection | None:
        if collection := bpy.data.collections.get(part.fullname):
            return collection
        prefix = part.fullname.lower()
        collections = [
            collection
            for collection in bpy.data.collections
            if collection.name.lower().startswith(prefix)
        ]
        if len(collections) > 1:
            raise Fatal(f"Found multiple collections with the name {part.fullname}.")
        return collections[0] if collections else None

    def _prepare_part(
        self,
        part: Part,
        collection: Collection | None,
        candidates: set[Object],
        export_keys: bool,
    ) -> None:
        entries = list(self._part_meshes(collection, candidates))
        main_obj = self._part_reference(part, collection, entries, candidates)
        part.reference_obj = main_obj
        props = migoto_props(main_obj)
        part.first_index = props.get("3DMigoto:FirstIndex", part.first_index)
        part.index_count = props.get("3DMigoto:IndexCount", part.index_count)

        if not any(obj == main_obj for obj, _, _ in entries):
            entries.insert(0, (main_obj, "", 0))

        seen = set()
        for obj, collection_name, depth in entries:
            if obj in seen:
                continue
            seen.add(obj)
            mesh = self.process_mesh(main_obj, obj, export_keys)
            part.objects.append(SubObj(collection_name, depth, obj.name, obj, mesh))

    def _part_reference(
        self,
        part: Part,
        collection: Collection | None,
        entries: list[tuple[Object, str, int]],
        candidates: set[Object],
    ) -> Object:
        exact = self.context.scene.objects.get(part.fullname)
        if collection is not None and "3DMigoto:VBLayout" in collection and entries:
            return next((obj for obj, _, _ in entries if obj == exact), entries[0][0])

        if exact in candidates:
            return exact

        matches = [obj for obj in candidates if obj.name.startswith(part.fullname)]
        if len(matches) == 1:
            return matches[0]

        for obj, _, _ in entries:
            if "3DMigoto:VBLayout" in migoto_props(obj):
                return obj
        if matches:
            raise Fatal(f"Found multiple objects with the name {part.fullname}.")
        raise Fatal(f"Cannot find an export mesh for {part.fullname} in the scene.")

    def _part_meshes(
        self,
        collection: Collection | None,
        candidates: set[Object],
        depth: int = 0,
    ) -> Iterator[tuple[Object, str, int]]:
        if collection is None:
            return

        collection_name = collection.name if depth else ""
        for obj in sorted(collection.objects, key=lambda obj: obj.name):
            if obj in candidates:
                yield obj, collection_name, depth
        for child in collection.children:
            yield from self._part_meshes(child, candidates, depth + 1)

    def process_mesh(self, main_obj: Object, obj: Object, export_keys: bool) -> Mesh:
        """Process the mesh of the object."""
        final_mesh = self._mesh_for_export(obj, export_keys)

        if main_obj != obj:
            final_mesh.transform(obj.matrix_world)
            final_mesh.transform(main_obj.matrix_world.inverted())
        mesh_triangulate(final_mesh)

        masked_groups = {
            group.index for group in obj.vertex_groups if group.name.startswith("MASK")
        }
        if masked_groups:
            for vertex in final_mesh.vertices:
                for group in vertex.groups:
                    if group.group in masked_groups:
                        group.weight = 0.0
        return final_mesh

    def _mesh_for_export(self, obj: Object, export_keys: bool) -> Mesh:
        if self.apply_modifiers and self.export_shapekeys:
            return self._evaluated_mesh_copy(obj, export_keys)

        owner = obj.evaluated_get(self._depsgraph) if self.apply_modifiers else obj
        mesh = owner.to_mesh()
        if mesh is None:
            raise Fatal(f"Object {obj.name} cannot be converted to an export mesh.")
        self._mesh_owners.append((owner, obj))
        return mesh

    def _evaluated_mesh_copy(self, obj: Object, export_keys: bool) -> Mesh:
        keys = shape_key_export.matching_keys(obj.data.shape_keys) if export_keys else {}
        unmuted = [block for block in keys.values() if not block.mute]

        try:
            # Exported keys are applied by ZZMI, so keep them out of the base mesh.
            for block in unmuted:
                block.mute = True
            if unmuted:
                self._depsgraph.update()
            evaluated = obj.evaluated_get(self._depsgraph)
            # Updating the depsgraph for another object can invalidate evaluated meshes.
            mesh = bpy.data.meshes.new_from_object(
                evaluated, preserve_all_data_layers=True, depsgraph=self._depsgraph
            )
            self._temporary_meshes.append(mesh)
        finally:
            for block in unmuted:
                block.mute = False

        if keys and not shape_key_export.has_matching_topology(obj.data, mesh):
            raise Fatal(
                f"Modifiers change the topology of {obj.name}. "
                "Disable those modifiers or turn off Apply modifiers and shapekeys "
                "to export shape keys."
            )
        return mesh

    def generate_buffers(self) -> None:
        self.files_to_write = {}
        self.files_to_copy = [
            (texture.path, self.destination / (texture.fullname + texture.extension))
            for component in self.mod_file.components
            for part in component.parts
            for texture in part.textures
        ]
        if not (self.write_buffers or self.write_ini):
            return

        for component in self.mod_file.components:
            if component.draw_vb and component.parts:
                self._generate_component_buffers(component)

    def _generate_component_buffers(self, component: Component) -> None:
        first_part = component.parts[0]
        model = DataModelXXMI.from_obj(
            first_part.reference_obj,
            self.game,
            self.normalize_weights,
            component.blend_vb,
            component.texcoord_vb,
        )

        chunks: dict[str, list[NDArray]] = {key: [] for key in model.buffers_format}
        vertex_offset = 0
        for part in component.parts:
            vertex_offset = self._generate_part_buffers(
                part, model, chunks, vertex_offset
            )

        component.vertex_count = vertex_offset
        component.strides = {
            key.lower(): layout.stride
            for key, layout in model.buffers_format.items()
            if key != "IB"
        }
        if self._exports_shape_keys(component):
            shape_buffers = shape_key_export.build_buffers(component, model.mirror_mesh)
            if self.write_buffers:
                for key, buffer in shape_buffers.items():
                    path = self.destination / (component.fullname + key + ".buf")
                    self.files_to_write[path] = buffer

        if not self.write_buffers:
            return

        buffers = {
            key: NumpyBuffer(layout, data=self._join_chunks(chunks[key]))
            for key, layout in model.buffers_format.items()
        }
        if self.outline_optimization and chunks["IB"]:
            self.optimize_outlines(buffers)
        for key, buffer in buffers.items():
            if key != "IB" and buffer.data is not None:
                path = self.destination / (component.fullname + key + ".buf")
                self.files_to_write[path] = buffer.data

    def _generate_part_buffers(
        self,
        part: Part,
        model: DataModelXXMI,
        chunks: dict[str, list[NDArray]],
        vertex_offset: int,
    ) -> int:
        print(f"Processing {part.fullname} " + "-" * 10)
        part_indices: list[NDArray] = []
        index_offset = 0
        for entry in part.objects:
            if not entry.mesh.polygons:
                continue

            print(f"Processing {entry.name}...")
            self.verify_mesh_requirements(entry.obj, entry.mesh, model.buffers_format)
            generated, vertex_ids = model.get_data(
                self.context, None, entry.obj, entry.mesh, [], model.mirror_mesh
            )

            entry.vertex_count = len(vertex_ids)
            if self.export_shapekeys:
                entry.vertex_ids = vertex_ids
                entry.vertex_offset = vertex_offset

            part.vertex_count += entry.vertex_count
            indices = generated["IB"].data
            entry.index_offset = index_offset
            entry.index_count = len(indices) if indices is not None else 0
            index_offset += entry.index_count

            if self.write_buffers:
                if indices is not None:
                    indices["INDEX"] += vertex_offset
                    part_indices.append(indices)
                for key, buffer in generated.items():
                    if buffer.data is not None and (
                        key != "IB" or self.outline_optimization
                    ):
                        chunks[key].append(buffer.data)
            vertex_offset += entry.vertex_count

        if part_indices:
            path = self.destination / (part.fullname + ".ib")
            self.files_to_write[path] = self._join_chunks(part_indices)
        return vertex_offset

    @staticmethod
    def _join_chunks(chunks: list[NDArray]) -> NDArray | None:
        if not chunks:
            return None
        if len(chunks) == 1:
            return chunks[0]
        return numpy.concatenate(chunks)

    def verify_mesh_requirements(
        self,
        obj: Object,
        mesh: Mesh,
        buffers_format: dict[str, BufferLayout],
    ) -> None:
        """Checks for format requirements in specific layouts"""
        semantics_to_check: list[BufferSemantic] = [
            semantic
            for layout in buffers_format.values()
            for semantic in layout.semantics
        ]
        missing_uvs: list[str] = []
        missing_colors: list[str] = []
        for sem in semantics_to_check:
            abs_enum: Semantic = sem.abstract.enum
            abs_name: str = sem.abstract.get_name()
            if (
                abs_enum == Semantic.Color
                and (
                    not hasattr(mesh, "vertex_colors")
                    or mesh.vertex_colors.get(abs_name) is None
                )
                and mesh.color_attributes.get(abs_name) is None
            ):
                missing_colors.append(abs_name)
            if abs_enum == Semantic.TexCoord and mesh.uv_layers.get(abs_name) is None:
                missing_uvs.append(abs_name)
            if abs_enum == Semantic.Blendweights:
                if len(mesh.vertices) > 0 and len(obj.vertex_groups) == 0:
                    self.operator.report(
                        {"WARNING"},
                        (
                            f"Mesh({obj.name}) requires vertex groups to be posed. "
                            "Please add vertex groups to the mesh if you intend for it to be rendered. "
                        ),
                    )
                max_groups: int = sem.format.get_num_values()
                for vertex in mesh.vertices:
                    if len(vertex.groups) > max_groups:
                        self.operator.report(
                            {"WARNING"},
                            (
                                f"Mesh({obj.name}) has some vertex with more VGs than the amount supported by the buffer format ({max_groups}). "
                                "Please remove the extra groups from the vertex or use to clean up the weights(limit total plus normalization). "
                                "Alternatively you can enable normalize weights to format(Ignore this warning if you already have it enabled)"
                            ),
                        )
                        break
        # At the moment these errors made the UV layers and vertex colors mandatory to export
        # in the future we might want to make them optional or auto generate them
        if len(missing_uvs) > 0:
            raise Fatal(
                f"Mesh({obj.name}) is missing the following UV layers: {', '.join(missing_uvs)}. "
                f"Please add them to the mesh before exporting."
            )
        if len(missing_colors) > 0:
            raise Fatal(
                f"Mesh({obj.name}) is missing the following vertex colors: {', '.join(missing_colors)}. "
                f"Please add them to the mesh before exporting."
            )

    def generate_ini(
        self,
        template_name: str = "default.ini.j2",
    ) -> None:
        # Extensions handle modifiable paths differently. If we ever move to them we should make modifications in here
        if self.write_ini is False:
            return
        print("Generating .ini file")
        addon_path: Path = Path(__file__).parent.parent
        templates_paths: list[Path] = [addon_path / "templates"]
        if self.template is not None and self.template.is_file():
            templates_paths.insert(0, self.template.parent)
            template_name = self.template.name
        env: Environment = Environment(
            loader=FileSystemLoader(searchpath=templates_paths),
            extensions=[ExprStmtExtension],
            trim_blocks=True,
            lstrip_blocks=True,
        )
        template = env.get_template(template_name)
        zzmi_template = GameEnum.ZenlessZoneZero + ".ini.j2"
        default_zzmi = (
            template_name == "default.ini.j2" and self.game == GameEnum.ZenlessZoneZero
        )
        if default_zzmi or template_name == zzmi_template:
            zzmi_path = Path(env.get_template(zzmi_template).filename)
            if zzmi_path == addon_path / "templates" / zzmi_template:
                self._validate_texture_filters()

        print(f"Using template {template_name}")
        ini_file: INI_file = INI_file(
            template.render(
                version=ADDON_VERSION,
                mod_file=self.mod_file,
                credit=self.credit,
                game=self.game,
                character_name=self.mod_name,
                scene=self.context.scene,
            )
        )
        ini_file.clean_up_indentation()
        ini_body: str = str(ini_file)
        self.files_to_write[self.destination / (self.mod_name + ".ini")] = ini_body

    def _validate_texture_filters(self) -> None:
        missing = [
            texture.fullname
            for component in self.mod_file.components
            if component.ib
            for part in component.parts
            for texture in part.textures
            if not texture.dhash
        ]
        if missing:
            raise Fatal(
                "Texture dHash missing from hash.json for "
                + ", ".join(missing)
                + ". Re-dump the model with dHash metadata or disable Copy textures."
            )

    def optimize_outlines(self, output_buffs: dict[str, NumpyBuffer]) -> None:
        """Optimize the outlines of the meshes with angle-weighted normal averaging."""

        def unit_vector(vector: NDArray) -> NDArray:
            """Normalize the input vector to unit length."""
            norm = numpy.linalg.norm(vector, axis=1, keepdims=True)
            norm = numpy.where(norm == 0, 1, norm)
            return vector / norm

        pos_buf: NumpyBuffer = output_buffs["Position"]
        if len(pos_buf) == 0:
            return

        tex_buf: NumpyBuffer = output_buffs["Texcoord"]
        ib_data: NDArray = output_buffs["IB"].data["INDEX"]

        start_time: int | float = time.time()

        loops_coord: NDArray = pos_buf.data["POSITION"][ib_data, 0:3]
        triangles: NDArray = loops_coord.reshape(-1, 3, 3)
        edge0: NDArray = triangles[:, 1] - triangles[:, 2]
        edge1: NDArray = triangles[:, 2] - triangles[:, 0]
        edge2: NDArray = triangles[:, 0] - triangles[:, 1]

        # Precompute pairwise cross vectors and their magnitudes (reuse for face normals and angles)
        cross01 = numpy.cross(edge0, edge1)  # edge0 x edge1
        cross12 = numpy.cross(edge1, edge2)  # edge1 x edge2
        cross20 = numpy.cross(edge2, edge0)  # edge2 x edge0

        cross01_mag = numpy.linalg.norm(cross01, axis=1)
        cross12_mag = numpy.linalg.norm(cross12, axis=1)
        cross20_mag = numpy.linalg.norm(cross20, axis=1)

        # Precompute pairwise dot products
        dot01 = numpy.einsum("ij,ij->i", edge0, edge1)
        dot12 = numpy.einsum("ij,ij->i", edge1, edge2)
        dot20 = numpy.einsum("ij,ij->i", edge2, edge0)

        # Interior angle at each loop corner via atan2(||a x b||, a.b); avoids the
        # sign/abs ambiguity of a plain arccos on the unit edges. Measured to match
        # the game's weighting better than the previously used abs-based calc_angle.
        angle0: NDArray = numpy.arctan2(cross12_mag, -dot12).astype(numpy.float32)
        angle1: NDArray = numpy.arctan2(cross20_mag, -dot20).astype(numpy.float32)
        angle2: NDArray = numpy.arctan2(cross01_mag, -dot01).astype(numpy.float32)

        loops_angle: NDArray = numpy.zeros((len(triangles), 3), dtype=numpy.float32)
        loops_angle[:, 0] = angle0
        loops_angle[:, 1] = angle1
        loops_angle[:, 2] = angle2

        # Loop normals for the weld. The outline must be derived from the
        # mesh's pure geometry (per-triangle face normals), not from the
        # buffer's NORMAL semantic: users customize the displayed normals,
        # which must never corrupt the outline. On the faithful Ramielle
        # mesh, the geometry weld reproduces the game's TEXCOORD1 mask at
        # >99.8% agreement (best of any variant). Only when the user
        # explicitly enables custom normals do we weld with the authored
        # split normals instead, as a deliberate opt-in.
        use_loop_normals: bool = self.outline_custom_normals
        if use_loop_normals and "NORMAL" in pos_buf.data.dtype.names:
            loops_face_normal: NDArray = unit_vector(
                pos_buf.data["NORMAL"][ib_data, 0:3]
            )
        else:
            if use_loop_normals:
                print(
                    "WARNING: outline normals require a NORMAL semantic; falling back to geometry face normals."
                )
            faces_normal: NDArray = unit_vector(cross01)
            loops_face_normal: NDArray = faces_normal.repeat(3, axis=0)

        verts_outline_vector: NDArray = numpy.zeros(
            (len(pos_buf), 3), dtype=numpy.float32
        )

        loops_angle = loops_angle.flatten()
        loops_weighted_normal = loops_face_normal * loops_angle[:, None]

        # Smooth-normal weld. Group loops by position (merging split-seam
        # duplicates that share a surface point even across small positional
        # drift), then angle-average the weighted normals per group. The
        # averaged normal is always used -- no crease/raw-face fallback: a
        # coherence-based fallback snaps mildly curved smooth areas to a raw
        # face normal, which shows up as high-frequency speckle on the outline.
        # Loop normals come from geometry by default (matching the game) or
        # from the buffer's authored split normals when custom normals are on.
        loops_round_coord: NDArray = numpy.round(
            loops_coord, self.outline_rounding_precision
        )
        unique_groups, _, u_inverse = numpy.unique(
            loops_round_coord,
            axis=0,
            return_index=True,
            return_inverse=True,
        )

        accumulated_normals: NDArray = numpy.zeros(
            (len(unique_groups), 3), dtype=numpy.float32
        )
        # Use numpy.add.at to efficiently sum weighted normals per group
        numpy.add.at(accumulated_normals, u_inverse, loops_weighted_normal)
        verts_outline_vector[ib_data] = unit_vector(accumulated_normals[u_inverse])

        if self.game == GameEnum.HonkaiImpactPart2:
            # HI3 Part 2 stores the outline in the vertex COLOR: RGB is the
            # object-space outline normal (angle-weighted weld), alpha is a
            # per-vertex outline weight capped at 0.5, tapered off at sharp
            # creases and mostly zero on non-outline components (eyes/mouth).
            # The game encodes the signed direction as UNORM with 2c-1 (and
            # the shader decodes it back), so re-centre the signed weld into
            # 0..1 and re-scale the stored alpha bytes to 0..1 before the
            # UNORM8 encoder converts them; passing signed vectors straight
            # through would wrap the negative channels into garbage.
            filled_outline = numpy.zeros_like(pos_buf.data["COLOR"], numpy.float32)
            filled_outline[:, 0:3] = (verts_outline_vector + 1.0) * 0.5

            result_abstract = AbstractSemantic(Semantic.Color)
            result_buf = pos_buf
            result_element: BufferSemantic | None = result_buf.layout.get_element(
                result_abstract
            )
            filled_outline[:, 3] = result_element.format.type_decoder(
                pos_buf.data["COLOR"][:, 3]
            )
            result_data = filled_outline

        elif self.game == GameEnum.ZenlessZoneZero:
            # Outlines for ZZZ are stored in TEXCOORD1 as the projected
            # outline normal in tangent space. The per-vertex angle-weighted
            # loop-normal weld (accumulated over rounding groups, matching the
            # game's own construction) is projected through the mesh's smooth
            # TBN basis (smooth NORMAL/TANGENT/BITANGENTSIGN), written raw.
            outline_vert: NDArray = verts_outline_vector
            tan: NDArray = unit_vector(pos_buf.data["TANGENT"][:, 0:3])
            bitansign: NDArray = pos_buf.data["BITANGENTSIGN"][:, None]
            bitan: NDArray = (
                numpy.cross(pos_buf.data["NORMAL"][:, 0:3], tan) * bitansign
            )
            dot_prods: NDArray = numpy.zeros(
                (len(outline_vert), 2), dtype=numpy.float32
            )
            dot_prods[:, 0] = numpy.einsum("ij,ij->i", tan, outline_vert)
            dot_prods[:, 1] = numpy.einsum("ij,ij->i", bitan, outline_vert)
            # The game writes TEXCOORD1 only where the angle-weighted
            # outline normal actually bends away from the vertex normal
            # (real creases/silhouettes). Where the weld hugs the smooth
            # normal the outline is null. The game applies a hard cut with
            # no fade band - above it the magnitude is the raw tangent-space
            # projection (|sin(divergence)| rising across the whole range),
            # so smoothing the gate would distort correct high-divergence
            # values. The cutoff is configurable in the UI; the default is
            # tuned to best reproduce the game's ZZZ mask with the
            # geometry weld.
            aligned = numpy.einsum(
                "ij,ij->i",
                outline_vert,
                pos_buf.data["NORMAL"][:, 0:3],
            )
            weld_divergence = numpy.degrees(numpy.arccos(numpy.clip(aligned, -1, 1)))
            fade = (weld_divergence >= self.outline_gate_divergence).astype(
                numpy.float32
            )
            dot_prods[:, 0] *= fade
            dot_prods[:, 1] *= fade

            result_abstract = AbstractSemantic(Semantic.TexCoord, 1)
            result_buf = tex_buf
            result_data = dot_prods
        else:
            result_abstract = AbstractSemantic(Semantic.Tangent)
            result_data = verts_outline_vector
            result_buf = pos_buf

        result_element: BufferSemantic | None = result_buf.layout.get_element(
            result_abstract
        )
        if result_element is None:
            # TODO: might want to force add anyways
            self.operator.report(
                {"WARNING"},
                "Semantic not found in the buffer layout. Skipping outline optimization.",
            )
        else:
            result_buf.import_semantic_data(
                result_data,
                result_element,
                [result_element.format.type_encoder],
            )
        print(f"Optimized outlines in {time.time() - start_time:.4f} seconds")

    def write_files(self) -> None:
        """Write the files to the destination."""
        self.destination.mkdir(parents=True, exist_ok=True)
        print("Writing files:")
        for file_path, content in self.files_to_write.items():
            try:
                print(f" - {file_path.name}")
                if isinstance(content, str) and self.write_ini:
                    with open(file_path, "w", encoding="utf-8") as file:
                        file.write(content)
                elif isinstance(content, numpy.ndarray) and self.write_buffers:
                    content.tofile(file_path)
            except OSError as e:
                raise Fatal(f"Error writing file {file_path}: {e}")
        if self.copy_textures:
            self._write_textures()

    def _write_textures(self) -> None:
        for source, destination in self.files_to_copy:
            try:
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not self.ignore_existing_textures:
                    self._replace_texture(source, destination)
                elif not self._copy_new_texture(source, destination):
                    print(f" - {destination.name} skipped.")
                    continue
                print(f" - {destination.name}")
            except OSError as error:
                raise Fatal(
                    f"Error copying file {source} to {destination}: {error}"
                ) from error

    @staticmethod
    def _replace_texture(source: Path, destination: Path) -> None:
        with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as file:
            temporary = Path(file.name)

        try:
            shutil.copy(source, temporary)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)

    @staticmethod
    def _copy_new_texture(source: Path, destination: Path) -> bool:
        try:
            output = destination.open("xb")
        except FileExistsError:
            return False

        try:
            with output, source.open("rb") as input_file:
                shutil.copyfileobj(input_file, output)
            shutil.copymode(source, destination)
        except OSError:
            destination.unlink(missing_ok=True)
            raise
        return True

    def cleanup(self) -> None:
        for owner, original in self._mesh_owners:
            owner.to_mesh_clear()
            if isinstance(original.data, Mesh):
                original.data.update()
        self._mesh_owners.clear()
        for mesh in self._temporary_meshes:
            bpy.data.meshes.remove(mesh)
        self._temporary_meshes.clear()

    def export(self) -> None:
        start = time.perf_counter()
        try:
            if not self.mod_file.components:
                raise Fatal("No components found to export.")
            print(f"Exporting {self.mod_name} to {self.destination}")
            self.generate_buffers()
            self.generate_ini()
            self.write_files()
        finally:
            self.cleanup()

        elapsed = time.perf_counter() - start
        self.operator.report(
            {"INFO"},
            f"Exported {self.mod_name} to {self.destination} in {elapsed:.2f} seconds",
        )

    def load_hashes(self, path: Path) -> list[dict]:
        """Load the hash data from the hash.json file."""
        if not path.exists() or not path.is_file():
            raise Fatal(f"Hash file {path} does not exist or is not a file.")
        with open(path, "r") as f:
            char_hashes = json.load(f)
        # TODO: Check for hash.json integrity
        return char_hashes
