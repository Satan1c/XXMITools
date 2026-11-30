import copy
import time
from dataclasses import dataclass, field
from pathlib import Path

import bmesh
import bpy
from bpy.types import Collection, Context, Mesh, Object, Operator
from bpy_extras.io_utils import axis_conversion

from .data.byte_buffer import MigotoFormat, Semantic
from .data.data_model import DataModelXXMI
from .data.hash_json import Component, HashJsonData
from .data.numpy_mesh import NumpyMesh, NumpyMeshGroup
from .datastructures import Fatal, ImportPaths


@dataclass
class ImporterOptions:
    flip_texcoord_v: bool = False
    flip_winding: bool = False
    flip_mesh: bool = False
    flip_normal: bool = False
    create_materials: bool = False
    create_collections: bool = False
    properties_container: str = "NONE"
    load_related: bool = False
    load_related_so_vb: bool = False
    load_buf: bool = True
    load_buf_limit_range: bool = False
    merge_meshes: bool = False
    pose_cb: str | None = None
    pose_cb_off: tuple[int, int] | None = None
    pose_cb_step: int | None = None
    semantic_remap: dict[str, Semantic] = field(default_factory=dict)
    merge_verts: bool = False
    tris_to_quads: bool = False
    clean_loose: bool = False
    import_paths: set[ImportPaths] = field(default_factory=set)
    axis_forward: str = "Y"
    axis_up: str = "Z"


# TODO: Support multiple vertex buffers and pose data


def _extract_path(
    path_or_tuple: str | tuple[str, str] | list[str] | None,
) -> Path | None:
    """
    Extract the text path from either a string path or a (binary, text) tuple.
    When use_bin=True, paths are tuples of (binary_path, text_path).
    When use_bin=False, paths are simple strings.
    A None input (or a pair with no text path) yields None for no-IB meshes.
    """
    if path_or_tuple is None:
        return None

    if isinstance(path_or_tuple, (tuple, list)):
        # Return the text path (second element of the tuple)
        found = path_or_tuple[1] if len(path_or_tuple) > 1 else path_or_tuple[0]
    else:
        found = path_or_tuple

    if found is None:
        return None

    if isinstance(found, str):
        return Path(found).absolute()
    return found.absolute()


def _component_name_from_paths(paths: ImportPaths) -> str:
    """
    Derive the component (mesh) name for grouping purposes.
    Prefers the index buffer name; falls back to the vertex buffer name when
    a mesh has no index buffer (use_bin tuples or no-IB dumps).
    """
    ib_path = _extract_path(paths.ib_paths)
    if ib_path is not None:
        return ib_path.stem.split("-ib")[0]

    if paths.vb_paths:
        vb_path = _extract_path(paths.vb_paths[0])
        if vb_path is not None:
            return vb_path.stem.split("-vb")[0]

    return "unamed"


def _find_fmt(paths: ImportPaths) -> tuple[Path | None, int | None]:
    """
    Locate the component .fmt and the IB block this buffer pair maps to.
    A `<name>-ib.buf` uses every block of `<name>.fmt`, while a part buffer
    `<name><letter>-ib=<hash>.buf` uses block `letter` of `<name>.fmt`.
    """
    name = _component_name_from_paths(paths)
    folder = _extract_path(paths.vb_paths[0]).parent
    fmt_path = folder / (name + ".fmt")
    if fmt_path.is_file():
        return fmt_path, None

    fmt_path = folder / (name[:-1] + ".fmt")
    if name[-1:].isupper() and fmt_path.is_file():
        return fmt_path, ord(name[-1]) - ord("A")

    return None, None


def _split_parts(
    paths: ImportPaths, formats_cache: dict[Path, list[MigotoFormat]]
) -> list[tuple[str, ImportPaths, MigotoFormat | None]]:
    name = _component_name_from_paths(paths)
    fmt_path, block = _find_fmt(paths)
    if fmt_path is None:
        return [(name, paths, None)]
    if fmt_path not in formats_cache:
        with open(fmt_path) as fmt_file:
            formats_cache[fmt_path] = MigotoFormat.from_multi_fmt_file(fmt_file)
    formats = formats_cache[fmt_path]
    if block is None:
        return [(name + chr(ord("A") + i), paths, f) for i, f in enumerate(formats)]
    if block >= len(formats):
        raise Fatal(f"{fmt_path.name} has no index buffer block for part {name[-1]}")
    return [(name, paths, formats[block])]


class ObjectImporter:
    def import_object(self, operator: Operator, context: Context, cfg):
        if not cfg.import_paths:
            raise Fatal("No matching vertex and index buffers found")

        # Extract the first path, handling both string and tuple formats
        first_import_path = next(iter(cfg.import_paths))
        first_vb_path = _extract_path(first_import_path.vb_paths[0])
        import_folder: Path = Path(first_vb_path).parent

        assert import_folder is not None
        assert context.scene is not None and context.scene.collection is not None

        start_time = time.time()
        print(f"Object import started for '{import_folder.stem}' folder")
        hash_json_data: HashJsonData | None = None
        try:
            hash_json_data = HashJsonData(import_folder / "hash.json")
        except FileNotFoundError:
            if cfg.merge_meshes or cfg.create_materials:
                operator.report(
                    {"WARNING"},
                    f"Specified folder is missing hash.json! Expected at: {import_folder / 'hash.json'}",
                )

        imported_objects: list[Object] = self.process_objects(
            operator, cfg, hash_json_data
        )
        if len(imported_objects) == 0:
            raise Fatal("Specified folder is missing files for components!")

        self.setup_collections(
            operator, context, cfg, hash_json_data, imported_objects, import_folder
        )
        print(f"Total import time: {time.time() - start_time:.3f}s")

    def process_objects(
        self, operator: Operator, cfg, hash_json_data: HashJsonData | None
    ) -> list[Object]:
        imported_objects: list[Object] = []

        # We use lists to ensure the order is kept
        grouped_paths: dict[str, list[tuple[ImportPaths, MigotoFormat | None]]] = {}
        formats_cache: dict[Path, list[MigotoFormat]] = {}
        entries = [
            e for p in cfg.import_paths for e in _split_parts(p, formats_cache)
        ]
        if cfg.merge_meshes and hash_json_data is not None:
            for component in hash_json_data.components:
                # TODO: Either reimplement this section as traditional import dealt with merged meshes or
                # at the very least remove dependency on hash.json/dump folder for framedump meshes to be efectively imported
                fullname: str = component.fullname
                result: list[tuple[ImportPaths, MigotoFormat | None]] = []
                for part in component.parts:
                    part_result = next(
                        (
                            (paths, fmt)
                            for part_name, paths, fmt in entries
                            if part_name == part.fullname
                        ),
                        None,
                    )
                    if part_result:
                        result.append(part_result)
                if len(result) > 0:
                    grouped_paths[fullname] = result
        else:
            for fullname, paths, fmt in entries:
                if fullname not in grouped_paths:
                    grouped_paths[fullname] = []
                grouped_paths[fullname].append((paths, fmt))

        for fullname, paths in grouped_paths.items():
            obj: Object = self.import_component(
                operator,
                cfg,
                paths,
                hash_json_data,
                fullname,
                axis_forward=cfg.axis_forward,
                axis_up=cfg.axis_up,
            )

            imported_objects.append(obj)

        return imported_objects

    def import_component(
        self,
        operator: Operator,
        cfg: ImporterOptions,
        paths: list[tuple[ImportPaths, MigotoFormat | None]],
        hash_json_data: HashJsonData | None,
        name: str,
        axis_forward="Y",
        axis_up="Z",
    ):
        start_time = time.time()
        numpy_mesh_group: NumpyMeshGroup = NumpyMeshGroup()

        migoto_format: MigotoFormat | None | int = -1
        for p, part_format in paths:
            vb_paths, ib_path, use_bin, _ = p
            # Extract text path from either string or (binary, text) tuple
            vb_path: Path = _extract_path(vb_paths[0])
            ib_path: Path = _extract_path(ib_path)
            fmt_path: Path = vb_path.with_suffix(".fmt")
            migoto_format = part_format or MigotoFormat.from_paths(
                fmt_path, vb_path, ib_path
            )
            if migoto_format.vb_layout is None or migoto_format.format is None:
                raise Fatal(
                    f"Specified .fmt file for {fmt_path.stem} is missing vertex buffer layout!",
                )

            deltas_path = None
            if part_format is not None and use_bin:
                component = _find_fmt(p)[0].stem
                candidate = vb_path.with_name(component + "-SKDeltas.buf")
                if candidate.is_file():
                    deltas_path = candidate
                    try:
                        migoto_format.add_binary_shapekey_elements()
                    except ValueError as error:
                        raise Fatal(f"{candidate.name}: {error}") from error

            mesh_format = migoto_format
            if cfg.semantic_remap:
                mesh_format = copy.deepcopy(migoto_format)
                mesh_format.vb_layout = migoto_format.vb_layout.generate_remapped_layout(
                    cfg.semantic_remap
                )

            mesh = NumpyMesh.from_paths(
                mesh_format,
                vb_path,
                ib_path,
                fmt_path,
                use_bin,
                deltas_path=deltas_path,
            )
            if part_format is not None:
                n = part_format.ib_layout.semantics[0].get_num_values()
                start = part_format.first_index // n
                end = start + part_format.index_count // n
                mesh.index_buffer.data = mesh.index_buffer.data[start:end]
            numpy_mesh_group.add_mesh(mesh)
        if migoto_format == -1 or (format := migoto_format) is None:
            raise Fatal(f"Failed to determine vertex format for component {name}!")
        vg_remap = None
        # if cfg.import_skeleton_type == "MERGED":
        #     component_pattern = re.compile(r".*component[ -_]*([0-9]+).*")
        #     result = component_pattern.findall(fmt_path.name.lower())
        #     if len(result) == 1:
        #         component = extracted_object.components[int(result[0])]
        #         vg_remap = numpy.array(list(component.vg_map.values()))

        mesh: Mesh = bpy.data.meshes.new(name)
        obj: Object = bpy.data.objects.new(mesh.name, mesh)
        assert mesh is not None and obj is not None

        obj.matrix_world = axis_conversion(axis_forward, axis_up).to_4x4()
        model = DataModelXXMI()
        model.flip_winding = cfg.flip_winding
        model.flip_texcoord_v = cfg.flip_texcoord_v
        model.legacy_vertex_colors = False

        if cfg.create_materials and hash_json_data is not None:
            self.set_materials(operator, obj, name, cfg, hash_json_data)
        model.set_data(obj, mesh, numpy_mesh_group, vg_remap, mirror_mesh=cfg.flip_mesh)
        self.set_custom_properties(obj, format, cfg)

        num_shapekeys: int = (
            0
            if mesh.shape_keys is None
            else len(getattr(mesh.shape_keys, "key_blocks", []))
        )
        print(
            f"{name} import time: {time.time() - start_time:.3f}s ({len(mesh.vertices)} vertices, {len(mesh.loops)} indices, {num_shapekeys} shapekeys)"
        )
        return obj

    def cleanup_object(
        self, operator: Operator, context: Context, obj: Object, cfg: ImporterOptions
    ):
        if cfg.merge_meshes and not cfg.clean_loose:
            operator.report(
                {"WARNING"},
                "Mesh merging enabled without loose geometry cleanup! This may result in floating vertex hidden among your mesh. Consider enabling 'Clean Loose' option to remove them.",
            )
        assert obj.data is not None and isinstance(obj.data, Mesh)
        assert context.view_layer is not None

        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        context.view_layer.objects.active = obj
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            bpy.ops.mesh.select_all(action="SELECT")
            if cfg.merge_verts:
                bpy.ops.mesh.remove_doubles(use_sharp_edge_from_normals=True)
            if cfg.tris_to_quads:
                bpy.ops.mesh.tris_convert_to_quads(
                    uvs=True, vcols=True, seam=True, sharp=True, materials=True
                )
            if cfg.clean_loose:
                bpy.ops.mesh.delete_loose()
        except Exception as e:
            operator.report(
                {"WARNING"},
                f"Failed to clean up mesh {obj.name} after import! Error: {e}",
            )
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")

    def set_custom_properties(
        self, obj: Object, migoto_format: MigotoFormat, cfg: ImporterOptions
    ):
        if migoto_format.vb_layout is None or migoto_format.format is None:
            raise Fatal(
                f"Specified .fmt file is missing vertex buffer layout for object {obj.name}!",
            )
        obj["3DMigoto:VBLayout"] = migoto_format.vb_layout.serialise()
        obj["3DMigoto:Topology"] = migoto_format.topology
        # for raw_vb in vb.vbs:
        #     obj["3DMigoto:VB%iStride" % raw_vb.idx] = raw_vb.stride
        obj["3DMigoto:VB0Stride"] = migoto_format.vb_layout.stride
        obj["3DMigoto:FirstVertex"] = migoto_format.first_vertex
        obj["3DMigoto:VertexCount"] = migoto_format.vertex_count
        obj["3DMigoto:FlipWinding"] = cfg.flip_winding
        obj["3DMigoto:FlipNormal"] = cfg.flip_normal
        obj["3DMigoto:FlipMesh"] = cfg.flip_mesh
        obj["3DMigoto:IBFormat"] = migoto_format.format.get_format()
        obj["3DMigoto:FirstIndex"] = migoto_format.first_index
        obj["3DMigoto:IndexCount"] = migoto_format.index_count
        if migoto_format.sk_offsets is not None and migoto_format.sk_counts is not None:
            obj["3DMigoto:SKOffsets"] = migoto_format.sk_offsets
            obj["3DMigoto:SKCounts"] = migoto_format.sk_counts
        for uv in obj.data.uv_layers:
            obj[f"3DMigoto:{uv.name}"] = {"flip_v": cfg.flip_texcoord_v}

    def set_materials(
        self,
        operator: Operator,
        obj: Object,
        name: str,
        cfg: ImporterOptions,
        hash_json_data: HashJsonData,
    ):
        def add_material(obj, part, diffuse):
            # TODO: add proper node support for old versions and fall off color to surface in case of errors
            mat_name = part.fullname
            mat = bpy.data.materials.new(mat_name)
            mat.use_nodes = True
            if mat.node_tree is None:
                operator.report(
                    {"WARNING"},
                    f"Failed to create node tree for material {mat_name}! Skipping..",
                )
                return
            if (bsdf := mat.node_tree.nodes.get("Principled BSDF")) is None:
                operator.report(
                    {"WARNING"},
                    f"Failed to find Principled BSDF node for material {mat_name}! Skipping..",
                )
                return
            if (tex_image := mat.node_tree.nodes.new("ShaderNodeTexImage")) is None:
                operator.report(
                    {"WARNING"},
                    f"Failed to create Image Texture node for material {mat_name}! Skipping..",
                )
                return

            for img in bpy.data.images:
                if img.filepath == str(diffuse.path):
                    material_img = img
                    break
            else:
                material_img = bpy.data.images.load(str(diffuse.path))
                material_img.alpha_mode = "CHANNEL_PACKED"
            tex_image.image = material_img
            mat.node_tree.links.new(
                bsdf.inputs["Base Color"],
                tex_image.outputs["Color"],
            )
            obj.data.materials.append(mat)
            prop_name = f"3DMigoto:Material_{part.name}"
            obj[prop_name] = mat

            obj.id_properties_ui(prop_name).update(id_type="MATERIAL", description="")

        if cfg.merge_meshes:
            component: Component = hash_json_data.get_component_by_fullname(name)
            for part in component.parts:
                if (diffuse := part.get_texture_by_name("diffuse")) is None:
                    operator.report(
                        {"WARNING"},
                        f"Failed to find diffuse texture for {part.fullname} in dump folder!",
                    )
                    continue
                if not diffuse.path.exists():
                    operator.report(
                        {"WARNING"},
                        f"Diffuse texture file for {part.fullname} not found at expected path: {diffuse.path}",
                    )
                    continue
                add_material(obj, part, diffuse)
            return

        if (part := hash_json_data.get_part_by_fullname(name)) is None:
            operator.report(
                {"WARNING"},
                f"Failed to find diffuse texture for {name} in dump folder!",
            )
            return
        if (diffuse := part.get_texture_by_name("diffuse")) is None:
            operator.report(
                {"WARNING"},
                f"Failed to find diffuse texture for {name} in dump folder!!",
            )
            return
        if not diffuse.path.exists():
            operator.report(
                {"WARNING"},
                f"Diffuse texture file for {name} not found at expected path: {diffuse.path}",
            )
            return
        add_material(obj, part, diffuse)

    def setup_collections(
        self,
        operator: Operator,
        context: Context,
        cfg: ImporterOptions,
        hash_json_data: HashJsonData | None,
        objs: list[Object],
        import_folder: Path,
    ):
        def fetch_by_fullname(objs: list[Object], fullname: str) -> Object | None:
            return next((o for o in objs if o.name.split(".")[0] == fullname), None)

        def create_and_link_collection(col_name: str, obj: Object, mesh_name: str):
            collection = bpy.data.collections.new(col_name)
            main_col.children.link(collection)
            if cfg.properties_container == "EMPTY_MESHES":
                props_col.objects.link(obj)
            else:
                collection.objects.link(obj)
            if cfg.properties_container == "COLLECTIONS":
                for k in [k for k in obj.keys() if k.startswith("3DMigoto:")]:
                    collection[k] = obj[k]
                    if isinstance(obj[k], bpy.types.ID):
                        collection.id_properties_ui(k).update_from(obj.id_properties_ui(k))
                    del obj[k]
            self.cleanup_object(operator, context, obj, cfg)
            if cfg.properties_container == "EMPTY_MESHES":
                mesh_obj = bpy.data.objects.new(mesh_name, obj.data.copy())
                mesh_obj.matrix_world = obj.matrix_world
                collection.objects.link(mesh_obj)
                bm = bmesh.new()
                bm.from_mesh(obj.data)
                bmesh.ops.delete(bm, geom=bm.verts, context="VERTS")
                bm.to_mesh(obj.data)
                bm.free()

        assert context.scene is not None and context.scene.collection is not None
        main_col: Collection = bpy.data.collections.new(import_folder.stem)
        context.scene.collection.children.link(main_col)

        if not cfg.create_collections or hash_json_data is None:
            for o in objs:
                main_col.objects.link(o)
                self.cleanup_object(operator, context, o, cfg)
            return

        assert hash_json_data is not None
        if cfg.properties_container == "EMPTY_MESHES":
            props_col = bpy.data.collections.new(import_folder.stem + "_CustomProperties")
            props_col.color_tag = "COLOR_08"
            main_col.children.link(props_col)
        for component in hash_json_data.components:
            if component_obj := fetch_by_fullname(objs, component.fullname):
                create_and_link_collection(
                    component.fullname, component_obj, component.name
                )

            if cfg.merge_meshes:
                continue
            for part in component.parts:
                if part_obj := fetch_by_fullname(objs, part.fullname):
                    create_and_link_collection(
                        part.fullname, part_obj, component.name + part.name
                    )
