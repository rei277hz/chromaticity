"""Generate the shipped native node library in pinned Blender."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def _install_packages(path):
    package = ModuleType("color_tools")
    package.__path__ = [str(path)]
    sys.modules[package.__name__] = package


def _grade_work(tree, attribution):
    """Count scalar work in the live graph, before backend-specific fusion.

    Report both the full graph and the subgraph downstream of pixel data.
    A selector uses the same per-lane count as in the fitting study. A Mix
    with a binary factor counts as a select, and multiply-add counts twice.
    Rewiring, packing, and alpha routing have no arithmetic cost.
    """
    from collections import Counter, defaultdict
    weights = {
        "cpu": dict(arithmetic=1, lookup=2, division=6, sqrt=4, exp_log=12, pow=24, trig=16, inverse_trig=24),
        "gpu": dict(arithmetic=1, lookup=4, division=4, sqrt=4, exp_log=4, pow=10, trig=8, inverse_trig=16),
    }
    stages = {name: stage for stage, names in attribution.items() for name in names}
    edges = defaultdict(list)
    pending = []
    for link in tree.links:
        if link.from_node.bl_idname == "NodeGroupInput" and link.from_socket.name in ("Color", "Alpha"):
            pending.append(link.to_node.name)
        edges[link.from_node.name].append(link.to_node.name)
    varying = set()
    while pending:
        name = pending.pop()
        if name not in varying:
            varying.add(name)
            pending.extend(edges[name])

    def cost(node):
        kind = node.bl_idname
        if kind in ("ShaderNodeTexImage", "CompositorNodeMapUV"):
            return Counter(lookup=1)
        if kind == "ShaderNodeClamp":
            return Counter(arithmetic=2)
        if kind == "ShaderNodeMix":
            return Counter(arithmetic=3 if node.data_type == "VECTOR" else 1)
        if kind in ("CompositorNodeSwitch", "CompositorNodeImage", "NodeGroupInput", "NodeGroupOutput",
                    "ShaderNodeValue", "ShaderNodeSeparateXYZ", "ShaderNodeCombineXYZ",
                    "CompositorNodeSeparateColor", "CompositorNodeSetAlpha"):
            return Counter()
        if kind not in ("ShaderNodeMath", "ShaderNodeVectorMath"):
            raise ValueError(f"Uncounted Grade node {kind}")
        op = node.operation
        lanes = 3 if kind == "ShaderNodeVectorMath" else 1
        if op == "DOT_PRODUCT":
            return Counter(arithmetic=5)
        if op in ("ADD", "SUBTRACT", "MULTIPLY", "MAXIMUM", "MINIMUM", "ABSOLUTE", "SIGN",
                  "SCALE", "FLOOR", "LESS_THAN", "GREATER_THAN", "COMPARE", "MULTIPLY_ADD"):
            return Counter(arithmetic=lanes * (2 if op == "MULTIPLY_ADD" else 1))
        category = {
            "DIVIDE": "division", "FLOORED_MODULO": "division", "SQRT": "sqrt", "POWER": "pow",
            "EXPONENT": "exp_log", "LOGARITHM": "exp_log", "SINE": "trig", "COSINE": "trig",
            "ARCTAN2": "inverse_trig",
        }[op]
        return Counter({category: lanes})

    def summary(count):
        return {"counts": dict(count), "scalar_ops": sum(count.values()), **{
            name: sum(w[key] * n for key, n in count.items()) for name, w in weights.items()
        }}

    pixel, all_nodes = defaultdict(Counter), Counter()
    for node in tree.nodes:
        count = cost(node)
        all_nodes.update(count)
        if node.name in varying:
            pixel[stages[node.name]].update(count)
    return {"nodes": len(tree.nodes), "all": summary(all_nodes),
            "per_pixel": summary(sum(pixel.values(), Counter())),
            "per_pixel_by_stage": {stage: summary(count) for stage, count in pixel.items()}}


def generate(packages, output_dir):
    """Emit every supported production topology from the canonical builders."""
    import bpy
    import numpy as np

    _install_packages(packages)
    from color_tools.kernel import lut
    from color_tools.kernel.prepare import prepare
    from color_tools.kernel.settings import SPACES, Settings
    from color_tools.kernel.grade_bindings import (
        PARAMETER_BANK_BINDINGS,
    )
    from color_tools.kernel.grade_bindings import PARAMETER_ROLE_BINDING
    from color_tools.kernel.grade_parameters import PARAMETER_ROLES, parameter_bank_images
    from color_tools.kernel.node_templates import SCHEMA as TEMPLATE_MANIFEST_SCHEMA
    from color_tools.kernel.node_templates import TEMPLATE_VARIANT, structure_receipt
    from color_tools.template_build.stack_shader_emitter import grade_source
    from color_tools.template_build.metadata import describe_template, tag_template
    from color_tools.template_build.stack_graph import build_stack_group
    from color_tools.template_build.grade_graph import build_grade_group
    from color_tools.template_build.wrapper_graph import build_wrapper_group
    from color_tools.template_build.fallback_graph import build_fallback_group

    if tuple(bpy.app.version) != (5, 2, 6):
        raise RuntimeError("Node templates must be generated by pinned Blender 5.2.6")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    variants = {}
    grade_node_attribution = {}
    grade_work = {}
    roots = set()
    tree_types = ("ShaderNodeTree", "CompositorNodeTree")
    space = SPACES[0]
    prepared = prepare(Settings(space=space))
    for tree_type in tree_types:
        key = f"grade:{tree_type}"
        node_attribution = {}
        built = build_grade_group(
            prepared, tree_type,
            name=f"PG Template Grade {tree_type.removesuffix('NodeTree')}",
            node_attribution=node_attribution,
        )
        grade_node_attribution[tree_type] = node_attribution
        grade_work[tree_type] = _grade_work(built.tree, node_attribution)
        record = tag_template(built.tree, key, "grade")
        parameter_primaries = [built.tree[key] for key in PARAMETER_BANK_BINDINGS]
        parameter_images = [
            image
            for primary in parameter_primaries
            for image in parameter_bank_images(primary).values()
        ]
        for bank in (0, 1):
            for role in PARAMETER_ROLES:
                for name in record["slots"].get(f"{role}:{bank}", ()):
                    built.tree.nodes[name].image = None
        for binding in PARAMETER_BANK_BINDINGS:
            if binding in built.tree:
                del built.tree[binding]
        for primary in parameter_primaries:
            for role in PARAMETER_ROLES:
                binding_key = PARAMETER_ROLE_BINDING + role
                if binding_key in primary:
                    del primary[binding_key]
        for image in parameter_images:
            if image.users != 0:
                raise RuntimeError("Grade template retained a parameter Image")
            bpy.data.images.remove(image)
        variants[key] = describe_template(built.tree, key, "grade")
        roots.add(built.tree)

    size = lut.PREVIEW_SIZE
    shape = (size, size, size, 3)
    to_lut, from_lut = lut.basis(space)
    cube = lut.LinearCube(
        np.zeros(shape, dtype=np.float32),
        np.zeros((3, *shape), dtype=np.float32),
        "node-template", space, to_lut, from_lut, size,
    )
    for tree_type in tree_types:
        key = f"stack:{tree_type}"
        tree, images = build_stack_group(
            SimpleNamespace(cube=cube), tree_type,
            name=f"PG Template Stack {tree_type.removesuffix('NodeTree')}",
        )
        record = tag_template(tree, key, "stack")
        for role in ("lut", "basis", "config"):
            for name in record["slots"].get(role, ()):
                tree.nodes[name].image = None
        for image in images:
            if image.users != 0:
                raise RuntimeError("Stack template retained a placeholder Image")
            bpy.data.images.remove(image)
        variants[key] = describe_template(tree, key, "stack")
        roots.add(tree)

    for tree_type in tree_types:
        key = f"wrapper:{tree_type}"
        tree = build_wrapper_group(tree_type)
        tree.name = f"PG Template Bake {tree_type.removesuffix('NodeTree')}"
        variants[key] = tag_template(tree, key, "wrapper")
        roots.add(tree)

    for mode in ("pending", "error"):
        for tree_type in tree_types:
            vector_variants = (False, True) if tree_type == "ShaderNodeTree" else (False,)
            for vector in vector_variants:
                key = f"fallback:{mode}:{tree_type}:{int(vector)}"
                tree = build_fallback_group(mode, tree_type, vector=vector)
                variants[key] = tag_template(
                    tree, key, "fallback", mode=mode, vector=vector,
                )
                roots.add(tree)

    if len(variants) != 12:
        raise RuntimeError("Node template generation did not emit all 12 supported variants")
    blend_path = output_dir / "node_templates.blend"
    bpy.data.libraries.write(str(blend_path), roots, path_remap="NONE",
                             fake_user=True, compress=True)
    shader_path = output_dir / "grade_stack.glsl"
    shader_path.write_text(grade_source() + "\n", encoding="utf-8", newline="\n")
    manifest = {
        "schema": TEMPLATE_MANIFEST_SCHEMA,
        "blender_version": list(bpy.app.version),
        "blend_sha256": _sha256(blend_path),
        "shader_sha256": _sha256(shader_path),
        "variants": variants,
    }
    manifest_path = output_dir / "node_templates.json"
    _write_json(manifest_path, manifest)
    sources = {str(path.relative_to(packages)): _sha256(path)
               for path in sorted(packages.rglob("*")) if path.is_file()}
    sources["generate_node_templates.py"] = _sha256(Path(__file__))
    _write_json(output_dir / "report.json", {
        "schema": 1,
        "blender_version": list(bpy.app.version),
        "variant_count": len(variants),
        "source_sha256": sources,
        "asset_sha256": {path.name: _sha256(path)
                         for path in (blend_path, manifest_path, shader_path)},
        "variants": variants,
        "grade_node_attribution": grade_node_attribution,
        "grade_work": grade_work,
        "structure_receipts": {
            tree[TEMPLATE_VARIANT]: structure_receipt(tree)
            for tree in roots
        },
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    arguments = sys.argv[sys.argv.index("--") + 1:]
    args = parser.parse_args(arguments)
    generate(args.packages.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
