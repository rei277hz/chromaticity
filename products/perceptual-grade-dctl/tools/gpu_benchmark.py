"""Compare the product DCTL with its matrix chart variant on Mesa llvmpipe."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile

from tests.support import dctl

CALCULATION_REVISION = "c65b25be3b131812630728d648acbbaad30d964b"
SETTINGS = {"ui_input_midtones_ev": 1.0}
WIDTH, HEIGHT = 6024, 4024
WARMUPS, SAMPLES = 4, 30
WORKLOADS = {
    "entry": "pg_enter(pixel.xyz)",
    "exit": "pg_leave(pixel.xyz)",
    "roundtrip": "pg_leave(pg_enter(pixel.xyz))",
    "full_grade": "transform(input_width, input_height, at.x, at.y, pixel.r, pixel.g, pixel.b)",
}


def _split_top_level(text):
    parts, start = [], 0
    depth = {"(": 0, "{": 0, "[": 0}
    closing = {")": "(", "}": "{", "]": "["}
    for index, character in enumerate(text):
        if character in depth:
            depth[character] += 1
        elif character in closing:
            depth[closing[character]] -= 1
        elif character == "," and not any(depth.values()):
            parts.append(text[start:index].strip())
            start = index + 1
    parts.append(text[start:].strip())
    return parts


def _braced(text):
    start = text.find("{")
    if start < 0:
        raise ValueError("Expected a DCTL aggregate initializer")
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:index]
    raise ValueError("Unclosed DCTL aggregate initializer")


def _initializer(source):
    """Translate transform's PGSettings initializer into GLSL member writes."""
    body = dctl.body(source)
    declaration = re.search(r"typedef struct\s*\{([^{}]*)\}\s*PGSettings;", body, re.DOTALL)
    entry = dctl.entry(source)
    initializer = re.search(r"PGSettings\s+s\s*=\s*\{", entry)
    if declaration is None or initializer is None:
        raise ValueError("Generated DCTL has no expected PGSettings declaration and initializer")
    members = []
    for raw in declaration.group(1).split(";"):
        raw = raw.strip()
        if not raw:
            continue
        kind, declarations = raw.split(None, 1)
        for item in _split_top_level(declarations):
            match = re.fullmatch(r"(\w+)(?:\[(\d+)\])?", item.strip())
            if match is None:
                raise ValueError(f"Unsupported PGSettings member declaration {item!r}")
            members.append((kind, match.group(1), int(match.group(2) or 0)))
    values = _split_top_level(_braced(entry[initializer.start():]))
    if len(members) != len(values):
        raise ValueError("Generated PGSettings initializer differs from its struct declaration")
    statements = ["PGSettings s;"]
    for (kind, name, length), value in zip(members, values, strict=True):
        if not length:
            statements.append(f"s.{name} = {value.replace('make_float3', 'vec3')};")
            continue
        items = _split_top_level(_braced(value))
        if len(items) != length:
            raise ValueError(f"PGSettings array {name} has an unexpected initializer count")
        for index, item in enumerate(items):
            if kind == "PGAnchor":
                item = "PGAnchor(" + ", ".join(_split_top_level(_braced(item))) + ")"
            else:
                item = item.replace("make_float3", "vec3")
            statements.append(f"s.{name}[{index}] = {item};")
    return "\n".join(statements)


def glsl(source):
    """Adapt this product's emitted C syntax to GLSL, including the UI initializer."""
    code = dctl.body(source) + dctl.entry(source)
    code = re.sub(r"typedef struct\s*(\{[^{}]+\})\s*(\w+);", r"struct \2 \1;", code)
    names = {
        "__DEVICE__": "", "__CONSTANT__": "const", "make_float3": "vec3", "float3": "vec3",
        "_fabs": "abs", "_floorf": "floor", "_sqrtf": "sqrt", "_powf": "pow",
        "_exp2f": "exp2", "_fmaf": "fma", "_fminf": "min", "_fmaxf": "max",
        "_atan2f": "atan", "_sinf": "sin", "_cosf": "cos",
        "output": "pg_result",
    }
    code = re.sub(r"\b\w+\b", lambda m: names.get(m[0], m[0]), code)

    entry_start = code.rfind("PGSettings s = {")
    if entry_start < 0:
        raise ValueError("Generated transform no longer initializes PGSettings in one expression")
    open_brace = code.index("{", entry_start)
    depth = 0
    for entry_end in range(open_brace, len(code)):
        if code[entry_end] == "{":
            depth += 1
        elif code[entry_end] == "}":
            depth -= 1
            if depth == 0:
                break
    else:
        raise ValueError("Unclosed PGSettings initializer")
    code = code[:entry_start] + _initializer(source) + code[entry_end + 1:]

    # Convert C casts to GLSL constructors while respecting nested operands.
    cast = re.compile(r"\((int|float)\)\s*")
    while matches := list(cast.finditer(code)):
        match = matches[-1]
        kind = match.group(1)
        operand_start = match.end()
        token = re.match(r"[A-Za-z_]\w*", code[operand_start:])
        if token and code[operand_start + token.end():].lstrip().startswith("("):
            expression_start = operand_start
            following = code[operand_start + token.end():]
            open_index = operand_start + token.end() + len(following) - len(following.lstrip())
            nesting = 0
            expression_end = open_index
            while expression_end < len(code):
                if code[expression_end] == "(":
                    nesting += 1
                elif code[expression_end] == ")":
                    nesting -= 1
                    if nesting == 0:
                        expression_end += 1
                        break
                expression_end += 1
            operand = code[expression_start:expression_end]
        elif code[operand_start:operand_start + 1] == "(":
            nesting = 0
            expression_end = operand_start
            while expression_end < len(code):
                if code[expression_end] == "(":
                    nesting += 1
                elif code[expression_end] == ")":
                    nesting -= 1
                    if nesting == 0:
                        expression_end += 1
                        break
                expression_end += 1
            operand = code[operand_start:expression_end]
        else:
            token = re.match(r"[A-Za-z_]\w*|\d+(?:\.\d*)?", code[operand_start:])
            if token is None:
                raise ValueError(f"Cannot translate C cast near {code[match.start():match.start()+50]!r}")
            operand = code[operand_start:operand_start + token.end()]
            expression_end = operand_start + token.end()
        replacement = f"{kind}({operand})"
        code = code[:match.start()] + replacement + code[expression_end:]

    # Convert C aggregate and fixed-size array initialization to constructors.
    array = re.compile(r"\b(float|int|vec[234])\s+(\w+)\[(\d+)\]\s*=\s*\{([^{}]*)\};")
    code = array.sub(lambda m: f"{m[1]} {m[2]}[{m[3]}] = {m[1]}[{m[3]}]({m[4]});", code)
    code = code.replace("PGCompression result = {q, 1};", "PGCompression result = PGCompression(q, true);")

    # The DCTL uses integer predicates. GLSL requires booleans in conditions
    # and explicit conversion back to integers for the sector and knot counts.
    flags = ("color_finite3?|pg_inside|pg_invertible|rotate|valid|inverse|upper|steer|"
             "linearEdit|toning|chartEdit|crossed|rejectedKnot|badSegment|badGap|badMidpoint|"
             "badAnchor|badExposure|gapWarning")
    code = re.sub(rf"\bint ({flags})\b", r"bool \1", code)
    code = code.replace("int rotate, changeDensity, expose, valid;",
                        "bool rotate, changeDensity, expose, valid;")
    code = re.sub(r"(bool pg_invertible\([^}]*?)return 0;", r"\1return false;", code)
    code = re.sub(r"(wheel\.\w+|result\.valid|bool toning) = 0;", r"\1 = false;", code)
    code = re.sub(r"(wheel\.\w+|toning) ([|&])= ([^;]+);", r"\1 = \1 \2\2 (\3);", code)
    code = code.replace("PGCompression result = {q, 1}", "PGCompression result = {q, true}")
    code = re.sub(r"\b(error|stripe) (?=\?|\|\|)", r"(\1 != 0) ", code)
    code = re.sub(r"(pg_(?:warp_fraction|warp|tone_curve|tone|toning|saturation|black|compress)\([^;\n]+?), ([01])\)",
                  lambda m: m[1] + (", true)" if m[2] == "1" else ", false)"), code)
    code = code.replace("int wrap = (d >= 360.0f) - (d < 0.0f);",
                        "int wrap = (d >= 360.0f ? 1 : 0) - (d < 0.0f ? 1 : 0);")

    def count_predicates(match):
        expression = match.group(1)
        terms, start, depth = [], 0, 0
        for index, character in enumerate(expression):
            if character == "(":
                depth += 1
            elif character == ")":
                depth -= 1
            elif character == "+" and depth == 0:
                terms.append(expression[start:index].strip())
                start = index + 1
        terms.append(expression[start:].strip())
        if len(terms) < 2 or not all(">=" in term for term in terms):
            return match.group(0)
        return "int i = " + " + ".join(f"({term} ? 1 : 0)" for term in terms) + ";"

    code = re.sub(r"\bint i = ([^;]+);", count_predicates, code)
    return code


def shader_source(source, workload):
    uniforms = []
    for field in dctl.controls(source):
        kind = "float" if field["type"] in dctl.FLOAT_TYPES else "int"
        uniforms.append(f"uniform {kind} {field['name']};")
    return "\n".join(["#version 450 core", *uniforms, glsl(source), f"""
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 0) uniform sampler2D input_pixels;
layout(rgba32f, binding = 1) writeonly uniform image2D output_pixels;
uniform int input_width;
uniform int input_height;
void main() {{
    ivec2 at = ivec2(gl_GlobalInvocationID.xy);
    if (at.x >= input_width || at.y >= input_height) return;
    vec4 pixel = texelFetch(input_pixels, at, 0);
    vec3 result = {WORKLOADS[workload]};
    imageStore(output_pixels, at, vec4(result, pixel.a));
}}
"""])


def pixels():
    """A deterministic scene-linear Rec.709 gradient, converted to XYZ D65."""
    import numpy as np
    from color_tools.color_core import linear

    matrix = np.asarray(linear.rgb_to_xyz("Linear Rec.709"), dtype=np.float32)
    u = (np.arange(WIDTH, dtype=np.float32) + .5) / WIDTH
    v = (np.arange(HEIGHT, dtype=np.float32) + .5) / HEIGHT
    frame = np.empty((HEIGHT, WIDTH, 4), dtype=np.float32)
    for start in range(0, HEIGHT, 128):
        rows = frame[start:start + 128]
        y = v[start:start + 128, None]
        rows[..., 0] = .01 + 1.2 * u
        rows[..., 1] = .015 + .95 * y
        rows[..., 2] = .02 + 1.15 * ((.17 + .43 * u + .51 * y) % 1.)
        rows[..., :3] = rows[..., :3] @ matrix.T
        rows[..., 3] = u
    return frame


def accuracy(inputs, probes):
    import numpy as np
    from tests.support import a02_reference as reference

    from color_tools.perceptual_grade_lut_fit import chart, linear

    xyz = inputs[:, :3].astype(np.float64)
    grade = np.asarray(reference.apply(xyz, SETTINGS))
    if not np.isfinite(grade).all() or np.allclose(xyz, grade):
        raise ValueError("Expected a finite, non-identity grade")
    targets = {
        "entry": np.asarray(chart.enter(xyz @ linear.XYZ_D65_TO_AP1.T)),
        "exit": xyz,
        "roundtrip": xyz,
        "full_grade": grade,
    }
    result = {}
    for workload, variants in probes.items():
        target = targets[workload]
        result[workload] = {}
        for variant, values in variants.items():
            if not np.isfinite(values).all() or not np.array_equal(values[:, 3], inputs[:, 3]):
                raise ValueError(f"{variant} {workload} produced nonfinite output or changed alpha")
            error = np.max(abs(values[:, :3] - target), axis=1)
            ratio = float(np.max(error / reference.tolerance(target)))
            if not ratio <= 1:
                raise ValueError(f"{variant} {workload} exceeds tolerance by a factor of {ratio}")
            result[workload][variant] = {
                "max_abs_error": float(error.max()),
                "max_tolerance_ratio": ratio,
            }
    return result


def summarize(values):
    ns = median(values)
    count = WIDTH * HEIGHT
    return {
        "wall_ns": values,
        "median_ms": ns / 1e6,
        "min_ms": min(values) / 1e6,
        "max_ms": max(values) / 1e6,
        "ns_per_pixel": ns / count,
        "megapixels_per_second": 1000 * count / ns,
    }


def markdown(report):
    env = report["environment"]
    lines = [
        "# A02 DCTL chart-variant software GPU benchmark", "",
        f"Run {report['run_id']} on {env['renderer']} with OpenGL {env['opengl']} via surfaceless EGL.",
        f"{env['cpu']}, {env['affinity']} available logical CPUs, LP_NUM_THREADS={env['threads']}.",
        f"The product DCTL uses direct chart conversion, restored from {CALCULATION_REVISION}. "
        "The matrix variant is generated separately for this comparison.", "",
        f"{WIDTH} × {HEIGHT} RGBA32F, {WARMUPS} warm-ups and {SAMPLES} alternating measurements "
        "per variant and workload. "
        "Wall time covers compute dispatch through glFinish after binding. Compilation, upload, "
        "readback and validation are excluded.", "",
        "Exit uses each variant's chart produced by entry. Round trip fuses entry and exit. "
        "Full grade adapts the emitted DCTL numerical body to GLSL and runs its transform with "
        "Input Midtones EV +1 and all other controls at reset. Input is a synthetic scene-linear "
        "Rec.709 gradient converted to XYZ D65, not a camera frame.",
        "These OpenGL measurements are specific to llvmpipe. They do not run inside Resolve, "
        "and hardware GPU results may differ.", "",
        "Negative change means the matrix variant is faster.", "",
        "| Workload | Direct median ms | Matrix median ms | Paired change | Direct range ms | Matrix range ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, item in report["workloads"].items():
        direct, matrix = item["direct"], item["matrix"]
        lines.append(f"| {key} | {direct['median_ms']:.3f} | {matrix['median_ms']:.3f} "
                     f"| {item['paired_change_percent']:+.2f}% "
                     f"| {direct['min_ms']:.3f}–{direct['max_ms']:.3f} "
                     f"| {matrix['min_ms']:.3f}–{matrix['max_ms']:.3f} |")
    lines.extend(["", f"Sampled {report['probe_count']} pixels per variant with finite output and exact alpha. "
                  "Entry and full grade use the FP64 A02 references. Exit and round trip use input XYZ. "
                  "Entry errors are in signed chart coordinates.", "",
                  "| Workload | Direct max error | Direct tolerance ratio | Matrix max error | Matrix tolerance ratio |",
                  "|---|---:|---:|---:|---:|"])
    for key, variants in report["accuracy"].items():
        direct, matrix = variants["direct"], variants["matrix"]
        lines.append(f"| {key} | {direct['max_abs_error']:.6g} | {direct['max_tolerance_ratio']:.6g} "
                     f"| {matrix['max_abs_error']:.6g} | {matrix['max_tolerance_ratio']:.6g} |")
    return "\n".join(lines) + "\n"


def benchmark(args):
    import numpy as np
    from tests.support import oracle
    from pg_dctl_tools.gpu_benchmark_runner import context, compute

    sources = {
        "direct": oracle.source(),
        "matrix": args.matrix_source.read_text(encoding="utf-8"),
    }
    shaders = {variant: {key: shader_source(source, key) for key in WORKLOADS}
               for variant, source in sources.items()}
    uniforms = {
        item["name"]: SETTINGS.get(item["name"], item["default"]) if item["type"] in dctl.FLOAT_TYPES
        else int(item["default"]) for item in oracle.ui()
    }
    if not SETTINGS.keys() <= uniforms.keys():
        raise ValueError("Missing DCTL control for benchmark")
    points = [(int(x), int(y)) for y in np.linspace(0, HEIGHT - 1, 13)
              for x in np.linspace(0, WIDTH - 1, 17)]
    with context() as (gl, environment):
        frame = pixels()
        inputs = np.array([frame[y, x] for x, y in points])
        samples, probes = compute(gl, frame, shaders, uniforms, points, WARMUPS, SAMPLES)
    del frame
    def digest(text):
        return hashlib.sha256(text.encode()).hexdigest()

    workloads = {}
    for key, variants in samples.items():
        metrics = {variant: summarize(values) for variant, values in variants.items()}
        paired_change = [100.0 * (matrix / direct - 1.0)
                         for direct, matrix in zip(variants["direct"], variants["matrix"], strict=True)]
        workloads[key] = {
            **metrics,
            "paired_change_percent": median(paired_change),
            "sampled_paired_changes_percent": paired_change,
        }
    return {
        "schema": 4,
        "run_id": args.run_id,
        "environment": environment,
        "calculation_revision": CALCULATION_REVISION,
        "dctl_sha256": {variant: digest(source) for variant, source in sources.items()},
        "shader_sha256": {variant: {key: digest(shader) for key, shader in by_workload.items()}
                          for variant, by_workload in shaders.items()},
        "profile": {
            "width": WIDTH, "height": HEIGHT, "format": "RGBA32F", "uniforms": uniforms,
            "warmups": WARMUPS, "samples": SAMPLES,
            "timing": "perf_counter_ns around glDispatchCompute through glFinish",
        },
        "probe_count": len(points),
        "accuracy": accuracy(inputs, probes),
        "workloads": workloads,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("mesa", "output-dir", "matrix-source"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    # The dynamic loader reads LD_LIBRARY_PATH at process start. Preserve Buck's
    # Python module paths when restarting with the pinned GLVND and Mesa libraries.
    usr = args.mesa.resolve() / "usr"
    lib = str(usr / "lib/x86_64-linux-gnu")
    env = dict(os.environ)
    env.update(
        LD_LIBRARY_PATH=os.pathsep.join(filter(None, [lib, env.get("LD_LIBRARY_PATH")])),
        PYTHONPATH=os.pathsep.join(sys.path),
        __EGL_VENDOR_LIBRARY_FILENAMES=str(usr / "share/glvnd/egl_vendor.d/50_mesa.json"),
        LIBGL_DRIVERS_PATH=str(Path(lib) / "dri"),
        LIBGL_ALWAYS_SOFTWARE="1", GALLIUM_DRIVER="llvmpipe", LP_NUM_THREADS="16",
        JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1",
    )
    subprocess.run([sys.executable, "-c",
                    "from pg_dctl_tools.gpu_benchmark import run; run()", *sys.argv[1:]],
                   env=env, check=True, timeout=160)


def run():
    import faulthandler
    faulthandler.dump_traceback_later(110, exit=True)
    parser = argparse.ArgumentParser()
    for arg in ("mesa", "output-dir", "matrix-source"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        os.environ["MESA_SHADER_CACHE_DIR"] = temp
        report = benchmark(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (args.output_dir / "report.md").write_text(markdown(report))


if __name__ == "__main__":
    main()
