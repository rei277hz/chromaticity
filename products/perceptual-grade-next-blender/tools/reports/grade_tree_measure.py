"""Measure the packaged shared Grade in two independent native Blender sessions."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import zipfile


def measure_tree(args, root, repository, tree_type):
    directory = root / tree_type
    directory.mkdir()
    report_path = directory / "tree.json"
    configuration = directory / "configuration.json"
    configuration.write_text(json.dumps({
        "repository": str(repository),
        "report": str(report_path),
        "attribution": str(args.attribution.resolve()),
        "tree_type": tree_type,
        "samples": 5,
    }), encoding="utf-8")
    environment = {
        key: value for key, value in os.environ.items()
        if key not in {"PYTHONPATH", "PYTHONHOME", "BLENDER_USER_SCRIPTS",
                       "BLENDER_SYSTEM_SCRIPTS", "BLENDER_SYSTEM_PYTHON"}
    }
    libraries = args.libraries.resolve() / "usr/lib/x86_64-linux-gnu"
    environment.update(
        BLENDER_USER_CONFIG=str(directory / "config"),
        BLENDER_USER_EXTENSIONS=str(directory / "extensions"),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONHASHSEED="0",
        PYTHONDONTWRITEBYTECODE="1",
        LD_LIBRARY_PATH=os.pathsep.join(
            value for value in (str(libraries), environment.get("LD_LIBRARY_PATH")) if value
        ),
    )
    subprocess.run([
        str(args.blender.resolve() / "blender"), "--background", "--factory-startup",
        "--disable-autoexec", "--python-exit-code", "1", "--python", str(args.runner.resolve()),
        "--", str(configuration),
    ], check=True, cwd=directory, env=environment, timeout=1200)
    tree = json.loads(report_path.read_text(encoding="utf-8"))
    if not tree["completed"]:
        raise RuntimeError(f"{tree_type} benchmark did not complete")
    return tree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("blender", "libraries", "extension", "runner", "attribution", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--worker-image", required=True)
    args = parser.parse_args()
    tree_types = ("ShaderNodeTree", "CompositorNodeTree")
    with tempfile.TemporaryDirectory(prefix="pg-grade-tree-") as temporary:
        root = Path(temporary)
        repository = root / "repository"
        with zipfile.ZipFile(args.extension) as archive:
            archive.extractall(repository / "perceptual_grade")
        trees = {kind: measure_tree(args, root, repository, kind) for kind in tree_types}

    shader, compositor = (trees[kind] for kind in tree_types)
    if shader["environment"] != compositor["environment"]:
        raise ValueError("Blender sessions reported different environments")
    report = {
        "schema": 1,
        "run_id": args.run_id,
        "extension_sha256": hashlib.sha256(args.extension.read_bytes()).hexdigest(),
        "environment": {
            **shader["environment"],
            "worker_image": args.worker_image, "openblas_threads": 1, "omp_threads": 1,
        },
        "profile": {
            "samples": 5, "space": shader["space"], "reference": shader["reference"],
            "edits": {case["setting"]: case["value"] for case in shader["cases"]},
        },
        "trees": trees,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "measurements.json").write_text(
        json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
