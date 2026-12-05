"""Start the pinned Blender build with software rendering for the quality gate."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from tools.perceptual_grade.reports.benchmark import software_gpu_environment
from tools.perceptual_grade.reports.gpu_report import display_environment


def blender_binary(resource):
    root = Path(resource).resolve()
    candidates = (root / "blender", root / "Blender.app/Contents/MacOS/Blender")
    binary = next((path for path in candidates if path.is_file()), None)
    if binary is None:
        raise RuntimeError(f"Pinned Blender executable not found under {root}")
    return binary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--blender", type=Path, required=True)
    parser.add_argument("--xvfb", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "software-gpu", "live-auto"), required=True)
    parser.add_argument("--profile", choices=("smoke", "full"), required=True)
    parser.add_argument("--contexts", nargs="+", choices=("shader", "compositor"))
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    binary = blender_binary(args.blender)
    with tempfile.TemporaryDirectory(prefix="pg-adaptance-quality-") as directory:
        tmp = Path(directory)
        config = dict(output_dir=str(output), profile=args.profile, backend=args.backend,
                      import_paths=[str(Path(entry).resolve()) for entry in sys.path
                                    if entry and Path(entry).is_dir()])
        path = tmp / "config.json"
        path.write_text(json.dumps(config))
        if args.backend == "live-auto":
            script = Path(__file__).with_name("live_runner.py")
            command = ["--window-geometry", "0", "0", "1280", "960",
                       "--python", str(script), "--", str(path)]
        else:
            # Blender's Python, OCIO, render engine and assets all come from
            # one pinned distribution. Buck supplies the model and graph code.
            entry = "import sys; sys.path.extend(" + repr(config["import_paths"]) + "); "
            entry += "from tools.perceptual_grade.adaptance_quality.report import main; "
            arguments = ["--output-dir", str(output), "--profile", args.profile,
                         "--backend", args.backend]
            if args.contexts:
                arguments.extend(["--contexts", *args.contexts])
            command = ["--background", "--python-expr", entry + "main(" + repr(arguments) + ")"]
        with display_environment(args.xvfb.resolve(), tmp) as display:
            env = software_gpu_environment(display, args.xvfb.resolve(), 4)
            env.update(BLENDER_USER_CONFIG=str(tmp / "config"), XDG_CACHE_HOME=str(tmp / "cache"),
                       MESA_SHADER_CACHE_DIR=str(tmp / "mesa-cache"), LP_NUM_THREADS="4")
            with (output / "blender.log").open("w") as log:
                proc = subprocess.run([str(binary), "--factory-startup", "--disable-autoexec",
                                       "--threads", "4", "--gpu-backend", "opengl",
                                       "--python-exit-code", "1", *command], env=env,
                                      cwd=tmp, stdout=log, stderr=subprocess.STDOUT,
                                      timeout=3600 if args.profile == "full" else 900)
    report = output / "report.json"
    if proc.returncode or not report.is_file():
        raise RuntimeError((output/"blender.log").read_text(errors="replace")[-4000:])
    receipt = json.loads(report.read_text())
    if not receipt["passed"] or receipt.get("complete") is False or receipt.get("error"):
        failures = [
            dict(case=row["case"], space=row["space"], context=row["context"],
                 safety=None if row["safety_passed"] else row["safety"],
                 hdr_worsening_witness=(row["hdr"]["witnesses"]["worsening"]
                                        if row["hdr"] else None))
            for row in receipt["rows"] if not row["passed"]
        ]
        raise RuntimeError(f"Adaptance quality gate failed {failures[:2]} {receipt.get('error')}")


if __name__ == "__main__":
    main()
