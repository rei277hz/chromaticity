"""Fit and render only the preferred alternatives from one B23 photograph."""
import json
import os

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

from . import b23_match, b23_render


def followup(args, request):
    xyz = b23_render.read_frame(args)
    view = request["view"]
    settings = {"reference": b23_render.SETTINGS["reference"]}
    matches = {}
    for role in request["winners"]:
        settings[role] = b23_render.SETTINGS[role]
        fit = b23_match.match(xyz, view, settings[role]["softness"], args.host, args.opendrt, args.color)
        matches[role] = fit
        settings[role + "_match"] = dict(settings["reference"], strength=fit["strength"], knee=fit["knee"])
    requested = {(view, role) for role in settings}
    hashes, _, _ = b23_render.render(args, xyz, settings, requested)
    return dict(source=args.source.name, view=view, settings=settings, jpeg_sha256=hashes, matches=matches)


def main():
    args = b23_render.arguments("--requests")
    request = json.loads(args.requests.read_text()).get(args.source.name)
    if request:
        recipe = followup(args, request)
        (args.output_dir / "match.json").write_text(json.dumps(recipe, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
