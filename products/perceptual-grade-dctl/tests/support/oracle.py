"""Run the generated DCTL in the float32 C++ host."""
from functools import cache
from importlib.resources import files
import subprocess

import numpy as np

from .dctl import FLOAT_TYPES, controls, filename

RESOURCES = files("tests.support")
DCTL_DIR = RESOURCES / "dctl"


@cache
def source(locale="en"):
    return (DCTL_DIR / filename(locale)).read_text(encoding="utf-8")


@cache
def ui(locale="en"):
    return controls(source(locale))


def run(values, settings=None, *, x=0, y=10, width=1920, height=1080, enter_only=False, shadow_only=False,
        output_only=False):
    layout = ui()
    values = np.asarray(values, dtype=np.float32).reshape(-1, 3)
    settings = settings or {}
    unknown = settings.keys() - {field["name"] for field in layout}
    if unknown:
        raise ValueError(f"Unknown DCTL controls {unknown}")
    fields = []
    for item in layout:
        value = settings.get(item["name"], item["default"])
        if item["type"] in FLOAT_TYPES:
            fields.append(format(value, ".17g"))
        else:
            if int(value) != value:
                raise ValueError(f"{item['name']} requires an integer")
            fields.append(str(int(value)))
    lines = [" ".join(fields)]
    xs = np.broadcast_to(x, (len(values),))
    ys = np.broadcast_to(y, (len(values),))
    for pixel, px, py in zip(values, xs, ys, strict=True):
        channels = " ".join(format(channel, ".9g") for channel in pixel)
        lines.append(f"{channels} {width} {height} {px} {py}")
    command = [str(RESOURCES / "oracle")]
    if output_only:
        if enter_only or shadow_only or settings.get("ui_mode") not in (2, 3, 4):
            raise ValueError("Output probe requires a destination gamut")
        command.append("--output")
    elif shadow_only:
        if enter_only or settings.keys() - {"ui_mode", "ui_shadow_saturation", "ui_toe_lift_ev"}:
            raise ValueError("Shadow probe accepts only Toe Lift and Shadow Saturation")
        command.append("--shadow")
    elif enter_only:
        command.append("--enter")
    result = subprocess.run(command,
                            input="\n".join(lines) + "\n", text=True,
                            capture_output=True, check=True)
    actual = np.fromstring(result.stdout, dtype=np.float32, sep=" ").reshape(-1, 3)
    if actual.shape != values.shape:
        raise ValueError(f"Host produced {len(actual)} rows for {len(values)} inputs")
    return actual
