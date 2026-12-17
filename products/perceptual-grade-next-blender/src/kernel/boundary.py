"""Packaged horizontal capacity limits for the supported working spaces."""
from dataclasses import dataclass
from functools import cached_property
from importlib import resources

import numpy as np

from ..color_core import linear
from ..color_core.output_capacity import (
    HUE_COUNT as CAPACITY_HUE_COUNT,
    J_COUNT as CAPACITY_J_COUNT,
    LOG_SATURATION_MAX,
    LOG_SATURATION_MIN,
    capacity_table,
)
from .settings import SPACES
from .tables import readonly


MAXIMUM = 1024.
CAPACITY_SHAPE = (len(SPACES), CAPACITY_J_COUNT, CAPACITY_HUE_COUNT)
ATLAS_SHAPE = (len(SPACES) * CAPACITY_J_COUNT, CAPACITY_HUE_COUNT, 4)
RESOURCE_NAME = "output_boundary.npz"
RESOURCE_SCHEMA = 4
RESOURCE_FLOATS = ("fl", "aw", "gamma", "white")
RESOURCE_INTS = ("schema",)


@dataclass(frozen=True)
class PreparedBoundary:
    """Immutable raw tables with a derived runtime RGBA32F atlas."""

    fl: float
    aw: float
    gamma: float
    white: float
    tables: np.ndarray

    @cached_property
    def atlas_pixels(self):
        if self.tables.shape != CAPACITY_SHAPE or self.tables.dtype != np.uint16:
            raise ValueError("Prepared output capacity tables have the wrong shape")
        pixels = np.zeros(ATLAS_SHAPE, dtype=np.float32)
        codes = self.tables.reshape(ATLAS_SHAPE[:2]).astype(np.float64)
        pixels[..., 0] = LOG_SATURATION_MIN + (
            codes / 65535. * (LOG_SATURATION_MAX - LOG_SATURATION_MIN))
        pixels[..., 3] = 1.
        return readonly(pixels, np.float32)


def _white_endpoint(fl, aw, gamma):
    """J_A of the 1024-code D65 neutral in the shared viewing conditions."""
    p = (fl * MAXIMUM) ** .42
    response_white = 400. * p / (27.13 + p)
    return 100. * (3.05 * response_white / aw) ** gamma


def build_capacity_tables(fl, aw, gamma):
    """Build uint16 log2(C / |J_A|) tables in settings-space order."""
    white = _white_endpoint(fl, aw, gamma)
    tables = []
    for space in SPACES:
        source_white = linear.SPACES[space][1]
        to_rgb = (np.asarray(linear.xyz_to_rgb(space), dtype=np.float64)
                  @ np.asarray(linear.bradford(linear.D65, source_white),
                                dtype=np.float64))
        tables.append(capacity_table(fl, aw, to_rgb, white))
    return readonly(np.stack(tables), np.uint16)


def _load_boundary(stream, fl, aw, gamma):
    """Validate compact raw tables and derive the GPU sampling atlas on demand."""
    expected = {*RESOURCE_FLOATS, *RESOURCE_INTS, "tables"}
    try:
        with np.load(stream, allow_pickle=False) as archive:
            if set(archive.files) != expected:
                raise ValueError("Output-capacity resource has unexpected fields")
            data = {name: np.array(archive[name], copy=True) for name in expected}
    except (OSError, EOFError, KeyError, TypeError) as error:
        raise ValueError("Cannot read packaged output-capacity resource") from error
    for name in RESOURCE_FLOATS:
        value = data[name]
        if value.shape != () or value.dtype != np.dtype("float64") or not np.isfinite(value):
            raise ValueError(f"Invalid output-capacity scalar: {name}")
    for name in RESOURCE_INTS:
        value = data[name]
        if value.shape != () or value.dtype != np.dtype("int64"):
            raise ValueError(f"Invalid output-capacity integer: {name}")
    if data["schema"].item() != RESOURCE_SCHEMA:
        raise ValueError("Unsupported output-capacity resource schema")
    for name, value in (("fl", fl), ("aw", aw), ("gamma", gamma)):
        if not np.isfinite(value) or float(data[name]) != value:
            raise ValueError(f"Output-capacity resource context mismatch: {name}")
    white = _white_endpoint(fl, aw, gamma)
    if float(data["white"]) != white:
        raise ValueError("Output-capacity resource context mismatch: white")
    tables = data["tables"]
    if tables.shape != CAPACITY_SHAPE or tables.dtype != np.dtype("uint16"):
        raise ValueError("Invalid working-space output-capacity tables")
    return PreparedBoundary(float(fl), float(aw), float(gamma), white,
                            readonly(tables, np.uint16))


def prepare_boundary(fl, aw, gamma):
    """Load immutable build-time capacity tables. Runtime never regenerates them."""
    try:
        with resources.files(__package__).joinpath(RESOURCE_NAME).open("rb") as stream:
            return _load_boundary(stream, fl, aw, gamma)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            "Packaged output-capacity resource is missing; build "
            "//products/perceptual-grade-next-blender:boundary_resource"
        ) from error


def inspect_rgb(rgba, space):
    """Inspect the open working-space result of a Stack lookup."""
    from .prepare import prepare
    from .settings import Settings

    return prepare(Settings(space=space)).inspect_output_rgb(rgba)
