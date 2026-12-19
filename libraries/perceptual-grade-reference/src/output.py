"""Forward-only Output on open linear RGB or XYZ D65."""
from dataclasses import dataclass
from numbers import Real

import numpy as np

from ..color_core import linear
from ..color_core.rgb_output import compress_rgb


_GAMUTS = {
    "ap1": "ACEScg",
    "rec2020": "Linear Rec.2020",
    "rec709": "Linear Rec.709",
}
_TO_RGB = {
    gamut: np.asarray(linear.mm(
        linear.xyz_to_rgb(space), linear.bradford(linear.D65, linear.SPACES[space][1])))
    for gamut, space in _GAMUTS.items()
}
_TO_XYZ = {key: np.linalg.inv(matrix) for key, matrix in _TO_RGB.items()}


@dataclass(frozen=True)
class OutputSettings:
    """Controls for the RGB deficit shoulder."""
    limit_to_gamut: bool = True
    gamut: str = "ap1"
    cyan_threshold: float = .8
    magenta_threshold: float = .8
    yellow_threshold: float = .8
    cyan_limit: float = 1.
    magenta_limit: float = 1.
    yellow_limit: float = 1.
    roll_off: float = 1.2

    def __post_init__(self):
        if type(self.limit_to_gamut) is not bool:
            raise ValueError("limit_to_gamut must be a boolean")
        if not isinstance(self.gamut, str) or self.gamut not in _GAMUTS:
            raise ValueError("gamut must be 'ap1', 'rec2020', or 'rec709'")
        for values, name, low, high in ((self.thresholds, "Thresholds", 0., 1.),
                                        (self.limits, "Limits", 1., 2.),
                                        ((self.roll_off,), "Roll-off", .5, 4.)):
            if any(isinstance(v, bool) or not isinstance(v, Real) or not low <= v <= high
                   for v in values):
                raise ValueError(f"Output {name} must be between {low} and {high}")

    @property
    def thresholds(self):
        """CMY settings in the RGB-deficit channel order used by the shoulder."""
        return (self.cyan_threshold, self.magenta_threshold, self.yellow_threshold)

    @property
    def limits(self):
        return (self.cyan_limit, self.magenta_limit, self.yellow_limit)


def _triples(values):
    values = np.asarray(values, dtype=np.float64)
    if values.shape[-1:] != (3,) or not np.isfinite(values).all():
        raise ValueError("Output requires finite triples")
    return values


def output_rgb(rgb, settings=OutputSettings()):
    """Apply Output to linear RGB already in the selected gamut."""
    if not settings.limit_to_gamut:
        return _triples(rgb)
    return compress_rgb(rgb, settings.thresholds, settings.limits, settings.roll_off)


def output_xyz(xyz, settings=OutputSettings()):
    """Apply final Output in the selected gamut and return XYZ D65."""
    xyz = _triples(xyz)
    if not settings.limit_to_gamut:
        return xyz
    rgb = xyz @ _TO_RGB[settings.gamut].T
    mapped = output_rgb(rgb, settings)
    return np.where(np.all(rgb == mapped, axis=-1, keepdims=True),
                    xyz, mapped @ _TO_XYZ[settings.gamut].T)
