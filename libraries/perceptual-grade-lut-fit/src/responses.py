"""Signed base modCAM16 response equations, with explicit decoder domains."""
from dataclasses import dataclass
import numpy as np
from colour.appearance.hellwig2022 import eccentricity_factor, VIEWING_CONDITIONS_HELLWIG2022


@dataclass(frozen=True)
class State:
    q: np.ndarray
    energy: np.ndarray

    @property
    def ja(self):
        return np.sign(self.energy) * np.sqrt(np.abs(self.energy))


HK = 66.
GAMMA = VIEWING_CONDITIONS_HELLWIG2022['Dark'].c*(1.48+np.sqrt(.1))
OPPONENT = np.array([[1., -12/11, 1/11], [1/9, 1/9, -2/9]])
INVERSE = np.array([[460., 451., 288.], [460., -891., -261.], [460., -220., -6300.]])/1403


def eccentricity(angle):
    return np.asarray(eccentricity_factor(np.rad2deg(angle) % 360), dtype=np.float64)


def signed_hk(ja, chroma):
    """Reflect H about sqrt(66C) on the negative achromatic side."""
    b = np.sqrt(HK*np.asarray(chroma))
    magnitude = np.hypot(ja, b)
    return np.where(np.asarray(ja) >= 0, magnitude, 2*b-magnitude)
