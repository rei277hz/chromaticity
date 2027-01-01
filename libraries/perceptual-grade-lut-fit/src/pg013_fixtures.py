"""Synthetic PG 0.1.3 product checks in linear XYZ D65."""
import os

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")

from . import pg012_fixtures as probes, pg013_reference, pg013_spec
from .pg012_fixtures import mixed, OUTPUT, polar


def cases():
    return probes.cases(pg013_reference, pg013_spec)


if __name__ == "__main__":
    probes.main(pg013_reference, pg013_spec)
