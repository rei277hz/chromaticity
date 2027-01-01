"""Synthetic PG 0.1.4 product checks in linear XYZ D65."""
import os

if __name__ == "__main__":
    os.environ.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", OPENBLAS_NUM_THREADS="1")

from . import pg012_fixtures as probes, pg014_reference, pg014_spec
from .pg012_fixtures import mixed, polar


OUTPUT = dict(protection=.76, compression_reach=.72, compression_density=.35)


def cases():
    return probes.cases(pg014_reference, pg014_spec, OUTPUT)


if __name__ == "__main__":
    probes.main(pg014_reference, pg014_spec, OUTPUT)
