"""CPU fitting of Perceptual Grade controls to XYZ charts and Kodak research tools."""
import os

# Set before the first numerical import, including in the Buck CLI workers.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")
