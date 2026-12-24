"""Deterministic independent validation inputs; no product fixtures required."""
import numpy as np


def samples(count=1024):
    """Finite float32 pixels with explicit black/neutral/HDR/sign edge cases."""
    rng = np.random.default_rng(20261027)
    values = rng.uniform(-1, 1, (count, 3)) * 10**rng.uniform(-8, np.log10(1024), (count, 1))
    levels = np.r_[0., np.geomspace(1e-8, 1024., 20)]
    rays = np.array(((1,1,1),(-1,-1,-1),(1,0,0),(0,1,0),(0,0,1),
                     (1,1,0),(0,1,1),(1,0,1),(-.1,.3,1),(1,-.2,.01)), float)
    explicit = (levels[:,None,None]*rays[None,:,:]).reshape(-1,3)
    values[:min(len(explicit),count)] = explicit[:count]
    if count > len(explicit)+6:
        values[len(explicit):len(explicit)+6] = [[.18,.18,.18+1e-7],[1,1-1e-6,1],
                                                [1024,1024,1023.999],[-1024,1024,0],
                                                [1e-30,0,-1e-30],[0,0,0]]
    return values.astype(np.float32)


def rgba(count=1024):
    values = samples(count)
    alpha = np.linspace(0., 1., count, dtype=np.float32)
    return np.column_stack((values, alpha))
