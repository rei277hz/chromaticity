"""Small, independent movements for comparing the visible jobs of the controls."""
import jax
import jax.numpy as jnp
import numpy as np

from . import ap1_guard, chart, control_density as density, control_warp_tone as study, linear, tone, warp


_SAMPLES = {
    "Blue": [.03, .08, .55],
    "Dark blue": [.002, .006, .042],
    "Cyan": [.02, .52, .58],
    "Green": [.025, .4, .05],
    "Orange": [.74, .15, .02],
    "Skin tone": [.49, .25, .17],
    "Neutral gray": [.18, .18, .18],
    "Pale yellow": [.93, .88, .58],
}
_TO_REC709 = np.linalg.inv(linear.REC709_TO_XYZ_D65) @ linear.AP1_TO_XYZ_D65


def _measure(points):
    rec709 = np.asarray(ap1_guard.decode(chart.close(points))) @ _TO_REC709.T
    rgb = np.clip(rec709, 0., 1.)
    preview = np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb**(1. / 2.4) - .055)
    swatches = np.rint(255. * preview).astype(int)
    rows = []
    for (ja, a, b), rgb, swatch in zip(np.asarray(points), rec709, swatches, strict=True):
        c = np.hypot(a, b)
        rows.append({
            "ja": float(ja), "c": float(c), "brightness": float(np.sqrt(ja**2 + tone.HK * c)),
            "hue": float(np.degrees(np.arctan2(b, a)) % 360.) if c > 1.e-8 else None,
            "preview": "#%02x%02x%02x" % tuple(swatch), "clipped": bool(np.any((rgb < 0.) | (rgb > 1.))),
        })
    return rows


def sweeps():
    """Sample native moves in isolation, without Output or the display transform."""
    rgb = np.array(list(_SAMPLES.values())) @ (linear.XYZ_D65_TO_AP1 @ linear.REC709_TO_XYZ_D65).T
    points = chart.enter(rgb)
    tone_controls = tone.DEFAULTS.copy()
    tone_controls[1] *= .6
    toned, slope = tone.apply(points, tone_controls, with_slope=True)
    controls = jnp.asarray(warp.DEFAULTS)

    def warp_move(stops=0., spread=0., *, radial=False, mix=0., linked=False, angle=0.):
        values = controls.at[:30:5].set(stops).at[1:30:5].set(spread)
        if linked:
            values = values.at[3:30:5].set(spread).at[2:30:5].set(angle).at[4:30:5].set(angle)
        return density.warp_density(points, values, mix, radial=radial, density=False)

    def shoulder(strength, steer=0., restore=False):
        return density.compress(points[:, 0], points[:, 1:], (strength, .65, steer), restore)

    experiments = [
        ("Warp Exposure", "stops", -.5, .5, lambda v: warp_move(stops=v)),
        ("Warp Density", "stops", -.5, .5, lambda v: warp_move(stops=v, mix=1.)),
        ("Shared response at 50%", "stops", -.5, .5, lambda v: warp_move(stops=v, mix=.5)),
        ("Radial Spread", "%", -50., 50., lambda v: warp_move(spread=v)),
        ("Radial Density", "%", -50., 50., lambda v: warp_move(spread=v, radial=True)),
        ("Linked Radial Density", "%", -50., 50., lambda v: warp_move(spread=v, radial=True, linked=True)),
        ("Linked Hue", "°", -30., 30., lambda v: warp_move(angle=v, radial=True, linked=True)),
        ("Compression Slope at strength 2", "", -1., 1., lambda v: shoulder(2., v)),
        ("Flat compression", "", 0., 4., lambda v: shoulder(v)),
        ("Brightness-preserving compression", "", 0., 4., lambda v: shoulder(v, restore=True)),
        ("Color follows contrast", "", -1., 1., lambda v: density.follow_contrast(toned, slope, v)),
        ("Print", "", 0., 1., lambda v: chart.enter(density.print_rgb(rgb, v))),
    ]
    results = []
    for label, unit, lo, hi, apply in experiments:
        values = np.linspace(lo, hi, 17)
        rows = jax.vmap(apply)(values)
        results.append({
            "name": label, "unit": unit, "steps": values.tolist(),
            "samples": [_measure(row) for row in rows],
        })
    return {"colors": list(_SAMPLES), "moves": results}


def _hue_ramp(hues, controls, geometry):
    """Differentiate the actual Warp angle, keeping J_A and C fixed across the input ramp."""
    def sample(h):
        radians = jnp.deg2rad(h)
        points = jnp.stack((jnp.full_like(h, 50.), 35. * jnp.cos(radians),
                            35. * jnp.sin(radians)), axis=-1)
        mapped, stops = study.components(points, controls, geometry)
        x, y = mapped.T
        direction = jnp.rad2deg(jnp.arctan2(y, x))
        moved = density.preserve(points[:, 0], points[:, 1:], mapped) * jnp.exp2(stops)[:, None]
        ja, a, b = moved.T
        brightness = jnp.sqrt(ja**2 + tone.HK * jnp.hypot(a, b))
        return direction, (jnp.hypot(x, y) / 35., ja, brightness)

    angle, derivative, (gain, ja, brightness) = jax.jvp(sample, (hues,), (jnp.ones_like(hues),), has_aux=True)
    # For these isolated edits the signed displacement is always less than a half-turn.
    destination = hues + jnp.mod(angle - hues + 180., 360.) - 180.
    return jnp.stack((destination, derivative, gain, ja, brightness))


def hue_sweeps():
    hues = jnp.arange(361., dtype=jnp.float64)
    moves = []
    fields = {
        "matrix": ("Perpendicular Spread", "Perpendicular Hue"),
        "anchor": ("Density Balance", "Hue Separation"),
        "midpoint": ("Midpoint Density", "Midpoint Hue"),
    }
    for geometry, secondary in fields.items():
        design = study.Design(geometry, False, False)
        low, high = study.BOUNDS[geometry]
        measure = jax.jit(jax.vmap(lambda c: _hue_ramp(hues, c, geometry)))
        for index, name in enumerate(("Exposure", "Density", "Hue", *secondary)):
            k = 4 * 5 + index  # Blue at 270°, or its following midpoint at 300°.
            limits = (low[k], high[k]) if index != 2 else (-45., 45.)
            values = np.r_[np.linspace(limits[0], 0., 9)[:-1], np.linspace(0., limits[1], 9)]
            controls = np.tile(warp.DEFAULTS, (len(values), 1))
            controls[:, k] = values
            keep = np.array([design.certified(c) for c in controls])
            controls[~keep] = warp.DEFAULTS
            data = np.asarray(measure(controls))
            if not np.isfinite(data[keep]).all():
                raise FloatingPointError(f"Invalid {geometry} ramp for {name}")
            moves.append({
                "geometry": geometry, "name": name, "center": 300 if name.startswith("Midpoint") else 270,
                "steps": values[keep].tolist(), "samples": data[keep].round(6).tolist(),
            })
    return {"input_hue": np.asarray(hues).tolist(), "moves": moves,
            "metrics": ["Destination hue (°)", "Angular derivative", "Density gain", "J_A", "Brightness"]}
