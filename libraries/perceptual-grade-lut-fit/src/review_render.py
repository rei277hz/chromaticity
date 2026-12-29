"""Common B18 shoulder settings, scene-linear Grade and SDR export for visual reviews."""
from hashlib import file_digest
import subprocess

import numpy as np
from PIL import Image, features
import PyOpenColorIO as ocio

from color_tools.color_core import linear

ACES_CONFIG = "ocio://cg-config-v4.0.0_aces-v2.0_ocio-v2.5"
# Each choice specifies the native display transfer, before JPEG conversion.
VIEWS = {
    "Khronos": ("rec709", "Linear Rec.709", "sRGB", "Khronos PBR Neutral"),
    "AgX": ("rec709", "Linear Rec.709", "Rec.1886", "AgX"),
    "ACES": ("ap1", "ACEScg", "Rec.1886 Rec.709 - Display", "ACES 2.0 - SDR 100 nits (Rec.709)"),
    "OpenDRT": ("ap1", "ACEScg", "Rec.1886", "OpenDRT v1.1.0 Standard 100 nits"),
}
XYZ_TO_RGB = {
    "rec709": np.asarray(linear.xyz_to_rgb("Linear Rec.709")),
    "ap1": np.asarray(linear.mm(linear.xyz_to_rgb("ACEScg"), linear.bradford(linear.D65, linear.ACES_WHITE))),
}


def removed(u, family, knee, shape):
    """Full-strength chroma removal in units of gamut capacity, only for swatches."""
    if u <= knee:
        return 0.
    x = (u - knee) / (1. - knee)
    if family == "pivot":
        retained = x / (1. + 2. * x ** (.5 + .25 * shape) + x)
    else:
        p = .5
        if family == "power":
            p *= 2. ** (2. * shape)
        elif family == "tail":
            x += shape * (.75 - .15 * shape) * max(0., x - 1.) ** 3 / x ** 2
        elif family != "original":
            raise ValueError(f"Unknown shoulder {family}")
        retained = x / (1. + x ** p) ** (1. / p)
    return u - knee - (1. - knee) * retained


def controls(family, shape, saturation, *, strength=.72, knee=.55, allow_unmatched=False):
    """Match B16 at one and two times capacity without observing any image."""
    def settings(name, strength, knee, z):
        return dict(family=name, strength=strength, knee=knee, shape=z, density=0., saturation=saturation)

    edge, far = (strength * removed(u, family, knee, shape) for u in (1., 2.))
    # B16's removal at u=1 is .75 * (1-k). Cancel strength in the
    # far/edge ratio, which is monotone in k, and solve for strength last.
    low, high = 0., .99999
    for _ in range(56):
        k = (low + high) * .5
        if removed(2., "original", k, 0.) * edge < .75 * (1. - k) * far:
            low = k
        else:
            high = k
    s = edge / (.75 * (1. - k))
    matched = settings("original", s, k, 0.)
    if not 0. <= s <= 1. or abs(s * removed(2., "original", k, 0.) - far) > 1.e-12:
        if not allow_unmatched:
            raise ValueError("B16 cannot match both swatches within slider bounds")
        matched = None
    return {
        "shape": settings(family, strength, knee, shape),
        "fixed": settings("original", strength, knee, 0.),
        "matched": matched,
    }


def stream(command, pixels):
    data = np.ascontiguousarray(pixels, dtype="<f4")
    result = subprocess.run(command, input=data.tobytes(), stdout=subprocess.PIPE, check=True)
    output = np.frombuffer(result.stdout, dtype="<f4").reshape(data.shape)
    if not np.isfinite(output).all():
        raise ValueError(f"Non-finite pixels from {command[0]}")
    return output


def srgb(codes, display):
    """Normalize to the physical SDR display, applying the transfer exactly once."""
    if not np.isfinite(codes).all():
        raise ValueError("Non-finite SDR output")
    v = np.clip(codes, 0., 1.).astype(np.float64)
    if display == "sRGB":
        return v
    if display not in ("Rec.1886", "Rec.1886 Rec.709 - Display"):
        raise ValueError(f"Unsupported native display {display}")
    light = v ** 2.4
    return np.where(light <= .0031308, 12.92 * light, 1.055 * light ** (1. / 2.4) - .055)


def processors(color):
    blender = ocio.Config.CreateFromFile(str(color / "config.ocio"))
    aces = ocio.Config.CreateFromFile(ACES_CONFIG)
    result = {}
    for name, (_, space, display, view) in VIEWS.items():
        if name != "OpenDRT":
            config = aces if name == "ACES" else blender
            result[name] = config.getProcessor(
                space, display, view, ocio.TRANSFORM_DIR_FORWARD,
            ).getDefaultCPUProcessor()
    return result


def display_codes(name, rgb, views, opendrt):
    if name == "OpenDRT":
        return stream([opendrt], rgb)
    codes = np.array(rgb, dtype=np.float32, order="C", copy=True)
    views[name].applyRGB(codes.reshape(-1, 3))
    return codes


def write_jpeg(path, image, icc):
    pixels = np.rint(255. * image).astype(np.uint8)
    Image.fromarray(pixels).save(path, format="JPEG", quality=100, subsampling=0, progressive=False, icc_profile=icc)


def fingerprint(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def b18_command(grade, gamut, state):
    return [grade, gamut, state["family"], *(
        str(state[key]) for key in ("strength", "knee", "shape", "density", "saturation")
    )]


def render_views(xyz, settings, output, grade, opendrt, color, source_space, command_for=b18_command,
                 *, requested=None, consume=None):
    """Render each Grade once per boundary, sharing it between two display transforms."""
    views = processors(color)
    profile = color / "icc/srgb_rec709_display.icc"
    icc = profile.read_bytes()
    for role, state in settings.items():
        for gamut, matrix in XYZ_TO_RGB.items():
            names = [name for name, (boundary, *_) in VIEWS.items()
                     if gamut == boundary and (requested is None or (name, role) in requested)]
            if not names:
                continue
            command = command_for(grade, gamut, state)
            # PG consumes and emits XYZ D65, with Y=1 at 203 nits. Forward
            # gamut selects the boundary only. Preserve signed scene values.
            rgb = stream(command, xyz) @ matrix.T
            for name in names:
                codes = display_codes(name, rgb, views, opendrt)
                image = srgb(codes, VIEWS[name][2])
                if consume is None:
                    write_jpeg(output / f"{name}-{role}.jpg", image, icc)
                else:
                    consume(name, role, image, icc)
                del codes, image
    return dict(
        grade="T17 B18, reset except listed controls, Clip Negative and overlay off",
        source_space=source_space, aces_config=ACES_CONFIG, views=VIEWS,
        blender="5.3.1", ocio=ocio.__version__, pillow=Image.__version__,
        libjpeg_turbo=features.version_feature("libjpeg_turbo"),
        config_sha256=fingerprint(color / "config.ocio"), icc_sha256=fingerprint(profile),
        encoding="8-bit full-range sRGB JPEG, quality 100, 4:4:4",
    )
