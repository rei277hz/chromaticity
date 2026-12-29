"""Frozen Output settings and comparison graph shared by every B21 photograph."""
from itertools import combinations
import json

from . import review_render

PRESETS = {"reference": (.72, .55), "mild": (.45, .35), "strong": (.90, .70)}
GEOMETRIES = (("original", "chroma"), ("shared", "chroma"), ("shared", "ray"))
SHAPES = ("power", "pivot", "tail")


def design(state):
    if state.get("family") == "bypass":
        return "off"
    family = state.get("family")
    model = "B16" if family in (None, "full") else state["dctl"] + "-" + family
    return ":".join((model, state["path"], state["geometry"]))


def configurations(ray_densities=(-.35, .35)):
    """Compile the union of control pairs and common-preset finalist matchups."""
    settings, contrasts, unmatched = {}, {}, []
    roles = {}

    def add(draft, *, density=0., path="original", geometry="chroma", **controls):
        state = dict(dctl=draft, saturation=0., density=density, path=path, geometry=geometry, **controls)
        key = json.dumps(state, sort_keys=True)
        if key not in roles:
            roles[key] = f"r{len(roles):03d}"
            settings[roles[key]] = state
        return roles[key]

    off = add("B18", family="bypass", strength=0., knee=.55, shape=0.)
    for preset, (strength, knee) in PRESETS.items():
        edge = 1. - .75 * strength

        def b16(d=0., path="original", geometry="chroma"):
            return add("B16", strength=strength, knee=knee, density=d, path=path, geometry=geometry)

        def b17(d=0., path="original", geometry="chroma", *, family="A", shape=0., retention=edge):
            return add("B17", family=family, enabled=1, knee=knee, edge=retention, shape=shape,
                       density=d, path=path, geometry=geometry)

        def b18(family, shape, d=0., path="original", geometry="chroma"):
            return add("B18", family=family, strength=strength, knee=knee, shape=shape,
                       density=d, path=path, geometry=geometry)

        def pair(name, left, right, variant="base", density=0., *, direct=False, slider=False):
            key = tuple(sorted((left, right)))
            if left == right:
                raise ValueError(f"Equivalent B21 pair {name}")
            if key in contrasts:
                if not direct:
                    raise ValueError(f"Duplicate controlled pair {name}")
                contrasts[key]["head_to_head"] = True
                return
            designs = [design(settings[r]) for r in (left, right)]
            if slider:
                # The zero-density control has no path of its own.
                designs[1] = designs[0]
            contrasts[key] = dict(comparison=name, roles=[left, right], designs=designs,
                                  preset=preset, variant=variant, density=density,
                                  direct=direct, head_to_head=direct)

        full = add("B18", family="full", strength=1., knee=knee, shape=0.)
        pair("b16-compression-vs-off", b16(), off)
        pair("b17-compression-vs-off", b17(), off)
        pair("b18-full-vs-partial", full, b16())
        if preset == "reference":
            soft = [b17(retention=r) for r in (.25, edge, .70)]
            for i, j in ((0, 1), (2, 1), (2, 0)):
                pair("b17-a-softness", soft[i], soft[j], f"{i}-{j}")

        for name, setter in (("b16", b16), ("b17", b17)):
            for sign, d in (("minus", -.65), ("plus", .65)):
                pair(name + "-density-path", setter(d, "shared"), setter(d), sign, d)
                pair(name + "-density-lightness", setter(d), setter(), sign, d, slider=True)
                pair(name + "-density-shared", setter(d, "shared"), setter(), sign, d, slider=True)
            for d in ray_densities:
                pair(name + "-geometry", setter(d, "shared", "ray"), setter(d, "shared"),
                     "plus" if d > 0 else "minus", d)

        densities = (0., -.65, .65) if preset == "reference" else (0.,)
        for d in densities:
            pair("b17-bounded-vs-b16", b17(d), b16(d), density=d)
            for sign, shape in (("minus", -.75), ("plus", .75)):
                c = b17(d, family="C", shape=shape)
                t = b17(d, family="D", shape=shape)
                pair("b17-pivot", c, b17(d), sign, d)
                pair("b17-tail", t, b17(d), sign, d)
                pair("b17-pivot-vs-tail", c, t, sign, d)
                for family in SHAPES:
                    match = review_render.controls(family, shape, 0., strength=strength, knee=knee,
                                                   allow_unmatched=True)["matched"]
                    role = b18(family, shape, d)
                    if d == 0.:
                        pair(f"b18-{family}-fixed", role, b16(), sign)
                    if match is None:
                        unmatched.append(dict(preset=preset, family=family, variant=sign, density=d))
                    else:
                        reference = add("B16", density=d, strength=match["strength"], knee=match["knee"])
                        pair(f"b18-{family}-matched", role, reference, sign, d)
                if preset != "reference":
                    continue
                if d == 0.:
                    for a, b in combinations(SHAPES, 2):
                        pair(f"b18-{a}-vs-{b}", b18(a, shape), b18(b, shape), sign)
                    continue

        if preset != "reference":
            continue
        for d in ray_densities:
            for sign, shape in (("minus", -.75), ("plus", .75)):
                # Hold the lightness law fixed while measuring the radius
                # change. B18 shared and ray are study-only extensions.
                joint = []
                for path, geometry in GEOMETRIES:
                    group = [b16(d, path, geometry), b17(d, path, geometry)]
                    group.extend(b17(d, path, geometry, family=model, shape=shape) for model in ("C", "D"))
                    group.extend(b18(model, shape, d, path, geometry) for model in SHAPES)
                    if geometry == "ray":
                        for ray, normal in zip(group[2:], shared[2:], strict=True):
                            model = design(settings[ray]).split(":")[0].lower()
                            pair(model + "-geometry", ray, normal, sign, d)
                    if path == "shared" and geometry == "chroma":
                        shared = group
                    joint.extend(group)
                for a, b in combinations(joint, 2):
                    pair("direct", a, b, sign, d, direct=True)
    return settings, list(contrasts.values()), unmatched
