"""Fixed edit slots for the H–K review. No photo or vote data enters the design."""
from . import jmh_density, pg012_spec as spec, pg012_tone
from .pg_hk import LAWS, PAIRS


LABEL = "PG-HK-001"
BASELINE = "flat"
GROUPS = ("Tone", "Density", "Hue")
VIEWS = ("ACES", "OpenDRT")
COHORTS = ("typical", "strong")


def edits():
    tone = [e for e in pg012_tone.edits() if e["key"] != "toe_lift_ev"]
    for g, group in enumerate(GROUPS):
        for i in range(8):
            # One edit of each sign and view within each half of a group.
            cohort = COHORTS[int(i in (1, 2, 4, 7)) ^ (g % 2)]
            look = VIEWS[int(i in (1, 3, 4, 6)) ^ (g % 2)]
            if group == "Tone":
                item = dict(tone[i], hue=None)
            else:
                mid = i >= 6
                j = (i if not mid else (i - 6) * 3 + int(group == "Hue"))
                positive = (i % 2 == 0) != (group == "Hue")
                direction = "increase" if positive else "decrease"
                hue = spec.HUES[j].title()
                if mid:
                    hue += "–" + spec.HUES[(j + 1) % 6].title()
                if group == "Density":
                    field = "midpoint_density" if mid else "radial_density"
                    amounts = list(jmh_density.AMOUNTS[field][int(positive)])
                    unit = " stops" if mid else "%"
                else:
                    field = "midpoint_hue" if mid else "radial_hue_offset"
                    amounts = [v if positive else -v for v in ((25., 65.) if mid else (8., 20.))]
                    unit = "%" if mid else "°"
                what = hue + (" midpoint" if mid else "")
                instruction = f"{what} {group} · {amounts[0]:+g} / {amounts[1]:+g}{unit}"
                item = dict(key=spec.warp_name(field, j), amounts=amounts, hue=hue,
                            instruction=instruction, direction=direction)
            yield dict(item, slot=8 * g + i, group=group, cohort=cohort, look=look)
