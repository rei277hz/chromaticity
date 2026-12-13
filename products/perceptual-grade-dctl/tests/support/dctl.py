"""Public DCTL files and section boundaries used by the host and tests."""
from dctl_testing.parser import controls as parse_controls, section
from tests.support.stages import DCTL_OUTPUT_VARIANTS, DCTL_STAGES as STAGES

LOCALES = ("en", "zh_HANS")
BEGIN = "/* PG_NUMERICAL_BEGIN */"
END = "/* PG_NUMERICAL_END */"


def filename(stage, locale="en"):
    slug = STAGES.get(stage)
    if slug is None:
        slug = DCTL_OUTPUT_VARIANTS[stage]["slug"]
    suffix = "" if locale == "en" else "-" + locale.replace("_", "-")
    return f"Perceptual-Grade-{slug}{suffix}.dctl"


def controls(source):
    if any(line.startswith("DEFINE_UI_PARAMS(") for line in source.splitlines()):
        return parse_controls(source)
    return []


def body(source):
    return section(source, BEGIN, END)


def entry(source):
    return source.split(END, 1)[1]
