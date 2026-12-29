"""Parse the same localized files that Resolve loads."""
from dctl_testing.parser import controls, section

LOCALES = ("en", "zh_HANS")
FLOAT_TYPES = ("DCTLUI_SLIDER_FLOAT", "DCTLUI_VALUE_BOX")
BEGIN = "/* PG_NUMERICAL_BEGIN */"
END = "/* PG_NUMERICAL_END */"


def filename(locale="en"):
    suffix = {"en": "", "zh_HANS": "-zh-HANS"}[locale]
    return f"Perceptual-Grade{suffix}.dctl"


def body(source):
    return section(source, BEGIN, END)


def entry(source):
    return source.split(END, 1)[1]
