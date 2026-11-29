# Keep this catalog connected to the maps that own the active package pins.
load(
    "//products/perceptual-grade-book/diagrams:native_packages.bzl",
    "BROWSER_PACKAGES",
)
load(
    "//products/perceptual-grade-book/generators/latex:packages.bzl",
    "TEX_PACKAGES",
)
load(
    "//products/perceptual-grade-book/print:native_packages.bzl",
    "NATIVE_PACKAGES",
)
load(
    "//third_party:debian_package_urls.bzl",
    "BPY_NATIVE_ABI_PACKAGES",
    "XVFB_PACKAGES",
)
load("//third_party:gui_software_packages.bzl", "GUI_SOFTWARE_PACKAGES")

_RAW_PACKAGE_PINS = (
    [(spec[0], spec[1]) for spec in XVFB_PACKAGES.values()] +
    [(spec[0], spec[1]) for spec in BPY_NATIVE_ABI_PACKAGES.values()] +
    [(spec[0], spec[1]) for spec in GUI_SOFTWARE_PACKAGES.values()] +
    [(spec["url"], spec["sha256"]) for spec in NATIVE_PACKAGES.values()] +
    [(spec["url"], spec["sha256"]) for spec in BROWSER_PACKAGES.values()] +
    [(spec["url"], spec["sha256"]) for spec in TEX_PACKAGES.values()]
)

DEBIAN_PACKAGE_URL_PINS = {
    url + "\n" + sha256: {"url": url, "sha256": sha256}
    for url, sha256 in _RAW_PACKAGE_PINS
}
