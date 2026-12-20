"""Blender downloads shared by host-specific builds and the pre-PR check."""

# SHA-256 values come from the official Blender release checksum files.
_RELEASES = "https://mirror.clarkson.edu/blender/release/"

BLENDER_ARCHIVES = {
    "blender_linux": {
        "url": _RELEASES + "Blender5.3/blender-5.3.1-linux-x64.tar.xz",
        "sha256": "32949925325bb85ee4273ea4c05841aa7abad81c5549c1543409f6824bc182fe",
    },
    "blender_macos": {
        "url": _RELEASES + "Blender5.3/blender-5.3.1-macos-arm64.dmg",
        "sha256": "06033f8b57a87dc29cd93ad0046cb9b8aabfdcc7f03414bf31d652670da7288f",
    },
    "blender_526_linux": {
        "url": _RELEASES + "Blender5.2/blender-5.2.6-linux-x64.tar.xz",
        "sha256": "cb46b4a3f2cb033e4a1813d024ca5b184bd8738194e5aca8e6d313cd8a4cde4e",
    },
    "blender_526_macos": {
        "url": _RELEASES + "Blender5.2/blender-5.2.6-macos-arm64.dmg",
        "sha256": "443a85db32d012141f7420a656f6eea6199a93e29fa32d306de087bb4b48abde",
    },
}

BPY_WHEELS = {
    "prelude//os:linux": {
        "url": "https://files.pythonhosted.org/packages/7a/ab/b8de75a117ccd13cb5affb61276cbd9bb80bc7009bec7d30ea810f2bc34e/bpy-5.3.1-cp313-cp313-manylinux_2_28_x86_64.whl",
        "sha256": "840909a6f9295f38a9316372300cf2c98aa27831e1a75bf9e94d41c786c01177",
    },
    "prelude//os:macos": {
        "url": "https://files.pythonhosted.org/packages/8f/ab/a0a2c3da682ef057bf88ea27b4000b61bf0005492a4a1238b164b7843be7/bpy-5.3.1-cp313-cp313-macosx_13_0_arm64.whl",
        "sha256": "d25e7d51d617d671bd759c62e28df5457beef92b0d250ed2d18aa900906983dd",
    },
}
