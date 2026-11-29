# Test-only Debian 13 amd64 virtual display packages; hashes are from Debian's
# signed package indexes. Core libc/X11/Mesa remain the native Linux platform ABI.
XVFB_PACKAGES = {
    "xvfb": ("https://security.debian.org/debian-security/pool/updates/main/x/xorg-server/xvfb_21.1.16-1.3+deb13u4_amd64.deb", "893d87bf159b6de077a929fc796a73c39f837d45310b2076e3eeebebb80552b6"),
    "xserver_common": ("https://security.debian.org/debian-security/pool/updates/main/x/xorg-server/xserver-common_21.1.16-1.3+deb13u4_all.deb", "94bc0dcceeefabd4f706af19b3424de7f827758d0ebad5c18c52e73365d7f3ab"),
    "libxfont": ("https://deb.debian.org/debian/pool/main/libx/libxfont/libxfont2_2.0.6-1+deb13u1_amd64.deb", "79a7f56e4a0c7b1defa706c7b1f3076f7d80aaeea9de253b2a87406253319681"),
    "libfontenc": ("https://deb.debian.org/debian/pool/main/libf/libfontenc/libfontenc1_1.1.8-1+b2_amd64.deb", "49f7330e1bbe3f48946fee5c07870df660374f9f77b378840d6edf1a3b3444cd"),
    "libunwind": ("https://deb.debian.org/debian/pool/main/libu/libunwind/libunwind8_1.8.1-0.1_amd64.deb", "db21a86dd05c93413f0ef36282a9c64d32410d240f332273a53be1408bec1f62"),
    "libxkbfile": ("https://deb.debian.org/debian/pool/main/libx/libxkbfile/libxkbfile1_1.1.0-1+b4_amd64.deb", "989b61e0eb7f1f99d0e969a5957e9a857a95941d5c0e86d5e2b502008b4ac28e"),
    "xkb_utils": ("https://deb.debian.org/debian/pool/main/x/x11-xkb-utils/x11-xkb-utils_7.7+9_amd64.deb", "745e29c79bb435d057cdbf8bb59a35fa33e818e566cb754674f44d381ccd4317"),
    "xkb_data": ("https://deb.debian.org/debian/pool/main/x/xkeyboard-config/xkb-data_2.42-1_all.deb", "196ff18533382f64e057ea49df2bb486bd4275a4cc0917361edb560b8756dada"),
}

# Blender's manylinux bpy wheel intentionally excludes Linux/X11 ABI libraries.
# Pin this Debian 13 X11/GL closure so the native test host does not rely on
# shell packages. These libraries require glibc >= 2.38; libc and GPU drivers
# remain platform dependencies.
BPY_NATIVE_ABI_PACKAGES = {
    "x11": ("https://deb.debian.org/debian/pool/main/libx/libx11/libx11-6_1.8.12-1_amd64.deb", "b5a3fd3bf8c8fd0364bfb9bea00dcba7fc301229bd02dded084632d31f5b0fb3"),
    "xrender": ("https://deb.debian.org/debian/pool/main/libx/libxrender/libxrender1_0.9.12-1_amd64.deb", "9d042dfd5e613be1e02e6ddd0c5c4adef19c5eb08f6db838c2eba672c496dca4"),
    "xfixes": ("https://deb.debian.org/debian/pool/main/libx/libxfixes/libxfixes3_6.0.0-2+b4_amd64.deb", "3fdd95d86d8e9d63e11f52070935c8f9f912c36aa3b17338d969f7685f3ed4fb"),
    "xi": ("https://deb.debian.org/debian/pool/main/libx/libxi/libxi6_1.8.2-1_amd64.deb", "093d0903f35bb7a9f6815180ee040e6951fecf9b66c128cd72f064710210606e"),
    "xkbcommon": ("https://deb.debian.org/debian/pool/main/libx/libxkbcommon/libxkbcommon0_1.7.0-2_amd64.deb", "f75ee544f55acc6a271debfab3ea4ae0458afc89d81cfe1a71137e07d4895b86"),
    "sm": ("https://deb.debian.org/debian/pool/main/libs/libsm/libsm6_1.2.6-1_amd64.deb", "03038b3002e6f44322554e335d60d8ff87acfcf2e21c904b6866610a9913ee00"),
    "ice": ("https://deb.debian.org/debian/pool/main/libi/libice/libice6_1.1.1-1_amd64.deb", "38185997162793b5dfb768644badc57852879784a2f9d83c6c4e47efa5e36698"),
    "xext": ("https://deb.debian.org/debian/pool/main/libx/libxext/libxext6_1.3.4-1+b3_amd64.deb", "fc618ec40465e5ce48622606299cb47833efc3fb235ba15543b81f850722f443"),
    "gl": ("https://deb.debian.org/debian/pool/main/libg/libglvnd/libgl1_1.7.0-1+b2_amd64.deb", "87fa2f6e5abaed4ed385fac879c8dd735af719ee2300222d901793c66e041678"),
    "glx": ("https://deb.debian.org/debian/pool/main/libg/libglvnd/libglx0_1.7.0-1+b2_amd64.deb", "2721fdca0fe3bd963cb39482eabc253af52b88f4a7f6dbb69e475549daf5af3b"),
    "glvnd": ("https://deb.debian.org/debian/pool/main/libg/libglvnd/libglvnd0_1.7.0-1+b2_amd64.deb", "887f74008166549ce9e100c906aa937e95d6e5ce1c8d86efe8c95fd953359b9c"),
    "xcb": ("https://deb.debian.org/debian/pool/main/libx/libxcb/libxcb1_1.17.0-2+b1_amd64.deb", "5c222a72d11b866447da31693254f738430726e3e065a384e82687b2fd2f978b"),
    "xau": ("https://deb.debian.org/debian/pool/main/libx/libxau/libxau6_1.0.11-1_amd64.deb", "689a9f0e0ba3e2c65431f864871e303ee904de69dd28abfc462663fae030227f"),
    "xdmcp": ("https://deb.debian.org/debian/pool/main/libx/libxdmcp/libxdmcp6_1.1.5-1_amd64.deb", "0740dc760916b2008b45417a42a8fd7dd5de370fb57d31373f15034cda8acf0b"),
    "bsd": ("https://deb.debian.org/debian/pool/main/libb/libbsd/libbsd0_0.12.2-2_amd64.deb", "e5a85986fa6bec3307ab1bc860736b478b331882bc45e17675a7bdf88eecb43a"),
    "md": ("https://deb.debian.org/debian/pool/main/libm/libmd/libmd0_1.1.0-2+b1_amd64.deb", "7244ec3839b61fac0c1884fe08aaa040f26e8f1f35f1f5d3482eacefd30d1b44"),
    "uuid": ("https://deb.debian.org/debian/pool/main/u/util-linux/libuuid1_2.41.5-0+deb13u1_amd64.deb", "c1bf4c4c3ff48c57fabf93307dfb56996b60cfa33927afc4158b5db36fb2721e"),
}

