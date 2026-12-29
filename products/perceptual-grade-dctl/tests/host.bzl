load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate")

def dctl_host(prefix, files, support_visibility = []):
    generate(
        name = prefix + "host_source",
        args = ["--dctl-dir", "$(location " + files + ")"],
        outputs = {"cpp": "host.cpp"},
        tool = ":host_generator",
    )
    native.cxx_binary(
        name = prefix + "oracle",
        srcs = [":" + prefix + "host_source[cpp]"],
        _cxx_toolchain = "toolchains//:clang",
        compiler_flags = ["-std=c++17", "-ffp-contract=off"],
        header_namespace = "",
        headers = {"float3.h": "//tools/dctl-testing:float3_shim"},
        visibility = ["PUBLIC"] if not prefix else [],
    )
    native.python_library(
        name = prefix + "support",
        srcs = {"oracle.py": "support/oracle.py"},
        base_module = "tests.support",
        resources = {
            "oracle": ":" + prefix + "oracle",
            "dctl": files,
        },
        deps = [":dctl_parser", "//third_party:numpy"],
        visibility = support_visibility,
    )

