load("@prelude//:prelude.bzl", "native")
load("//build_defs:artifacts.bzl", "generate", "source_tree")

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

def preview_tests(name, deps = [], support_visibility = [], test_module = None, fixed_model = None):
    # The CPU host reads the canonical locale paths for every standalone preview.
    target = "//libraries/perceptual-grade-lut-fit/dctl:" + name + "_dctl"
    source_tree(
        name = name + "_files",
        srcs = {
            "Perceptual-Grade.dctl": target + "[en]",
            "Perceptual-Grade-zh-HANS.dctl": target + "[zh_HANS]",
        },
    )
    dctl_host(name + "_", ":" + name + "_files", support_visibility)
    native.python_test(
        name = name,
        srcs = ["test_" + (test_module or name) + ".py", "test_portability.py"] + (
            ["test_fixed_interface.py"] if fixed_model else []
        ),
        base_module = "tests.dctl",
        env = {
            "JAX_ENABLE_X64": "1",
            "JAX_PLATFORMS": "cpu",
            "OPENBLAS_NUM_THREADS": "1",
        } | ({"MODEL": fixed_model} if fixed_model else {}),
        deps = [":b15_reference", ":compiler", ":" + name + "_support"] + deps,
    )
