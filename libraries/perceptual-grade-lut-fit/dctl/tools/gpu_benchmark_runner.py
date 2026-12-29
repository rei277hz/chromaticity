"""Minimal surfaceless EGL and OpenGL 4.5 compute harness for the pinned Mesa fixture."""
from contextlib import contextmanager
import ctypes as ct
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np


def _bind(library, name, result, *parameters):
    function = getattr(library, name)
    function.restype = result
    function.argtypes = parameters


def _opengl():
    gl = ct.CDLL("libGL.so.1")
    i, u, p = ct.c_int, ct.c_uint, ct.c_void_p
    _bind(gl, "glGetString", ct.c_char_p, u)
    _bind(gl, "glGetError", u)
    _bind(gl, "glCreateShader", u, u)
    _bind(gl, "glShaderSource", None, u, i, ct.POINTER(ct.c_char_p), p)
    _bind(gl, "glCompileShader", None, u)
    _bind(gl, "glCreateProgram", u)
    _bind(gl, "glAttachShader", None, u, u)
    _bind(gl, "glLinkProgram", None, u)
    for kind in ("Shader", "Program"):
        _bind(gl, f"glGet{kind}iv", None, u, u, ct.POINTER(i))
        _bind(gl, f"glGet{kind}InfoLog", None, u, i, p, p)
        _bind(gl, f"glDelete{kind}", None, u)
    _bind(gl, "glUseProgram", None, u)
    _bind(gl, "glGetUniformLocation", i, u, ct.c_char_p)
    _bind(gl, "glUniform1i", None, i, i)
    _bind(gl, "glUniform1f", None, i, ct.c_float)
    _bind(gl, "glCreateTextures", None, u, i, ct.POINTER(u))
    _bind(gl, "glTextureStorage2D", None, u, i, u, i, i)
    _bind(gl, "glTextureSubImage2D", None, u, i, i, i, i, i, u, u, p)
    _bind(gl, "glGetTextureSubImage", None, u, i, i, i, i, i, i, i, u, u, i, p)
    _bind(gl, "glBindTextureUnit", None, u, u)
    _bind(gl, "glBindImageTexture", None, u, u, i, ct.c_ubyte, i, u, u)
    _bind(gl, "glDispatchCompute", None, u, u, u)
    _bind(gl, "glMemoryBarrier", None, u)
    _bind(gl, "glFinish", None)
    _bind(gl, "glDeleteTextures", None, i, ct.POINTER(u))
    return gl


@contextmanager
def context():
    egl = ct.CDLL("libEGL.so.1")
    p, u = ct.c_void_p, ct.c_uint
    _bind(egl, "eglGetPlatformDisplay", p, u, p, p)
    _bind(egl, "eglInitialize", u, p, p, p)
    _bind(egl, "eglBindAPI", u, u)
    _bind(egl, "eglCreateContext", p, p, p, p, p)
    _bind(egl, "eglMakeCurrent", u, p, p, p, p)
    _bind(egl, "eglDestroyContext", u, p, p)
    _bind(egl, "eglTerminate", u, p)
    _bind(egl, "eglGetError", u)
    display = egl.eglGetPlatformDisplay(0x31DD, None, None)  # EGL_PLATFORM_SURFACELESS_MESA
    if not display or not egl.eglInitialize(display, None, None) or not egl.eglBindAPI(0x30A2):
        raise RuntimeError(f"Cannot initialize surfaceless EGL OpenGL ({egl.eglGetError():#x})")
    attrs = (ct.c_int * 5)(0x3098, 4, 0x30FB, 5, 0x3038)  # major, minor, EGL_NONE
    ctx = egl.eglCreateContext(display, None, None, attrs)
    try:
        if not ctx or not egl.eglMakeCurrent(display, None, None, ctx):
            raise RuntimeError(f"Cannot create OpenGL 4.5 context ({egl.eglGetError():#x})")
        gl = _opengl()
        renderer = gl.glGetString(0x1F01).decode()
        if "llvmpipe" not in renderer.lower():
            raise RuntimeError(f"Expected llvmpipe, received {renderer}")
        cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                   if line.startswith("model name"))
        yield gl, {
            "renderer": renderer, "opengl": gl.glGetString(0x1F02).decode(),
            "vendor": gl.glGetString(0x1F00).decode(), "cpu": cpu,
            "affinity": len(os.sched_getaffinity(0)), "threads": int(os.environ["LP_NUM_THREADS"]),
        }
    finally:
        egl.eglMakeCurrent(display, None, None, None)
        if ctx:
            egl.eglDestroyContext(display, ctx)
        egl.eglTerminate(display)


def _check(gl):
    error = gl.glGetError()
    if error:
        raise RuntimeError(f"OpenGL error {error:#x}")


def _program(gl, source, uniforms):
    def check_status(kind, obj, flag):
        status = ct.c_int()
        getattr(gl, f"glGet{kind}iv")(obj, flag, ct.byref(status))
        if not status.value:
            log = ct.create_string_buffer(8192)
            getattr(gl, f"glGet{kind}InfoLog")(obj, len(log), None, log)
            import re
            messages = log.value.decode()
            line_numbers = sorted({int(n) for n in re.findall(r"0:(\d+)", messages)})
            lines = source.splitlines()
            details = "\n".join(f"{n} {lines[n-1]}" for n in line_numbers if 0 < n <= len(lines))
            raise ValueError(messages + details)

    shader = gl.glCreateShader(0x91B9)  # GL_COMPUTE_SHADER
    gl.glShaderSource(shader, 1, ct.byref(ct.c_char_p(source.encode())), None)
    gl.glCompileShader(shader)
    check_status("Shader", shader, 0x8B81)
    program = gl.glCreateProgram()
    gl.glAttachShader(program, shader)
    gl.glDeleteShader(shader)
    gl.glLinkProgram(program)
    check_status("Program", program, 0x8B82)
    gl.glUseProgram(program)
    for key, value in uniforms.items():
        location = gl.glGetUniformLocation(program, key.encode())
        if location < 0:
            raise ValueError(f"Missing active grade uniform {key}")
        set_value = gl.glUniform1i if isinstance(value, int) else gl.glUniform1f
        set_value(location, value)
    _check(gl)
    return program


RGBA32F, RGBA, FLOAT = 0x8814, 0x1908, 0x1406


def _read(gl, texture, points):
    result = np.empty((len(points), 4), dtype=np.float32)
    for row, (x, y) in zip(result, points, strict=True):
        gl.glGetTextureSubImage(texture, 0, x, y, 0, 1, 1, 1, RGBA, FLOAT, row.nbytes, row.ctypes.data)
    _check(gl)
    return result


def compute(gl, frame, shaders, uniforms, points, warmups, samples_per_workload):
    height, width, _ = frame.shape
    variants = ("direct", "matrix")
    textures = (ct.c_uint * 4)()
    gl.glCreateTextures(0x0DE1, len(textures), textures)  # GL_TEXTURE_2D
    for texture in textures:
        gl.glTextureStorage2D(texture, 1, RGBA32F, width, height)
    xyz, direct_chart, matrix_chart, output = textures
    chart_textures = {"direct": direct_chart, "matrix": matrix_chart}
    gl.glTextureSubImage2D(xyz, 0, 0, 0, width, height, RGBA, FLOAT, frame.ctypes.data)
    _check(gl)
    input_width = width
    input_height = height

    groups = ((width + 7) // 8, (height + 7) // 8, 1)

    def dispatch(program, src, dst):
        gl.glUseProgram(program)
        gl.glBindTextureUnit(0, src)
        gl.glBindImageTexture(1, dst, 0, False, 0, 0x88B9, RGBA32F)  # GL_WRITE_ONLY
        for name, value in (("input_width", input_width), ("input_height", input_height)):
            location = gl.glGetUniformLocation(program, name.encode())
            if location >= 0:
                gl.glUniform1i(location, value)
        gl.glFinish()
        start = perf_counter_ns()
        gl.glDispatchCompute(*groups)
        gl.glFinish()
        elapsed = perf_counter_ns() - start
        gl.glMemoryBarrier(0x20 | 0x100)  # shader image access and texture readback
        _check(gl)
        return elapsed

    programs = {variant: {} for variant in variants}
    for variant in variants:
        for key, source in shaders[variant].items():
            print("Compiling", variant, key, flush=True)
            programs[variant][key] = _program(gl, source, uniforms if key == "full_grade" else {})
        dispatch(programs[variant]["entry"], xyz, chart_textures[variant])

    samples = {key: {variant: [] for variant in variants} for key in shaders["direct"]}
    probes = {key: {} for key in shaders["direct"]}
    for key in shaders["direct"]:
        src = {variant: chart_textures[variant] if key == "exit" else xyz for variant in variants}
        for index in range(warmups + samples_per_workload):
            order = variants if index % 2 == 0 else tuple(reversed(variants))
            for variant in order:
                elapsed = dispatch(programs[variant][key], src[variant], output)
                if index >= warmups:
                    samples[key][variant].append(elapsed)
        for variant in variants:
            if key == "entry":
                probe_source = chart_textures[variant]
            else:
                dispatch(programs[variant][key], src[variant], output)
                probe_source = output
            probes[key][variant] = _read(gl, probe_source, points)

    for variant in variants:
        for program in programs[variant].values():
            gl.glDeleteProgram(program)
    gl.glDeleteTextures(len(textures), textures)
    return samples, probes
