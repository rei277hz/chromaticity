"""Compile generated DCTL source against the OpenCL or C++ float3 ABI."""
from importlib.resources import files
import json
import subprocess

OPENCL = '''#define DEVICE_IS_OPENCL 1
#define __DEVICE__ static inline
#define __CONSTANT__ __constant
#define __CONSTANTREF__ __constant
static inline float3 make_float3(float x,float y,float z) {return (float3)(x,y,z);}
#define _fabs fabs
#define _sqrtf sqrt
#define _sinf sin
#define _cosf cos
#define _fmaxf fmax
#define _fminf fmin
#define _powf pow
#define _exp2f exp2
#define _floorf floor
#define _logf log
#define _expf exp
#define _fmaf fma
#define _atan2f atan2
#define _tanhf tanh
#define _sinhf sinh
#define _asinhf asinh
'''


def compile_dctl(language, source):
    command = json.loads((files('tests.support') / 'compilers.json').read_text())[language]
    if language == 'cl':
        command += ['-x', 'cl', '-cl-std=CL1.2']
        prefix = OPENCL
    else:
        command += ['-x', 'c++', '-std=c++17']
        prefix = (files('tests.support') / 'float3.h').read_text()
    command += ['-fsyntax-only', '-Wall', '-Werror', '-Wno-unused-function', '-']
    return subprocess.run(command, input=prefix + source, text=True, capture_output=True)
