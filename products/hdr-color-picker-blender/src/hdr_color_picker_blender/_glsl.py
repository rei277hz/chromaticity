"""Blender compute shader for the centered appearance disk and linear RGB cubes."""
import numpy as np

from .. import hdr_color_picker_core as model


def _scalar(x):
    result = format(float(np.float32(x)), '.9g')
    return result if '.' in result or 'e' in result else result + '.0'


def _matrix_function(name, matrix):
    rows = [f'dot(vec3({",".join(map(_scalar, row))}), v)' for row in matrix]
    return f'vec3 {name}(vec3 v) {{ return vec3({",".join(rows)}); }}\n'


def source():
    header = _matrix_function('fromCat16', model.CAT16_INVERSE)
    header += _matrix_function('toCompressed', model.OPPONENT_TO_COMPRESSED)
    header += _matrix_function('toAcescg', model.XYZ_TO_ACESCG)
    header += 'const vec3 ADAPTATION = vec3(' + ','.join(map(_scalar, model.ADAPTATION)) + ');\n'
    for name in ('AW', 'FL', 'LOW', 'HIGH', 'SLOPE', 'Z', 'HK_COEFFICIENT',
                 'SURROUND_C', 'SURROUND_N_C', 'SATURATION_AXIS_SCALE', 'CUBE_RELATIVE_EPSILON'):
        header += f'const float {name} = {_scalar(getattr(model, name))};\n'
    cases = []
    for mode in model.MODES.values():
        convert = f'toCube{mode.number}'
        header += _matrix_function(convert, mode.xyz_to_rgb)
        cases.append(f'case {mode.number}: peak = {_scalar(mode.peak)}; return {convert}(xyz);')
    header += ('vec3 cubeRGB(vec3 xyz, out float peak) {\n'
               '    switch (picking_mode) {\n' + '\n'.join(cases) + '\n'
               '    default: peak = -1.0; return vec3(0);\n'
               '    }\n}\n')
    return header + MATH


MATH = r'''
float inverseResponse(float v) {
    v -= 0.1;
    if (v < LOW) return 0.26 * v / LOW;
    if (v > HIGH) return 150.0 + (v - HIGH) / SLOPE;
    return 100.0 / FL * pow(27.13 * v / (400.0 - v), 1.0 / 0.42);
}

vec3 decodeJhk(float j, vec2 disk, float radius) {
    if (j == 0.0) return vec3(0);
    float u = SATURATION_AXIS_SCALE * radius / sqrt((1.0 - radius) * (1.0 + radius));
    float offset = 0.5 * HK_COEFFICIENT * u;
    float ja = j * j / (length(vec2(j, offset)) + offset);
    float chroma = u * ja;

    // (cos(h), sin(h)) follows the disk's orientation even along its axes.
    vec2 h = radius > 0.0 ? vec2(disk.y, -disk.x) / radius : vec2(1.0, 0.0);
    vec2 h2 = vec2(h.x * h.x - h.y * h.y, 2.0 * h.x * h.y);
    vec2 h3 = vec2(h2.x * h.x - h2.y * h.y, h2.x * h.y + h2.y * h.x);
    vec2 h4 = vec2(h2.x * h2.x - h2.y * h2.y, 2.0 * h2.x * h2.y);
    float eccentricity = 1.0 + dot(h, vec2(-0.0582, -0.1475))
        + dot(h2, vec2(-0.0258, -0.0308)) + dot(h3, vec2(-0.1347, 0.0385))
        + dot(h4, vec2(0.0289, 0.0096));
    vec2 opponent = h * (chroma * AW / (35.0 * 43.0 * SURROUND_N_C * eccentricity));
    float achromatic = AW * pow(ja / 100.0, 1.0 / (SURROUND_C * Z));
    vec3 c = toCompressed(vec3(achromatic + 0.305, opponent));
    vec3 cone = vec3(inverseResponse(c.x), inverseResponse(c.y), inverseResponse(c.z));
    return fromCat16(cone / ADAPTATION) / 100.0;
}

bool finite3(vec3 v) {
    return !any(isnan(v)) && !any(isinf(v));
}

void main() {
    ivec2 id = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(id, dimensions))) return;
    vec2 disk = vec2(
        dimensions.x == 1 ? 0.0 : 2.0 * float(id.x) / float(dimensions.x - 1) - 1.0,
        dimensions.y == 1 ? 0.0 : 1.0 - 2.0 * float(id.y) / float(dimensions.y - 1));
    float radius = length(disk);
    if (isnan(j_value) || isinf(j_value) || j_value < 0.0 || radius >= 1.0) {
        imageStore(output_pixels, id, vec4(0));
        return;
    }
    vec3 xyz = decodeJhk(j_value, disk, radius);
    float peak;
    vec3 rgb = cubeRGB(xyz, peak);
    vec3 magnitude = abs(rgb);
    float tolerance = CUBE_RELATIVE_EPSILON * max(1.0, max(magnitude.x, max(magnitude.y, magnitude.z)));
    bool valid = finite3(rgb) && !any(lessThan(rgb, vec3(-tolerance)))
        && !any(greaterThan(rgb, vec3(peak + tolerance)));
    vec3 scene = toAcescg(xyz);
    imageStore(output_pixels, id, valid && finite3(scene) ? vec4(scene, 1.0) : vec4(0));
}
'''
