"""Inverse PG 0.1.1 Grade in the canonical ACEScg cube basis."""

INVERSE_SOURCE = r"""
vec4 parameter_at(int slot) {
    return texelFetch(grade_parameters, ivec2(slot, grade_index), 0);
}

float peak_component(vec3 value) {
    vec3 a = abs(value);
    return max(a.x, max(a.y, a.z));
}

vec3 inverse_linear(vec3 cones) {
    int base = textureSize(grade_parameters, 0).x - 3;
    vec3 red = parameter_at(base).xyz;
    vec3 neutral = parameter_at(base + 1).xyz;
    vec3 blue = parameter_at(base + 2).xyz;
    return red * (cones.x - cones.y) + blue * (cones.z - cones.y) + neutral * cones.y;
}

vec3 stack_inverse(vec3 target, out float residual) {
    vec3 cones = target_cones(target);
    vec3 chart = encode_open_cones(cones);
    chart = undo_expose(chart);
    chart = undo_saturate(chart);
    chart = undo_toning(chart);
    chart = undo_black(chart);
    chart = undo_regional(chart);
    chart = undo_tone(chart);
    chart = undo_warp6(chart);
    vec3 candidate = inverse_linear(decode_cones(chart));
    float tolerance = max(3e-5, 1e-4*peak_component(target));
    vec3 error = grade_value(candidate) - target;
    residual = any(isnan(error)) || any(isinf(error))
        ? uintBitsToFloat(0x7f800000u) : peak_component(error) / tolerance;
    return candidate;
}
"""
