"""Inverse six-stage Grade in the canonical ACEScg cube basis."""

INVERSE_SOURCE = r"""
vec4 parameter_at(int slot) {
    return texelFetch(grade_parameters, ivec2(slot, grade_index), 0);
}

float peak_component(vec3 value) {
    vec3 a = abs(value);
    return max(a.x, max(a.y, a.z));
}

mat2 warp_matrix(int sector) {
    vec4 p = parameter_at(warp_base + 2 * sector);
    float phi = radians(30.0 + 60.0 * float(sector));
    float radial = phi + radians(p.z);
    float tangent = phi + radians(parameter_at(warp_base + 2 * sector + 1).x);
    mat2 basis = mat2(cos(phi), sin(phi), -sin(phi), cos(phi));
    mat2 destination = mat2((1.0 + .01*p.y) * vec2(cos(radial), sin(radial)),
                            (1.0 + .01*p.w) * vec2(-sin(tangent), cos(tangent)));
    return destination * transpose(basis);
}

vec3 inverse_warp(vec3 chart) {
    if (all(equal(chart.yz, vec2(0.0)))) return chart;
    float hue = degrees(atan(chart.z, chart.y));
    float wanted = mod(hue - 30.0 - parameter_at(warp_base).z, 360.0);
    int sector = 0;
    float gap = 0.0;
    vec4 a, b;
    for (int i = 0; i < 6; ++i) {
        sector = i;
        a = parameter_at(warp_base + 2*i);
        b = parameter_at(warp_base + 2*((i+1)%6));
        gap = mod(60.0 + b.z - a.z, 360.0);
        if (wanted < gap || i == 5) break;
        wanted -= gap;
    }
    mat2 left = warp_matrix(sector);
    mat2 delta = warp_matrix((sector + 1) % 6) - left;
    float origin = 30.0 + 60.0 * float(sector);
    float lo = 0.0, hi = 1.0;
    for (int i = 0; i < 25; ++i) {
        float mid = (lo + hi) * .5;
        float angle = radians(origin + 60.0*mid);
        vec2 ray = (left + mid*delta) * vec2(cos(angle), sin(angle));
        float relative = degrees(atan(ray.y, ray.x)) - (origin + a.z);
        relative = mod(relative - .5*gap + 180.0, 360.0) + .5*gap - 180.0;
        if (relative < wanted) lo = mid; else hi = mid;
    }
    float fraction = .5 * (lo + hi);
    chart.yz = inverse(left + fraction*delta) * chart.yz;
    // Undoing the matrix recovers source saturation up to a common gain.
    return chart * exp2(-warp_exposure_weight(chart) * mix(a.x, b.x, fraction));
}

vec3 inverse_tone(vec3 chart) {
    if (parameter_at(grade_flags).x == 0.0) return chart;
    float chroma = length(chart.yz);
    float height = length(vec2(chart.x, sqrt(66.0 * chroma)));
    if (height == 0.0) return chart;
    float lo = 0.0, hi = height;
    for (int j = 0; j < 32 && tone_height(hi) < height; ++j) hi *= 2.0;
    for (int j = 0; j < 26; ++j) {
        float mid = .5*(lo + hi);
        if (tone_height(mid) < height) lo = mid; else hi = mid;
    }
    float ratio = (.5*(lo + hi)) / height;
    float c = (66.0*chroma / height) / height;
    float denom = length(vec2(c, 2.0*(chart.x/height)*ratio)) + c;
    return chart * (2.0*ratio*ratio / denom);
}

vec3 inverse_adaptance(vec3 chart) {
    vec2 controls = parameter_at(adaptance_scalars).xy;
    if (controls.y == 0.0) return chart;
    float height = abs(chart.x);
    vec2 target = adaptance_target(height).xy;
    if (all(equal(target, vec2(0.0)))) return chart;
    if (all(equal(chart.yz, target))) return vec3(chart.x, 0.0, 0.0);
    if (all(equal(chart.yz, vec2(0.0)))) return vec3(chart.x, -target);
    float reach = controls.x * height;
    float scale = max(reach, max(max(abs(chart.y), abs(chart.z)), max(abs(target.x), abs(target.y))));
    vec2 tint = target / scale;
    vec2 opponent = chart.yz / scale;
    float tint_squared = dot(tint, tint);
    float r = reach / scale;
    float base = r*r + tint_squared;
    float numerator = base + .25*tint_squared;
    float lo = 0.0, hi = 1.25;
    for (int j = 0; j < 32; ++j) {
        float m = .5*(lo + hi);
        vec2 midpoint = opponent + (.5 - m)*tint;
        if (m*(base + dot(midpoint, midpoint)) < numerator) lo = m; else hi = m;
    }
    vec2 midpoint = opponent + (.5 - .5*(lo + hi))*tint;
    chart.yz -= (numerator / (base + dot(midpoint, midpoint)))*target;
    return chart;
}

vec3 inverse_appearance(vec3 chart) {
    float chroma = length(chart.yz);
    if (parameter_at(appearance_tone).w == 0.0 || chroma == 0.0) return chart;
    // The total radial gain is bounded below by .1*.1*2^-4.
    float lo = 0.0, hi = chroma * 1600.0;
    for (int j = 0; j < 32; ++j) {
        float mid = .5*(lo + hi);
        float mapped = stage_appearance6(vec3(chart.x, mid, 0.0)).y;
        if (mapped < chroma) lo = mid; else hi = mid;
    }
    chart.yz *= (.5*(lo + hi)) / chroma;
    return chart;
}

vec3 inverse_export(vec3 chart) {
    vec4 controls = parameter_at(output_scalars);
    float h = abs(chart.x), chroma = length(chart.yz);
    if (parameter_at(output_flags).x != 0.0 && chroma > h * controls.z) {
        float excess = chroma - h*controls.z;
        float width = h*(controls.w - controls.z);
        // Beyond the asymptote, retain the closest finite candidate and
        // expose its reconstruction residual with the inverse receipt.
        if (excess < width && width > 0.0) {
            float source = h*controls.z + width*(excess/(width-excess));
            chart.yz *= source/chroma;
            chroma = source;
        }
    }
    if (controls.x == 0.0 || h == 0.0 || chroma == 0.0) return chart;
    float lo = h, hi = h * pow(10.0, controls.x);
    for (int j = 0; j < 25; ++j) {
        float mid = .5*(lo + hi);
        float ratio = mid*controls.y/chroma;
        float mapped = mid * pow(10.0, -controls.x/(1.0 + ratio*ratio));
        if (mapped < h) lo = mid; else hi = mid;
    }
    chart.x = sign(chart.x)*(.5*(lo + hi));
    return chart;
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
    vec3 chart = open_chart(inverse_export(encode_cones(cones)));
    chart = inverse_appearance(chart);
    chart = inverse_adaptance(chart);
    chart = inverse_warp(inverse_tone(chart));
    chart = close_chart(chart);
    vec3 candidate = inverse_linear(decode_cones(chart));
    vec3 prior = inverse_linear(cones);
    float tolerance = max(3e-5, 1e-4*peak_component(target));
    float error = peak_component(grade_value(candidate) - target);
    if (any(isnan(candidate)) || any(isinf(candidate)) || isnan(error) || isinf(error)
            || error > tolerance) {
        float prior_error = peak_component(grade_value(prior) - target);
        if (isnan(error) || isinf(error) || prior_error < error) {
            candidate = prior;
            error = prior_error;
        }
    }
    residual = error/tolerance;
    return candidate;
}
"""
