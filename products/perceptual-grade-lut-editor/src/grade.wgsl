// LUT Editor forward transform and modCAM16-UCS used by the fit scorer.
// Buck supplies the shared LUT Editor viewing constants above this source.
fn row(base: u32, p: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(
    candidates[base] * p.x + candidates[base + 1u] * p.y + candidates[base + 2u] * p.z,
    candidates[base + 3u] * p.x + candidates[base + 4u] * p.y + candidates[base + 5u] * p.z,
    candidates[base + 6u] * p.x + candidates[base + 7u] * p.y + candidates[base + 8u] * p.z);
}
fn response(x: f32, extended: bool) -> f32 {
  let p = pow(abs(FL * x), 0.42);
  if (extended && p > 27.13) { return sign(x) * 100.0 * (1.0 + p / 27.13); }
  return sign(x) * 400.0 * p / (27.13 + p);
}
fn response3(c: vec3<f32>, extended: bool) -> vec3<f32> {
  return vec3<f32>(response(c.x, extended), response(c.y, extended), response(c.z, extended));
}
fn normalizedCones(x: vec3<f32>) -> vec3<f32> {
  let d = x - x.y * WHITE;
  let r = CAT * d;
  let w = CAT * WHITE;
  return vec3<f32>(x.y) + r / w;
}
fn eccentricity(a: f32, b: f32) -> f32 {
  let radius = length(vec2<f32>(a, b));
  if (radius == 0.0) { return 1.0; }
  let c = a / radius; let s = b / radius;
  let c2 = c*c - s*s; let s2 = 2.0*c*s;
  let c3 = c2*c - s2*s; let s3 = s2*c + c2*s;
  let c4 = c2*c2 - s2*s2; let s4 = 2.0*c2*s2;
  return 1.0 - .0582*c - .0258*c2 - .1347*c3 + .0289*c4
    - .1475*s - .0308*s2 + .0385*s3 + .0096*s4;
}
fn chart(x: vec3<f32>) -> vec3<f32> {
  let aw = 3.05 * WHITE_RESPONSE;
  let ach = (2.0*x.x + x.y + .05*x.z) / aw;
  let a = (x.x - x.y) + (x.z - x.y) / 11.0;
  let b = ((x.x - x.z) + (x.y - x.z)) / 9.0;
  let k = 1204.0 / aw * eccentricity(a, b);
  return vec3<f32>(100.0 * pow(abs(ach), GAMMA) * sign(ach), a*k, b*k);
}
fn chartToCones(v: vec3<f32>) -> vec3<f32> {
  let white_response = WHITE_RESPONSE;
  let neutral = white_response * pow(abs(v.x) / 100.0, 1.0 / GAMMA) * sign(v.x);
  let opponent = 3.05 * white_response / (1204.0 * eccentricity(v.y, v.z) * 1403.0);
  let q = vec3<f32>(451.0*v.y + 288.0*v.z, -891.0*v.y - 261.0*v.z, -220.0*v.y - 6300.0*v.z);
  let signed_value = vec3<f32>(neutral) + opponent * q;
  let u = abs(signed_value);
  let value = select(27.13*u/(vec3<f32>(400.0)-u), 27.13*(u/100.0-vec3<f32>(1.0)), u > vec3<f32>(200.0));
  return sign(signed_value) * pow(value, vec3<f32>(1.0 / 0.42)) / FL;
}
fn brightness(p: vec3<f32>) -> f32 { return sqrt(p.x*p.x + HK * length(p.yz)); }
fn harmonic(a: f32, b: f32) -> f32 { return 2.0*a*b / (a+b); }
fn rayGain(j: f32, chroma: f32, h: f32) -> f32 {
  if (h == 0.0) { return 1.0; }
  let axis = HK * chroma;
  return 2.0 * h * h / (length(vec2<f32>(axis, 2.0*j*h)) + axis);
}
fn preserve(p: vec3<f32>, ab: vec2<f32>) -> vec3<f32> {
  let old = length(p.yz); let next = length(ab);
  let gain = select(rayGain(p.x, next, brightness(p)), 1.0, old == next);
  return vec3<f32>(p.x, ab) * gain;
}
fn rational(t: f32, rate: f32, left: f32, right: f32) -> vec2<f32> {
  let cross = t * (1.0-t);
  let denominator = rate + (left + right - 2.0*rate)*cross;
  let value = (rate*t*t + left*cross) / denominator;
  let derivative = rate * (right*t*t + 2.0*rate*cross + left*(1.0-t)*(1.0-t)) / (denominator*denominator);
  return vec2<f32>(value, derivative);
}
fn log1p(x: f32) -> f32 {
  let y = 1.0 + x;
  if (y == 1.0) { return x; }
  return log(y) * (x / (y - 1.0));
}
fn tone(p: vec3<f32>, base: u32) -> vec3<f32> {
  let h = brightness(p); if (h == 0.0) { return p; }
  var i = 3u;
  for (var k = 0u; k < 4u; k++) {
    if (h < candidates[base+32u+k+1u]) { i = k; break; }
  }
  let source = candidates[base+32u+i];
  let width = candidates[base+33u+i]-source;
  let t = clamp((h-source)/width, 0.0, 1.0);
  let rate = candidates[base+37u+i];
  let curve = rational(t, rate, candidates[base+41u+i], candidates[base+42u+i]);
  var y = candidates[base+27u+i] + (candidates[base+28u+i]-candidates[base+27u+i])*curve.x;
  var derivative = rate*curve.y;
  if (h > candidates[base+36u]) {
    y = candidates[base+31u] + candidates[base+40u]*(h-candidates[base+36u]);
    derivative = candidates[base+40u];
  }
  let q = p * rayGain(p.x, length(p.yz), y);
  let follow = candidates[base + 46u];
  if (follow != 0.0) {
    let elasticity = h * derivative / y;
    let e = elasticity * elasticity;
    return preserve(q, q.yz * exp2(follow * (e-1.0)/(e+1.0)));
  }
  return q;
}
fn warp(p: vec3<f32>, base: u32) -> vec3<f32> {
  let chroma = length(p.yz); if (chroma == 0.0) { return p; }
  let hue = degrees(atan2(p.z, p.y));
  let sector = (hue - 30.0 - floor((hue - 30.0)/360.0)*360.0) / 60.0;
  let i = min(u32(floor(sector)), 5u); let k = (i + 1u) % 6u; let t = sector - f32(i);
  let li = base + 75u + i*5u; let ri = base + 75u + k*5u;
  let left_gain = candidates[base+69u+i]; let right_gain = candidates[base+69u+k];
  let midpoint = candidates[li+3u];
  let midpoint_gain = sqrt(left_gain*right_gain)*exp2(midpoint);
  var density: f32;
  if (t < 0.5) {
    density = mix(left_gain, midpoint_gain, 2.0*t);
  } else {
    density = mix(midpoint_gain, right_gain, 2.0*t-1.0);
  }
  let split = .5 + .005*candidates[li+4u];
  let gap = candidates[base+57u+i];
  let first = 2.0*gap/60.0*split; let last = 2.0*gap/60.0*(1.0-split);
  let middle = harmonic(first, last);
  var angleT: f32;
  if (t < 0.5) {
    angleT = split * rational(t*2.0, first, candidates[base+63u+i], middle).x;
  } else {
    angleT = split + (1.0-split) * rational(2.0*t-1.0, last, middle, candidates[base+63u+k]).x;
  }
  let angle = radians(candidates[li+2u] + gap*angleT - 60.0*t);
  let rotated = vec2<f32>(p.y*cos(angle)-p.z*sin(angle), p.y*sin(angle)+p.z*cos(angle));
  return preserve(p, rotated*density);
}
fn warpExposure(p: vec3<f32>, base: u32) -> vec3<f32> {
  let chroma = length(p.yz); if (chroma == 0.0) { return p; }
  let hue = degrees(atan2(p.z, p.y));
  let sector = (hue - 30.0 - floor((hue - 30.0)/360.0)*360.0) / 60.0;
  let i = min(u32(floor(sector)), 5u); let k = (i + 1u) % 6u; let t = sector - f32(i);
  let li = base + 75u + i*5u; let ri = base + 75u + k*5u;
  let exposure = mix(candidates[li], candidates[ri], t);
  let protection = chroma / length(vec2<f32>(chroma, candidates[base+105u]*p.x));
  return p * exp2(protection*protection*exposure);
}
fn ucs(x: vec3<f32>) -> vec3<f32> {
  let c = chart(response3(normalizedCones(x), false));
  let radius = length(c.yz);
  let gain = select((2.4/.098)*log1p(.098*radius)/radius, 2.4, radius == 0.0);
  return vec3<f32>(1.7*c.x/(1.0+.007*abs(c.x)), c.y*gain, c.z*gain);
}
fn blackWeight(t: f32, b: f32) -> f32 {
  if (t < 0.0) {
    return (1.0+t)*(1.0+t)*(1.0-(4.0-b)*t);
  }
  return (1.0-t)*(1.0-t)/(1.0-b*t);
}
fn opponentScale(ab: vec2<f32>, inverseScale: bool) -> vec2<f32> {
  let aw = 3.05 * WHITE_RESPONSE;
  let e0 = 1.0 - .0582 - .0258 - .1347 + .0289;
  let ep0 = -.1475 - 2.0*.0308 + 3.0*.0385 + 4.0*.0096;
  let f0 = 1204.0/aw*e0;
  let cross0 = 1204.0/aw*ep0;
  let radius = length(ab);
  if (radius == 0.0) {
    if (inverseScale) {
      return vec2<f32>(ab.x/f0-cross0*ab.y/(f0*f0), ab.y/f0);
    }
    return vec2<f32>(f0*ab.x+cross0*ab.y, f0*ab.y);
  }
  let factor = 1204.0/aw*eccentricity(ab.x/radius, ab.y/radius);
  return select(ab*factor, ab/factor, inverseScale);
}
fn finite3(v: vec3<f32>) -> bool { return all(abs(v) <= vec3<f32>(3.402823466e38)); }
fn saturation(point: vec3<f32>, base: u32) -> vec3<f32> {
  let contrast = candidates[base+127u];
  let pivot = candidates[base+128u];
  let stops = candidates[base+136u];
  let old_chroma = length(point.yz);
  if (old_chroma == 0.0) { return point; }
  let radius = abs(point.x)*pivot;
  let ratio = min(old_chroma, radius)/max(old_chroma, radius);
  let blend = contrast*(1.0-ratio)+ratio;
  let gain = select(blend, 1.0/blend, old_chroma < radius)*exp2(stops);
  return vec3<f32>(point.x, point.yz*gain);
}
fn compression(point: vec3<f32>, base: u32) -> vec3<f32> {
  let strength = candidates[base+129u];
  let knee = candidates[base+130u];
  let slope = candidates[base+131u];
  let old_chroma = length(point.yz);
  if (old_chroma == 0.0) { return point; }
  let h = abs(point.x);
  let chroma = old_chroma;
  if (chroma <= knee*h || strength == 0.0) { return point; }
  let s = candidates[base+137u];
  var axis = 0.0;
  var start = 0.0;
  if (h > 0.0) {
    axis = select(h, 2.0*s-s*s/h, h < s);
    let offset = axis - slope*chroma;
    let rate = slope*knee;
    let k = 1.0-rate;
    var join = offset/k;
    if (offset < k*s) {
      let b = 2.0 - offset/s;
      join = (2.0*s/b)/(1.0 + sqrt(max(1.0-4.0*rate/(b*b), 0.0)));
    }
    start = min(knee*join, chroma);
  }
  let excess = chroma-start;
  let weight = strength*sqrt(excess/100.0);
  let ratio = 1.0/((1.0+weight)*(1.0+weight));
  let removed = excess*(1.0-ratio);
  let shifted = axis-slope*removed;
  let magnitude = select(shifted, s*s/(2.0*s-shifted), shifted < s);
  let j = select(magnitude*sign(point.x), point.x, h == 0.0 || slope == 0.0);
  let chroma_gain = ratio+(1.0-ratio)*start/chroma;
  return vec3<f32>(j, point.yz*chroma_gain);
}
fn apply(scene: vec3<f32>, base: u32) -> vec3<f32> {
  if (!finite3(scene)) { return scene; }
  let linear = row(base, scene);
  if (!finite3(linear)) { return linear; }
  let points = chart(response3(normalizedCones(linear), true));
  let toned = tone(warp(points, base), base);
  let t = clamp(toned.x / candidates[base+106u], -1.0, 1.0);
  let j = toned.x + candidates[base+108u] * blackWeight(t, candidates[base+107u]);
  var ab = toned.yz;
  let x = abs(j);
  var response_ab = opponentScale(ab, true);
  var shift = vec2<f32>(0.0);
  var previous = vec2<f32>(0.0);
  for (var i = 0u; i < 5u; i++) {
    let lo = candidates[base+109u+i]; let hi = candidates[base+110u+i];
    let u = (x-lo)/(hi-lo);
    var mix_value = clamp(u, 0.0, 1.0);
    if (i == 0u) { mix_value = mix_value*mix_value*(3.0-2.0*mix_value); }
    if (i == 4u) { mix_value = max(u, 0.0); }
    let value = vec2<f32>(candidates[base+117u+i*2u], candidates[base+118u+i*2u]);
    shift += mix_value*(value-previous);
    previous = value;
  }
  response_ab = opponentScale(response_ab+shift, false);
  let saturated = saturation(vec3<f32>(j, response_ab), base);
  let compressed = compression(saturated, base);
  let point = warpExposure(compressed, base);
  return row(base+9u, chartToCones(point));
}
