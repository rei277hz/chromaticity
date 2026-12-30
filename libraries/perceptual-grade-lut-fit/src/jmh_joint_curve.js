// Browser version of jmh_joint.py. All physical coordinates and slopes use J.
function jointTools(data, grade, key) {
  const look = data.settings[grade];
  const {a, q, pin, family} = data.models[key].info;
  const secant = family === 'secant';
  const [y, Y, peak] = data.layout;
  const {fl, gamma, white_response: white, scene_white_nits: ref} = data.calibration;
  function neutral(n) {
    const p = (fl * n / ref) ** .42 / 27.13;
    return 100 * ((p <= 1 ? p / (1 + p) : .25 * (1 + p)) / white) ** gamma;
  }
  function nits(j) {
    const r = white * (j / 100) ** (1 / gamma);
    return ref * (27.13 * (r <= .5 ? r / (1 - r) : 4 * r - 1)) ** (1 / .42) / fl;
  }
  const m = neutral(nits(Y) * 2 ** look.input_midtones_ev);
  const top = neutral(nits(peak) * 2 ** look.input_highlights_ev);
  const lowN = nits(y), rWhite = (100 - Y) / (100 - m), rPeak = (peak - 100) / (top - 100);
  const u0 = y / m, v = (Y - y) / y;
  const p = u => 1 + u * (2 * v - (v + 1) * u);
  const g = u => secant ? u / (1 - u) : u;
  const uAt = E => neutral(lowN * 2 ** E) / m;
  const uMin = neutral(.00125) / m, uMax = Math.min(neutral(50), m - .1) / m;
  const d0 = 3 / p(u0), f0 = Math.asinh(d0 - q * g(u0)), z0 = (u0 + a) * d0;
  const bright = f => (Math.asinh(f) - f0) / Math.LN2, toe = z => Math.log2(z / z0);

  function harmonic(u) {
    const width = m * (1 - u), right = 100 - m;
    return 3 * (width + right) / ((width + 2 * right) * width / (Y - y) + (2 * width + right) / rWhite);
  }
  // Swap the inner endpoints to invert the fractional-linear transition.
  function middle(u, value, inverse) {
    if (!pin) return value;
    const shift = Math.log2(harmonic(u) / harmonic(u0));
    const [left, right] = inverse ? [-shift, 0] : [0, -shift];
    if (value >= -1 + left && value <= 2 + left) return value - left + right;
    const edge = value < -1 + left ? -1 : 2, end = edge < 0 ? -3 : 3;
    const t = value - edge - left;
    return edge + right + t / (1 + t * (1 / (end - edge - right) - 1 / (end - edge - left)));
  }
  function encode(E, c, n) {
    const u = uAt(E), d = 3 * 2 ** c / p(u);
    return [bright(d - q * g(u)), toe((u + a) * d), middle(u, n, true)];
  }
  function physical(u, d, M) {
    const c = Math.log2(d * p(u) / 3);
    if (!(u >= uMin - 1e-12 && u <= uMax + 1e-12 && Math.abs(c) <= 3 + 1e-10 && Math.abs(M) <= 3)) return null;
    return [Math.log2(nits(u * m) / lowN), c, middle(u, M, false)];
  }
  function decode(B, T, M) {
    const f = Math.sinh(f0 + B * Math.LN2), z = z0 * 2 ** T;
    if (q === 0) return physical(z / f - a, f, M);
    const A = secant ? q - f : q, C = f * a - z;
    const b = f + A * a + (secant ? z : 0);
    const root = Math.sqrt(b * b - 4 * A * C);
    const u = b >= 0 ? -2 * C / (b + root) : (root - b) / (2 * A);
    return physical(u, z / (u + a), M);
  }

  // The only possible intervening violation is a maximum of c at fixed z,
  // or at fixed F for q=0. Test it before accepting any single-slider drag.
  const pPeak = v / (v + 1);
  const zPeak = 2 * v * a > 1 ? Math.sqrt(a * a + (2 * v * a - 1) / (v + 1)) - a : 0;
  function allowed(before, after, index) {
    const end = decode(...after);
    if (!end) return false;
    const peak = index === 0 ? zPeak : index === 1 && q === 0 ? pPeak : 0;
    if (!peak) return true;
    const u = uAt(decode(...before)[0]), next = uAt(end[0]);
    if ((u - peak) * (next - peak) >= 0) return true;
    const d = index === 0 ? z0 * 2 ** before[1] / (peak + a) : Math.sinh(f0 + before[0] * Math.LN2);
    return d * p(peak) <= 24 + 1e-10;
  }
  function matched(start, control, step) {
    const [B, T, M] = start, lift = control === 'brightness';
    const u = uAt(decode(...start)[0]) * 2 ** (lift ? -step : step);
    const d = lift ? z0 * 2 ** T / (u + a) : Math.sinh(f0 + B * Math.LN2) + q * g(u);
    if (!physical(u, d, M)) return null;
    const next = lift ? [bright(d - q * g(u)), T, M] : [B, toe((u + a) * d), M];
    return allowed(start, next, lift ? 0 : 1) ? next : null;
  }
  function bounds(B, T) {
    const f = Math.sinh(f0 + B * Math.LN2), z = z0 * 2 ** T;
    const e = [uMin, uMax, Math.max(uMin, Math.min(zPeak, uMax))];
    const ratio = e.map(u => (u + a) / p(u));
    const b = u => bright(z / (u + a) - q * g(u));
    const t = u => (u + a) * (f + q * g(u));
    return [[b(uMax), b(uMin)],
            [toe(Math.max(t(uMin), .375 * Math.min(...ratio))), toe(Math.min(t(uMax), 24 * Math.max(...ratio)))],
            [-3, 3]];
  }
  function curve(E, c, n) {
    const u = uAt(E), x = m * u;
    const inputs = [0, x, m, 100, top], outputs = [0, y, Y, 100, peak];
    const rates = [y / x, (Y - y) / (m - x), rWhite, rPeak];
    const slopes = [y / x, 3 * 2 ** c * (Y - y) / (m * p(u)), harmonic(u) * 2 ** n,
                    Math.sqrt(rWhite * rPeak) * 2 ** look.white_contrast, rPeak];
    return ev => {
      const j = neutral(ref * 2 ** ev);
      if (j >= top) return [Math.log2(nits(peak + (j - top) * rPeak) / ref), rPeak];
      const i = j < x ? 0 : j < m ? 1 : j < 100 ? 2 : 3;
      const t = (j - inputs[i]) / (inputs[i + 1] - inputs[i]), s = 1 - t;
      const l = slopes[i], r = slopes[i + 1], k = rates[i];
      const den = k * (s * s + t * t) + (l + r) * s * t;
      const z = (k * t * t + l * s * t) / den;
      return [Math.log2(nits(outputs[i] + z * (outputs[i + 1] - outputs[i])) / ref),
              (k / den) ** 2 * (l * s * s + 2 * k * s * t + r * t * t)];
    };
  }
  return {encode, decode, matched, bounds, allowed, curve, lowEV: Math.log2(lowN / ref),
          midEV: Math.log2(nits(m) / ref)};
}
