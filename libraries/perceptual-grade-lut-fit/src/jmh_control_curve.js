// Browser counterpart of jmh_controls.py for the labeled Tone explorer.
function toneTools(data, grade, key) {
  const look = data.settings[grade];
  const [low, mid, peak] = data.layout;
  const {fl, gamma, white_response: white, scene_white_nits: ref} = data.calibration;
  const [kind, axis, strength] = key.split('-');
  const tangent = axis === 'tangent';
  const k = Number(strength);

  function neutral(n) {
    const p = (fl * n / ref) ** .42 / 27.13;
    const response = p <= 1 ? p / (1 + p) : .25 * (1 + p);
    return 100 * (response / white) ** gamma;
  }
  function nits(j) {
    const response = white * (j / 100) ** (1 / gamma);
    const p = response <= .5 ? response / (1 - response) : 4 * response - 1;
    return ref * (27.13 * p) ** (1 / .42) / fl;
  }
  const lowN = nits(low);
  const X = neutral(nits(mid) * 2 ** look.input_midtones_ev);
  const top = neutral(nits(peak) * 2 ** look.input_highlights_ev);
  const L = Math.log2(lowN / .00125);
  const H = Math.log2(Math.min(50, nits(X - .1)) / lowN);
  const depth = E => E === 0 ? 0 : Math.log2(neutral(lowN * 2 ** E) / low);
  const rWhite = (100 - mid) / (100 - X);
  const rPeak = (peak - 100) / (top - 100);
  const whiteSlope = Math.sqrt(rWhite * rPeak) * 2 ** look.white_contrast;

  function harmonic(a, b, left, right) {
    return 3 * (a + b) / ((a + 2 * b) / left + (2 * a + b) / right);
  }
  function segment(x) {
    const width = X - x;
    const r = (mid - low) / width;
    const h = harmonic(x, width, low / x, r);
    const end = harmonic(width, 100 - X, r, rWhite) * 2 ** look.midtone_contrast;
    return {r, h, end};
  }

  // The positive root for w = (p - x) / (X - p) gives the input p
  // producing the requested output q. The reference follows Midtones.
  const q = kind === 'crossing' ? neutral(ref * 2 ** (-Number(axis))) : low;
  const odds = (q - low) / (mid - q);
  function crossing(x, c) {
    const {r, h, end} = segment(x);
    const d = h * 2 ** c - odds * end;
    const root = Math.hypot(d, 2 * r * Math.sqrt(odds));
    const w = d >= 0 ? 2 * odds * r / (root + d) : (root - d) / (2 * r);
    return nits(x + (X - x) * w / (1 + w));
  }
  const reference = kind === 'crossing' ? crossing(low, 0) : segment(low).h;
  function level(t, c) {
    const x = low * 2 ** t;
    return kind === 'crossing' ? Math.log2(reference / crossing(x, c))
                              : c + Math.log2(segment(x).h / reference);
  }
  function bounds(b, t) {
    if (kind === 'current') return [[-3, 3], [-L, H]];
    if (kind === 'fixed') return [[-1, 1], [-1, 1]];
    if (kind === 'linear') {
      return tangent
        ? [[-3 - k * t, 3 - k * t], [Math.max(-L, (-3 - b) / k), Math.min(H, (3 - b) / k)]]
        : [[t - k * H, t + k * L], [Math.max(-3, b - k * L), Math.min(3, b + k * H)]];
    }
    // For the nonlinear maps this is the outer Toe interval. A movement
    // may require Brightness to exceed the tangent limits at the new Toe.
    return [[level(t, -3), level(t, 3)], [depth(-L), depth(H)]];
  }
  function checked(value, lo, hi) {
    if (!Number.isFinite(value) || value < lo - 1e-12 || value > hi + 1e-12) return NaN;
    return Math.min(hi, Math.max(lo, value));
  }
  function encode(E, c) {
    E = checked(E, -L, H);
    c = checked(c, -3, 3);
    if (!Number.isFinite(E) || !Number.isFinite(c)) return null;
    if (kind === 'current') return [c, E];
    if (kind === 'linear') return [c - k * E, tangent ? E : c];
    if (kind === 'fixed') {
      const u = E === -L ? -1 : E === H ? 1 : (L + H) * E / (2 * L * H + (H - L) * E);
      const v = c / 3, t = tangent ? u : v, s = Math.tanh(k * t);
      return [tangent ? (v - s) / (1 - s * v) : (s - u) / (1 - s * u), t];
    }
    const t = depth(E);
    return [level(t, c), t];
  }
  function decode(b, t) {
    if (!Number.isFinite(b) || !Number.isFinite(t)) return null;
    const [[bmin, bmax], [tmin, tmax]] = bounds(b, t);
    b = checked(b, bmin, bmax);
    t = checked(t, tmin, tmax);
    if (!Number.isFinite(b) || !Number.isFinite(t)) return null;
    let E, c;
    if (kind === 'current') {
      E = t;
      c = b;
    } else if (kind === 'linear') {
      E = tangent ? t : (t - b) / k;
      c = tangent ? b + k * t : t;
    } else if (kind === 'fixed') {
      const s = Math.tanh(k * t);
      const u = tangent ? t : (s - b) / (1 - s * b);
      E = u === -1 ? -L : u === 1 ? H : 2 * L * H * u / (L + H - (H - L) * u);
      c = 3 * (tangent ? (b + s) / (1 + b * s) : t);
    } else {
      const x = low * 2 ** t;
      E = Math.log2(nits(x) / lowN);
      if (kind === 'slopes') c = b - level(t, 0);
      else if (b === 0 && t === 0) c = 0;
      else if (b === bmin || b === bmax) c = b === bmin ? -3 : 3;
      else {
        const {r, h, end} = segment(x);
        const p = neutral(reference * 2 ** (-b));
        const w = (p - x) / (X - p);
        c = Math.log2((odds * (r / w + end) - r * w) / h);
      }
    }
    E = checked(E, -L, H);
    c = checked(c, -3, 3);
    return Number.isFinite(E) && Number.isFinite(c) ? [E, c] : null;
  }

  // Return neutral-equivalent EV and the analytical slope in native J.
  function curve(E, c) {
    const x = neutral(lowN * 2 ** E);
    const {r, h, end} = segment(x);
    const source = [0, x, X, 100, top];
    const target = [0, low, mid, 100, peak];
    const rates = [low / x, r, rWhite, rPeak];
    const slopes = [low / x, h * 2 ** c, end, whiteSlope, rPeak];
    return ev => {
      const input = neutral(ref * 2 ** ev);
      if (input >= top) return [Math.log2(nits(peak + rPeak * (input - top)) / ref), rPeak];
      const i = input < x ? 0 : input < X ? 1 : input < 100 ? 2 : 3;
      const v = (input - source[i]) / (source[i + 1] - source[i]), u = 1 - v;
      const a = slopes[i], b = slopes[i + 1], rate = rates[i];
      const denom = rate * (u * u + v * v) + (a + b) * u * v;
      const z = (rate * v * v + a * u * v) / denom;
      const output = target[i] + z * (target[i + 1] - target[i]);
      const slope = (rate / denom) ** 2 * (a * u * u + 2 * rate * u * v + b * v * v);
      return [Math.log2(nits(output) / ref), slope];
    };
  }
  return {decode, encode, bounds, curve};
}
