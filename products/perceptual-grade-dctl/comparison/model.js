// Work in the physical chart. The displayed J is signed, and steering uses |J|.
const Model = (() => {
  const H = spec.white;
  const base = Object.fromEntries(Object.entries(spec.sliders).map(([key, ui]) => [key, ui.default]));

  function preset(name) {
    const slope = {...base}, focus = {...base}, direct = {...base};
    if (name === "matched") {
      slope.chromaCompressionStrength = focus.chromaCompressionStrength = direct.chromaCompressionStrength = 2;
      slope.compressionSlope = .4;
    } else if (name === "kodak") {
      // Only the rounded Output controls from the three 64-start AP1 fits.
      Object.assign(slope, {saturationKnee: 0.04, chromaCompressionStrength: 1.32, compressionSlope: 0.47,
        shadowSlopeTransition: 46, highlightSlopeTransition: 935});
      Object.assign(focus, {saturationKnee: 0.04, chromaCompressionStrength: 1.33, maximumSlope: 0.73,
        shadowSlopeTransition: 48, highlightSlopeTransition: 935, focusDistance: 1.82,
        focusJ30: -100, focusJ90: -57, focusJ150: -77, focusJ210: -100, focusJ270: -35, focusJ330: -81});
      Object.assign(direct, {saturationKnee: 0.03, chromaCompressionStrength: 1.31, maximumSlope: 0.69,
        shadowSlopeTransition: 47, highlightSlopeTransition: 935, focusDistance: 1.19,
        directJ30: 0, directJ90: 28, directJ150: 12, directJ210: 0, directJ270: 20, directJ330: 13});
    }
    return {slope, focus, direct, gamut: spec.gamut, linked: name !== "kodak"};
  }

  function handleAt(hue, settings, prefix) {
    const sector = (((hue % 360) + 360) % 360 - 30) / 60;
    const index = Math.floor(sector), t = sector - index;
    const value = n => settings[prefix + spec.anchors[(n + 6) % 6]];
    return value(index) + t * t * (3 - 2 * t) * (value(index + 1) - value(index));
  }

  function directPoint(hue, settings) {
    const F = handleAt(hue, settings, "directJ");
    return focusPoint(settings, F, H - F);
  }

  function focalPoint(gamut, hue, settings) {
    const table = spec.gamuts[gamut];
    const h = ((hue % 360) + 360) % 360;
    // The closest quarter-degree knots move to the actual RGB corner hues.
    let i = Math.floor(h / 360 * (table.hue.length - 1));
    if (h < table.hue[i]) --i;
    else if (h > table.hue[i + 1]) ++i;
    const f = (h - table.hue[i]) / (table.hue[i + 1] - table.hue[i]);
    const cusp = table.j[i] + f * (table.j[i + 1] - table.j[i]);
    const u = handleAt(h, settings, "focusJ") / 100;
    const low = (1 + u) * cusp, high = (1 - u) * (H - cusp);
    const F = H * (low / (low + high)), gap = H * (high / (low + high));
    return {cusp, ...focusPoint(settings, F, gap)};
  }

  function focusPoint(settings, F, gap) {
    const A = settings.shadowSlopeTransition, B = settings.highlightSlopeTransition;
    // Represent Y(F) as p/q, including both infinite endpoints.
    const q = Math.min(1, F / A, gap / (H - B));
    const p = F < A ? 2 * F - A : F > B ? (2 * B - H) * q + H - B : F;
    return {F, p, q};
  }

  function focusSlope(axis, C, s, {p, q}) {
    const x = q * axis - p, w = q * 54 * s.focusDistance, a = q * s.maximumSlope * C;
    const scale = Math.max(Math.abs(x), w + a);
    const b = Math.abs(x) / scale + w / scale, v = a / scale;
    return s.maximumSlope * (2 * (x / scale) / (b + v + Math.sqrt((b - v) ** 2 + 4 * (w / scale) * v)));
  }

  // Solve Y(L) - rate * L = position on the appropriate reciprocal tail.
  function intersect(position, rate, shadow, highlight) {
    const gain = 1 - rate;
    const upper = position > gain * highlight;
    if (!upper && position >= gain * shadow) return position / gain;
    const width = upper ? H - highlight : shadow;
    const b = 2 - (upper ? gain * H - position : position) / width;
    const d = 2 * width / (b + Math.sqrt(b * b - 4 * rate));
    return upper ? H - d : d;
  }

  function chromaPath(C, L, s, focal) {
    const A = s.shadowSlopeTransition, B = s.highlightSlopeTransition;
    if (L === 0 || L >= H) return horizontal(L);
    const axis = L < A ? 2 * A - A * A / L :
      L > B ? H - 2 * (H - B) + (H - B) ** 2 / (H - L) : L;
    const m = focal ? focusSlope(axis, C, s, focal) : s.compressionSlope;
    if (m === 0) return horizontal(L);
    const local = m * (L < A ? (L / A) ** 2 : L > B ? ((H - L) / (H - B)) ** 2 : 1);
    const kneeL = intersect(axis - m * C, m * s.saturationKnee, A, B);
    return {m, local, kneeL, height: c => intersect(axis + m * (c - C), 0, A, B)};
  }

  function horizontal(L) {
    return {m: 0, local: 0, kneeL: L, height: () => L};
  }

  function evaluate(C, J, settings, focal = null) {
    const L = Math.abs(J), sign = J < 0 ? -1 : 1;
    const k = settings.saturationKnee, q = settings.chromaCompressionStrength;
    const path = chromaPath(C, L, settings, focal);
    const knee = {c: k * path.kneeL, j: sign * path.kneeL};
    const at = c => sign * path.height(c);
    const active = q > 0 && C > k * L;
    let c = C;
    if (active) {
      const excess = C - knee.c;
      c = knee.c + excess / (1 + q * excess / 100);
    }
    const j = c === C ? J : at(c);
    return {c, j, knee, at, axisSlope: path.m, local: path.local, removed: C - c, change: j - J,
      effective: c === C ? null : (L - Math.abs(j)) / (C - c)};
  }

  // Both controls move in hundredths. Round the coupled limit down to a legal tick.
  function limit(other, maximum) {
    return other === 0 ? maximum : Math.min(maximum, Math.floor(90 / Math.abs(other) + 1e-9) / 100);
  }

  return {preset, focalPoint, directPoint, evaluate, limit};
})();
