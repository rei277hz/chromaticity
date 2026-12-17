// Work in the physical chart. The displayed J is signed, and steering uses |J|.
const Model = (() => {
  const H = spec.white;

  function defaults(controls) {
    return Object.fromEntries(Object.entries(controls).map(([key, ui]) => [key, ui.default]));
  }

  function preset(name) {
    const direct = defaults(spec.sliders.direct);
    const density = defaults(spec.sliders.density);
    if (name === "matched") {
      direct.chromaCompressionStrength = density.chromaCompressionStrength = 2;
    } else if (name === "direct-fit") {
      // The historical Direct Focus fit seeds both variants with matched controls.
      const shared = {saturationKnee: 0.03, chromaCompressionStrength: 1.31,
        directJ30: 0, directJ90: 28, directJ150: 12, directJ210: 0, directJ270: 20, directJ330: 13};
      Object.assign(direct, shared, {maximumSlope: 0.69, shadowSlopeTransition: 47,
        highlightSlopeTransition: 935, focusDistance: 1.19});
      Object.assign(density, shared, {focusDensity: direct.maximumSlope});
    }
    return {direct, density, linked: name !== "direct-fit"};
  }

  function handleAt(hue, settings) {
    const sector = (((hue % 360) + 360) % 360 - 30) / 60;
    const index = Math.floor(sector), t = sector - index;
    const value = n => settings["directJ" + spec.anchors[(n + 6) % 6]];
    return value(index) + t * t * (3 - 2 * t) * (value(index + 1) - value(index));
  }

  function focusPoint(hue, settings) {
    const F = handleAt(hue, settings);
    const {maximumSlope, focusDistance, shadowSlopeTransition: A, highlightSlopeTransition: B} =
      "focusDensity" in settings ? {
        maximumSlope: settings.focusDensity * (.9 / Math.max(settings.saturationKnee, .9)),
        focusDistance: 1, shadowSlopeTransition: 10, highlightSlopeTransition: 985,
      } : settings;
    const gap = H - F;
    // Represent Y(F) as p/q, including both infinite endpoints.
    const q = Math.min(1, F / A, gap / (H - B));
    const p = F < A ? 2 * F - A : F > B ? (2 * B - H) * q + H - B : F;
    return {F, p, q, maximumSlope, focusDistance, shadowSlopeTransition: A, highlightSlopeTransition: B};
  }

  function focusSlope(axis, C, focal) {
    const x = focal.q * axis - focal.p;
    const w = focal.q * 54 * focal.focusDistance;
    const a = focal.q * focal.maximumSlope * C;
    const scale = Math.max(Math.abs(x), w + a);
    const b = Math.abs(x) / scale + w / scale, v = a / scale;
    return focal.maximumSlope * (2 * (x / scale) /
      (b + v + Math.sqrt((b - v) ** 2 + 4 * (w / scale) * v)));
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
    const A = focal.shadowSlopeTransition, B = focal.highlightSlopeTransition;
    if (L === 0 || L >= H) return horizontal(L);
    const axis = L < A ? 2 * A - A * A / L :
      L > B ? H - 2 * (H - B) + (H - B) ** 2 / (H - L) : L;
    const m = focusSlope(axis, C, focal);
    if (m === 0) return horizontal(L);
    const local = m * (L < A ? (L / A) ** 2 : L > B ? ((H - L) / (H - B)) ** 2 : 1);
    const kneeL = intersect(axis - m * C, m * s.saturationKnee, A, B);
    return {m, local, kneeL, height: c => intersect(axis + m * (c - C), 0, A, B)};
  }

  function horizontal(L) {
    return {m: 0, local: 0, kneeL: L, height: () => L};
  }

  function evaluate(C, J, settings, focal) {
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
    return {c, j, knee, at, axisSlope: path.m,
      local: path.local, removed: C - c, change: j - J,
      effective: c === C ? null : (L - Math.abs(j)) / (C - c)};
  }

  // Both controls move in hundredths. Round the coupled limit down to a legal tick.
  function limit(other, maximum) {
    return other === 0 ? maximum : Math.min(maximum, Math.floor(90 / Math.abs(other) + 1e-9) / 100);
  }

  return {preset, focusPoint, handleAt, evaluate, limit};
})();
