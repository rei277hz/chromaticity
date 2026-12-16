const palette = {slope: "#55dbe6", focus: "#ffac6e", direct: "#bc9aff", text: "#e6edf8", dim: "#97a5b9"};
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const num = (value, places = 2) => Number(value.toFixed(places)).toFixed(places).replace("-", "−");
const signed = (value, places) => (Number(value.toFixed(places)) > 0 ? "+" : "") + num(value, places);

function surface(canvas) {
  const {width, height} = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  const w = Math.round(width * ratio), h = Math.round(height * ratio);
  if (w !== canvas.width || h !== canvas.height) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  function line(points, color, weight = 1, dash = []) {
    ctx.strokeStyle = color;
    ctx.lineWidth = weight;
    ctx.setLineDash(dash);
    ctx.beginPath();
    for (const p of points) ctx.lineTo(...p);
    ctx.stroke();
    ctx.setLineDash([]);
  }
  function dot(x, y, radius, color, shape = "round") {
    ctx.fillStyle = color;
    ctx.beginPath();
    if (shape === "round") ctx.arc(x, y, radius, 0, 2 * Math.PI);
    else if (shape === "square") ctx.rect(x - radius, y - radius, 2 * radius, 2 * radius);
    else if (shape === "triangle") {
      ctx.moveTo(x, y - radius * 1.3);
      ctx.lineTo(x + radius * 1.15, y + radius * .8);
      ctx.lineTo(x - radius * 1.15, y + radius * .8);
    } else {
      ctx.moveTo(x, y - radius);
      ctx.lineTo(x + radius, y);
      ctx.lineTo(x, y + radius);
      ctx.lineTo(x - radius, y);
    }
    ctx.fill();
  }
  return {ctx, width, height, line, dot};
}

function stepFor(span, count) {
  const raw = span / count;
  const power = 10 ** Math.floor(Math.log10(raw));
  return power * [1, 2, 2.5, 5, 10].find(n => n * power >= raw);
}

function renderPlot(canvas, state, result) {
  const {focus: focal, direct} = result.points;
  const {ctx, width, height, line, dot} = surface(canvas);
  const {C, J, view, field} = state;
  const narrow = width < 560;
  const left = narrow ? 46 : 63, right = width - (narrow ? 16 : 25);
  const top = 25, bottom = height - (narrow ? 47 : 56);
  const w = right - left, h = bottom - top;
  const x = c => left + (c - view.c) * w / view.w;
  const y = j => bottom - (j - view.j) * h / view.h;
  const coords = (px, py) => ({C: view.c + (px - left) * view.w / w, J: view.j + (bottom - py) * view.h / h});
  const inside = (px, py) => px >= left && px <= right && py >= top && py <= bottom;
  const labelFont = (narrow ? "10.5px" : "12px") + " Arial, sans-serif";
  const tickFont = (narrow ? "10px" : "12px") + " monospace";
  function text(value, px, py, color, align = "center", font = labelFont) {
    ctx.font = font;
    ctx.fillStyle = color;
    ctx.textBaseline = "middle";
    ctx.textAlign = align;
    ctx.fillText(value, px, py);
  }

  const labels = [];
  function label(value, px, py, color, alignRight = false) {
    ctx.font = labelFont;
    const length = ctx.measureText(value).width + 14;
    const lx = clamp(alignRight ? px - length : px, left + 2, right - length - 2);
    let ly = clamp(py, top + 11, bottom - 11);
    // Keep the callouts readable even when several levels coincide.
    for (let i = 0; i < 15; i++) {
      const next = ly + (i % 2 ? 1 : -1) * Math.ceil(i / 2) * 21;
      if (next < top + 10 || next > bottom - 10) continue;
      if (labels.some(b => lx < b.end + 3 && lx + length + 3 > b.x && Math.abs(next - b.y) < 20)) continue;
      labels.push({x: lx, end: lx + length, y: next, value, color, target: py});
      break;
    }
  }

  function grid(start, span, size, horizontal) {
    const step = stepFor(span, Math.max(3, size / (horizontal ? 45 : 68)));
    for (let i = Math.ceil(start * 2 / step); i <= (start + span) * 2 / step + 1e-9; i++) {
      const v = i * step / 2;
      const p = Math.floor(horizontal ? y(v) : x(v)) + .5;
      const color = !i ? "#505d70" : i % 2 ? "#1b212c" : "#262e3a";
      line(horizontal ? [[left, p], [right, p]] : [[p, top], [p, bottom]], color);
      if (i % 2 === 0) {
        const tick = String(+v.toFixed(5)).replace("-", "−");
        if (horizontal) text(tick, left - 10, p, palette.dim, "right", tickFont);
        else text(tick, p, bottom + 17, palette.dim, "center", tickFont);
      }
    }
  }
  grid(view.c, view.w, w, false);
  grid(view.j, view.h, h, true);
  text("Chroma  C", (left + right) / 2, height - 13, palette.dim, "center", "12px Arial, sans-serif");
  ctx.save();
  ctx.translate(narrow ? 9 : 14, (top + bottom) / 2);
  ctx.rotate(-Math.PI / 2);
  text(narrow ? "Jₐ" : "Lightness  Jₐ", 0, 0, palette.dim, "center", "12px Arial, sans-serif");
  ctx.restore();

  function arrow(ax, ay, bx, by, color, size) {
    const angle = Math.atan2(by - ay, bx - ax);
    ctx.save();
    ctx.translate(bx, by);
    ctx.rotate(angle);
    line([[-size, -size * .58], [0, 0], [-size, size * .58]], color, size > 5 ? 2 : 1.25);
    ctx.restore();
  }

  ctx.save();
  ctx.beginPath();
  ctx.rect(left, top, w, h);
  ctx.clip();
  const x0 = x(C), y0 = y(J);
  if (inside(x0, y0)) {
    label("Input  " + num(C, 1) + ", " + num(J, 1), x0 + (x0 > right - 130 ? -14 : 14), y0 - 21,
          "#ffffff", x0 > right - 130);
    line([[left, y0], [x0, y0], [x0, bottom]], "#93a6c36e", 1, [3, 5]);
  }

  // Mirrored guides follow the same |J| geometry on the negative half-plane.
  function guide(j, name, color, dash, side = "right") {
    const py = y(j);
    if (py < top || py > bottom) return;
    line([[left, py], [right, py]], color + "78", 1, dash);
    if (side === "left") label(name, left + 5, py, color);
    else label(name, right - 5, py, color, true);
  }
  // Combine repeated levels, even when just two variants share a setting.
  function groups(key) {
    const levels = new Map();
    for (const id of keys) {
      const v = state[id][key];
      if (!levels.has(v)) levels.set(v, []);
      levels.get(v).push(id);
    }
    return levels;
  }
  const guideColor = ids => ids.length === 1 ? palette[ids[0]] : "#bbc3d0";
  const guideTitle = (ids, title) => ids.length === 2 ?
    ids.map(id => variants[id][0]).join("+") + " " + title : title;
  for (const sign of [1, -1]) {
    const mark = (value, title) => title + "  " + num(value * sign, Number.isInteger(value) ? 0 : 1);
    const merged = Math.abs(focal.cusp - focal.F) < 1e-7;
    if (sign > 0 || focal.F !== 0) {
      guide(sign * focal.F, mark(focal.F, merged ? "Cusp · Focus" : "Focus"), palette.focus, [6, 5]);
    }
    if (sign > 0 || direct.F !== 0) {
      guide(sign * direct.F, mark(direct.F, "Direct"), palette.direct, [3, 4], "left");
    }
    if (!merged) guide(sign * focal.cusp, mark(focal.cusp, "Cusp"), "#bbc3d0", [2, 4]);
    guide(sign * 100, sign > 0 ? "Unit white  100" : "−100", "#b3bdcd", [8, 6]);
    for (const [key, title] of [["shadowSlopeTransition", "Shadow"], ["highlightSlopeTransition", "Highlight"]]) {
      for (const [level, ids] of groups(key)) {
        guide(sign * level, mark(level, guideTitle(ids, title)), guideColor(ids), [3, 6],
              ids[0] === "focus" ? "left" : "right");
      }
    }
    if (focal.F !== spec.white) guide(sign * spec.white, mark(spec.white, "Cube white"), "#bbc3d0", [8, 5]);
  }

  for (const [k, ids] of groups("saturationKnee")) {
    const edge = j => [x(Math.abs(j) * k), y(j)];
    const a = view.j, b = a + view.h;
    const points = [edge(a), ...(a < 0 && b > 0 ? [edge(0)] : []), edge(b)];
    const color = guideColor(ids);
    ctx.fillStyle = color + "09";
    ctx.beginPath();
    ctx.moveTo(left, bottom);
    points.forEach(p => ctx.lineTo(...p));
    ctx.lineTo(left, top);
    ctx.fill();
    line(points, color + "ba", 1.35, [5, 5]);
    const j = Math.abs(b) >= Math.abs(a) ? b - view.h * .05 : a + view.h * .05;
    const px = edge(j)[0];
    if (px >= left && px <= right) label(guideTitle(ids, "Knee") + "  " + num(k), px + 3, y(j), color);
  }

  if (field !== "off") {
    const color = palette[field] + "85";
    for (let px = left + 19; px < right - 8; px += 37) {
      for (let py = top + 15; py < bottom - 5; py += 32) {
        const p = coords(px, py);
        const r = Model.evaluate(p.C, p.J, state[field], result.points[field]);
        const dx = x(r.c) - px, dy = y(r.j) - py;
        const length = Math.hypot(dx, dy);
        if (length < 1) continue;
        const scale = Math.min(1, 22 / length);
        const bx = px + dx * scale, by = py + dy * scale;
        line([[px, py], [bx, by]], color, 1.1);
        arrow(px, py, bx, by, color, Math.min(4, length * .5));
      }
    }
  }

  // Sample the actual path rather than drawing a chord across a transition.
  function trace(path, from, to, color, weight, dash) {
    const c0 = Math.max(view.c, Math.min(from, to));
    const c1 = Math.min(view.c + view.w, Math.max(from, to));
    if (c1 <= c0) return;
    const n = Math.max(2, Math.ceil((x(c1) - x(c0)) / 2));
    const points = [];
    for (let i = 0; i <= n; i++) {
      const c = c0 + (c1 - c0) * i / n;
      const j = path.at(c);
      points.push([x(c), y(j)]);
    }
    line(points, color, weight, dash);
  }
  // Wider strokes behind later coincident paths keep all the colors visible.
  for (const [i, key] of keys.entries()) {
    const r = result[key], color = palette[key];
    const layers = keys.slice(i + 1).filter(other =>
      Math.abs(r.axisSlope - result[other].axisSlope) < 1e-9 && (r.axisSlope === 0 ||
        (state[key].shadowSlopeTransition === state[other].shadowSlopeTransition &&
         state[key].highlightSlopeTransition === state[other].highlightSlopeTransition))).length;
    const start = Math.min(r.knee.c, C);
    const end = Math.max(r.knee.c, C);
    trace(r, 0, start, color + "88", 1.5 + 2.5 * layers, [4, 5]);
    trace(r, end, Math.max(end, view.c + view.w), color + "88", 1.5 + 2.5 * layers, [4, 5]);
    trace(r, r.knee.c, C, color, 2 + 2.5 * layers, [7, 5]);
    if (r.removed > 0) {
      trace(r, r.c, C, color, 2.8 + 2.7 * layers, []);
      const mid = (C + r.c) / 2;
      if (Math.hypot(x(r.c) - x0, y(r.j) - y0) > 32) {
        const prev = mid + view.w / w;
        arrow(x(prev), y(r.at(prev)), x(mid), y(r.at(mid)), color, 7);
      }
    }
  }
  ctx.restore();

  for (const {x: px, end, y: py, value, color, target} of labels) {
    if (Math.abs(py - target) > 12) line([[end, py], [end, target]], color + "80");
    ctx.fillStyle = color === "#ffffff" ? "#303847" : "#171e28";
    ctx.beginPath();
    ctx.roundRect(px, py - 9, end - px, 18, 4);
    ctx.fill();
    text(value, px + 7, py, color, "left");
  }

  function near(a, b) {
    return Math.hypot(x(a.c) - x(b.c), y(a.j) - y(b.j)) < 3;
  }
  for (const [i, key] of keys.entries()) {
    const r = result[key], color = palette[key];
    const later = keys.slice(i + 1).map(k => result[k]);
    if (inside(x(r.knee.c), y(r.knee.j))) {
      const count = later.filter(o => near(o.knee, r.knee)).length;
      dot(x(r.knee.c), y(r.knee.j), 6 + 3 * count, color, "diamond");
      dot(x(r.knee.c), y(r.knee.j), 3.5, "#10141b", "diamond");
    }
    if (r.removed > 0 && inside(x(r.c), y(r.j))) {
      const count = later.filter(o => near(o, r)).length;
      const shared = count || keys.slice(0, i).some(k => near(result[k], r));
      const shape = shared ? "round" : {slope: "round", focus: "square", direct: "triangle"}[key];
      const radius = shared ? 3 + 3.5 * count : 5;
      dot(x(r.c), y(r.j), radius + 1, "#10141b", shape);
      dot(x(r.c), y(r.j), radius, color, shape);
    }
  }
  if (inside(x0, y0)) {
    dot(x0, y0, 12, "#ffffff22");
    dot(x0, y0, 8, "#0c111a");
    dot(x0, y0, 5.5, "white");
    // Concentric arcs make coincident results visible without moving them.
    const arc = 2 * Math.PI / keys.length;
    for (const [i, key] of keys.entries()) {
      if (result[key].removed !== 0) continue;
      ctx.strokeStyle = palette[key];
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(x0, y0, 9, i * arc + .08, (i + 1) * arc - .08);
      ctx.stroke();
    }
  }
  return {coords, inside, x0, y0, w, h};
}

function renderProfile(canvas, state, points) {
  const {ctx, width, height, line, dot} = surface(canvas);
  const x = hue => 8 + hue / 360 * (width - 16);
  const profile = Array.from({length: 361}, (_, h) => Model.focalPoint(state.gamut, h, state.focus));
  const peak = Math.max(100, ...profile.map(f => f.F));
  const top = Math.min(spec.white, 100 * Math.ceil(peak / 100));
  document.getElementById("profile-range").textContent = "J 0–" + num(top, 0);
  const y = j => height - 7 - j / top * (height - 14);
  for (const hue of spec.anchors) line([[x(hue), 0], [x(hue), height]], "#252c38");
  const original = profile.map((f, h) => [x(h), y(f.cusp)]);
  const adjusted = profile.map((f, h) => [x(h), y(f.F)]);
  line(original, "#a1acbc", 1.5, [3, 3]);
  line(adjusted, palette.focus, 1.85);
  line(profile.map((_, h) => [x(h), y(Model.directPoint(h, state.direct).F)]), palette.direct, 2, [7, 3]);
  const cursor = x(state.hue);
  line([[cursor, 0], [cursor, height]], "#ffffff77");
  dot(cursor, y(points.focus.F), 4, palette.focus);
  dot(cursor, y(points.direct.F), 3, palette.direct);
}
