import { ANCHORS, TONE_EV } from "./editor_grade";
import type { Control } from "./wasm_bridge";

type Point = [number, number];
type Edit = { index: number; value: number };
type Hooks = { edit: (edits: Edit[]) => void; focus: (index: number, touch: boolean) => void };
type Handle = { point: Point; name: string; indices: number[]; drag: (point: Point) => Edit[]; radius?: number };
const DEG = Math.PI / 180;
const INK = "#cbd0da";
const MUTED = "#858c98";
const GRID = "#2b3038";
const clamp = (value: number, min = 0, max = 1) => Math.max(min, Math.min(max, value));
const wrapAngle = (degrees: number) => ((degrees % 360 + 540) % 360) - 180;
const plus = (a: Point, b: Point): Point => [a[0] + b[0], a[1] + b[1]];
const minus = (a: Point, b: Point): Point => [a[0] - b[0], a[1] - b[1]];
const position = (origin: Point, degrees: number, radius: number) => plus(origin, [Math.cos(degrees * DEG) * radius, -Math.sin(degrees * DEG) * radius]);
const bearing = (a: Point, b: Point) => Math.atan2(a[1] - b[1], b[0] - a[0]) / DEG;
const label = (context: CanvasRenderingContext2D, point: Point, text: string, color = MUTED) => {
  context.fillStyle = color; context.font = "10px system-ui"; context.fillText(text, point[0], point[1]);
};
function line(context: CanvasRenderingContext2D, points: Point[], color = GRID, width = 1, dashed = false) {
  if (!points.length) return;
  context.lineWidth = width; context.strokeStyle = color; context.setLineDash(dashed ? [3, 4] : []); context.beginPath();
  points.forEach(([x, y], i) => { if (i) context.lineTo(x, y); else context.moveTo(x, y); });
  context.stroke(); context.setLineDash([]);
}
function ring(context: CanvasRenderingContext2D, point: Point, radius: number, color = GRID, filled = false) {
  context.strokeStyle = color; context.lineWidth = 1.2; context.fillStyle = filled ? "#232730" : "transparent";
  context.beginPath(); context.arc(point[0], point[1], radius, 0, 2 * Math.PI);
  if (filled) context.fill(); context.stroke();
}
function grid(context: CanvasRenderingContext2D, x0: number, y0: number, width: number, height: number, columns = 8, rows = 5) {
  for (let i = 0; i <= columns; i++) { const x = x0 + width * i / columns; line(context, [[x, y0], [x, y0 + height]]); }
  for (let i = 0; i <= rows; i++) { const y = y0 + height * i / rows; line(context, [[x0, y], [x0 + width, y]]); }
}

export class StageDiagrams {
  private readonly canvases = ["linear-diagram", "warp-diagram", "tone-diagram"].map(id => document.getElementById(id) as HTMLCanvasElement);
  private readonly readouts = ["linear-diagram-value", "warp-diagram-value", "tone-diagram-value"].map(id => document.getElementById(id)!);
  private readonly handles: Handle[][] = [[], [], []];
  private settings = new Map<string, Control>();
  private trace: Float32Array = new Float32Array(0);
  private selected = [-1, -1, -1];
  private drag: { canvas: HTMLCanvasElement; stage: number; id: number; press: Point; handle: Handle; original: Edit[]; moved: boolean; touch: boolean } | null = null;

  constructor(private readonly hooks: Hooks) {
    this.canvases.forEach((canvas, stage) => {
      canvas.setAttribute("aria-label", ["Linear vectorscope and Grade vectors", "Warp hue and density anchors", "Tone, Black Level and Toning control landmarks"][stage]);
      canvas.addEventListener("pointerdown", event => this.press(event, stage));
      canvas.addEventListener("pointermove", event => this.move(event, stage));
      canvas.addEventListener("pointerup", event => { if (this.drag?.id === event.pointerId) this.finish(false); });
      canvas.addEventListener("pointercancel", event => { if (this.drag?.id === event.pointerId) this.cancelDrag(); });
      canvas.addEventListener("lostpointercapture", event => { if (this.drag?.id === event.pointerId) this.cancelDrag(); });
      canvas.addEventListener("contextmenu", event => event.preventDefault());
      canvas.tabIndex = 0;
      canvas.addEventListener("keydown", event => {
        if (event.key === "Enter" || event.key === " ") {
          const handle = this.handles[stage].find(item => item.indices.includes(this.selected[stage])) ?? this.handles[stage][0];
          if (handle) { event.preventDefault(); this.hooks.focus(handle.indices[0], false); }
        }
      });
    });
    window.addEventListener("keydown", event => {
      if (!this.drag) return;
      if (event.key === "Escape") { event.preventDefault(); this.cancelDrag(); }
    });
  }

  update(controls: Control[], viewport: Float32Array) {
    this.settings = new Map(controls.map(control => [control.name, control]));
    this.trace = viewport;
    this.canvases.forEach((canvas, stage) => this.draw(canvas, stage));
  }

  cancelDrag() { this.finish(true); }

  private value(name: string, fallback = 0) { return this.settings.get(name)?.value ?? fallback; }

  private point(event: PointerEvent, canvas: HTMLCanvasElement): Point {
    const bounds = canvas.getBoundingClientRect();
    return [(event.clientX - bounds.left) * canvas.width / bounds.width, (event.clientY - bounds.top) * canvas.height / bounds.height];
  }

  private nearest(stage: number, point: Point) {
    let active: Handle | undefined;
    let distance = Infinity;
    for (const handle of this.handles[stage]) {
      const d = Math.hypot(...minus(point, handle.point));
      if (d < (handle.radius ?? 12) && d < distance) { active = handle; distance = d; }
    }
    return active;
  }

  private press(event: PointerEvent, stage: number) {
    if (event.button !== 0 || this.drag) return;
    const canvas = this.canvases[stage];
    const press = this.point(event, canvas);
    const handle = this.nearest(stage, press);
    if (!handle) return;
    const original = [...this.settings.values()].filter(control => handle.indices.includes(control.index)).map(control => ({ index: control.index, value: control.value }));
    this.drag = { canvas, stage, id: event.pointerId, press, handle, original, moved: false, touch: event.pointerType === "touch" };
    this.selected[stage] = handle.indices[0];
    this.readouts[stage].textContent = handle.name;
    canvas.setPointerCapture(event.pointerId);
    this.draw(canvas, stage);
    event.preventDefault();
  }

  private move(event: PointerEvent, stage: number) {
    const canvas = this.canvases[stage];
    const point = this.point(event, canvas);
    if (!this.drag) {
      const handle = this.nearest(stage, point);
      canvas.style.cursor = handle ? "grab" : "default";
      return;
    }
    if (this.drag.stage !== stage || this.drag.id !== event.pointerId) return;
    const delta = minus(point, this.drag.press);
    if (!this.drag.moved && Math.hypot(...delta) < 2) return;
    this.drag.moved = true;
    canvas.style.cursor = "grabbing";
    this.hooks.edit(this.drag.handle.drag(plus(this.drag.handle.point, delta)));
  }

  private finish(restore: boolean) {
    if (!this.drag) return;
    const drag = this.drag;
    this.drag = null;
    if (drag.canvas.hasPointerCapture(drag.id)) drag.canvas.releasePointerCapture(drag.id);
    drag.canvas.style.cursor = "default";
    if (restore && drag.moved) this.hooks.edit(drag.original);
    else if (!restore && !drag.moved) this.hooks.focus(drag.handle.indices[0], drag.touch);
  }

  private handle(stage: number, context: CanvasRenderingContext2D, point: Point, caption: string, names: string[], update: (point: Point) => number[], shape: "circle" | "diamond" = "circle") {
    const controls = names.map(name => this.settings.get(name));
    if (controls.some(control => control === undefined)) return;
    const indices = controls.map(control => control!.index);
    const ink = indices.includes(this.selected[stage]) ? "#fff" : INK;
    if (shape === "diamond") {
      context.fillStyle = "#232730"; context.beginPath();
      [[0, -5], [5, 0], [0, 5], [-5, 0]].forEach(([x, y], i) => { if (i) context.lineTo(point[0] + x, point[1] + y); else context.moveTo(point[0] + x, point[1] + y); });
      context.closePath(); context.fill(); context.strokeStyle = ink; context.lineWidth = 1.2; context.stroke();
    } else ring(context, point, 5, ink, true);
    this.handles[stage].push({ point, name: caption, indices, drag: target => update(target).map((value, i) => ({ index: indices[i], value })) });
  }

  private draw(canvas: HTMLCanvasElement, stage: number) {
    const context = canvas.getContext("2d");
    if (!context) return;
    this.handles[stage] = [];
    context.fillStyle = "#101217"; context.fillRect(0, 0, canvas.width, canvas.height);
    if (stage === 0) this.linear(context);
    if (stage === 1) this.warp(context);
    if (stage === 2) this.tone(context);
  }

  private linear(context: CanvasRenderingContext2D) {
    const origin: Point = [179, 105];
    const radius = 86;
    for (const factor of [0.33, 0.66, 1]) ring(context, origin, radius * factor);
    line(context, [[24, origin[1]], [336, origin[1]]]);
    line(context, [[origin[0], 15], [origin[0], 194]]);
    const sample = this.trace;
    if (sample.length >= 6) {
      let extent = 1e-6;
      for (let i = 0; i + 5 < sample.length; i += 6) {
        extent = Math.max(extent, Math.hypot(sample[i + 1], sample[i + 2]), Math.hypot(sample[i + 4], sample[i + 5]));
      }
      const project = (a: number, b: number): Point => [origin[0] + radius * a / extent, origin[1] - radius * b / extent];
      for (let i = 0; i + 5 < sample.length; i += 6) {
        const source = project(sample[i + 1], sample[i + 2]);
        const destination = project(sample[i + 4], sample[i + 5]);
        line(context, [source, destination], "rgba(224,230,240,.38)", 0.8);
        ring(context, source, 1.8, "#c1c9d5");
        const hue = (Math.atan2(sample[i + 5], sample[i + 4]) * 180 / Math.PI + 360) % 360;
        context.fillStyle = `hsl(${hue} 72% 58%)`;
        context.beginPath(); context.arc(destination[0], destination[1], 2.1, 0, Math.PI * 2); context.fill();
      }
    }
    label(context, [309, 120], "a′"); label(context, [186, 24], "b′");
    label(context, [20, 205], "LUT and Grade · UCS chroma");
    for (const [axis, base, caption] of [["cr", 102, "Cyan–red"], ["yb", -12, "Yellow–blue"]] as const) {
      const spread = this.value(`${axis}_spread`);
      const heading = this.value(`${axis}_heading`);
      const value = base + heading;
      const length = 22 + (1 + spread / 100) * 31;
      const end = position(origin, value, length);
      line(context, [position(origin, value + 180, length), end], MUTED);
      label(context, plus(end, [8, 0]), axis.toUpperCase());
      this.handle(0, context, end, caption, [`${axis}_spread`, `${axis}_heading`], point => [100 * ((Math.hypot(...minus(point, origin)) - 22) / 31 - 1), wrapAngle(bearing(origin, point) - base)]);
    }
  }

  private warp(context: CanvasRenderingContext2D) {
    const center: Point = [180, 105];
    const radius = 88;
    const ringAt = (hue: number, distance: number) => position(center, hue + 90, distance);
    const graphHue = (point: Point) => bearing(center, point) - 90;
    for (const scale of [0.33, 0.66, 1]) ring(context, center, radius * scale);
    const primary: Point[] = [];
    for (let i = 0; i < ANCHORS.length; i++) {
      const name = ANCHORS[i];
      const other = ANCHORS[(i + 1) % ANCHORS.length];
      const baseHue = 30 + i * 60;
      const hueName = `warp_radial_hue_offset_${name}`;
      const densityName = `warp_radial_density_${name}`;
      const hue = baseHue + this.value(hueName);
      const r = 23 + (1 + this.value(densityName) / 100) * 30;
      const end = ringAt(hue, r);
      primary.push(end);
      line(context, [center, ringAt(baseHue, radius)], GRID, 1, true);
      const text = ringAt(baseHue, radius + 10);
      label(context, [text[0] - 12, text[1] + 3], name[0].toUpperCase() + name.slice(1, 3));
      this.handle(1, context, end, `${name} · density and hue`, [densityName, hueName], point => [100 * ((Math.hypot(...minus(point, center)) - 23) / 30 - 1), wrapAngle(graphHue(point) - baseHue)]);
      const midHueName = `warp_midpoint_hue_${name}_${other}`;
      const midDensityName = `warp_midpoint_density_${name}_${other}`;
      const gap = (60 + this.value(`warp_radial_hue_offset_${other}`) - this.value(hueName) + 360) % 360;
      const baseline = hue + gap * 0.5;
      const midpoint = ringAt(baseline + gap * 0.005 * this.value(midHueName), 38 + this.value(midDensityName) * 14);
      this.handle(1, context, midpoint, `${name}–${other} midpoint`, [midDensityName, midHueName], point => [
        (Math.hypot(...minus(point, center)) - 38) / 14,
        gap > 0 ? wrapAngle(graphHue(point) - baseline) / (gap * 0.005) : this.value(midHueName),
      ], "diamond");
    }
    line(context, [...primary, primary[0]], "#7c8491", 0.9);
    label(context, [15, 204], "Circle · anchor"); label(context, [254, 204], "Diamond · midpoint");
  }

  private tone(context: CanvasRenderingContext2D) {
    const left = 23, top = 17, width = 315, plotHeight = 86;
    const evToX = (ev: number) => left + width * clamp((ev + 15) / 21);
    const xToEV = (x: number) => 21 * clamp((x - left) / width) - 15;
    grid(context, left, top, width, plotHeight, 7, 3);
    const tone = [
      { name: "input_shadows_ev", label: "Shadows", base: TONE_EV.shadows, y: 88 },
      { name: "input_midtones_ev", label: "Midtones", base: TONE_EV.midtones, y: 64 },
      { name: "white", label: "White", base: 0, y: 42 },
      { name: "input_highlights_ev", label: "Highlights", base: TONE_EV.highlights, y: 24 },
    ];
    const points: Point[] = tone.map(item => [evToX(item.base + this.value(item.name)), item.y]);
    line(context, [[left, top + plotHeight], ...points], INK, 1.35);
    tone.forEach((item, i) => {
      if (item.name === "white") ring(context, points[i], 4, MUTED, true);
      else this.handle(2, context, points[i], `${item.label} input EV`, [item.name], point => [xToEV(point[0]) - item.base]);
    });
    label(context, [left, 117], "Tone · EV relative to white");
    const black = this.settings.get("merged_black_level");
    if (black) {
      const blackLeft = 178, blackRight = 335, blackY = 119;
      line(context, [[blackLeft, blackY], [blackRight, blackY]], MUTED);
      const x = blackLeft + (black.value - black.min) / (black.max - black.min) * (blackRight - blackLeft);
      this.handle(2, context, [x, blackY], "Merged black level", [black.name], point => [
        black.min + clamp((point[0] - blackLeft) / (blackRight - blackLeft)) * (black.max - black.min),
      ]);
      label(context, [left, 137], "Black Level");
    }
    grid(context, left, 145, width, 50, 5, 2);
    const toning = ["shadows", "low_midtones", "midtones", "white", "highlights"];
    const axis = (component: string, color: string, offset: number) => {
      const values: Point[] = toning.map((where, i) => [left + 34 + i * 62 + offset, 168 - 0.20 * this.value(`toning_${where}_${component}`)]);
      line(context, values, color, 1.25);
      toning.forEach((where, i) => this.handle(2, context, values[i], `Toning ${where.replaceAll("_", " ")} ${component}`, [`toning_${where}_${component}`], point => [(168 - point[1]) / 0.20], component === "b" ? "diamond" : "circle"));
    };
    axis("a", INK, -4); axis("b", MUTED, 4);
    label(context, [left, 212], "Toning control profile · a / b");
  }
}
