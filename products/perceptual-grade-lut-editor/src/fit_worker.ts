import initialize, { aces_gpu_parameters, LutEditor } from "./wasm/grade_pkg/perceptual_grade_lut_editor_wasm.js";
import { FitWebGpuScorer } from "./fit_webgpu";
import { createSliceRenderer, renderSliceCpu, type SliceWebGpuRenderer } from "./slice_webgpu";
import { rec2020PqPng } from "./slice_png";
import type { Backend, Control, CubeInfo, FitProgress, Request, Response, SliceLayout } from "./wasm_bridge";

const worker = self as unknown as { onmessage: ((event: MessageEvent<Request>) => void) | null; postMessage(message: Response, transfer?: Transferable[]): void };
const FIT_STEPS = 250;
const FIT_ROW_BUDGET = 8192;
const FIT_GPU_BATCH = 32;
const yieldChannel = new MessageChannel();
const turnWaiters: Array<() => void> = [];
yieldChannel.port1.onmessage = () => turnWaiters.shift()?.();
const nextTurn = () => new Promise<void>(resolve => {
  turnWaiters.push(resolve);
  yieldChannel.port2.postMessage(0);
});

let editor: LutEditor;
type FitJob = { token: number; request: { id: number; revision: number }; backend: Backend };
let fit: FitJob | null = null;
let cache: { generation: number; before: Float64Array; after: Float64Array; gradeBackend: Backend } | null = null;
let cachedSliceLayout: SliceLayout | null = null;
const positionCache = new Map<string, Float32Array>();
let cachedViewport: { generation: number; points: Float32Array } | null = null;
let gradeRenderer: Promise<FitWebGpuScorer | undefined> | undefined;
let sliceRenderer: Promise<SliceWebGpuRenderer | undefined> | undefined;

function send(request: { id: number; revision: number }, payload: ResponsePayload, transfer?: Transferable[]) {
  worker.postMessage({ ...payload, id: request.id, revision: request.revision } as Response, transfer);
}

type ResponsePayload = Response extends infer Item ? Item extends Response ? Omit<Item, "id" | "revision"> : never : never;
const controls = (): Control[] => JSON.parse(editor.controls_json());
const resolution = (): CubeInfo => JSON.parse(editor.resolution_json());
function sliceLayout(): SliceLayout {
  if (!cachedSliceLayout) {
    const [jMin, jMax, abExtent] = editor.ucs_bounds();
    cachedSliceLayout = { jMin, jMax, abExtent };
  }
  return cachedSliceLayout;
}
function slicePositions(jPrime: number, side: number, layout: SliceLayout): Float32Array {
  const key = `${jPrime}:${side}:${layout.abExtent}`;
  const cached = positionCache.get(key);
  if (cached) {
    positionCache.delete(key);
    positionCache.set(key, cached);
    return cached;
  }
  const positions = editor.slice_positions(jPrime, side, side, layout.abExtent);
  positionCache.set(key, positions);
  if (positionCache.size > 48) positionCache.delete(positionCache.keys().next().value!);
  return positions;
}

function reportControls(request: Request) {
  send(request, { type: "controls", controls: controls(), loss: editor.fit_loss() ?? null, sliceLayout: sliceLayout() });
}

function cancelFit() {
  if (fit) editor.cancel_fit(fit.token);
  fit = null;
}

function newFit(request: Request) {
  cancelFit();
  const current: FitJob = { token: editor.begin_fit(FIT_STEPS), request, backend: "wasm" };
  fit = current;
  let last: { phase: FitProgress["phase"]; step: number; percent: number; backend: Backend } | undefined;
  function report(progress: FitProgress, backend: Backend) {
    const percent = Math.round((progress.phase_progress ?? 0) * 100);
    if (last?.phase === progress.phase && last.step === progress.step && last.percent === percent && last.backend === backend) return;
    last = { phase: progress.phase, step: progress.step, percent, backend };
    send(request, { type: "progress", fit: progress, backend });
  }
  void (async () => {
    let scorer: FitWebGpuScorer | undefined;
    try {
      let progress: FitProgress = JSON.parse(editor.fit_prepare_batch(current.token, FIT_ROW_BUDGET));
      while (progress.phase === "preparing") {
        report(progress, "wasm");
        await nextTurn();
        if (fit !== current) return;
        progress = JSON.parse(editor.fit_prepare_batch(current.token, FIT_ROW_BUDGET));
      }

      // Device creation and readback may finish after the job is cancelled.
      // Only the current job can hand a result back to the Rust state.
      if ("gpu" in navigator) {
        try {
          report({ ...progress, phase: "gpu_setup", phase_progress: null }, "webgpu");
          await nextTurn();
          if (fit !== current) return;
          const samples = editor.fit_gpu_samples(current.token);
          scorer = await FitWebGpuScorer.create(samples, aces_gpu_parameters());
        } catch {
          // Float32 input limits and adapter failures both use the CPU path.
        }
      }
      while (fit === current) {
        current.backend = scorer ? "webgpu" : "wasm";
        if (progress.done) {
          send(request, { type: "fit-ready" });
          return;
        }
        report(progress, current.backend);
        await nextTurn();
        if (fit !== current) return;
        if (scorer) {
          try {
            if (progress.phase === "gpu_verify") {
              progress = JSON.parse(editor.fit_verify_best_batch(current.token, FIT_ROW_BUDGET));
              continue;
            }
            const candidates = editor.fit_gpu_candidates(current.token, FIT_GPU_BATCH);
            let losses: Float64Array<ArrayBufferLike> = new Float64Array(0);
            if (candidates.length) {
              // Rust accounts for earlier batches. Add only this batch's share
              // of the phase, including the partial rows of each candidate.
              const start = progress.phase_progress ?? 0;
              losses = await scorer.score(candidates, scored => {
                if (fit !== current) return false;
                report({ ...progress, phase_progress: start + scored / progress.phase_candidates }, "webgpu");
                return true;
              });
              if (fit !== current) return;
              if (progress.phase === "initial") {
                do {
                  progress = JSON.parse(editor.fit_verify_gpu_batch(current.token, losses[0], FIT_ROW_BUDGET));
                  report(progress, "webgpu");
                  if (progress.phase_progress === 1) break;
                  await nextTurn();
                  if (fit !== current) return;
                } while (true);
              }
            }
            progress = JSON.parse(editor.fit_gpu_results(current.token, losses));
          } catch {
            if (fit !== current) return;
            scorer.destroy();
            scorer = undefined;
            // Restart CPU scoring from the reset Grade. Losses accumulated at
            // different precision cannot be used in one line search.
            progress = JSON.parse(editor.fit_batch(current.token, FIT_ROW_BUDGET));
          }
        } else {
          progress = JSON.parse(editor.fit_batch(current.token, FIT_ROW_BUDGET));
        }
      }
    } catch (error) {
      if (fit !== current) return;
      cancelFit();
      send(request, { type: "error", operation: "fit", message: describe(error) });
    } finally {
      scorer?.destroy();
    }
  })();
}

function requireGeneration(generation: number) {
  if (editor.generation() !== generation) throw new Error("Preview was superseded by newer Grade settings");
}

async function renderLattices(generation: number) {
  if (cache && cache.generation === generation) return cache;
  if ("gpu" in navigator) gradeRenderer ??= FitWebGpuScorer.create(undefined, aces_gpu_parameters());
  const gpu = await gradeRenderer;
  requireGeneration(generation);
  const before = editor.imported_values();
  let after: Float64Array | undefined;
  if (gpu) {
    try {
      const candidate = editor.render_gpu_parameters();
      const scene = editor.render_gpu_scene();
      const values = await gpu.render(candidate, scene);
      requireGeneration(generation);
      after = editor.encode_gpu_render(generation, values);
    } catch {
      requireGeneration(generation);
      gpu.destroy();
      gradeRenderer = Promise.resolve(undefined);
      // The full-precision renderer can recover from GPU range, accuracy, or device failures.
    }
  }
  const gradeBackend: Backend = after ? "webgpu" : "wasm";
  return cache = { generation, before, after: after ?? editor.render_values(), gradeBackend };
}

async function render(request: Request & { type: "render" }) {
  const generation = editor.generation();
  const { before, after, gradeBackend } = await renderLattices(generation);
  requireGeneration(generation);
  const latticeSize = resolution().working_size;
  const layout = sliceLayout();
  const jPrime = layout.jMin + request.slice * (layout.jMax - layout.jMin);
  // The displayed PNG is 256². Compute the expensive inverse appearance map
  // at half resolution and replicate the samples to keep slider interaction
  // responsive on the CPU fallback as well as on WebGPU.
  const sampleSide = Math.max(1, Math.ceil(request.side / 2));
  const positions = slicePositions(jPrime, sampleSide, layout);
  sliceRenderer ??= createSliceRenderer();
  const gpu = await sliceRenderer;
  requireGeneration(generation);
  let result: { before: Float32Array; after: Float32Array };
  let sliceBackend: Backend = "wasm";
  if (gpu) {
    try {
      const gpuBefore = Float32Array.from(before);
      const gpuAfter = Float32Array.from(after);
      result = await gpu.render(gpuBefore, gpuAfter, latticeSize, positions, sampleSide, sampleSide);
      sliceBackend = "webgpu";
    } catch {
      gpu.destroy();
      sliceRenderer = Promise.resolve(undefined);
      result = renderSliceCpu(before, after, latticeSize, positions, sampleSide, sampleSide);
    }
  } else result = renderSliceCpu(before, after, latticeSize, positions, sampleSide, sampleSide);
  requireGeneration(generation);
  const upscale = (source: Float32Array) => {
    if (sampleSide === request.side) return source;
    const output = new Float32Array(request.side * request.side * 4);
    for (let y = 0; y < request.side; y += 1) for (let x = 0; x < request.side; x += 1) {
      const from = 4 * (Math.floor(y * sampleSide / request.side) * sampleSide + Math.floor(x * sampleSide / request.side));
      const to = 4 * (y * request.side + x);
      output.set(source.subarray(from, from + 4), to);
    }
    return output;
  };
  result = { before: upscale(result.before), after: upscale(result.after) };
  const toRgb = (pixels: Float32Array) => {
    const rgb = new Float32Array((pixels.length / 4) * 3);
    for (let source = 0, target = 0; source < pixels.length; source += 4, target += 3) {
      rgb[target] = pixels[source];
      rgb[target + 1] = pixels[source + 1];
      rgb[target + 2] = pixels[source + 2];
    }
    return rgb;
  };
  const beforeRgb = editor.preview_rec2020(toRgb(result.before));
  const afterRgb = editor.preview_rec2020(toRgb(result.after));
  const maskOutsideDomain = (rgb: Float32Array, pixels: Float32Array) => {
    for (let pixel = 0; pixel < pixels.length / 4; pixel += 1) {
      if (pixels[4 * pixel + 3] !== 0) continue;
      const x = pixel % request.side;
      const y = Math.floor(pixel / request.side);
      const gray = (x + y) % 12 < 2 ? 0.04 : 0.012;
      rgb[3 * pixel] = gray;
      rgb[3 * pixel + 1] = gray;
      rgb[3 * pixel + 2] = gray;
    }
  };
  maskOutsideDomain(beforeRgb, result.before);
  maskOutsideDomain(afterRgb, result.after);
  const beforePng = rec2020PqPng(beforeRgb, request.side, request.side);
  const afterPng = rec2020PqPng(afterRgb, request.side, request.side);
  const transfers = [beforePng.buffer, afterPng.buffer, result.after.buffer] as ArrayBuffer[];
  if (cachedViewport?.generation !== generation) cachedViewport = { generation, points: Float32Array.from(editor.viewport_points()) };
  const viewport = Float32Array.from(cachedViewport.points);
  transfers.push(viewport.buffer);
  send(request, { type: "rendered", before: beforePng, after: afterPng, trace: result.after, viewport, gradeBackend, sliceBackend, sliceLayout: layout }, transfers);
}

function describe(error: unknown) { return error instanceof Error ? error.message : String(error); }

async function handle(request: Request) {
  try {
    switch (request.type) {
      case "load": {
        cancelFit();
        const info: CubeInfo = JSON.parse(editor.load_cube(request.text));
        cache = null;
        cachedSliceLayout = null;
        cachedViewport = null;
        positionCache.clear();
        send(request, { type: "loaded", info, name: request.name, controls: controls(), sliceLayout: sliceLayout() });
        break;
      }
      case "resolution":
        editor.set_resolution(request.kind, request.size);
        if (request.kind === "working") { cancelFit(); cache = null; }
        if (request.kind === "working") cachedViewport = null;
        send(request, { type: "resolution", kind: request.kind, info: resolution() });
        break;
      case "mode":
        cancelFit(); editor.set_mode(request.mode); cache = null; cachedViewport = null; reportControls(request); break;
      case "codec":
        cancelFit(); editor.set_codec(request.side, request.codec.gamut, request.codec.transfer, request.codec.eiStops);
        cache = null;
        cachedViewport = null;
        if (request.side === "input") { cachedSliceLayout = null; positionCache.clear(); }
        reportControls(request); break;
      case "edit": {
        cancelFit();
        cachedViewport = null;
        try {
          editor.set_controls(
            Uint32Array.from(request.edits, edit => edit.index),
            Float64Array.from(request.edits, edit => edit.value),
          );
          reportControls(request);
        } catch (error) {
          send(request, { type: "edit-rejected", controls: controls(), loss: editor.fit_loss() ?? null, message: describe(error), sliceLayout: sliceLayout() });
        }
        break;
      }
      case "reset":
        cancelFit(); cachedViewport = null; editor.reset_controls(); reportControls(request); break;
      case "fit": newFit(request); break;
      case "publish-fit": {
        const current = fit;
        if (!current || current.request.id !== request.fitId || current.request.revision !== request.revision) break;
        try {
          editor.publish_fit(current.token);
          fit = null;
          send(current.request, { type: "fitted", controls: controls(), loss: editor.fit_loss() ?? null, backend: current.backend, sliceLayout: sliceLayout() });
        } catch (error) {
          fit = null;
          send(current.request, { type: "error", operation: "fit", message: describe(error) });
        }
        break;
      }
      case "cancel": {
        cancelFit();
        send(request, { type: "cancelled" });
        break;
      }
      case "render": await render(request); break;
      case "export": send(request, { type: "exported", contents: editor.export_cube() }); break;
    }
  } catch (error) {
    send(request, { type: "error", operation: request.type, message: describe(error) });
  }
}

void (async () => {
  try {
    await initialize();
    editor = new LutEditor();
    worker.onmessage = event => { void handle(event.data); };
    send({ id: 0, revision: 0 }, { type: "ready", controls: controls(), sliceLayout: sliceLayout() });
  } catch (error) {
    send({ id: 0, revision: 0 }, { type: "error", operation: "init", message: describe(error) });
  }
})();
