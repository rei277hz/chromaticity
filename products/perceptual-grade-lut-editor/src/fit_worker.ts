import initialize, { aces_gpu_parameters, LutEditor } from "./wasm/grade_pkg/perceptual_grade_lut_editor_wasm.js";
import { FitWebGpuScorer } from "./fit_webgpu";
import { createSliceRenderer, renderSliceCpu, type SliceWebGpuRenderer } from "./slice_webgpu";
import { rec2020PqPng } from "./slice_png";
import type { Backend, Control, CubeInfo, FitProgress, Request, Response } from "./wasm_bridge";

const worker = self as unknown as { onmessage: ((event: MessageEvent<Request>) => void) | null; postMessage(message: Response, transfer?: Transferable[]): void };
const FIT_STARTS = 8;
const FIT_STEPS = 250;
const FIT_ROW_BUDGET = 2048;
const FIT_GPU_BATCH = 32;
const nextTurn = () => new Promise<void>(resolve => setTimeout(resolve, 0));

let editor: LutEditor;
let fit: { token: number } | null = null;
let cache: { generation: number; before: Float64Array; after: Float64Array; gradeBackend: Backend } | null = null;
let gradeRenderer: Promise<FitWebGpuScorer | undefined> | undefined;
let sliceRenderer: Promise<SliceWebGpuRenderer | undefined> | undefined;

function send(request: { id: number; revision: number }, payload: ResponsePayload, transfer?: Transferable[]) {
  worker.postMessage({ ...payload, id: request.id, revision: request.revision } as Response, transfer);
}

type ResponsePayload = Response extends infer Item ? Item extends Response ? Omit<Item, "id" | "revision"> : never : never;
const controls = (): Control[] => JSON.parse(editor.controls_json());
const resolution = (): CubeInfo => JSON.parse(editor.resolution_json());

function reportControls(request: Request) {
  send(request, { type: "controls", controls: controls(), loss: editor.fit_loss() ?? null });
}

function cancelFit() {
  if (fit) editor.cancel_fit(fit.token);
  fit = null;
}

function newFit(request: Request) {
  cancelFit();
  const current = { token: editor.begin_fit(FIT_STARTS, FIT_STEPS) };
  fit = current;
  void (async () => {
    let scorer: FitWebGpuScorer | undefined;
    let checked = false;
    try {
      // Device creation and readback may finish after the job is cancelled.
      // Only the current job can hand a result back to the Rust state.
      if ("gpu" in navigator) {
        try {
          const samples = editor.fit_gpu_samples(current.token);
          scorer = await FitWebGpuScorer.create(samples, aces_gpu_parameters());
        } catch {
          // Float32 input limits and adapter failures both use the CPU path.
        }
      }
      while (fit === current) {
        let backend: Backend = "wasm";
        let progress: FitProgress;
        if (scorer) {
          try {
            const candidates = editor.fit_gpu_candidates(current.token, FIT_GPU_BATCH);
            let losses: Float64Array<ArrayBufferLike> = new Float64Array(0);
            if (candidates.length) {
              losses = await scorer.score(candidates);
              if (fit !== current) return;
              if (!checked) {
                editor.check_fit_gpu_loss(current.token, losses[0]);
                checked = true;
              }
            }
            progress = JSON.parse(editor.fit_gpu_results(current.token, losses));
            backend = "webgpu";
          } catch {
            if (fit !== current) return;
            scorer.destroy();
            scorer = undefined;
            // Start CPU scoring from the same seeds. Losses accumulated at
            // different precision cannot be used in one line search.
            progress = JSON.parse(editor.fit_batch(current.token, FIT_ROW_BUDGET));
          }
        } else {
          progress = JSON.parse(editor.fit_batch(current.token, FIT_ROW_BUDGET));
        }
        if (progress.done) {
          fit = null;
          send(request, { type: "fitted", controls: controls(), loss: editor.fit_loss() ?? null, backend });
        } else {
          send(request, { type: "progress", fit: progress, backend });
          await nextTurn();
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
  const latticeSize = resolution().working_size;
  sliceRenderer ??= createSliceRenderer();
  const gpu = await sliceRenderer;
  requireGeneration(generation);
  let result: { before: Float32Array; after: Float32Array };
  let sliceBackend: Backend = "wasm";
  if (gpu) {
    try {
      const gpuBefore = Float32Array.from(before);
      const gpuAfter = Float32Array.from(after);
      result = await gpu.render(gpuBefore, gpuAfter, latticeSize, request.slice, request.side, request.side);
      sliceBackend = "webgpu";
    } catch {
      gpu.destroy();
      sliceRenderer = Promise.resolve(undefined);
      result = renderSliceCpu(before, after, latticeSize, request.slice, request.side, request.side);
    }
  } else result = renderSliceCpu(before, after, latticeSize, request.slice, request.side, request.side);
  requireGeneration(generation);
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
  const beforePng = rec2020PqPng(beforeRgb, request.side, request.side);
  const afterPng = rec2020PqPng(afterRgb, request.side, request.side);
  const transfers = [beforePng.buffer, afterPng.buffer, result.after.buffer] as ArrayBuffer[];
  send(request, { type: "rendered", before: beforePng, after: afterPng, trace: result.after, gradeBackend, sliceBackend }, transfers);
}

function describe(error: unknown) { return error instanceof Error ? error.message : String(error); }

async function handle(request: Request) {
  try {
    switch (request.type) {
      case "load": {
        cancelFit();
        const info: CubeInfo = JSON.parse(editor.load_cube(request.text));
        cache = null;
        send(request, { type: "loaded", info, name: request.name, controls: controls() });
        break;
      }
      case "resolution":
        editor.set_resolution(request.kind, request.size);
        if (request.kind === "working") { cancelFit(); cache = null; }
        send(request, { type: "resolution", kind: request.kind, info: resolution() });
        break;
      case "mode":
        cancelFit(); editor.set_mode(request.mode); reportControls(request); break;
      case "codec":
        cancelFit(); editor.set_codec(request.side, request.codec.gamut, request.codec.transfer, request.codec.eiStops);
        reportControls(request); break;
      case "edit": {
        cancelFit();
        try {
          editor.set_controls(
            Uint32Array.from(request.edits, edit => edit.index),
            Float64Array.from(request.edits, edit => edit.value),
          );
          reportControls(request);
        } catch (error) {
          send(request, { type: "edit-rejected", controls: controls(), loss: editor.fit_loss() ?? null, message: describe(error) });
        }
        break;
      }
      case "reset":
        cancelFit(); editor.reset_controls(); reportControls(request); break;
      case "fit": newFit(request); break;
      case "cancel": cancelFit(); send(request, { type: "cancelled" }); break;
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
    send({ id: 0, revision: 0 }, { type: "ready", controls: controls() });
  } catch (error) {
    send({ id: 0, revision: 0 }, { type: "error", operation: "init", message: describe(error) });
  }
})();
