export type FitMode = "open" | "display";
export type Gamut = "Rec.709" | "ACES AP1" | "ARRI Wide Gamut 3" | "DaVinci Wide Gamut" | "Sony S-Gamut3" | "Sony S-Gamut3.Cine";
export type Transfer = "Linear" | "Gamma 2.4" | "Cineon" | "S-Log3" | "ARRI LogC3" | "DaVinci Intermediate" | "ACEScct";
export type Codec = { gamut: Gamut; transfer: Transfer; eiStops: number };
export type Side = "input" | "output";
export type Control = { index: number; name: string; value: number; min: number; max: number; step: number; stage: string; default_value: number };
export type CubeInfo = { size: number; rows: number; source_size: number | null; source_1d_size: number | null; output_size: number; working_size: number; working_rows: number; one_d: boolean; range_min: [number, number, number]; range_max: [number, number, number]; assumed_range: boolean; video_in: boolean; video_out: boolean };
export type FitPhase = "preparing" | "gpu_setup" | "initial" | "gradient" | "search" | "gpu_verify" | "done";
export type FitProgress = { progress: number; phase: FitPhase; phase_progress: number | null; phase_candidates: number; step: number; max_steps: number; done: boolean; loss: number | null };
export type Backend = "webgpu" | "wasm";
export type SliceLayout = { jMin: number; jMax: number; abExtent: number };
export type Action =
  | { type: "load"; name: string; text: string }
  | { type: "resolution"; kind: "working" | "output"; size: number }
  | { type: "mode"; mode: FitMode }
  | { type: "codec"; side: Side; codec: Codec }
  | { type: "edit"; edits: Array<{ index: number; value: number }> }
  | { type: "reset" }
  | { type: "fit" }
  | { type: "publish-fit"; fitId: number }
  | { type: "cancel" }
  | { type: "render"; slice: number; side: number }
  | { type: "export" };
export type Request = Action & { id: number; revision: number };
export type Response = (
  | { type: "ready"; controls: Control[]; sliceLayout: SliceLayout }
  | { type: "loaded"; name: string; info: CubeInfo; controls: Control[]; sliceLayout: SliceLayout }
  | { type: "resolution"; kind: "working" | "output"; info: CubeInfo }
  | { type: "controls"; controls: Control[]; loss: number | null; sliceLayout: SliceLayout }
  | { type: "edit-rejected"; controls: Control[]; loss: number | null; message: string; sliceLayout: SliceLayout }
  | { type: "progress"; fit: FitProgress; backend: Backend }
  | { type: "fit-ready" }
  | { type: "fitted"; controls: Control[]; loss: number | null; backend: Backend; sliceLayout: SliceLayout }
  | { type: "cancelled" }
  | { type: "rendered"; gradeBackend: Backend; sliceBackend: Backend; sliceLayout: SliceLayout; before: Uint8Array; after: Uint8Array; trace: Float32Array; viewport: Float32Array }
  | { type: "exported"; contents: string }
  | { type: "error"; operation: "init" | Action["type"]; message: string }
) & { id: number; revision: number };

export const GAMUTS: readonly Gamut[] = ["Rec.709", "ACES AP1", "ARRI Wide Gamut 3", "DaVinci Wide Gamut", "Sony S-Gamut3", "Sony S-Gamut3.Cine"];
export const TRANSFERS: readonly Transfer[] = ["Linear", "Gamma 2.4", "Cineon", "S-Log3", "ARRI LogC3", "DaVinci Intermediate", "ACEScct"];
export const LOGC3_MIN = -Math.log2(5);
export const LOGC3_MAX = 1;
