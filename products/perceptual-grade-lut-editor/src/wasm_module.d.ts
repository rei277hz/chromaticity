declare module "*perceptual_grade_lut_editor_wasm.js" {
  export default function initialize(): Promise<unknown>;
  export class LutEditor {
    constructor();
    load_cube(text: string): string;
    set_resolution(kind: string, size: number): string;
    resolution_json(): string;
    set_codec(side: string, gamut: string, transfer: string, eiStops: number): void;
    controls_json(): string;
    fit_loss(): number | undefined;
    set_controls(indices: Uint32Array, values: Float64Array): void;
    reset_controls(): void;
    generation(): number;
    viewport_points(): Float32Array;
    begin_fit(maxSteps: number): number;
    fit_prepare_batch(token: number, rowBudget: number): string;
    fit_batch(token: number, rowBudget: number): string;
    fit_gpu_samples(token: number): Float32Array;
    fit_gpu_candidates(token: number, limit: number): Float32Array;
    fit_verify_gpu_batch(token: number, loss: number, rowBudget: number): string;
    fit_gpu_results(token: number, losses: Float64Array): string;
    fit_verify_best_batch(token: number, rowBudget: number): string;
    publish_fit(token: number): void;
    cancel_fit(token: number): boolean;
    export_cube(): string;
  }
}

declare module "*.wgsl?raw" {
  const source: string;
  export default source;
}
