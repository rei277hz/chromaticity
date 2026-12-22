declare module "*perceptual_grade_lut_editor_wasm.js" {
  export default function initialize(): Promise<unknown>;
  export function aces_gpu_parameters(): Float32Array;
  export class LutEditor {
    constructor();
    load_cube(text: string): string;
    set_resolution(kind: string, size: number): string;
    resolution_json(): string;
    set_mode(mode: string): void;
    set_codec(side: string, gamut: string, transfer: string, eiStops: number): void;
    controls_json(): string;
    fit_loss(): number | undefined;
    set_controls(indices: Uint32Array, values: Float64Array): void;
    reset_controls(): void;
    generation(): number;
    begin_fit(starts: number, maxSteps: number): number;
    fit_batch(token: number, rowBudget: number): string;
    fit_gpu_samples(token: number): Float32Array;
    fit_gpu_candidates(token: number, limit: number): Float32Array;
    check_fit_gpu_loss(token: number, loss: number): void;
    fit_gpu_results(token: number, losses: Float64Array): string;
    cancel_fit(token: number): boolean;
    export_cube(): string;
    imported_values(): Float64Array;
    render_values(): Float64Array;
    preview_rec2020(encodedRgb: Float32Array): Float32Array;
    render_gpu_scene(): Float32Array;
    render_gpu_parameters(): Float32Array;
    encode_gpu_render(generation: number, values: Float32Array): Float64Array;
  }
}
