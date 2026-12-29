/** Batched finite-difference objective evaluation for the accepted Grade model.
 *
 * The Rust worker supplies two vec4 values per lattice row. The first contains
 * the scene XYZ sample and the second contains the target UCS J′a′b′. Candidate
 * records use the 139-float layout from PreparedGrade.gpu_parameters. The shader
 * sums squared losses within each workgroup. The worker accumulates those
 * partial sums in Float64 and checks that every lattice vertex contributed.
 */

import grade from "./editor_grade.wgsl?raw";

const CANDIDATE_STRIDE = 139;
const WORKGROUP = 64;
const ROW_CHUNK = 8192;

type Buffer = { destroy(): void; mapAsync(mode: number): Promise<void>; getMappedRange(): ArrayBuffer; unmap(): void };
type Pass = { setPipeline(pipeline: object): void; setBindGroup(index: number, group: object): void; dispatchWorkgroups(x: number, y: number): void; end(): void };
type Encoder = { beginComputePass(): Pass; copyBufferToBuffer(source: Buffer, sourceOffset: number, target: Buffer, targetOffset: number, bytes: number): void; finish(): object };
type Device = {
  readonly lost: Promise<unknown>;
  destroy(): void;
  createBindGroupLayout(descriptor: object): object;
  createPipelineLayout(descriptor: object): object;
  createShaderModule(descriptor: object): object;
  createComputePipelineAsync(descriptor: object): Promise<object>;
  createBuffer(descriptor: object): Buffer;
  createBindGroup(descriptor: object): object;
  createCommandEncoder(): Encoder;
  queue: { writeBuffer(buffer: Buffer, offset: number, data: ArrayBuffer | Float32Array): void; submit(commands: object[]): void };
};
type Gpu = { requestAdapter(): Promise<{ requestDevice(): Promise<Device> } | null> };

// The expressions mirror model.rs. Candidate matrices, tone windows, Warp
// knots, tint intervals and appearance values are precomputed by Rust. The
// shader only applies those values to each row, which keeps finite differences
// in the worker independent from browser floating point implementation.
const SHADER = /* wgsl */ `
struct Settings { rows: u32, groups: u32, padding0: u32, padding1: u32 }
@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var<storage, read> samples: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> candidates: array<f32>;
@group(0) @binding(3) var<storage, read_write> losses: array<vec4<f32>>;
var<workgroup> partials: array<vec2<f32>, ${WORKGROUP}>;

${grade}
@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>,
    @builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
  let base = id.y*139u;
  var partial = vec2<f32>(0.0);
  if (id.x < settings.rows && candidates[base+138u] >= 0.5) {
    let sample_index = id.x + settings.padding0;
    let scene = samples[sample_index*2u].xyz;
    let target_value = samples[sample_index*2u+1u].xyz;
    let xyzd = apply(scene, base);
    if (finite3(xyzd)) {
      let value = ucs(xyzd);
      let d = value-target_value;
      let error = dot(d, d);
      if (abs(error) <= 3.402823466e38) { partial = vec2<f32>(error, 1.0); }
    }
  }
  partials[lane] = partial;
  workgroupBarrier();
  for (var stride = ${WORKGROUP / 2}u; stride > 0u; stride /= 2u) {
    if (lane < stride) { partials[lane] += partials[lane + stride]; }
    workgroupBarrier();
  }
  if (lane == 0u) { losses[group.y*settings.groups+group.x] = vec4<f32>(partials[0], 0.0, 1.0); }
}
`;

export class FitWebGpuScorer {
  private valid = true;
  private constructor(private readonly device: Device, private readonly layout: object, private readonly pipeline: object, private readonly samplesBuffer: Buffer, private readonly sampleRows: number) {
    void device.lost.then(() => { this.valid = false; });
  }

  static async create(samples: Float32Array): Promise<FitWebGpuScorer | undefined> {
    if (samples.length === 0 || samples.length % 8 !== 0 || !samples.every(Number.isFinite)) return undefined;
    const gpu = (globalThis.navigator as (Navigator & { gpu?: Gpu }) | undefined)?.gpu;
    let device: Device | undefined;
    try {
      const adapter = await gpu?.requestAdapter(); if (!adapter) return undefined;
      device = await adapter.requestDevice();
      const layout = device.createBindGroupLayout({ entries: [
        { binding: 0, visibility: 4, buffer: { type: "uniform" } },
        { binding: 1, visibility: 4, buffer: { type: "read-only-storage" } },
        { binding: 2, visibility: 4, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: 4, buffer: { type: "storage" } },
      ] });
      const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
      const module = device.createShaderModule({ code: SHADER });
      const pipeline = await device.createComputePipelineAsync({ layout: pipelineLayout, compute: { module, entryPoint: "main" } });
      const sampleBuffer = device.createBuffer({ size: samples.byteLength, usage: 8 | 128 });
      device.queue.writeBuffer(sampleBuffer, 0, samples);
      return new FitWebGpuScorer(device, layout, pipeline, sampleBuffer, samples.length / 8);
    } catch {
      device?.destroy(); return undefined;
    }
  }

  destroy(): void {
    this.valid = false;
    this.samplesBuffer.destroy();
    this.device.destroy();
  }

  async score(candidates: Float32Array, onProgress: (scoredCandidates: number) => boolean): Promise<Float64Array> {
    if (!this.valid || this.sampleRows === 0 || candidates.length === 0 || candidates.length % CANDIDATE_STRIDE !== 0
        || !candidates.every(Number.isFinite)) {
      throw new Error("Invalid GPU candidate batch");
    }
    const rows = this.sampleRows;
    const count = candidates.length / CANDIDATE_STRIDE;
    const totals = new Float64Array(count);
    const validRows = new Uint32Array(count);
    for (let offset = 0; offset < rows; offset += ROW_CHUNK) {
      const chunkRows = Math.min(ROW_CHUNK, rows - offset);
      const groups = Math.ceil(chunkRows / WORKGROUP);
      const parts = await this.dispatch(this.pipeline, this.samplesBuffer, candidates, chunkRows, count, groups * count, offset);
      for (let i = 0; i < count; i += 1) {
        let total = 0;
        let valid = 0;
        for (let group = 0; group < groups; group += 1) {
          const base = (i * groups + group) * 4;
          if (parts[base + 3] !== 1) throw new Error("The WebGPU fit dispatch did not complete");
          total += parts[base];
          valid += parts[base + 1];
        }
        totals[i] += total;
        validRows[i] += valid;
      }
      if (!onProgress(count * (offset + chunkRows) / rows)) throw new Error("WebGPU fit scoring was cancelled");
    }
    const result = new Float64Array(count);
    for (let i = 0; i < count; i += 1) {
      if (candidates[i * CANDIDATE_STRIDE + 138] < 0.5) {
        result[i] = 1.0e30;
      } else if (validRows[i] !== rows || !Number.isFinite(totals[i]) || totals[i] < 0) {
        throw new Error("The WebGPU fit did not produce a finite loss for each sample");
      } else {
        result[i] = totals[i] / rows;
      }
    }
    return result;
  }

  private async dispatch(pipeline: object, input: Buffer, candidates: Float32Array, rows: number, count: number, resultRows: number, rowOffset = 0): Promise<Float32Array> {
    const { device } = this;
    const buffers: Buffer[] = [];
    const create = (size: number, usage: number) => {
      const buffer = device.createBuffer({ size, usage });
      buffers.push(buffer);
      return buffer;
    };
    const groups = Math.ceil(rows / WORKGROUP);
    const outputBytes = resultRows * 16;
    let mapped: Buffer | undefined;
    try {
      const uniform = create(16, 8 | 64);
      const candidateBuffer = create(candidates.byteLength, 8 | 128);
      const output = create(outputBytes, 4 | 128);
      const readback = create(outputBytes, 1 | 8);
      device.queue.writeBuffer(candidateBuffer, 0, candidates);
      const data = new ArrayBuffer(16);
      const view = new DataView(data);
      view.setUint32(0, rows, true);
      view.setUint32(4, groups, true);
      view.setUint32(8, rowOffset, true);
      device.queue.writeBuffer(uniform, 0, data);
      const group = device.createBindGroup({ layout: this.layout, entries: [
        { binding: 0, resource: { buffer: uniform } },
        { binding: 1, resource: { buffer: input } },
        { binding: 2, resource: { buffer: candidateBuffer } },
        { binding: 3, resource: { buffer: output } },
      ] });
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(groups, count);
      pass.end();
      encoder.copyBufferToBuffer(output, 0, readback, 0, outputBytes);
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(1);
      mapped = readback;
      if (!this.valid) throw new Error("The WebGPU Grade device was lost");
      return new Float32Array(readback.getMappedRange().slice(0));
    } finally {
      mapped?.unmap();
      for (const buffer of buffers) buffer.destroy();
    }
  }
}
