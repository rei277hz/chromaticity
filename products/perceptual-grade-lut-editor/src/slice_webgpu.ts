const SIZE = 33;
const ROWS = SIZE ** 3;
const WORKGROUP_SIZE = 8;

export type SlicePixels = { before: Float32Array; after: Float32Array };

type Buffer = {
  destroy(): void;
  mapAsync(mode: number): Promise<void>;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
};
type Texture = { createView(): object; destroy(): void };
type Pass = {
  setPipeline(pipeline: object): void;
  setBindGroup(index: number, group: object): void;
  dispatchWorkgroups(x: number, y: number): void;
  end(): void;
};
type Encoder = {
  beginComputePass(): Pass;
  copyBufferToBuffer(source: Buffer, sourceOffset: number, target: Buffer, targetOffset: number, bytes: number): void;
  finish(): object;
};
type Device = {
  readonly lost: Promise<unknown>;
  destroy(): void;
  createBindGroupLayout(descriptor: object): object;
  createPipelineLayout(descriptor: object): object;
  createShaderModule(descriptor: object): object;
  createComputePipelineAsync(descriptor: object): Promise<object>;
  createTexture(descriptor: object): Texture;
  createBuffer(descriptor: object): Buffer;
  createBindGroup(descriptor: object): object;
  createCommandEncoder(): Encoder;
  queue: {
    writeTexture(destination: object, data: Float32Array, layout: object, size: object): void;
    writeBuffer(buffer: Buffer, offset: number, data: ArrayBuffer): void;
    submit(commands: object[]): void;
  };
};
type Gpu = { requestAdapter(): Promise<{ requestDevice(): Promise<Device> } | null> };

const SHADER = /* wgsl */ `
struct Settings {
  width: u32,
  height: u32,
  slice: f32,
  padding: u32,
}

@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var before: texture_3d<f32>;
@group(0) @binding(2) var after: texture_3d<f32>;
@group(0) @binding(3) var<storage, read_write> pixels: array<vec4<f32>>;

fn sampleLattice(cube: texture_3d<f32>, coordinate: vec3<f32>) -> vec4<f32> {
  let end = vec3<i32>(textureDimensions(cube, 0)) - vec3<i32>(1);
  let position = coordinate * vec3<f32>(end);
  let lo = vec3<i32>(floor(position));
  let hi = min(lo + vec3<i32>(1), end);
  let weight = fract(position);
  let loLo = mix(textureLoad(cube, lo, 0), textureLoad(cube, vec3<i32>(hi.x, lo.yz), 0), weight.x);
  let loHi = mix(textureLoad(cube, vec3<i32>(lo.x, hi.y, lo.z), 0), textureLoad(cube, vec3<i32>(hi.xy, lo.z), 0), weight.x);
  let hiLo = mix(textureLoad(cube, vec3<i32>(lo.xy, hi.z), 0), textureLoad(cube, vec3<i32>(hi.x, lo.y, hi.z), 0), weight.x);
  let hiHi = mix(textureLoad(cube, vec3<i32>(lo.x, hi.yz), 0), textureLoad(cube, hi, 0), weight.x);
  return mix(mix(loLo, loHi, weight.y), mix(hiLo, hiHi, weight.y), weight.z);
}

@compute @workgroup_size(${WORKGROUP_SIZE}, ${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x >= settings.width || id.y >= settings.height) { return; }
  let r = select(f32(id.x) / f32(max(settings.width - 1u, 1u)), 0.5, settings.width == 1u);
  let g = select(1.0 - f32(id.y) / f32(max(settings.height - 1u, 1u)), 0.5, settings.height == 1u);
  let position = vec3<f32>(r, g, settings.slice);
  let index = id.x + id.y * settings.width;
  pixels[index] = sampleLattice(before, position);
  pixels[index + settings.width * settings.height] = sampleLattice(after, position);
}
`;

type Lattice = Float32Array | Float64Array;

function checkSlice(before: Lattice, after: Lattice, slice: number, width: number, height: number): void {
  if (before.length !== 3 * ROWS || after.length !== 3 * ROWS) {
    throw new Error("The preview requires two 33³ RGB lattices.");
  }
  if (!Number.isInteger(width) || width < 1 || !Number.isInteger(height) || height < 1) {
    throw new Error("The preview dimensions must be positive integers.");
  }
  if (!Number.isFinite(slice) || slice < 0 || slice > 1) {
    throw new Error("The blue slice coordinate must be in [0, 1].");
  }
}

function rgba(cube: Float32Array): Float32Array {
  const result = new Float32Array(4 * ROWS);
  for (let row = 0; row < ROWS; row += 1) {
    result[4 * row] = cube[3 * row];
    result[4 * row + 1] = cube[3 * row + 1];
    result[4 * row + 2] = cube[3 * row + 2];
    result[4 * row + 3] = 1;
  }
  return result;
}

export class SliceWebGpuRenderer {
  private valid = true;

  private constructor(private readonly device: Device, private readonly layout: object, private readonly pipeline: object) {
    void device.lost.then(() => { this.valid = false; });
  }

  static async create(): Promise<SliceWebGpuRenderer | undefined> {
    const gpu = (globalThis.navigator as (Navigator & { gpu?: Gpu }) | undefined)?.gpu;
    let device: Device | undefined;
    try {
      const adapter = await gpu?.requestAdapter();
      if (!adapter) return undefined;
      device = await adapter.requestDevice();
      const layout = device.createBindGroupLayout({ entries: [
        { binding: 0, visibility: 4, buffer: { type: "uniform" } },
        { binding: 1, visibility: 4, texture: { sampleType: "unfilterable-float", viewDimension: "3d" } },
        { binding: 2, visibility: 4, texture: { sampleType: "unfilterable-float", viewDimension: "3d" } },
        { binding: 3, visibility: 4, buffer: { type: "storage" } },
      ] });
      const pipeline = await device.createComputePipelineAsync({
        layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
        compute: { module: device.createShaderModule({ code: SHADER }), entryPoint: "main" },
      });
      return new SliceWebGpuRenderer(device, layout, pipeline);
    } catch {
      device?.destroy();
      return undefined;
    }
  }

  destroy(): void {
    this.valid = false;
    this.device.destroy();
  }

  async render(before: Float32Array, after: Float32Array, slice: number, width: number, height: number): Promise<SlicePixels> {
    checkSlice(before, after, slice, width, height);
    if (!before.every(Number.isFinite) || !after.every(Number.isFinite)) {
      throw new Error("The lattice is outside WebGPU's finite float32 range.");
    }
    if (!this.valid) throw new Error("The WebGPU preview device is unavailable.");
    const { device } = this;
    const textures: Texture[] = [];
    const buffers: Buffer[] = [];
    const size = { width: SIZE, height: SIZE, depthOrArrayLayers: SIZE };
    const pixelCount = width * height;
    const bytes = 2 * pixelCount * 4 * Float32Array.BYTES_PER_ELEMENT;
    let mapped = false;
    let readback: Buffer | undefined;
    try {
      for (const cube of [before, after]) {
        const texture = device.createTexture({ size, dimension: "3d", format: "rgba32float", usage: 2 | 4 });
        textures.push(texture);
        device.queue.writeTexture({ texture }, rgba(cube), { bytesPerRow: SIZE * 16, rowsPerImage: SIZE }, size);
      }
      const settings = device.createBuffer({ size: 16, usage: 8 | 64 });
      buffers.push(settings);
      const configuration = new DataView(new ArrayBuffer(16));
      configuration.setUint32(0, width, true);
      configuration.setUint32(4, height, true);
      configuration.setFloat32(8, slice, true);
      device.queue.writeBuffer(settings, 0, configuration.buffer);
      const output = device.createBuffer({ size: bytes, usage: 4 | 128 });
      buffers.push(output);
      readback = device.createBuffer({ size: bytes, usage: 1 | 8 });
      buffers.push(readback);
      const group = device.createBindGroup({ layout: this.layout, entries: [
        { binding: 0, resource: { buffer: settings } },
        { binding: 1, resource: textures[0].createView() },
        { binding: 2, resource: textures[1].createView() },
        { binding: 3, resource: { buffer: output } },
      ] });
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(width / WORKGROUP_SIZE), Math.ceil(height / WORKGROUP_SIZE));
      pass.end();
      encoder.copyBufferToBuffer(output, 0, readback, 0, bytes);
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(1);
      mapped = true;
      if (!this.valid) throw new Error("The WebGPU preview device was lost.");
      const result = new Float32Array(readback.getMappedRange());
      for (let i = 0; i < result.length; i += 4) {
        if (!Number.isFinite(result[i]) || !Number.isFinite(result[i + 1]) || !Number.isFinite(result[i + 2]) || result[i + 3] < 0.99) {
          throw new Error("The WebGPU preview did not produce a complete slice.");
        }
      }
      return { before: result.slice(0, pixelCount * 4), after: result.slice(pixelCount * 4) };
    } finally {
      if (mapped) readback?.unmap();
      for (const buffer of buffers) buffer.destroy();
      for (const texture of textures) texture.destroy();
    }
  }
}

export const createSliceRenderer = () => SliceWebGpuRenderer.create();

export function renderSliceCpu(before: Lattice, after: Lattice, slice: number, width: number, height: number): SlicePixels {
  checkSlice(before, after, slice, width, height);
  const pixels = { before: new Float32Array(width * height * 4), after: new Float32Array(width * height * 4) };
  const z = slice * (SIZE - 1);
  const z0 = Math.floor(z);
  const z1 = Math.min(z0 + 1, SIZE - 1);
  const offset = (r: number, g: number, b: number) => 3 * (r + SIZE * (g + SIZE * b));
  const mix = (lo: number, hi: number, t: number) => lo * (1 - t) + hi * t;
  const sample = (cube: Lattice, output: Float32Array) => {
    for (let y = 0; y < height; y += 1) {
      const g = (height === 1 ? 0.5 : 1 - y / (height - 1)) * (SIZE - 1);
      const g0 = Math.floor(g);
      const g1 = Math.min(g0 + 1, SIZE - 1);
      for (let x = 0; x < width; x += 1) {
        const r = (width === 1 ? 0.5 : x / (width - 1)) * (SIZE - 1);
        const r0 = Math.floor(r);
        const r1 = Math.min(r0 + 1, SIZE - 1);
        const channel = 4 * (x + y * width);
        const c000 = offset(r0, g0, z0);
        const c100 = offset(r1, g0, z0);
        const c010 = offset(r0, g1, z0);
        const c110 = offset(r1, g1, z0);
        const c001 = offset(r0, g0, z1);
        const c101 = offset(r1, g0, z1);
        const c011 = offset(r0, g1, z1);
        const c111 = offset(r1, g1, z1);
        for (let c = 0; c < 3; c += 1) {
          const x000 = mix(cube[c000 + c], cube[c100 + c], r - r0);
          const x010 = mix(cube[c010 + c], cube[c110 + c], r - r0);
          const x001 = mix(cube[c001 + c], cube[c101 + c], r - r0);
          const x011 = mix(cube[c011 + c], cube[c111 + c], r - r0);
          output[channel + c] = mix(mix(x000, x010, g - g0), mix(x001, x011, g - g0), z - z0);
        }
        output[channel + 3] = 1;
      }
    }
  };
  sample(before, pixels.before);
  sample(after, pixels.after);
  return pixels;
}
