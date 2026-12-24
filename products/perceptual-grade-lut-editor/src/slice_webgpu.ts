const WORKGROUP_SIZE = 64;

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
  dispatchWorkgroups(x: number): void;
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
    writeBuffer(buffer: Buffer, offset: number, data: Float32Array): void;
    submit(commands: object[]): void;
  };
};
type Gpu = { requestAdapter(): Promise<{ requestDevice(): Promise<Device> } | null> };

const SHADER = /* wgsl */ `
@group(0) @binding(0) var<storage, read> positions: array<vec4<f32>>;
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

@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let count = arrayLength(&positions);
  let index = id.x;
  if (index >= count) { return; }
  let position = positions[index];
  if (position.w == 0.0) {
    // Distinguish a masked sample from an unwritten, zero-filled buffer.
    let masked = vec4<f32>(0.0, 0.0, 0.0, -1.0);
    pixels[index] = masked;
    pixels[index + count] = masked;
    return;
  }
  pixels[index] = sampleLattice(before, position.xyz);
  pixels[index + count] = sampleLattice(after, position.xyz);
}
`;

type Lattice = Float32Array | Float64Array;

function checkSlice(before: Lattice, after: Lattice, latticeSize: number, positions: Float32Array, width: number, height: number): void {
  if (![17, 33, 65].includes(latticeSize) || before.length !== 3 * latticeSize ** 3 || after.length !== 3 * latticeSize ** 3) {
    throw new Error("The preview requires matching 17³, 33³, or 65³ RGB lattices.");
  }
  if (!Number.isInteger(width) || width < 1 || !Number.isInteger(height) || height < 1) {
    throw new Error("The preview dimensions must be positive integers.");
  }
  if (positions.length !== 4 * width * height) {
    throw new Error("The UCS slice requires one position and mask per pixel.");
  }
  for (let i = 0; i < positions.length; i += 4) {
    if (positions[i + 3] === 0) continue;
    if (positions[i + 3] !== 1 || !(positions[i] >= 0 && positions[i] <= 1 &&
        positions[i + 1] >= 0 && positions[i + 1] <= 1 && positions[i + 2] >= 0 && positions[i + 2] <= 1)) {
      throw new Error("The UCS slice contains an invalid lattice position.");
    }
  }
}

function rgba(cube: Float32Array, latticeSize: number): { data: Float32Array; bytesPerRow: number } {
  const bytesPerRow = Math.ceil(latticeSize * 16 / 256) * 256;
  const rowFloats = bytesPerRow / Float32Array.BYTES_PER_ELEMENT;
  const result = new Float32Array(rowFloats * latticeSize * latticeSize);
  for (let b = 0; b < latticeSize; b += 1) for (let g = 0; g < latticeSize; g += 1) for (let r = 0; r < latticeSize; r += 1) {
    const source = 3 * (r + latticeSize * (g + latticeSize * b));
    const target = rowFloats * (g + latticeSize * b) + 4 * r;
    result[target] = cube[source];
    result[target + 1] = cube[source + 1];
    result[target + 2] = cube[source + 2];
    result[target + 3] = 1;
  }
  return { data: result, bytesPerRow };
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
        { binding: 0, visibility: 4, buffer: { type: "read-only-storage" } },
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

  async render(before: Float32Array, after: Float32Array, latticeSize: number, positions: Float32Array, width: number, height: number): Promise<SlicePixels> {
    checkSlice(before, after, latticeSize, positions, width, height);
    if (!before.every(Number.isFinite) || !after.every(Number.isFinite)) {
      throw new Error("The lattice is outside WebGPU's finite float32 range.");
    }
    if (!this.valid) throw new Error("The WebGPU preview device is unavailable.");
    const { device } = this;
    const textures: Texture[] = [];
    const buffers: Buffer[] = [];
    const size = { width: latticeSize, height: latticeSize, depthOrArrayLayers: latticeSize };
    const pixelCount = width * height;
    const bytes = 2 * pixelCount * 4 * Float32Array.BYTES_PER_ELEMENT;
    let mapped = false;
    let readback: Buffer | undefined;
    try {
      for (const cube of [before, after]) {
        const texture = device.createTexture({ size, dimension: "3d", format: "rgba32float", usage: 2 | 4 });
        textures.push(texture);
        const packed = rgba(cube, latticeSize);
        device.queue.writeTexture({ texture }, packed.data, { bytesPerRow: packed.bytesPerRow, rowsPerImage: latticeSize }, size);
      }
      const coordinates = device.createBuffer({ size: positions.byteLength, usage: 8 | 128 });
      buffers.push(coordinates);
      device.queue.writeBuffer(coordinates, 0, positions);
      const output = device.createBuffer({ size: bytes, usage: 4 | 128 });
      buffers.push(output);
      readback = device.createBuffer({ size: bytes, usage: 1 | 8 });
      buffers.push(readback);
      const group = device.createBindGroup({ layout: this.layout, entries: [
        { binding: 0, resource: { buffer: coordinates } },
        { binding: 1, resource: textures[0].createView() },
        { binding: 2, resource: textures[1].createView() },
        { binding: 3, resource: { buffer: output } },
      ] });
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(pixelCount / WORKGROUP_SIZE));
      pass.end();
      encoder.copyBufferToBuffer(output, 0, readback, 0, bytes);
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(1);
      mapped = true;
      if (!this.valid) throw new Error("The WebGPU preview device was lost.");
      const result = new Float32Array(readback.getMappedRange());
      for (let i = 0; i < 2 * positions.length; i += 4) {
        const valid = positions[(i % positions.length) + 3];
        if (!Number.isFinite(result[i]) || !Number.isFinite(result[i + 1]) || !Number.isFinite(result[i + 2]) ||
            result[i + 3] !== (valid ? 1 : -1)) {
          throw new Error("The WebGPU preview did not produce a complete slice.");
        }
        result[i + 3] = valid;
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

export function renderSliceCpu(before: Lattice, after: Lattice, latticeSize: number, positions: Float32Array, width: number, height: number): SlicePixels {
  checkSlice(before, after, latticeSize, positions, width, height);
  const pixels = { before: new Float32Array(positions.length), after: new Float32Array(positions.length) };
  const pairs = [[before, pixels.before], [after, pixels.after]] as const;
  const last = latticeSize - 1;
  const offset = (r: number, g: number, b: number) => 3 * (r + latticeSize * (g + latticeSize * b));
  const mix = (lo: number, hi: number, t: number) => lo * (1 - t) + hi * t;
  for (let i = 0; i < positions.length; i += 4) {
    if (positions[i + 3] === 0) continue;
    const r = positions[i] * last, g = positions[i + 1] * last, b = positions[i + 2] * last;
    const r0 = Math.floor(r), g0 = Math.floor(g), b0 = Math.floor(b);
    const r1 = Math.min(r0 + 1, last), g1 = Math.min(g0 + 1, last), b1 = Math.min(b0 + 1, last);
    const c000 = offset(r0, g0, b0), c100 = offset(r1, g0, b0);
    const c010 = offset(r0, g1, b0), c110 = offset(r1, g1, b0);
    const c001 = offset(r0, g0, b1), c101 = offset(r1, g0, b1);
    const c011 = offset(r0, g1, b1), c111 = offset(r1, g1, b1);
    for (const [cube, output] of pairs) {
      for (let c = 0; c < 3; c += 1) {
        const x000 = mix(cube[c000 + c], cube[c100 + c], r - r0);
        const x010 = mix(cube[c010 + c], cube[c110 + c], r - r0);
        const x001 = mix(cube[c001 + c], cube[c101 + c], r - r0);
        const x011 = mix(cube[c011 + c], cube[c111 + c], r - r0);
        output[i + c] = mix(mix(x000, x010, g - g0), mix(x001, x011, g - g0), b - b0);
      }
      output[i + 3] = 1;
    }
  }
  return pixels;
}
