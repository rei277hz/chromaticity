import assert from "node:assert/strict";
import test from "node:test";
import { chromium } from "playwright-core";
import { createServer } from "vite";

const CHROMIUM = process.env.CHROMIUM;
if (!CHROMIUM) {
  throw new Error("CHROMIUM must point to the declared Buck browser executable.");
}

test("WebGPU image and slice appearance matches the official-table WASM path", { timeout: 60_000 }, async context => {
  const server = await createServer({ server: { host: "127.0.0.1", port: 0 } });
  await server.listen();
  let browser;
  context.after(async () => { await browser?.close(); await server.close(); });
  const address = server.httpServer?.address();
  assert.ok(address && typeof address !== "string");
  browser = await chromium.launch({
    executablePath: CHROMIUM,
    headless: true,
    args: ["--no-sandbox", "--disable-dev-shm-usage", "--enable-unsafe-webgpu", "--use-angle=swiftshader"],
  });
  const page = await browser.newPage();
  await page.goto(`http://127.0.0.1:${address.port}/`, { waitUntil: "networkidle" });
  const parity = await page.evaluate(async () => {
    const wasm = await import("/src/wasm/decomposition_pkg/modcam16_decomposition_wasm.js");
    await wasm.default();
    const core = await import("/src/wasm/pkg/modcam16_color_core.js");
    await core.default();
    const { SliceWebGpuRenderer } = await import("/src/slice_webgpu.ts");
    const renderer = new SliceWebGpuRenderer();
    if (!renderer.available) return null;
    const parameters = core.picker_gpu_parameters();
    const source = new Float32Array([.18, .18, .18, .5, .1, .05, .02, .3, .7, 1.2, .8, .25]);
    const results = [];
    for (const view of [1, 4, 2, 0, 5, 6, 7, 8]) for (const referenceWhiteEncodedAsLinear203 of [false, true]) {
      const gpu = await renderer.renderImage(parameters, view, "display-linear-xyz-d65", referenceWhiteEncodedAsLinear203, source);
      const cpu = wasm.image_picker_display_rgb_xyz_d65_batch(source, view, referenceWhiteEncodedAsLinear203);
      let maximum = 0;
      for (let index = 0; index < cpu.length; index += 1)
        maximum = Math.max(maximum, Math.abs(gpu[index] - cpu[index]));
      results.push({ view, referenceWhiteEncodedAsLinear203, maximum, length: gpu.length });
    }
    const sceneSource = new Float32Array([.18, .18, .18, .5, -.1, .05, 1.2, .8, .25]);
    const sceneResults = [];
    for (const view of [1, 4, 2, 0, 5, 6, 7, 8]) {
      const gpu = await renderer.renderImage(parameters, view, "scene-reference-aces", false, sceneSource);
      const cpu = wasm.image_picker_display_rgb_scene_ap0_batch(sceneSource, view);
      let maximum = 0;
      for (let index = 0; index < cpu.length; index += 1)
        maximum = Math.max(maximum, Math.abs(gpu[index] - cpu[index]));
      sceneResults.push({ view, maximum, length: gpu.length });
    }
    const width = 65, height = 65;
    const sliceResults = [];
    for (const j of [95, 150, 500]) for (const view of [1, 4, 2, 0, 5, 6, 7, 8]) {
      const gpuSlice = await renderer.render(parameters, view, j, width, height);
      const cpuSlice = core.picker_render_linear_rows(view, j, width, height, 0, height);
      let sliceMaximum = 0, alphaMismatches = 0, visible = 0;
      const mismatchSamples = [];
      for (let index = 0; index < cpuSlice.length; index += 4) {
        for (let channel = 0; channel < 3; channel++) {
          const difference = Math.abs(gpuSlice[index + channel] - cpuSlice[index + channel]);
          sliceMaximum = Math.max(sliceMaximum, difference);
        }
        if (Math.abs(gpuSlice[index + 3] - cpuSlice[index + 3]) > 1e-6) {
          alphaMismatches++;
          if (mismatchSamples.length < 8) mismatchSamples.push({
            x: (index / 4) % width,
            y: Math.floor(index / 4 / width),
            gpu: [...gpuSlice.slice(index, index + 4)],
            cpu: [...cpuSlice.slice(index, index + 4)],
          });
        }
        if (cpuSlice[index + 3] > .5 && cpuSlice.slice(index, index + 3).some(value => Math.abs(value) > 1e-9)) visible++;
      }
      sliceResults.push({ view, j, maximum: sliceMaximum, alphaMismatches, mismatchSamples, visible });
    }
    const caps = [];
    for (const view of [0, 1, 2, 4]) {
      const j = core.picker_j_hk_max(view);
      const peak = view === 0 || view === 2 ? 10 : 1;
      const gpu = await renderer.render(parameters, view, j, width, height);
      const cpu = core.picker_render_linear_rows(view, j, width, height, 0, height);
      for (const [backend, pixels] of [["WebGPU", gpu], ["WASM", cpu]]) {
        let visible = 0, nonwhite = 0;
        for (let i = 0; i < pixels.length; i += 4) {
          if (pixels[i + 3] === 0) continue;
          visible++;
          if (pixels[i] !== peak || pixels[i + 1] !== peak || pixels[i + 2] !== peak) nonwhite++;
        }
        caps.push({ view, j, backend, visible, nonwhite });
      }
    }
    return { images: results, sceneImages: sceneResults, slices: sliceResults, caps };
  });
  assert.ok(parity, "SwiftShader WebGPU adapter is required for parity coverage");
  for (const cap of parity.caps) {
    assert.ok(cap.visible > 0, JSON.stringify(cap));
    assert.equal(cap.nonwhite, 0, JSON.stringify(cap));
  }
  assert.equal(parity.images.length, 16);
  for (const result of parity.images) {
    assert.equal(result.length, 12);
    assert.ok(result.maximum < .002, JSON.stringify(result));
  }
  assert.equal(parity.sceneImages.length, 8);
  for (const result of parity.sceneImages) {
    assert.equal(result.length, 9);
    assert.ok(result.maximum < .002, JSON.stringify(result));
  }
  assert.equal(parity.slices.length, 24);
  for (const slice of parity.slices) {
    assert.equal(slice.alphaMismatches, 0, JSON.stringify(slice));
    if (slice.view < 5) {
      assert.ok(slice.visible > 0, JSON.stringify(slice));
    } else if (slice.j === 500) {
      assert.equal(slice.visible, 0, JSON.stringify(slice));
    }
    assert.ok(slice.maximum < .007, JSON.stringify(slice));
  }
  const at95 = new Map(parity.slices.filter(slice => slice.j === 95).map(slice => [slice.view, slice.visible]));
  assert.equal(at95.get(0), at95.get(1));
  assert.equal(at95.get(0), at95.get(2));
  assert.equal(at95.get(0), at95.get(4));
  assert.ok(at95.get(0) > at95.get(5));
  assert.ok(at95.get(6) > at95.get(5));
});
