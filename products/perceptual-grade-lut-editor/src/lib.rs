//! Rust/WASM state and numerical boundary for the browser LUT editor.

mod codec;
mod cube;
mod fit;
mod model;

use std::fmt::Write as _;
use std::collections::HashSet;
use wasm_bindgen::prelude::*;

use codec::Codec;
use cube::{Cube, Domain, SUPPORTED_SIZES};
use fit::{Fit, Sample, Triple};
use model::{controls, safe_white, signed_j_a, slope_bound, ucs, xyz_from_ucs, PreparedGrade};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode { Open, Display }

impl Mode {
    fn display(self) -> bool { self == Self::Display }
    fn index(self) -> usize { usize::from(self.display()) }
    fn name(self) -> &'static str { if self.display() { "display" } else { "open" } }
}

struct GradeState {
    values: Vec<f64>,
    loss: Option<f64>,
}

impl GradeState {
    fn new(mode: Mode) -> Self {
        Self { values: controls(mode.display()).into_iter().map(|c| c.value).collect(), loss: None }
    }
}

#[wasm_bindgen]
pub struct LutEditor {
    mode: Mode,
    input: Codec,
    output: Codec,
    cube: Option<Cube>,
    source_uploaded: bool,
    output_size: usize,
    modes: [GradeState; 2],
    generation: u32,
    fit_serial: u32,
    fit: Option<Fit>,
    viewport_sources: Option<Vec<Triple>>,
}

fn js_error(message: impl AsRef<str>) -> JsValue { JsValue::from_str(message.as_ref()) }
fn finite(v: Triple) -> bool { v.into_iter().all(f64::is_finite) }

#[wasm_bindgen]
impl LutEditor {
    #[wasm_bindgen(constructor)]
    pub fn new() -> LutEditor {
        LutEditor {
            mode: Mode::Open,
            input: Codec::parse("Rec.709", "Cineon", 0.0).expect("built-in input codec"),
            output: Codec::parse("Rec.709", "Gamma 2.4", 0.0).expect("built-in output codec"),
            cube: Some(Cube::identity(SUPPORTED_SIZES[1])),
            source_uploaded: false,
            output_size: SUPPORTED_SIZES[1],
            modes: [GradeState::new(Mode::Open), GradeState::new(Mode::Display)],
            generation: 0,
            fit_serial: 0,
            fit: None,
            viewport_sources: None,
        }
    }

    pub fn load_cube(&mut self, text: &str) -> Result<String, JsValue> {
        let cube = Cube::parse(text).map_err(js_error)?;
        let range = cube.range();
        let assumed_range = cube.declared_range.is_none();
        let source_size = cube.source_size();
        let source_1d_size = cube.source_1d_size();
        let output_size = source_size.filter(|size| SUPPORTED_SIZES.contains(size)).unwrap_or(cube.size);
        let (video_in, video_out) = cube.video_flags();
        self.cube = Some(cube);
        self.viewport_sources = None;
        self.source_uploaded = true;
        self.output_size = output_size;
        self.modes = [GradeState::new(Mode::Open), GradeState::new(Mode::Display)];
        self.changed();
        Ok(format!(
            "{{\"size\":{},\"rows\":{},\"working_size\":{},\"working_rows\":{},\"source_size\":{},\"source_1d_size\":{},\"output_size\":{output_size},\"range_min\":{},\"range_max\":{},\"assumed_range\":{assumed_range},\"one_d\":{},\"video_in\":{video_in},\"video_out\":{video_out},\"generation\":{}}}",
            self.cube.as_ref().unwrap().size,
            self.cube.as_ref().unwrap().values.len(),
            self.cube.as_ref().unwrap().size,
            self.cube.as_ref().unwrap().values.len(),
            source_size.map_or_else(|| "null".to_owned(), |size| size.to_string()),
            source_1d_size.map_or_else(|| "null".to_owned(), |size| size.to_string()),
            array_json(range.min),
            array_json(range.max),
            self.cube.as_ref().unwrap().has_one_d(),
            self.generation
        ))
    }

    pub fn set_resolution(&mut self, kind: &str, size: u32) -> Result<String, JsValue> {
        let size = size as usize;
        if !SUPPORTED_SIZES.contains(&size) { return Err(js_error("Resolution must be 17, 33, or 65")); }
        match kind {
            "working" => {
                let changed = {
                    let cube = self.cube.as_mut().ok_or_else(|| js_error("Load a cube before changing resolution"))?;
                    if cube.size == size { false } else { cube.resample(size).map_err(js_error)?; true }
                };
                if changed {
                    for mode in &mut self.modes { mode.loss = None; }
                    self.changed();
                }
            }
            "output" => {
                self.output_size = size;
            }
            _ => return Err(js_error("Resolution kind must be working or output")),
        }
        Ok(self.resolution_json())
    }

    pub fn resolution_json(&self) -> String { self.resolution_metadata() }

    pub fn set_mode(&mut self, mode: &str) -> Result<(), JsValue> {
        let mode = match mode {
            "open" => Mode::Open,
            "display" => Mode::Display,
            _ => return Err(js_error("Mode must be open or display")),
        };
        if mode != self.mode {
            self.mode = mode;
            self.changed();
        }
        Ok(())
    }

    pub fn set_codec(&mut self, side: &str, gamut: &str, transfer: &str, ei_stops: f64) -> Result<(), JsValue> {
        let codec = Codec::parse(gamut, transfer, ei_stops).map_err(js_error)?;
        let current = match side {
            "input" => &mut self.input,
            "output" => &mut self.output,
            _ => return Err(js_error("Codec side must be input or output")),
        };
        if *current != codec {
            *current = codec;
            if side == "input" { self.viewport_sources = None; }
            for mode in &mut self.modes { mode.loss = None; }
            self.changed();
        }
        Ok(())
    }

    pub fn controls_json(&self) -> String {
        let mut json = String::from("[");
        let values = &self.state().values;
        for c in controls(self.mode.display()) {
            let i = c.index;
            if i > 0 { json.push(','); }
            let (mut min, mut max) = (c.min, c.max);
            match i {
                9 => max = max.min(values[10].next_down()),
                10 => min = min.max(values[9].next_up()),
                61 => { max = slope_bound(values[60]); min = -max; }
                _ => {}
            }
            let _ = write!(
                json,
                "{{\"index\":{i},\"name\":\"{}\",\"value\":{},\"min\":{min},\"max\":{max},\"step\":{},\"stage\":\"{}\",\"default_value\":{}}}",
                c.name, values[i], c.step, c.stage, c.value
            );
        }
        json.push(']');
        json
    }

    pub fn set_control(&mut self, index: u32, value: f64) -> Result<(), JsValue> {
        self.set_controls(&[index], &[value])
    }

    pub fn set_controls(&mut self, indices: &[u32], values: &[f64]) -> Result<(), JsValue> {
        if indices.len() != values.len() { return Err(js_error("Control edit arrays must have equal lengths")); }
        let mode = self.mode;
        let specs = controls(mode.display());
        let mut next = self.state().values.clone();
        for (&i, &value) in indices.iter().zip(values) {
            let index = i as usize;
            let c = specs.get(index).ok_or_else(|| js_error("Control is unavailable in this mode"))?;
            if !value.is_finite() { return Err(js_error("Control value must be finite")); }
            next[index] = value.clamp(c.min, c.max);
        }
        let white = safe_white([next[1], next[2]]);
        next[1..3].copy_from_slice(&white);
        next[10] = next[10].max(next[9].next_up());
        let slope = slope_bound(next[60]);
        next[61] = next[61].clamp(-slope, slope);
        if PreparedGrade::new(&next, mode.display()).is_none() {
            return Err(js_error("Warp destinations must remain ordered around one hue turn"));
        }
        if next != self.state().values {
            self.modes[mode.index()] = GradeState { values: next, loss: None };
            self.changed();
        }
        Ok(())
    }

    pub fn reset_controls(&mut self) {
        self.modes[self.mode.index()] = GradeState::new(self.mode);
        self.changed();
    }

    pub fn generation(&self) -> u32 { self.generation }

    pub fn fit_loss(&self) -> Option<f64> { self.state().loss }

    pub fn begin_fit(&mut self, max_steps: u32) -> Result<u32, JsValue> {
        if !self.source_uploaded { return Err(js_error("Load a source LUT before fitting controls")); }
        let rows = self.cube()?.values.len();
        self.fit_serial = self.fit_serial.wrapping_add(1);
        let token = self.fit_serial;
        self.fit = Some(Fit::preparing(token, self.generation, self.mode.display(), rows, max_steps));
        Ok(token)
    }

    pub fn fit_prepare_batch(&mut self, token: u32, row_budget: u32) -> Result<String, JsValue> {
        let start = self.fit_mut(token)?.prepared_rows();
        let budget = (row_budget as usize).clamp(1, 65_536);
        let cube = self.cube()?;
        let end = start.saturating_add(budget).min(cube.values.len());
        let input = self.input;
        let output = self.output;
        let mut samples = Vec::with_capacity(end.saturating_sub(start));
        for (i, &target) in cube.values[start..end].iter().enumerate() {
            let row = start + i;
            let scene = input.decode(cube.coordinate(row));
            let target = ucs(output.decode(target));
            if !finite(scene) || !finite(target) {
                return Err(js_error(format!("RGB row {} cannot be represented using the selected codecs", row + 1)));
            }
            samples.push(Sample { scene, target });
        }
        let fit = self.fit_mut(token)?;
        fit.append_samples(samples).map_err(js_error)?;
        Ok(fit.progress())
    }

    pub fn fit_batch(&mut self, token: u32, row_budget: u32) -> Result<String, JsValue> {
        let fit = self.fit_mut(token)?;
        fit.cpu_batch(row_budget as usize);
        Ok(fit.progress())
    }

    pub fn fit_gpu_samples(&mut self, token: u32) -> Result<Vec<f32>, JsValue> {
        self.fit_mut(token)?.gpu_samples().map_err(js_error)
    }

    pub fn fit_gpu_candidates(&mut self, token: u32, limit: u32) -> Result<Vec<f32>, JsValue> {
        self.fit_mut(token)?.gpu_candidates(limit as usize).map_err(js_error)
    }

    pub fn fit_verify_gpu_batch(&mut self, token: u32, loss: f64, row_budget: u32) -> Result<String, JsValue> {
        let fit = self.fit_mut(token)?;
        fit.verify_gpu_batch(loss, row_budget as usize).map_err(js_error)?;
        Ok(fit.progress())
    }

    pub fn fit_gpu_results(&mut self, token: u32, losses: &[f64]) -> Result<String, JsValue> {
        let fit = self.fit_mut(token)?;
        fit.gpu_results(losses).map_err(js_error)?;
        Ok(fit.progress())
    }

    pub fn fit_verify_best_batch(&mut self, token: u32, row_budget: u32) -> Result<String, JsValue> {
        let fit = self.fit_mut(token)?;
        fit.verify_best_batch(row_budget as usize).map_err(js_error)?;
        Ok(fit.progress())
    }

    // The editor acknowledges the finished job only if it is still wanted.
    pub fn publish_fit(&mut self, token: u32) -> Result<(), JsValue> {
        let (loss, values) = self.fit_mut(token)?.verified_best().map_err(js_error)?;
        self.modes[self.mode.index()] = GradeState { values, loss: Some(loss) };
        self.changed();
        Ok(())
    }

    pub fn cancel_fit(&mut self, token: u32) -> bool {
        if self.fit.as_ref().is_some_and(|job| job.token == token) {
            self.fit = None;
            true
        } else { false }
    }

    pub fn imported_values(&self) -> Result<Vec<f64>, JsValue> {
        Ok(self.cube()?.values.iter().flatten().copied().collect())
    }

    pub fn render_values(&self) -> Result<Vec<f64>, JsValue> {
        self.render().map(|v| v.into_iter().flatten().collect())
    }

    pub fn preview_rec2020(&self, encoded_rgb: &[f32]) -> Result<Vec<f32>, JsValue> {
        if encoded_rgb.len() % 3 != 0 {
            return Err(js_error("Preview colors must contain complete RGB triples"));
        }
        let mut output = Vec::with_capacity(encoded_rgb.len());
        for color in encoded_rgb.chunks_exact(3) {
            let encoded = [f64::from(color[0]), f64::from(color[1]), f64::from(color[2])];
            if !finite(encoded) {
                return Err(js_error("Preview contains a non-finite encoded RGB value"));
            }
            let rec2020 = self.output.decode_to_rec2020(encoded);
            if !finite(rec2020) || rec2020.iter().any(|&v| !(v as f32).is_finite()) {
                return Err(js_error("Output codec cannot represent a preview color"));
            }
            output.extend(rec2020.into_iter().map(|v| v as f32));
        }
        Ok(output)
    }

    /// Return `[minimum J′, maximum J′, symmetric a′/b′ extent]` for the full
    /// encoded input domain. The small margin keeps sampled boundary colors
    /// visible despite the finite bounds-estimation grid.
    pub fn ucs_bounds(&self) -> Result<Vec<f64>, JsValue> {
        const GRID: usize = 17;
        let range = self.cube()?.range();
        let mut j_min = f64::INFINITY;
        let mut j_max = f64::NEG_INFINITY;
        let mut ab_extent: f64 = 0.;
        for b in 0..GRID {
            for g in 0..GRID {
                for r in 0..GRID {
                    let index = [r, g, b];
                    let encoded = std::array::from_fn(|channel| {
                        let t = index[channel] as f64 / (GRID - 1) as f64;
                        range.min[channel] * (1. - t) + range.max[channel] * t
                    });
                    let coordinates = ucs(self.input.decode(encoded));
                    if !finite(coordinates) {
                        return Err(js_error("The input codec cannot produce finite modCAM16-UCS bounds"));
                    }
                    j_min = j_min.min(coordinates[0]);
                    j_max = j_max.max(coordinates[0]);
                    ab_extent = ab_extent.max(coordinates[1].abs()).max(coordinates[2].abs());
                }
            }
        }
        let j_margin = ((j_max - j_min) / (GRID - 1) as f64).max(1.0e-3);
        let ab_margin = (ab_extent / (GRID - 1) as f64).max(1.0e-3);
        Ok(vec![j_min - j_margin, j_max + j_margin, (ab_extent + ab_margin).max(1.0e-3)])
    }

    /// Return interleaved source and destination modCAM16-UCS positions for
    /// the fixed gamut-aware viewport sample set.
    pub fn viewport_points(&mut self) -> Result<Vec<f32>, JsValue> {
        let sources = if let Some(sources) = &self.viewport_sources {
            sources.clone()
        } else {
            let sources = self.build_viewport_sources()?;
            self.viewport_sources = Some(sources.clone());
            sources
        };
        let cube = self.cube()?;
        let grade = self.grade()?;
        let mut result = Vec::with_capacity(sources.len() * 6);
        for source in sources {
            let xyz = xyz_from_ucs(source).ok_or_else(|| js_error("Viewport source UCS coordinate could not be decoded"))?;
            let encoded = self.input.encode(xyz);
            let lut_rgb = cube.sample_tetrahedral(encoded);
            let lut_xyz = self.output.decode(lut_rgb);
            let destination_xyz = if self.mode.display() || !self.source_uploaded { grade.apply(lut_xyz) } else { lut_xyz };
            let (from, to) = if self.mode.display() { (ucs(lut_xyz), ucs(destination_xyz)) } else { (source, ucs(destination_xyz)) };
            if !finite(from) || !finite(to) || from.iter().chain(to.iter()).any(|value| !(*value as f32).is_finite()) {
                return Err(js_error("Viewport Grade produced a non-finite UCS position"));
            }
            result.extend(from.into_iter().chain(to).map(|value| value as f32));
        }
        Ok(result)
    }

    /// Return RGBA tuples containing normalized LUT input coordinates and a
    /// validity mask for a constant-J′ plane. `ab_extent` is shared by both
    /// chroma axes so the rendered UCS geometry remains undistorted.
    pub fn slice_positions(&self, j_prime: f64, width: u32, height: u32, ab_extent: f64) -> Result<Vec<f32>, JsValue> {
        if !j_prime.is_finite() || !ab_extent.is_finite() || ab_extent <= 0. {
            return Err(js_error("The J′ coordinate must be finite and the UCS chroma extent must be positive"));
        }
        let width = width as usize;
        let height = height as usize;
        if width == 0 || height == 0 {
            return Err(js_error("The UCS slice dimensions must be positive"));
        }
        let count = width.checked_mul(height).ok_or_else(|| js_error("The slice dimensions are too large"))?;
        let values = count.checked_mul(4).ok_or_else(|| js_error("The slice dimensions are too large"))?;
        let mut positions = Vec::new();
        positions.try_reserve_exact(values).map_err(|_| js_error("The UCS slice is too large to allocate"))?;
        let range = self.cube()?.range();
        for y in 0..height {
            let b_prime = if height == 1 { 0. } else { ab_extent * (1. - 2. * y as f64 / (height - 1) as f64) };
            for x in 0..width {
                let a_prime = if width == 1 { 0. } else { ab_extent * (2. * x as f64 / (width - 1) as f64 - 1.) };
                let xyz = xyz_from_ucs([j_prime, a_prime, b_prime]);
                let encoded = match xyz {
                    Some(xyz) => self.input.encode(xyz),
                    None => {
                        positions.extend_from_slice(&[0., 0., 0., 0.]);
                        continue;
                    }
                };
                if !finite(encoded) {
                    positions.extend_from_slice(&[0., 0., 0., 0.]);
                    continue;
                }
                let mut normalized = [0.; 3];
                let mut valid = true;
                for channel in 0..3 {
                    let span = range.max[channel] - range.min[channel];
                    let tolerance = 1.0e-9 * (1. + range.min[channel].abs().max(range.max[channel].abs()));
                    if encoded[channel] < range.min[channel] - tolerance || encoded[channel] > range.max[channel] + tolerance {
                        valid = false;
                        break;
                    }
                    normalized[channel] = ((encoded[channel] - range.min[channel]) / span).clamp(0., 1.);
                }
                if valid {
                    positions.extend(normalized.map(|coordinate| coordinate as f32));
                    positions.push(1.);
                } else {
                    positions.extend_from_slice(&[0., 0., 0., 0.]);
                }
            }
        }
        Ok(positions)
    }

    pub fn render_gpu_scene(&self) -> Result<Vec<f32>, JsValue> {
        let cube = self.cube()?;
        let mut output = Vec::with_capacity(cube.values.len() * 4);
        for i in 0..cube.values.len() {
            let xyz = self.input.decode(cube.coordinate(i)).map(|v| v as f32);
            if !xyz.iter().all(|v| v.is_finite()) {
                return Err(js_error("Lattice cannot be represented by WebGPU float32"));
            }
            output.extend(xyz);
            output.push(0.0);
        }
        Ok(output)
    }

    pub fn render_gpu_parameters(&self) -> Result<Vec<f32>, JsValue> {
        self.grade().map(|grade| grade.gpu_parameters().to_vec())
    }

    pub fn encode_gpu_render(&self, generation: u32, values: &[f32]) -> Result<Vec<f64>, JsValue> {
        if generation != self.generation { return Err(js_error("GPU render belongs to an older Grade")); }
        let cube = self.cube()?;
        let rows = cube.values.len();
        if values.len() != rows * 4 { return Err(js_error("Expected one GPU result per working LUT vertex")); }
        let grade = self.grade()?;
        // Check the corners and a regular grid of interior colors before publishing.
        let size = cube.size;
        let last = size - 1;
        for b in [0, last / 2, last] {
            for g in [0, last / 2, last] {
                for r in [0, last / 2, last] {
                    let row = r + size * (g + size * b);
                    let reference = grade.apply(self.input.decode(cube.coordinate(row)));
                    if !finite(reference) || reference.into_iter().enumerate().any(|(i, x)| {
                        (f64::from(values[4 * row + i]) - x).abs() > 2e-5 + 2e-3 * x.abs()
                    }) {
                        return Err(js_error("WebGPU Grade did not match the Rust reference"));
                    }
                }
            }
        }
        let mut output = Vec::with_capacity(rows * 3);
        for v in values.chunks_exact(4) {
            let xyz = [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])];
            if v[3] != 1.0 || !finite(xyz) { return Err(js_error("WebGPU returned an incomplete or non-finite Grade lattice")); }
            let encoded = self.output.encode(xyz);
            if !finite(encoded) { return Err(js_error("Output codec cannot represent the current Grade")); }
            output.extend(encoded);
        }
        Ok(output)
    }

    pub fn export_cube(&self) -> Result<String, JsValue> {
        let values = self.render_grid(self.output_size)?;
        let (input_gamut, input_transfer, input_ei) = self.input.metadata();
        let (output_gamut, output_transfer, output_ei) = self.output.metadata();
        let comments = [
            format!("Perceptual Grade LUT Editor, mode {}", self.mode.name()),
            format!("Input {input_gamut} / {input_transfer}, EI offset {input_ei} stops"),
            format!("Output {output_gamut} / {output_transfer}, EI offset {output_ei} stops"),
        ];
        self.cube()?.export(self.output_size, &comments, &values).map_err(js_error)
    }

    pub fn render_json(&self) -> Result<String, JsValue> { self.export_cube() }
}

impl LutEditor {
    fn build_viewport_sources(&self) -> Result<Vec<Triple>, JsValue> {
        const BOUNDS_GRID: usize = 17;
        const LIGHTNESS_LEVELS: usize = 9;
        const RADIAL_LEVELS: usize = 9;
        const HUE_COUNTS: [usize; 8] = [8, 16, 16, 32, 32, 32, 64, 64];
        let cube = self.cube()?;
        let domain = cube.range();
        let mut j_min = f64::INFINITY;
        let mut j_max = f64::NEG_INFINITY;
        let mut radius_max: f64 = 0.;
        let mut has_negative_j = false;
        for b in 0..BOUNDS_GRID {
            for g in 0..BOUNDS_GRID {
                for r in 0..BOUNDS_GRID {
                    let indexes = [r, g, b];
                    let encoded = [0, 1, 2].map(|channel| {
                        let t = indexes[channel] as f64 / (BOUNDS_GRID - 1) as f64;
                        domain.min[channel] * (1. - t) + domain.max[channel] * t
                    });
                    let position = ucs(self.input.decode(encoded));
                    if !finite(position) { return Err(js_error("Input gamut could not be mapped to finite UCS bounds")); }
                    has_negative_j |= position[0] < 0.;
                    if position[0] >= 0. {
                        j_min = j_min.min(position[0]);
                        j_max = j_max.max(position[0]);
                        radius_max = radius_max.max(position[1].hypot(position[2]));
                    }
                }
            }
        }
        if !j_max.is_finite() || !radius_max.is_finite() || j_max <= 0. || radius_max <= 0. {
            return Err(js_error("Selected input gamut has no usable nonnegative-J_A viewport volume"));
        }
        if has_negative_j { j_min = 0.; } else { j_min = j_min.max(0.); }
        let in_domain = |point: Triple| -> bool {
            let Some(xyz) = xyz_from_ucs(point) else { return false; };
            if signed_j_a(xyz) < -1.0e-10 { return false; }
            let encoded = self.input.encode(xyz);
            finite(encoded) && (0..3).all(|channel| {
                let tolerance = 1.0e-8 * (1. + domain.min[channel].abs().max(domain.max[channel].abs()));
                encoded[channel] >= domain.min[channel] - tolerance && encoded[channel] <= domain.max[channel] + tolerance
            })
        };
        let mut samples = Vec::new();
        let mut seen = HashSet::new();
        let mut add = |point: Triple| {
            if in_domain(point) {
                let key = point.map(|value| (value * 100_000.).round() as i64);
                if seen.insert(key) { samples.push(point); }
            }
        };
        for j_index in 0..LIGHTNESS_LEVELS {
            let j = j_min + (j_max - j_min) * j_index as f64 / (LIGHTNESS_LEVELS - 1) as f64;
            add([j, 0., 0.]);
            for radial_index in 1..RADIAL_LEVELS {
                let radius = radius_max * radial_index as f64 / (RADIAL_LEVELS - 1) as f64;
                let hue_count = HUE_COUNTS[radial_index - 1];
                for hue_index in 0..hue_count {
                    let hue = std::f64::consts::TAU * hue_index as f64 / hue_count as f64;
                    add([j, radius * hue.cos(), radius * hue.sin()]);
                }
            }
            // Add one actual gamut boundary point per hue ray. The regular rings
            // remain circular and are simply clipped where they leave the gamut.
            for hue_index in 0..64 {
                let hue = std::f64::consts::TAU * hue_index as f64 / 64.;
                const BOUNDARY_SCAN: usize = 32;
                let mut previous_radius = 0.;
                let mut previous_inside = in_domain([j, 0., 0.]);
                for step in 1..=BOUNDARY_SCAN {
                    let radius = radius_max * 1.5 * step as f64 / BOUNDARY_SCAN as f64;
                    let inside = in_domain([j, radius * hue.cos(), radius * hue.sin()]);
                    if previous_inside != inside {
                        let (mut inside_radius, mut outside_radius) = if previous_inside { (previous_radius, radius) } else { (radius, previous_radius) };
                        for _ in 0..24 {
                            let middle = (inside_radius + outside_radius) * 0.5;
                            let point_inside = in_domain([j, middle * hue.cos(), middle * hue.sin()]);
                            if point_inside { inside_radius = middle; } else { outside_radius = middle; }
                        }
                        let boundary_radius = (inside_radius + outside_radius) * 0.5;
                        add([j, boundary_radius * hue.cos(), boundary_radius * hue.sin()]);
                    }
                    previous_radius = radius;
                    previous_inside = inside;
                }
            }
        }
        if samples.is_empty() { return Err(js_error("No viewport samples lie inside the nonnegative-J_A input volume")); }
        Ok(samples)
    }

    fn state(&self) -> &GradeState { &self.modes[self.mode.index()] }

    fn resolution_metadata(&self) -> String {
        let (working_size, working_rows, source_size, source_1d_size, one_d, range, video_in, video_out) = self.cube.as_ref().map_or((0, 0, None, None, false, Domain::unit(), false, false), |cube| {
            let (video_in, video_out) = cube.video_flags();
            (cube.size, cube.values.len(), cube.source_size(), cube.source_1d_size(), cube.has_one_d(), cube.range(), video_in, video_out)
        });
        format!(
            "{{\"size\":{working_size},\"rows\":{working_rows},\"working_size\":{working_size},\"working_rows\":{working_rows},\"source_size\":{},\"source_1d_size\":{},\"output_size\":{},\"one_d\":{one_d},\"range_min\":{},\"range_max\":{},\"assumed_range\":{},\"video_in\":{video_in},\"video_out\":{video_out}}}",
            source_size.map_or_else(|| "null".to_owned(), |size| size.to_string()),
            source_1d_size.map_or_else(|| "null".to_owned(), |size| size.to_string()),
            self.output_size, array_json(range.min), array_json(range.max), self.cube.as_ref().is_some_and(|cube| cube.declared_range.is_none())
        )
    }

    fn cube(&self) -> Result<&Cube, JsValue> {
        self.cube.as_ref().ok_or_else(|| js_error("Load a cube before fitting or rendering"))
    }

    fn grade(&self) -> Result<PreparedGrade, JsValue> {
        PreparedGrade::new(&self.state().values, self.mode.display())
            .ok_or_else(|| js_error("The current Grade could not be prepared"))
    }

    fn changed(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.fit = None;
    }

    fn fit_mut(&mut self, token: u32) -> Result<&mut Fit, JsValue> {
        self.fit.as_mut().filter(|fit| fit.token == token && fit.generation == self.generation)
            .ok_or_else(|| js_error("Fit no longer belongs to the current Grade"))
    }

    fn render(&self) -> Result<Vec<Triple>, JsValue> { self.render_grid(self.cube()?.size) }

    fn render_grid(&self, size: usize) -> Result<Vec<Triple>, JsValue> {
        let cube = self.cube()?;
        let grade = self.grade()?;
        let mut out = Vec::with_capacity(size * size * size);
        for i in 0..size * size * size {
            let coordinate = cube.coordinate_for(size, i);
            let xyz = self.input.decode(coordinate);
            let graded = grade.apply(xyz);
            let output = self.output.encode(graded);
            if !finite(output) {
                return Err(js_error(format!("Grade or codec produced a non-finite color at LUT vertex {}", i + 1)));
            }
            out.push(output);
        }
        Ok(out)
    }
}

fn array_json(values: [f64; 3]) -> String { format!("[{}, {}, {}]", values[0], values[1], values[2]) }

#[wasm_bindgen]
pub fn aces_gpu_parameters() -> Vec<f32> {
    modcam16_color_core::aces_output::gpu_parameter_blob()
}

#[wasm_bindgen]
pub fn supported_gamuts_json() -> String { names_json(&codec::GAMUTS) }

#[wasm_bindgen]
pub fn supported_transfers_json() -> String { names_json(&codec::TRANSFERS) }

fn names_json(names: &[&str]) -> String { format!("[\"{}\"]", names.join("\",\"")) }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_resolution_keeps_grade_generation_current_and_working_resolution_invalidates_it() {
        let mut editor = LutEditor::new();
        editor.load_cube("LUT_1D_SIZE 2\n0 0 0\n1 1 1\n").unwrap();
        let generation = editor.generation();
        editor.set_resolution("output", 17).unwrap();
        assert_eq!(editor.generation(), generation);
        editor.set_resolution("working", 17).unwrap();
        assert_ne!(editor.generation(), generation);
    }

    #[test]
    fn new_editor_uses_a_renderable_and_exportable_identity_cube() {
        let editor = LutEditor::new();
        assert_eq!(editor.render_values().unwrap().len(), 33usize.pow(3) * 3);
        let exported = editor.export_cube().unwrap();
        assert!(exported.contains("LUT_3D_SIZE 33"));
        assert!(exported.contains("DOMAIN_MIN 0 0 0"));
        assert!(exported.contains("DOMAIN_MAX 1 1 1"));
    }

    #[test]
    fn viewport_samples_form_a_fixed_nonnegative_nested_hue_grid() {
        let editor = LutEditor::new();
        let samples = editor.build_viewport_sources().unwrap();
        assert!(samples.len() > 100);
        assert!(samples.iter().all(|point| point[0] >= 0.));
        assert!(samples.iter().all(|point| {
            let radius = point[1].hypot(point[2]);
            radius == 0. || {
                let hue = point[2].atan2(point[1]).rem_euclid(std::f64::consts::TAU);
                (hue * 64. / std::f64::consts::TAU - (hue * 64. / std::f64::consts::TAU).round()).abs() < 1e-7
            }
        }));
        let unique: HashSet<[i64; 3]> = samples.iter().map(|point| point.map(|value| (value * 100_000.).round() as i64)).collect();
        assert_eq!(unique.len(), samples.len());
    }

    #[test]
    fn viewport_source_positions_survive_mode_and_resolution_changes() {
        let mut editor = LutEditor::new();
        let sources = editor.build_viewport_sources().unwrap();
        let lightness_levels: HashSet<_> = sources.iter().map(|point| (point[0] * 100_000.).round() as i64).collect();
        assert_eq!(lightness_levels.len(), 9);
        editor.viewport_sources = Some(sources.clone());
        editor.set_mode("display").unwrap();
        editor.set_resolution("output", 17).unwrap();
        editor.set_resolution("working", 17).unwrap();
        assert_eq!(editor.viewport_sources.as_ref().unwrap(), &sources);
        editor.set_control(0, 1.).unwrap();
        assert_eq!(editor.viewport_sources.as_ref().unwrap(), &sources);
    }

    #[test]
    fn viewport_grade_moves_destinations_without_moving_open_sources() {
        let mut editor = LutEditor::new();
        let before = editor.viewport_points().unwrap();
        editor.set_control(0, 1.).unwrap();
        let after = editor.viewport_points().unwrap();
        assert_eq!(before.len(), after.len());
        for (before, after) in before.chunks_exact(6).zip(after.chunks_exact(6)) {
            assert_eq!(&before[..3], &after[..3]);
        }
        assert!(before.chunks_exact(6).zip(after.chunks_exact(6)).any(|(before, after)| before[3..] != after[3..]));
    }
}
