//! Incremental, deterministic multistart bounded L-BFGS.
//! CPU and WebGPU use the same candidates, decisions and full-lattice loss.

use std::collections::VecDeque;

use crate::model::{controls, slope_bound, ucs, Control, PreparedGrade, GPU_STRIDE};

const HISTORY: usize = 8;
const EPS: f64 = 0.001;
const MIN_STEP: f64 = 1e-8;
const LOSS_FLOOR: f64 = 1e-12;

pub(crate) fn gpu_loss_matches(loss: f64, reference: f64) -> bool {
    loss.is_finite() && reference.is_finite()
        && (loss - reference).abs() <= 1e-5 + 1e-3 * reference
}

pub(crate) type Triple = [f64; 3];

#[derive(Clone, Copy)]
pub(crate) struct Sample {
    pub(crate) scene: Triple,
    pub(crate) target: Triple,
}

struct Candidate {
    point: Vec<f64>,
    grade: Option<PreparedGrade>,
    cursor: usize,
    sum: f64,
    loss: Option<f64>,
}

fn sample_error(grade: &PreparedGrade, sample: &Sample) -> f64 {
    ucs(grade.apply(sample.scene)).into_iter().zip(sample.target)
        .map(|(a, b)| (a - b).powi(2)).sum()
}

impl Candidate {
    fn new(point: Vec<f64>, specs: &[Control], display: bool) -> Self {
        let grade = PreparedGrade::new(&settings(&point, specs), display);
        let loss = grade.is_none().then_some(f64::INFINITY);
        Self { point, grade, cursor: 0, sum: 0.0, loss }
    }

    fn cpu_score(&mut self, samples: &[Sample], count: usize) -> usize {
        let Some(grade) = &self.grade else { return 0; };
        let upper = self.cursor.saturating_add(count).min(samples.len());
        let used = upper - self.cursor;
        for sample in &samples[self.cursor..upper] {
            let error = sample_error(grade, sample);
            if !error.is_finite() {
                self.loss = Some(f64::INFINITY);
                return used;
            }
            self.sum += error;
        }
        self.cursor = upper;
        if self.cursor == samples.len() {
            self.loss = Some(self.sum / samples.len() as f64);
        }
        used
    }
}

enum Phase {
    Initial,
    Gradient(Vec<(Option<usize>, Option<usize>)>),
    Search,
    Done,
}

enum Backend {
    Initial,
    Gpu,
    Pending(Vec<usize>),
    Cpu,
}

struct Pair {
    s: Vec<f64>,
    y: Vec<f64>,
    reciprocal: f64,
}

pub(crate) struct Fit {
    pub(crate) token: u32,
    pub(crate) generation: u32,
    display: bool,
    samples: Vec<Sample>,
    specs: Vec<Control>,
    reset: Vec<f64>,
    starts: u32,
    step_limit: u32,
    start: u32,
    step: u32,
    best: Option<(f64, Vec<f64>)>,
    point: Vec<f64>,
    loss: f64,
    gradient: Vec<f64>,
    direction: Vec<f64>,
    scale: Vec<f64>,
    step_size: f64,
    prior_gradient: Option<(Vec<f64>, Vec<f64>)>,
    memory: VecDeque<Pair>,
    probes: Vec<Candidate>,
    phase: Phase,
    backend: Backend,
}

impl Fit {
    pub(crate) fn new(
        token: u32, generation: u32, display: bool, samples: Vec<Sample>, starts: u32, step_limit: u32,
    ) -> Self {
        let specs = controls(display);
        let reset = specs.iter().map(|c| unit(c.value, *c, specs[9].value)).collect::<Vec<_>>();
        let initial = Candidate::new(reset.clone(), &specs, display);
        Self {
            token, generation, display, samples, specs, reset: reset.clone(),
            starts: starts.clamp(1, 8), step_limit: step_limit.clamp(1, 250),
            start: 0, step: 0, best: None, point: reset, loss: f64::INFINITY, gradient: Vec::new(),
            direction: Vec::new(), scale: Vec::new(), step_size: 1.0, prior_gradient: None,
            memory: VecDeque::new(), probes: vec![initial], phase: Phase::Initial,
            backend: Backend::Initial,
        }
    }

    pub(crate) fn done(&self) -> bool { matches!(self.phase, Phase::Done) }

    pub(crate) fn best(&self) -> Option<(f64, Vec<f64>)> {
        self.best.as_ref().map(|(loss, p)| (*loss, settings(p, &self.specs)))
    }

    pub(crate) fn verified_best(&self) -> Result<(f64, Vec<f64>), &'static str> {
        let (loss, values) = self.best().ok_or("No finite Grade fit was found")?;
        if !matches!(self.backend, Backend::Gpu) { return Ok((loss, values)); }
        let grade = PreparedGrade::new(&values, self.display).ok_or("Invalid fitted Grade")?;
        let reference = self.reference_loss(&grade);
        if gpu_loss_matches(loss, reference) { Ok((reference, values)) }
        else { Err("The fitted WebGPU Grade did not match the Rust reference") }
    }

    pub(crate) fn progress(&self) -> String {
        let done = self.done();
        let phase = if self.probes.is_empty() { 0.0 } else {
            self.probes.iter().map(|p| if p.loss.is_some() { 1.0 } else {
                p.cursor as f64 / self.samples.len() as f64
            }).sum::<f64>() / self.probes.len() as f64
        };
        let substep = match &self.phase {
            Phase::Initial => phase * 0.05,
            Phase::Gradient(_) => 0.05 + phase * 0.85,
            Phase::Search => 0.9 + phase * 0.09,
            Phase::Done => 0.0,
        };
        let progress = if done { 1.0 } else {
            (self.start as f64 + (self.step as f64 + substep) / self.step_limit as f64) / self.starts as f64
        };
        let loss = self.best.as_ref().map_or_else(|| "null".to_owned(), |x| x.0.to_string());
        format!(
            "{{\"progress\":{progress},\"step\":{},\"max_steps\":{},\"starts\":{},\"start\":{},\"done\":{done},\"loss\":{loss}}}",
            self.step, self.step_limit, self.starts, self.start
        )
    }

    pub(crate) fn gpu_samples(&self) -> Result<Vec<f32>, &'static str> {
        let mut rows = Vec::with_capacity(self.samples.len() * 8);
        for sample in &self.samples {
            rows.extend(sample.scene.map(|x| x as f32));
            rows.push(0.0);
            rows.extend(sample.target.map(|x| x as f32));
            rows.push(0.0);
        }
        if rows.iter().all(|v| v.is_finite()) {
            Ok(rows)
        } else {
            Err("Lattice cannot be represented by WebGPU float32")
        }
    }

    pub(crate) fn gpu_candidates(&mut self, limit: usize) -> Result<Vec<f32>, &'static str> {
        if !matches!(self.backend, Backend::Initial | Backend::Gpu) {
            return Err("Wait for the pending GPU batch or continue on the CPU");
        }
        while !self.done() && self.probes.iter().all(|p| p.loss.is_some()) {
            self.advance();
        }
        let indices: Vec<_> = self.probes.iter().enumerate()
            .filter_map(|(i, p)| p.loss.is_none().then_some(i)).take(limit.clamp(1, 256)).collect();
        let mut packed = Vec::with_capacity(indices.len() * GPU_STRIDE);
        for &i in &indices {
            let grade = self.probes[i].grade.as_ref().ok_or("Missing prepared GPU Grade")?;
            packed.extend(grade.gpu_parameters());
        }
        // A single batch may be outstanding. Switching to CPU invalidates it
        // and prohibits opening a second GPU batch within this job.
        self.backend = Backend::Pending(indices);
        Ok(packed)
    }

    pub(crate) fn gpu_reference_loss(&self) -> Result<f64, &'static str> {
        let Backend::Pending(indices) = &self.backend else {
            return Err("No GPU fit batch is pending");
        };
        let grade = indices.first().and_then(|&i| self.probes[i].grade.as_ref())
            .ok_or("No GPU candidate is available for reference scoring")?;
        let score = self.reference_loss(grade);
        if score.is_finite() { Ok(score) }
        else { Err("GPU candidate cannot be scored by the CPU reference") }
    }

    fn reference_loss(&self, grade: &PreparedGrade) -> f64 {
        self.samples.iter().map(|sample| sample_error(grade, sample)).sum::<f64>()
            / self.samples.len() as f64
    }

    pub(crate) fn gpu_results(&mut self, losses: &[f64]) -> Result<(), &'static str> {
        let Backend::Pending(indices) = &self.backend else { return Err("No GPU fit batch is pending"); };
        if losses.len() != indices.len() { return Err("GPU fit result count does not match its batch"); }
        if losses.iter().any(|loss| !loss.is_finite() || *loss < 0.0) {
            return Err("WebGPU returned an invalid Grade loss");
        }
        for (&i, &loss) in indices.iter().zip(losses) {
            self.probes[i].loss = Some(loss);
        }
        self.backend = Backend::Gpu;
        while !self.done() && self.probes.iter().all(|p| p.loss.is_some()) {
            self.advance();
        }
        Ok(())
    }

    pub(crate) fn cpu_batch(&mut self, budget: usize) {
        // Device loss or a parity failure must not mix f32 GPU losses with
        // f64 CPU losses inside one finite-difference stencil or line search.
        if matches!(self.backend, Backend::Gpu | Backend::Pending(_)) {
            let samples = std::mem::take(&mut self.samples);
            *self = Self::new(self.token, self.generation, self.display, samples, self.starts, self.step_limit);
        }
        self.backend = Backend::Cpu;
        let mut budget = budget.clamp(1, 65_536);
        while !self.done() && budget > 0 {
            for candidate in self.probes.iter_mut().filter(|p| p.loss.is_none()) {
                budget -= candidate.cpu_score(&self.samples, budget);
                if budget == 0 { break; }
            }
            if self.probes.iter().all(|p| p.loss.is_some()) {
                self.advance();
            }
        }
    }

    fn advance(&mut self) {
        match std::mem::replace(&mut self.phase, Phase::Done) {
            Phase::Initial => {
                if !self.accept_probe() || self.loss <= LOSS_FLOOR {
                    self.next_start();
                } else {
                    self.gradient_probes();
                }
            }
            Phase::Gradient(probes) => {
                self.finish_gradient(&probes);
                self.trial();
            }
            Phase::Search => {
                let trial = &self.probes[0];
                let loss = trial.loss.unwrap_or(f64::INFINITY);
                let slope = self.gradient.iter().zip(trial.point.iter().zip(&self.point))
                    .map(|(g, (x, old))| g * (x - old)).sum::<f64>();
                if slope < 0.0 && loss.is_finite() && loss <= self.loss + 0.0001 * slope {
                    let improvement = self.loss - loss;
                    self.prior_gradient = Some((self.point.clone(), std::mem::take(&mut self.gradient)));
                    self.accept_probe();
                    self.step += 1;
                    if self.step >= self.step_limit || self.loss <= LOSS_FLOOR
                        || improvement <= 1e-10 * (1.0 + self.loss)
                    {
                        self.next_start();
                    } else {
                        self.gradient_probes();
                    }
                } else {
                    self.step_size *= 0.5;
                    self.trial();
                }
            }
            Phase::Done => {}
        }
    }

    fn accept_probe(&mut self) -> bool {
        let trial = &self.probes[0];
        let loss = trial.loss.unwrap_or(f64::INFINITY);
        if !loss.is_finite() { return false; }
        self.point.clone_from(&trial.point);
        self.loss = loss;
        if self.best.as_ref().map_or(true, |x| loss < x.0) {
            self.best = Some((loss, self.point.clone()));
        }
        true
    }

    fn next_start(&mut self) {
        if self.start + 1 >= self.starts || self.best.as_ref().is_some_and(|x| x.0 <= LOSS_FLOOR) {
            self.phase = Phase::Done;
            self.probes.clear();
            return;
        }
        self.start += 1;
        self.step = 0;
        self.loss = f64::INFINITY;
        self.gradient.clear();
        self.direction.clear();
        self.scale.clear();
        self.memory.clear();
        self.prior_gradient = None;
        let point = start_point(self.start, self.starts, &self.reset, &self.specs, self.display);
        self.probes = vec![Candidate::new(point, &self.specs, self.display)];
        self.phase = Phase::Initial;
    }

    fn gradient_probes(&mut self) {
        let mut candidates = Vec::with_capacity(2 * self.point.len());
        let mut indices = Vec::with_capacity(self.point.len());
        for (i, &z) in self.point.iter().enumerate() {
            let mut add = |new: f64| {
                if new == z { return None; }
                let mut point = self.point.clone();
                point[i] = new;
                let candidate = Candidate::new(point, &self.specs, self.display);
                let index = candidates.len();
                candidates.push(candidate);
                Some(index)
            };
            indices.push((add((z - EPS).max(0.0)), add((z + EPS).min(1.0))));
        }
        self.probes = candidates;
        self.phase = Phase::Gradient(indices);
    }

    fn finish_gradient(&mut self, probes: &[(Option<usize>, Option<usize>)]) {
        let mut curvature = Vec::with_capacity(probes.len());
        let mut gradient = Vec::with_capacity(probes.len());
        for (i, &(lo, hi)) in probes.iter().enumerate() {
            let z = self.point[i];
            let probe = |k: Option<usize>| k.and_then(|k| {
                self.probes[k].loss.filter(|loss| loss.is_finite()).map(|loss| (self.probes[k].point[i], loss))
            });
            let left = probe(lo).map(|(x, y)| ((self.loss - y) / (z - x), z - x));
            let right = probe(hi).map(|(x, y)| ((y - self.loss) / (x - z), x - z));
            let (g, c) = match (left, right) {
                (Some((l, a)), Some((r, b))) => ((b * l + a * r) / (a + b), 2.0 * (r - l) / (a + b)),
                (Some((l, _)), None) => (l, l.abs()),
                (None, Some((r, _))) => (r, r.abs()),
                _ => (0.0, 0.0),
            };
            gradient.push(g);
            curvature.push(c.abs());
        }
        if self.scale.is_empty() {
            let largest = curvature.iter().copied().fold(0.0_f64, f64::max);
            let floor = (0.001 * largest).max(1.0);
            self.scale = curvature.into_iter().map(|x| x.max(floor).recip()).collect();
        }
        if let Some((point, previous_gradient)) = self.prior_gradient.take() {
            let s = difference(&self.point, &point);
            let y = difference(&gradient, &previous_gradient);
            let sy = dot(&s, &y);
            if sy > 1e-10 * (dot(&s, &s) * dot(&y, &y)).sqrt() && sy > 1e-14 {
                if self.memory.len() == HISTORY { self.memory.pop_front(); }
                self.memory.push_back(Pair { s, y, reciprocal: sy.recip() });
            }
        }
        let projected = gradient.iter().zip(&self.point).map(|(&g, &z)| {
            if (g > 0.0 && z <= 0.0) || (g < 0.0 && z >= 1.0) { 0.0 } else { g }
        }).collect::<Vec<_>>();
        let mut direction = self.lbfgs_direction(&projected);
        let project = |d: &mut [f64]| {
            for (d, &z) in d.iter_mut().zip(&self.point) {
                if (z <= 0.0 && *d < 0.0) || (z >= 1.0 && *d > 0.0) { *d = 0.0; }
            }
        };
        project(&mut direction);
        if dot(&direction, &gradient) >= 0.0 {
            self.memory.clear();
            direction = projected.iter().zip(&self.scale).map(|(&x, &s)| -s * x).collect();
            project(&mut direction);
        }
        self.gradient = gradient;
        self.direction = direction;
        self.step_size = 1.0;
    }

    fn lbfgs_direction(&self, gradient: &[f64]) -> Vec<f64> {
        let mut q = gradient.to_vec();
        let mut alphas = Vec::with_capacity(self.memory.len());
        for pair in self.memory.iter().rev() {
            let a = pair.reciprocal * dot(&pair.s, &q);
            alphas.push(a);
            for (q, y) in q.iter_mut().zip(&pair.y) { *q -= a * y; }
        }
        let scale = self.memory.back().map_or(1.0, |pair| {
            let curvature = pair.y.iter().zip(&self.scale).map(|(y, s)| y * y * s).sum::<f64>();
            (pair.reciprocal * curvature).recip().clamp(0.001, 10.0)
        });
        for (q, d) in q.iter_mut().zip(&self.scale) { *q *= d * scale; }
        for (pair, a) in self.memory.iter().zip(alphas.into_iter().rev()) {
            let b = pair.reciprocal * dot(&pair.y, &q);
            for (q, s) in q.iter_mut().zip(&pair.s) { *q += (a - b) * s; }
        }
        for q in &mut q { *q = -*q; }
        q
    }

    fn trial(&mut self) {
        let max_delta = self.direction.iter().map(|d| d.abs()).fold(0.0_f64, f64::max);
        if !max_delta.is_finite() || max_delta * self.step_size < MIN_STEP {
            self.next_start();
            return;
        }
        while self.step_size * max_delta >= MIN_STEP {
            let point = self.point.iter().zip(&self.direction)
                .map(|(&x, &d)| (x + self.step_size * d).clamp(0.0, 1.0)).collect::<Vec<_>>();
            if point == self.point { break; }
            let next = Candidate::new(point, &self.specs, self.display);
            if next.grade.is_some() {
                self.probes = vec![next];
                self.phase = Phase::Search;
                return;
            }
            self.step_size *= 0.5;
        }
        self.next_start();
    }
}

fn difference(a: &[f64], b: &[f64]) -> Vec<f64> { a.iter().zip(b).map(|(a, b)| a - b).collect() }
fn dot(a: &[f64], b: &[f64]) -> f64 { a.iter().zip(b).map(|(a, b)| a * b).sum() }

fn tone_min(spec: Control, shadows: f64) -> f64 {
    if spec.index == 10 { spec.min.max(shadows.next_up()) } else { spec.min }
}

fn unit(x: f64, spec: Control, shadows: f64) -> f64 {
    if matches!(spec.index, 9..=11) {
        let min = tone_min(spec, shadows);
        (x / min).ln() / (spec.max / min).ln()
    } else {
        (x - spec.min) / (spec.max - spec.min)
    }
}

fn settings(point: &[f64], specs: &[Control]) -> Vec<f64> {
    let mut native: Vec<f64> = Vec::with_capacity(specs.len());
    for (&z, &spec) in point.iter().zip(specs) {
        let value = if matches!(spec.index, 9..=11) {
            let min = tone_min(spec, native.get(9).copied().unwrap_or(0.));
            (min * (z * (spec.max / min).ln()).exp()).clamp(min, spec.max)
        } else {
            spec.min + z * (spec.max - spec.min)
        };
        native.push(value.clamp(spec.min, spec.max));
    }
    // Decode slope in its signed, knee-dependent admissible interval.
    native[61] *= slope_bound(native[60]);
    let white = crate::model::safe_white([native[1], native[2]]);
    native[1..3].copy_from_slice(&white);
    native
}

fn start_point(i: u32, starts: u32, reset: &[f64], specs: &[Control], display: bool) -> Vec<f64> {
    if i == 0 { return reset.to_vec(); }
    if i == 1 && display {
        let mut smooth = reset.to_vec();
        smooth[65..68].fill(0.25);
        return smooth;
    }
    let local = i < starts.div_ceil(2);
    let mut state = 0x9e37_79b9_u32.wrapping_mul(i + 1);
    let mut point = reset.iter().map(|&z| {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let q = state as f64 / (u32::MAX as f64 + 1.0);
        if local { (z + 0.24 * (q - 0.5)).clamp(0.0, 1.0) } else { q }
    }).collect::<Vec<_>>();
    // Contract illegal hue geometry until all six destination gaps make a
    // valid turn. Keep the wider draw on all unrelated coordinates.
    for _ in 0..32 {
        if PreparedGrade::new(&settings(&point, specs), display).is_some() {
            return point;
        }
        for j in (17..=42).step_by(5) { point[j] = 0.5 * (point[j] + reset[j]); }
    }
    reset.to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_reset_remains_a_candidate_and_can_stop_early() {
        let t = controls(false).into_iter().map(|c| c.value).collect::<Vec<_>>();
        let model = PreparedGrade::new(&t, false).unwrap();
        let scene = [0.2, 0.1, 0.4];
        let samples = vec![Sample { scene, target: ucs(model.apply(scene)) }];
        let mut fit = Fit::new(1, 1, false, samples, 8, 250);
        fit.cpu_batch(1);
        assert!(fit.done());
        assert!(fit.best().unwrap().0 < LOSS_FLOOR);
    }

    #[test]
    fn tone_midpoint_lower_bound_follows_the_shadow_setting() {
        let specs = controls(false);
        let mut point = specs.iter().map(|c| unit(c.value, *c, specs[9].value)).collect::<Vec<_>>();
        point[9] = 1.0;
        point[10] = 0.0;
        let actual = settings(&point, &specs);
        assert_eq!(actual[9], 50.);
        assert_eq!(actual[10], 50_f64.next_up());
    }

    #[test]
    fn gpu_batch_shape_and_error_are_checked_before_publication() {
        let samples = vec![Sample { scene: [0.1; 3], target: [10.0, 0.0, 0.0] }];
        let mut fit = Fit::new(1, 1, false, samples, 1, 1);
        assert_eq!(fit.gpu_samples().unwrap().len(), 8);
        assert_eq!(fit.gpu_candidates(4).unwrap().len(), GPU_STRIDE);
        assert!(fit.gpu_reference_loss().unwrap().is_finite());
        assert!(fit.gpu_candidates(4).is_err());
        assert!(fit.gpu_results(&[]).is_err());
        assert!(fit.gpu_results(&[f64::NAN]).is_err());
        assert!(fit.gpu_results(&[2.0]).is_ok());
        assert!(fit.gpu_results(&[2.0]).is_err());
    }

    #[test]
    fn gpu_winner_requires_reference_parity_and_cpu_can_recover() {
        let samples = vec![Sample { scene: [0.; 3], target: [10., 0., 0.] }];
        let mut fit = Fit::new(1, 1, false, samples, 1, 1);
        assert_eq!(fit.gpu_candidates(4).unwrap().len(), GPU_STRIDE);
        fit.gpu_results(&[0.]).unwrap();
        assert!(fit.done());
        assert!(fit.verified_best().is_err());
        fit.cpu_batch(4096);
        assert!(fit.done());
        assert!(fit.verified_best().unwrap().0 > 0.);
    }

    #[test]
    fn projected_fit_improves_a_nonzero_exposure_fixture() {
        let specs = controls(false);
        let mut truth = specs.iter().map(|c| c.value).collect::<Vec<_>>();
        truth[0] = 0.6;
        let target = PreparedGrade::new(&truth, false).unwrap();
        let neutral = [0.9504559270516716, 1.0, 1.0890577507598784];
        let samples: Vec<_> = (1..=8).map(|i| {
            let p = neutral.map(|x| x * f64::from(i) * 0.05);
            Sample { scene: p, target: ucs(target.apply(p)) }
        }).collect();
        let reference = PreparedGrade::new(&specs.iter().map(|c| c.value).collect::<Vec<_>>(), false)
            .unwrap();
        let initial = samples.iter().map(|s| sample_error(&reference, s)).sum::<f64>() / samples.len() as f64;
        let mut fit = Fit::new(1, 1, false, samples, 1, 16);
        for _ in 0..200 {
            if fit.done() { break; }
            fit.cpu_batch(257);
        }
        assert!(fit.done());
        let (actual, values) = fit.best().unwrap();
        assert!(actual < initial * 0.5, "fit loss {actual}, initial {initial}");
        for (value, spec) in values.iter().zip(specs) {
            assert!(value.is_finite() && *value >= spec.min - 1e-9 && *value <= spec.max + 1e-9);
        }
        assert!(PreparedGrade::new(&values, false).is_some());
    }
}
