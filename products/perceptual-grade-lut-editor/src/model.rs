//! F9-044 forward model used by the LUT-fit study.
//! Linear, hue and density Warp, H–K Tone and Follow, Black Level, Toning,
//! Saturation, Compression, late Warp Exposure, and (Display only) the shared
//! AP1 Output limiter and ACES 2.0 SDR view.
pub(crate) const OPEN_COUNT: usize = 62;
pub(crate) const CONTROL_COUNT: usize = 66;
pub(crate) const GPU_STRIDE: usize = 140;
type Triple = [f64; 3];
type Matrix = [Triple; 3];

const CAT: Matrix = [
    [0.401288, 0.650173, -0.051461],
    [-0.250268, 1.204414, 0.045854],
    [-0.002079, 0.048952, 0.953127],
];
const BRADFORD: Matrix = [
    [0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296],
];
const WHITE: [f64; 2] = [0.3127, 0.3290];
const FL: f64 = 0.46646834500532247;
const WHITE_RESPONSE: f64 = 10.424311198861508;
const GAMMA: f64 = 0.9430195771588399; // .525 * (1.48 + sqrt(.1))
const HK: f64 = 66.0;
const BLACK_SLOPE_FLOOR: f64 = 0.1;
const F9_LOCATIONS: [f64; 11] = [
    8.625254207195436, 54.66723157442984, 17.358071626463676, 36.09475060661091,
    57.33572571312268, 70.32616262775511, 60.72045744564676, 166.50835599593208,
    144.64581164113795, 0.25, 0.4974710985563657,
];
const IDENTITY: Matrix = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];

fn black_limit() -> f64 {
    F9_LOCATIONS[6] * (1. - BLACK_SLOPE_FLOOR) / (2. / (1. + F9_LOCATIONS[9]))
}

#[derive(Clone, Copy)]
pub(crate) struct Control {
    pub index: usize,
    pub name: &'static str,
    pub value: f64,
    pub min: f64,
    pub max: f64,
    pub step: f64,
    pub stage: &'static str,
}

pub(crate) fn controls(display: bool) -> Vec<Control> {
    let mut list = Vec::with_capacity(CONTROL_COUNT);
    let mut add = |stage, name, value, min, max, step| {
        list.push(Control { index: list.len(), name, value, min, max, step, stage });
    };
    for (name, value, min, max, step) in [
        ("exposure", 0., -6., 6., 0.01),
        ("source_x", WHITE[0], 0., 0.9, 0.0001),
        ("source_y", WHITE[1], 0.002, 0.9, 0.0001),
        ("cr_balance", 0., -2., 2., 0.01),
        ("yb_balance", 0., -2., 2., 0.01),
        ("cr_spread", 0., -100., 150., 0.1),
        ("yb_spread", 0., -100., 150., 0.1),
        ("cr_heading", 0., -180., 180., 0.1),
        ("yb_heading", 0., -180., 180., 0.1),
    ] {
        add("Linear", name, value, min, max, step);
    }
    for (name, value, min, max, step) in [
        ("input_shadows_nits", neutral_nits(F9_LOCATIONS[0]), 0.01, 50., 0.001),
        ("input_midtones_nits", neutral_nits(F9_LOCATIONS[1]), 0.1, 202.4, 0.01),
        ("input_highlights_nits", neutral_nits(F9_LOCATIONS[7]), 203.6, 10000., 0.1),
        ("tone_tangent_stops", 0., -2., 2., 0.01),
        ("shadow_contrast", 0., -2., 2., 0.01),
        ("color_follows_contrast", 0., -1., 1., 0.01),
    ] {
        add("Tone", name, value, min, max, step);
    }
    for names in [
        ["warp_exposure_stops_red", "warp_radial_density_red", "warp_radial_hue_offset_red", "warp_midpoint_density_red_yellow", "warp_midpoint_hue_red_yellow"],
        ["warp_exposure_stops_yellow", "warp_radial_density_yellow", "warp_radial_hue_offset_yellow", "warp_midpoint_density_yellow_green", "warp_midpoint_hue_yellow_green"],
        ["warp_exposure_stops_green", "warp_radial_density_green", "warp_radial_hue_offset_green", "warp_midpoint_density_green_cyan", "warp_midpoint_hue_green_cyan"],
        ["warp_exposure_stops_cyan", "warp_radial_density_cyan", "warp_radial_hue_offset_cyan", "warp_midpoint_density_cyan_blue", "warp_midpoint_hue_cyan_blue"],
        ["warp_exposure_stops_blue", "warp_radial_density_blue", "warp_radial_hue_offset_blue", "warp_midpoint_density_blue_magenta", "warp_midpoint_hue_blue_magenta"],
        ["warp_exposure_stops_magenta", "warp_radial_density_magenta", "warp_radial_hue_offset_magenta", "warp_midpoint_density_magenta_red", "warp_midpoint_hue_magenta_red"],
    ] {
        for (name, (min, max, step)) in names.into_iter().zip([
            (-0.5, 0.5, 0.01), (-95., 150., 0.1), (-180., 180., 0.1),
            (-1., 1., 0.01), (-90., 90., 0.1),
        ]) {
            add("Warp", name, 0., min, max, step);
        }
    }
    add("Warp", "warp_neutral_protection", 0.25, 0.05, 1., 0.01);
    add("Black Level", "merged_black_level", 0., 0., black_limit(), 0.01);
    for name in [
        "toning_shadows_a", "toning_shadows_b", "toning_low_midtones_a", "toning_low_midtones_b",
        "toning_midtones_a", "toning_midtones_b", "toning_white_a", "toning_white_b",
        "toning_highlights_a", "toning_highlights_b",
    ] {
        add("Toning", name, 0., -100., 100., 0.1);
    }
    for (name, value, min, max) in [
        ("saturation_contrast", 1., 0.1, 4.), ("saturation_stops", 0., -2., 2.),
        ("sqrt_chroma_compression_strength", 0., 0., 8_f64.sqrt()), ("saturation_knee", 0.65, 0., 0.95),
        ("compression_slope", 0., -1., 1.),
    ] {
        add("Appearance", name, value, min, max, 0.01);
    }
    if display {
        for name in ["output_cyan_threshold", "output_magenta_threshold", "output_yellow_threshold"] {
            add("Output", name, 0.8, 0., 1., 0.01);
        }
        add("Output", "output_shared_limit", 1., 1., 2., 0.01);
    }
    list
}

fn dot(p: Triple, q: Triple) -> f64 { (0..3).map(|i| p[i] * q[i]).sum() }

pub(crate) fn mat(a: Matrix, p: Triple) -> Triple { a.map(|r| dot(r, p)) }

fn mul(a: Matrix, b: Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| dot(a[i], b.map(|r| r[j]))))
}

fn columns(a: Triple, b: Triple, c: Triple) -> Matrix {
    std::array::from_fn(|i| [a[i], b[i], c[i]])
}

pub(crate) fn inverse(a: Matrix) -> Matrix {
    let cross = |p: Triple, q: Triple| -> Triple {
        std::array::from_fn(|i| p[(i + 1) % 3] * q[(i + 2) % 3] - p[(i + 2) % 3] * q[(i + 1) % 3])
    };
    let u = cross(a[1], a[2]);
    let v = cross(a[2], a[0]);
    let w = cross(a[0], a[1]);
    let d = dot(a[0], u);
    columns(u, v, w).map(|r| r.map(|x| x / d))
}

fn xyz([x, y]: [f64; 2]) -> Triple { [x / y, 1., (1. - x - y) / y] }
fn diagonal(d: Triple) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| if i == j { d[i] } else { 0. }))
}

pub(crate) fn rgb_to_xyz(primaries: [[f64; 2]; 3], white: [f64; 2]) -> Matrix {
    let [r, g, b] = primaries.map(xyz);
    let m = columns(r, g, b);
    let native = mul(m, diagonal(mat(inverse(m), xyz(white))));
    if white == WHITE { native } else { mul(adapt(BRADFORD, white, WHITE), native) }
}

fn adapt(matrix: Matrix, source: [f64; 2], destination: [f64; 2]) -> Matrix {
    let a = mat(matrix, xyz(source));
    let b = mat(matrix, xyz(destination));
    mul(inverse(matrix), mul(diagonal(std::array::from_fn(|i| b[i] / a[i])), matrix))
}

fn ap1_to_xyz() -> Matrix {
    rgb_to_xyz([[0.713, 0.293], [0.165, 0.830], [0.128, 0.044]], [0.32168, 0.33767])
}

pub(crate) fn safe_white(point: [f64; 2]) -> [f64; 2] {
    let point = [point[0].clamp(0., 0.9), point[1].clamp(0.002, 0.9)];
    let planes = CAT.map(|[a, b, c]| {
        let (dx, dy) = (a - c, b - c);
        [dx, dy, c - 0.002 * dx.hypot(dy)]
    });
    let eval = |[a, b, c]: Triple, [x, y]: [f64; 2]| a * x + b * y + c;
    if planes.iter().all(|&p| eval(p, point) >= 0.) { return point; }
    let mut poly = vec![[0., 0.002], [0.9, 0.002], [0.9, 0.9], [0., 0.9]];
    for p in planes {
        let mut next = Vec::new();
        for i in 0..poly.len() {
            let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
            let (f, g) = (eval(p, a), eval(p, b));
            if f >= 0. { next.push(a); }
            if (f >= 0.) != (g >= 0.) {
                let t = f / (f - g);
                next.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
            }
        }
        poly = next;
    }
    let mut best = WHITE;
    let mut distance = f64::INFINITY;
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let t = (((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / (dx * dx + dy * dy)).clamp(0., 1.);
        let q = [a[0] + t * dx, a[1] + t * dy];
        let d = (q[0] - point[0]).hypot(q[1] - point[1]);
        if d < distance { best = q; distance = d; }
    }
    best
}

fn linear(t: &[f64]) -> Matrix {
    let cat = if t[1..3] == WHITE { IDENTITY } else { adapt(CAT, safe_white([t[1], t[2]]), WHITE) };
    let anchors = [[0.64, 0.33], [0.15, 0.06]].map(|p| {
        [(p[0] - WHITE[0]) * 0.3, (p[1] - WHITE[1]) * 0.3]
    });
    let reference = anchors.map(|p| xyz([WHITE[0] + p[0], WHITE[1] + p[1]]));
    let basis = columns(xyz(WHITE), reference[0], reference[1]);
    let targets: [Triple; 2] = std::array::from_fn(|i| {
        let [x, y] = anchors[i];
        let (s, c) = t[7 + i].to_radians().sin_cos();
        let k = 1. + t[5 + i] / 100.;
        xyz([WHITE[0] + k * (c * x - s * y), (WHITE[1] + k * (s * x + c * y)).max(0.01)])
            .map(|v| v * (-t[3 + i]).exp2())
    });
    mul(mul(columns(xyz(WHITE), targets[0], targets[1]), inverse(basis)), cat)
        .map(|row| row.map(|v| v * t[0].exp2()))
}

fn response(x: f64, open: bool) -> f64 {
    let p = (FL * x.abs()).powf(0.42);
    let y = if open && p > 27.13 { 100. * (1. + p / 27.13) } else { 400. * p / (27.13 + p) };
    y.copysign(x)
}

fn neutral_j(nits: f64) -> f64 {
    100. * (response(nits / 203., false) / WHITE_RESPONSE).powf(GAMMA)
}

fn neutral_nits(j: f64) -> f64 {
    let r = (j / 100.).powf(1. / GAMMA) * WHITE_RESPONSE;
    let p = 27.13 * r / (400. - r);
    203. / FL * p.powf(1. / 0.42)
}

fn eccentricity(a: f64, b: f64) -> f64 {
    let r = a.hypot(b);
    if r == 0. { return 1.; }
    let (c, s) = (a / r, b / r);
    let (c2, s2) = (c * c - s * s, 2. * c * s);
    let (c3, s3) = (c2 * c - s2 * s, s2 * c + c2 * s);
    let (c4, s4) = (c2 * c2 - s2 * s2, 2. * c2 * s2);
    1. - 0.0582 * c - 0.0258 * c2 - 0.1347 * c3 + 0.0289 * c4
        - 0.1475 * s - 0.0308 * s2 + 0.0385 * s3 + 0.0096 * s4
}

fn chart([r, g, b]: Triple) -> Triple {
    let aw = 3.05 * WHITE_RESPONSE;
    let ach = (2. * r + g + 0.05 * b) / aw;
    let a = (r - g) + (b - g) / 11.;
    let b = ((r - b) + (g - b)) / 9.;
    let k = 1204. / aw * eccentricity(a, b);
    [100. * ach.abs().powf(GAMMA).copysign(ach), a * k, b * k]
}

fn chart_to_cones([j, a, b]: Triple) -> Triple {
    let neutral = WHITE_RESPONSE * (j.abs() / 100.).powf(1. / GAMMA).copysign(j);
    let opponent = (3.05 * WHITE_RESPONSE) / (1204. * eccentricity(a, b) * 1403.);
    [(451. * a + 288. * b), (-891. * a - 261. * b), (-220. * a - 6300. * b)]
        .map(|v| {
            let v = neutral + opponent * v;
            let u = v.abs();
            // Fold and expand the physical response without subtracting near the pole at 400.
            let p = if u > 200. { 27.13 * (u / 100. - 1.) } else { 27.13 * u / (400. - u) };
            (p.powf(1. / 0.42) / FL).copysign(v)
        })
}

fn inverse_response(value: f64) -> Option<f64> {
    let magnitude = value.abs();
    if !value.is_finite() || magnitude >= 400. { return None; }
    if magnitude == 0. { return Some(0.); }
    let p = 27.13 * magnitude / (400. - magnitude);
    let result = (p.powf(1. / 0.42) / FL).copysign(value);
    result.is_finite().then_some(result)
}

/// Invert this module's signed modCAM16-UCS mapping, including the same
/// normalized-cone and response conventions used by `ucs`.
pub(crate) fn xyz_from_ucs([j_prime, a_prime, b_prime]: Triple) -> Option<Triple> {
    if ![j_prime, a_prime, b_prime].iter().all(|value| value.is_finite()) { return None; }
    let denominator = 1.7 - 0.007 * j_prime.abs();
    if denominator <= 0. { return None; }
    let j = j_prime / denominator;

    let radius_prime = a_prime.hypot(b_prime);
    let radius = if radius_prime == 0. {
        0.
    } else {
        ((radius_prime * (0.098 / 2.4)).exp_m1()) / 0.098
    };
    if !radius.is_finite() { return None; }
    let (a, b) = if radius_prime == 0. {
        (0., 0.)
    } else {
        let scale = radius / radius_prime;
        (a_prime * scale, b_prime * scale)
    };

    // chart_to_cones has an extended open-view branch. Fitting UCS uses the
    // closed response in `ucs`, so reconstruct its chart response directly.
    let neutral = WHITE_RESPONSE * (j.abs() / 100.).powf(1. / GAMMA).copysign(j);
    let opponent = (3.05 * WHITE_RESPONSE) / (1204. * eccentricity(a, b) * 1403.);
    let responses = [451. * a + 288. * b, -891. * a - 261. * b, -220. * a - 6300. * b]
        .map(|value| neutral + opponent * value);
    let cones = [inverse_response(responses[0])?, inverse_response(responses[1])?, inverse_response(responses[2])?];

    let white_cones = mat(CAT, xyz(WHITE));
    let scaled = std::array::from_fn(|i| cones[i] * white_cones[i]);
    let result = mat(inverse(CAT), scaled);
    result.iter().all(|value| value.is_finite()).then_some(result)
}

fn normalized_cones(xyz_value: Triple) -> Triple {
    let white = xyz(WHITE);
    let y = xyz_value[1];
    let delta = std::array::from_fn(|i| xyz_value[i] - y * white[i]);
    let r = mat(CAT, delta);
    let w = mat(CAT, white);
    std::array::from_fn(|i| y + r[i] / w[i])
}

pub(crate) fn ucs(xyz_value: Triple) -> Triple {
    if !xyz_value.iter().all(|x| x.is_finite()) { return [f64::NAN; 3]; }
    let [j, a, b] = chart(normalized_cones(xyz_value).map(|x| response(x, false)));
    let radius = a.hypot(b);
    let gain = if radius == 0. { 2.4 } else { (2.4 / 0.098) * (0.098 * radius).ln_1p() / radius };
    [1.7 * j / (1. + 0.007 * j.abs()), a * gain, b * gain]
}

pub(crate) fn signed_j_a(xyz_value: Triple) -> f64 {
    let cone = normalized_cones(xyz_value).map(|x| response(x, false));
    chart(cone)[0]
}

fn rational(t: f64, rate: f64, l: f64, r: f64) -> (f64, f64) {
    let cross = t * (1. - t);
    let numerator = rate * t * t + l * cross;
    let denominator = rate + (l + r - 2. * rate) * cross;
    let derivative = rate * (r * t * t + 2. * rate * cross + l * (1. - t).powi(2))
        / denominator.powi(2);
    (numerator / denominator, derivative)
}

fn harmonic(a: f64, b: f64) -> f64 { 2. * a * b / (a + b) }
fn brightness([j, a, b]: Triple) -> f64 { j.hypot((HK * a.hypot(b)).sqrt()) }

fn ray_gain(j: f64, c: f64, h: f64) -> f64 {
    if h == 0. { return 1.; }
    let a = HK * c;
    2. * h * h / (a.hypot(2. * j * h) + a)
}

fn preserve(p: Triple, a: f64, b: f64) -> Triple {
    let c = a.hypot(b);
    let gain = if c == p[1].hypot(p[2]) { 1. } else { ray_gain(p[0], c, brightness(p)) };
    [p[0] * gain, a * gain, b * gain]
}

struct Tone {
    dest: [f64; 5],
    source: [f64; 5],
    rates: [f64; 4],
    tangents: [f64; 5],
    follow: f64,
}

impl Tone {
    fn new(t: &[f64]) -> Self {
        let dest = [0., F9_LOCATIONS[0], F9_LOCATIONS[1], 100., F9_LOCATIONS[7]];
        let mut source = [0., neutral_j(t[9]), neutral_j(t[10]), 100., neutral_j(t[11])];
        source[2] = source[2].max(source[1] + 0.1);
        let rates: [f64; 4] = std::array::from_fn(|i| {
            (dest[i + 1] - dest[i]) / (source[i + 1] - source[i])
        });
        let mut tangents = [0.; 5];
        tangents[0] = rates[0];
        tangents[4] = rates[3];
        for i in 1..4 {
            let a = rates[i - 1];
            let b = rates[i];
            tangents[i] = harmonic(a, b) * 2_f64.powf(t[12] * ((a - b) / (a + b)).powi(2));
        }
        tangents[1] *= 2_f64.powf(t[13]);
        Self { dest, source, rates, tangents, follow: t[14] }
    }

    fn curve(&self, h: f64) -> (f64, f64) {
        let i = (0..4).find(|&i| h < self.source[i + 1]).unwrap_or(3);
        if h > self.source[4] {
            return (self.dest[4] + self.rates[3] * (h - self.source[4]), self.rates[3]);
        }
        let width = self.source[i + 1] - self.source[i];
        let t = ((h - self.source[i]) / width).clamp(0., 1.);
        let (value, derivative) = rational(t, self.rates[i], self.tangents[i], self.tangents[i + 1]);
        let y = self.dest[i] + (self.dest[i + 1] - self.dest[i]) * value;
        (y, self.rates[i] * derivative)
    }

    fn apply(&self, p: Triple) -> Triple {
        let h = brightness(p);
        if h == 0. { return p; }
        let (y, slope) = self.curve(h);
        let gain = ray_gain(p[0], p[1].hypot(p[2]), y);
        let toned = p.map(|v| v * gain);
        if self.follow == 0. { return toned; }
        let e2 = (h * slope / y).powi(2);
        let g = (self.follow * (e2 - 1.) / (e2 + 1.)).exp2();
        preserve(toned, toned[1] * g, toned[2] * g)
    }
}

struct Warp {
    gap: [f64; 6],
    tangents: [f64; 6],
    density: [f64; 6],
    controls: [[f64; 5]; 6],
    protection: f64,
}

impl Warp {
    fn new(t: &[f64]) -> Option<Self> {
        let controls: [[f64; 5]; 6] = std::array::from_fn(|i| std::array::from_fn(|k| t[15 + 5 * i + k]));
        let gap: [f64; 6] = std::array::from_fn(|i| (60. + controls[(i + 1) % 6][2] - controls[i][2]).rem_euclid(360.));
        if gap.iter().any(|&g| g < 1.0e-4) || (gap.iter().sum::<f64>() - 360.).abs() >= 1.0e-8 { return None; }
        let tangents = std::array::from_fn(|i| harmonic(gap[(i + 5) % 6], gap[i]) / 60.);
        let density = controls.map(|r| 1. + r[1] * 0.01);
        Some(Self { gap, tangents, density, controls, protection: t[45] })
    }

    fn sector(&self, hue: f64) -> (usize, usize, f64) {
        let sector = (hue - 30.).rem_euclid(360.) / 60.;
        let i = (sector.floor() as usize).min(5);
        (i, (i + 1) % 6, sector - i as f64)
    }

    fn apply_x(&self, p: Triple) -> Triple {
        let [_, a, b] = p;
        let chroma = a.hypot(b);
        if chroma == 0. { return p; }
        let (i, k, t) = self.sector(b.atan2(a).to_degrees());
        let l = self.controls[i];
        // Choice 44 linearly interpolates gains through a geometric midpoint
        // with the midpoint-density control expressed in stops.
        let left = self.density[i];
        let right = self.density[k];
        let midpoint = (left * right).sqrt() * 2_f64.powf(l[3]);
        let gain = if t < 0.5 {
            left + 2. * t * (midpoint - left)
        } else {
            midpoint + (2. * t - 1.) * (right - midpoint)
        };
        let split = 0.5 + 0.005 * l[4];
        let first = 2. * self.gap[i] / 60. * split;
        let last = 2. * self.gap[i] / 60. * (1. - split);
        let middle = harmonic(first, last);
        let angular = if t < 0.5 {
            split * rational(t * 2., first, self.tangents[i], middle).0
        } else {
            split + (1. - split) * rational(2. * t - 1., last, middle, self.tangents[k]).0
        };
        let angle = (l[2] + self.gap[i] * angular - 60. * t).to_radians();
        let (s, c) = angle.sin_cos();
        preserve(p, gain * (a * c - b * s), gain * (a * s + b * c))
    }

    fn apply_e(&self, p: Triple) -> Triple {
        let chroma = p[1].hypot(p[2]);
        if chroma == 0. { return p; }
        let (i, k, t) = self.sector(p[2].atan2(p[1]).to_degrees());
        // Choice 44 applies linear exposure at twice each slider value.
        let exposure = 2. * (self.controls[i][0] * (1. - t) + self.controls[k][0] * t);
        let protection = (chroma / chroma.hypot(self.protection * p[0])).powi(2);
        p.map(|v| v * (protection * exposure).exp2())
    }
}

fn raw_saturation(x: f64) -> f64 { (34.09902169100728 / 75.) * x / ((1. - x) * (1. + x)).sqrt() }

fn saturation_decode(position: f64) -> f64 { raw_saturation(position) }

pub(crate) fn slope_bound(knee: f64) -> f64 { 0.9 / 0.45_f64.max(raw_saturation(knee)) }

fn opponent_scale([a, b]: [f64; 2], inverse: bool) -> [f64; 2] {
    let aw = 3.05 * WHITE_RESPONSE;
    let e0 = 1. - 0.0582 - 0.0258 - 0.1347 + 0.0289;
    let eprime0 = -0.1475 - 2. * 0.0308 + 3. * 0.0385 + 4. * 0.0096;
    let factor0 = 1204. / aw * e0;
    let cross = 1204. / aw * eprime0;
    let radius = a.hypot(b);
    if radius == 0. {
        let cross = if inverse { -cross / factor0.powi(2) } else { cross };
        let factor = if inverse { factor0.recip() } else { factor0 };
        return [factor * a + cross * b, factor * b];
    }
    let factor = 1204. / aw * eccentricity(a / radius, b / radius);
    let factor = if inverse { factor.recip() } else { factor };
    [factor * a, factor * b]
}

fn tint([j, a, b]: Triple, knots: &[f64; 6], values: &[[f64; 2]; 6]) -> Triple {
    let height = j.abs().sqrt();
    let mut weights = [0.; 5];
    for i in 0..5 {
        let u = (height - knots[i]) / (knots[i + 1] - knots[i]);
        weights[i] = u.clamp(0., 1.);
        if i == 0 { weights[i] = weights[i] * weights[i] * (3. - 2. * weights[i]); }
        if i == 4 { weights[i] = u.max(0.); }
    }
    let mut shift = [0.; 2];
    let mut previous = [0.; 2];
    for i in 0..5 {
        for axis in 0..2 {
            shift[axis] += weights[i] * (values[i + 1][axis] - previous[axis]);
            previous[axis] = values[i + 1][axis];
        }
    }
    let [a, b] = opponent_scale([a, b], true);
    let [a, b] = opponent_scale([a + shift[0], b + shift[1]], false);
    [j, a, b]
}

fn black_level(j: f64, amount: f64) -> f64 {
    let t = (j / F9_LOCATIONS[6]).clamp(-1., 1.);
    let q = F9_LOCATIONS[9];
    let k = 2. / (1. + q);
    let shape = if t >= 0. {
        if t < q { 1. - k * t }
        else { (1. - t).powi(2) / (1. - q.powi(2)) }
    } else {
        (1. + t).powi(2) * (1. - (2. + k) * t)
    };
    if j.abs() >= F9_LOCATIONS[6] { j } else { j + amount * shape }
}

fn saturation(p: Triple, contrast: f64, pivot: f64, stops: f64) -> Triple {
    let [j, a, b] = p;
    let chroma = a.hypot(b);
    if chroma == 0. { return p; }
    let radius = j.abs() * pivot;
    let ratio = chroma.min(radius) / chroma.max(radius);
    let blend = contrast * (1. - ratio) + ratio;
    let gain = if chroma < radius { 1. / blend } else { blend } * stops.exp2();
    [j, a * gain, b * gain]
}

fn compression(p: Triple, strength: f64, knee: f64, slope: f64, transition: f64) -> Triple {
    let [j, a, b] = p;
    let h = j.abs();
    let chroma = a.hypot(b);
    if chroma == 0. { return p; }
    let c = chroma;
    let knee_radius = knee;
    if c <= knee_radius * h || strength == 0. { return p; }
    let axis = if h > 0. && h < transition { 2. * transition - transition * transition / h }
        else if h > 0. { h } else { transition };
    let start = if h > 0. {
        let offset = axis - slope * c;
        let rate = slope * knee_radius;
        let k = 1. - rate;
        let join = if offset < k * transition {
            let b = 2. - offset / transition;
            (2. * transition / b) / (1. + (1. - 4. * rate / (b * b)).max(0.).sqrt())
        } else { offset / k };
        knee_radius * join
    } else { 0. };
    let start = start.min(c);
    let excess = c - start;
    let u = strength * (excess / 100.).sqrt();
    let gain = (1. + u).powi(-2);
    let removed = excess * (1. - gain);
    let shifted = axis - slope * removed;
    let mapped = if shifted < transition { transition * transition / (2. * transition - shifted) } else { shifted };
    let chroma_gain = gain + (1. - gain) * start / c;
    [if h == 0. || slope == 0. { j } else { mapped.copysign(j) }, a * chroma_gain, b * chroma_gain]
}

pub(crate) struct PreparedGrade {
    linear: Matrix,
    cones_to_xyz: Matrix,
    xyz_to_ap1: Matrix,
    tone: Tone,
    warp: Warp,
    black: f64,
    tint_knots: [f64; 6],
    tint: [[f64; 2]; 6],
    appearance: [f64; 5],
    saturation_stops: f64,
    output: Option<[f64; 4]>,
}

impl PreparedGrade {
    pub(crate) fn new(t: &[f64], display: bool) -> Option<Self> {
        let count = if display { CONTROL_COUNT } else { OPEN_COUNT };
        if t.len() != count || t.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let warp = Warp::new(t)?;
        let white = mat(CAT, xyz(WHITE));
        let [contrast, _, strength, knee, slope] = <[f64; 5]>::try_from(&t[57..62]).ok()?;
        let appearance = [contrast, raw_saturation(F9_LOCATIONS[10]), strength, raw_saturation(knee),
            slope.clamp(-slope_bound(knee), slope_bound(knee))];
        Some(Self {
            linear: linear(t),
            cones_to_xyz: mul(inverse(CAT), diagonal(white)),
            xyz_to_ap1: inverse(ap1_to_xyz()),
            tone: Tone::new(t),
            warp,
            black: t[46],
            tint_knots: [0., F9_LOCATIONS[2], F9_LOCATIONS[3], F9_LOCATIONS[4], 100., F9_LOCATIONS[8]].map(f64::sqrt),
            tint: std::array::from_fn(|i| if i == 0 { [0., 0.] } else {
                let index = 47 + (i - 1) * 2;
                opponent_scale([t[index], t[index + 1]], true)
            }),
            appearance,
            saturation_stops: t[58],
            output: if display { <[f64; 4]>::try_from(&t[62..]).ok() } else { None },
        })
    }

    /// Precomputed operands in the order consumed by fit_webgpu.ts.
    /// A zero validity flag is reserved for candidates rejected before dispatch.
    pub(crate) fn gpu_parameters(&self) -> [f32; GPU_STRIDE] {
        let mut out = [0.; GPU_STRIDE];
        let mut put = |offset: usize, values: &[f64]| {
            for (slot, &value) in out[offset..offset + values.len()].iter_mut().zip(values) {
                *slot = value as f32;
            }
        };
        for (i, matrix) in [self.linear, self.cones_to_xyz, self.xyz_to_ap1].into_iter().enumerate() {
            for (j, row) in matrix.iter().enumerate() { put(9 * i + 3 * j, row); }
        }
        put(27, &self.tone.dest);
        put(32, &self.tone.source);
        put(37, &self.tone.rates);
        put(41, &self.tone.tangents);
        put(46, &[self.tone.follow]);
        put(57, &self.warp.gap);
        put(63, &self.warp.tangents);
        put(69, &self.warp.density);
        for (i, controls) in self.warp.controls.iter().enumerate() { put(75 + 5 * i, controls); }
        put(105, &[self.warp.protection, F9_LOCATIONS[6], F9_LOCATIONS[9], self.black]);
        put(109, &self.tint_knots);
        for (i, tint) in self.tint.iter().enumerate() { put(115 + 2 * i, tint); }
        put(127, &self.appearance);
        if let Some(output) = self.output {
            put(132, &output);
            put(138, &[1.]);
        }
        put(136, &[self.saturation_stops]);
        put(137, &[F9_LOCATIONS[5]]);
        put(139, &[1.]);
        out
    }

    pub(crate) fn apply(&self, value: Triple) -> Triple {
        if !value.iter().all(|x| x.is_finite()) { return [f64::NAN; 3]; }
        let points = chart(normalized_cones(mat(self.linear, value)).map(|v| response(v, true)));
        let [j, a, b] = self.tone.apply(self.warp.apply_x(points));
        let j = black_level(j, self.black);
        let p = tint([j, a, b], &self.tint_knots, &self.tint);
        let [contrast, pivot, strength, knee, slope] = self.appearance;
        let p = saturation(p, contrast, pivot, self.saturation_stops);
        let p = compression(p, strength, knee, slope, F9_LOCATIONS[5]);
        let p = self.warp.apply_e(p);
        let v = mat(self.cones_to_xyz, chart_to_cones(p));
        if !v.iter().all(|x| x.is_finite()) { return [f64::NAN; 3]; }
        if let Some(controls) = &self.output {
            let ap1 = mat(self.xyz_to_ap1, v);
            let peak = ap1.into_iter().fold(0., f64::max);
            let rgb = std::array::from_fn(|i| {
                let x = ap1[i];
                let width = 1. - controls[i];
                let reach = controls[3] - 1.;
                let mut y = x.max(0.);
                if peak > 0. && width > 0. && reach > 0. && x < peak * width && x > -peak * reach {
                    let excess = width - x / peak;
                    let h = width / (width + reach);
                    let shoulder = if excess <= width {
                        excess * (1. - 0.5 * (1. - h) * excess / width)
                    } else {
                        let b = (width + reach - excess) / reach;
                        width * (1. - 0.5 * (1. - h) * b * b)
                    };
                    y = y.max(peak * (width - shoulder));
                }
                y.min(1024.)
            });
            modcam16_color_core::aces_output::forward(1, rgb)
        } else { v }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reset(display: bool) -> Vec<f64> {
        controls(display).into_iter().map(|c| c.value).collect()
    }

    fn close(actual: Triple, expected: Triple, tolerance: f64) {
        for (a, e) in actual.into_iter().zip(expected) {
            assert!((a - e).abs() <= tolerance * (1. + e.abs()), "{actual:?} vs {expected:?}");
        }
    }

    #[test]
    fn modcam_ucs_inverse_round_trips_neutral_hdr_and_signed_xyz() {
        let white = xyz(WHITE);
        for xyz_value in [
            [0.; 3],
            white.map(|v| v * 1.0e-7),
            white.map(|v| v * 0.18),
            [white[0] * 0.18 + 1.0e-5, 0.18, white[2] * 0.18 - 1.0e-5],
            [4.0, 2.0, 0.5],
            [-0.04, 0.03, -0.01],
            [-0.25, 0.18, 3.0],
        ] {
            let coordinates = ucs(xyz_value);
            let reconstructed = xyz_from_ucs(coordinates).expect("finite UCS should be invertible");
            close(reconstructed, xyz_value, 2.0e-10);
        }
    }

    #[test]
    fn reset_preserves_signed_open_values() {
        let grade = PreparedGrade::new(&reset(false), false).unwrap();
        for point in [[0.; 3], [0.05, 0.1, 0.3], [-0.4, 0.2, -0.25], [2000., 500., 300.]] {
            close(grade.apply(point), point, 1.0e-10);
        }
    }

    #[test]
    fn output_is_display_only_and_uses_the_rec709_view() {
        let open = reset(false);
        let display = reset(true);
        assert_eq!(open.len(), 62);
        assert_eq!(&display[..62], open);
        assert_eq!(display.len(), 66);
        let output = controls(true);
        assert_eq!(output[62].name, "output_cyan_threshold");
        assert_eq!(output[63].name, "output_magenta_threshold");
        assert_eq!(output[64].name, "output_yellow_threshold");
        assert_eq!(output[65].name, "output_shared_limit");
        assert!(PreparedGrade::new(&display, false).is_none());
        let ap1 = [0.5, 0.18, 0.2];
        let fixture = mat(ap1_to_xyz(), ap1);
        let grade = PreparedGrade::new(&display, true).unwrap();
        close(grade.apply(fixture), modcam16_color_core::aces_output::forward(1, ap1), 1.0e-11);

        let ap1 = [-0.04, 0.01, 0.2];
        let fixture = mat(ap1_to_xyz(), ap1);
        let mut limited = display.clone();
        limited[65] = 1.25;
        let expected = [0, 1, 2].map(|i| {
            let x = ap1[i];
            let peak = 0.2_f64;
            let width = 1. - limited[62 + i];
            let reach = limited[65] - 1.;
            if x < peak * width && x > -peak * reach {
                let excess = width - x / peak;
                let h = width / (width + reach);
                let shoulder = if excess <= width {
                    excess * (1. - 0.5 * (1. - h) * excess / width)
                } else {
                    let b = (width + reach - excess) / reach;
                    width * (1. - 0.5 * (1. - h) * b * b)
                };
                (peak * (width - shoulder)).max(x.max(0.))
            } else {
                x.max(0.)
            }
        });
        let actual = PreparedGrade::new(&limited, true).unwrap().apply(fixture);
        close(actual, modcam16_color_core::aces_output::forward(1, expected), 1.0e-11);
    }

    #[test]
    fn rejects_warp_fold_and_exposes_matching_gpu_layout() {
        let mut open = reset(false);
        let packed = PreparedGrade::new(&open, false).unwrap().gpu_parameters();
        assert_eq!(packed[57..63], [60.; 6]);
        assert_eq!(packed[138..140], [0., 1.]);
        assert_eq!(PreparedGrade::new(&reset(true), true).unwrap().gpu_parameters()[138..140], [1., 1.]);
        open[17] = 90.;
        assert!(PreparedGrade::new(&open, false).is_none());
    }

    #[test]
    fn tone_elasticity_uses_the_analytic_derivative() {
        let mut values = reset(false);
        values[9] = 0.9;
        values[10] = 20.;
        values[12] = 2.;
        values[13] = -0.45;
        let tone = Tone::new(&values);
        for h in [0.5, 5., 20., 100., 250.] {
            let delta = 1.0e-4;
            let (_, derivative) = tone.curve(h);
            let numerical = (tone.curve(h + delta).0 - tone.curve(h - delta).0) / (2. * delta);
            assert!((derivative - numerical).abs() < 1.0e-5, "h={h} analytic={derivative} numerical={numerical}");
        }
    }

    #[test]
    fn learned_tone_knots_and_highlight_tail_are_exact() {
        let values = reset(false);
        let tone = Tone::new(&values);
        for i in 0..5 {
            let expected = (tone.dest[i], if i == 4 { tone.rates[3] } else { tone.tangents[i] });
            let actual = tone.curve(tone.source[i]);
            assert!((actual.0 - expected.0).abs() < 1.0e-10);
            assert!((actual.1 - expected.1).abs() < 1.0e-10);
        }
        let h = tone.source[4] + 17.;
        let tail = tone.curve(h);
        assert!((tail.0 - tone.dest[4] - 17. * tone.rates[3]).abs() < 1.0e-10);
        assert_eq!(tail.1, tone.rates[3]);
    }

    #[test]
    fn black_level_uses_learned_endpoint_and_signed_shape() {
        let endpoint = F9_LOCATIONS[6];
        assert!((black_level(0., 1.) - 1.).abs() < 1.0e-12);
        assert!(black_level(-endpoint * 0.5, 1.) > -endpoint * 0.5);
        assert!(black_level(endpoint, 1.).to_bits() == endpoint.to_bits());
        assert!(black_level(-endpoint, 1.).to_bits() == (-endpoint).to_bits());
    }

    #[test]
    fn warp_midpoint_and_late_exposure_use_choice_44_laws() {
        let mut values = reset(false);
        values[15 + 3] = 0.5;
        values[15] = 0.2;
        let warp = Warp::new(&values).unwrap();
        let source = [12., 1.5, 3. * 3_f64.sqrt() / 2.];
        let density = 2_f64.powf(0.5);
        let expected = preserve(source, source[1] * density, source[2] * density);
        close(warp.apply_x(source), expected, 1.0e-12);

        let exposure_point = [12., 3. * 3_f64.sqrt() / 2., 1.5];
        let protection = (3. / 3_f64.hypot(0.25 * 12.)).powi(2);
        let expected = exposure_point.map(|v| v * (protection * 0.4).exp2());
        close(warp.apply_e(exposure_point), expected, 1.0e-12);
    }

    #[test]
    fn tone_compression_uses_square_root_strength_and_decoded_knee() {
        let point = [40., 5., 3.];
        let unchanged = compression(saturation(point, 1., raw_saturation(F9_LOCATIONS[10]), 0.),
            0., raw_saturation(0.65), 0., F9_LOCATIONS[5]);
        close(unchanged, point, 1.0e-12);
        let compressed = compression(saturation(point, 1., raw_saturation(F9_LOCATIONS[10]), 0.),
            0.6, raw_saturation(0.2), 0., F9_LOCATIONS[5]);
        assert_eq!(compressed[0], point[0]);
        assert!(compressed[1].hypot(compressed[2]) < point[1].hypot(point[2]));
    }

    #[test]
    fn saturation_pivot_is_fixed_and_slope_bound_uses_decoded_knee() {
        let mut values = reset(false);
        values[57] = 0.2;
        values[58] = 0.4;
        let packed = PreparedGrade::new(&values, false).unwrap().gpu_parameters();
        assert_eq!(packed[128], raw_saturation(F9_LOCATIONS[10]) as f32);
        assert_eq!(packed[136], 0.4);
        let decoded = raw_saturation(0.8);
        assert!((slope_bound(0.8) - 0.9 / 0.45_f64.max(decoded)).abs() < 1.0e-12);
    }

    #[test]
    fn tint_uses_response_plane_smooth_black_fade_and_linear_tail() {
        let grade = PreparedGrade::new(&reset(false), false).unwrap();
        let knots = grade.tint_knots;
        let mut values = [[0.; 2]; 6];
        for i in 1..6 {
            values[i] = opponent_scale([i as f64 * 0.2, i as f64 * -0.1], true);
        }
        let neutral = tint([0., 0., 0.], &knots, &values);
        close(neutral, [0., 0., 0.], 1.0e-12);
        let before_tail = tint([knots[5].powi(2), 0., 0.], &knots, &values);
        let beyond_tail = tint([(knots[5] + 0.5).powi(2), 0., 0.], &knots, &values);
        let delta = [beyond_tail[1] - before_tail[1], beyond_tail[2] - before_tail[2]];
        assert!(delta[0].is_finite() && delta[1].is_finite());
        assert!(delta[0].abs() + delta[1].abs() > 0.);
    }

    #[test]
    fn gpu_pack_contains_the_cpu_stage_operands() {
        let mut values = reset(false);
        values[46] = 0.2;
        values[58] = 1.25;
        let grade = PreparedGrade::new(&values, false).unwrap();
        let packed = grade.gpu_parameters();
        assert_eq!(&packed[27..32], &grade.tone.dest.map(|v| v as f32));
        assert_eq!(&packed[32..37], &grade.tone.source.map(|v| v as f32));
        assert_eq!(packed[105], grade.warp.protection as f32);
        assert_eq!(packed[106], F9_LOCATIONS[6] as f32);
        assert_eq!(packed[107], F9_LOCATIONS[9] as f32);
        assert_eq!(packed[108], 0.2);
        assert_eq!(packed[136], 1.25);
        assert_eq!(packed[137], F9_LOCATIONS[5] as f32);
        assert_eq!(packed[138], 0.);
        assert_eq!(packed[139], 1.);
    }
}
