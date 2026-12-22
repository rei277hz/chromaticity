//! Color-space and full-range transfer conversion at the .cube boundary.

use crate::model::{inverse, mat, rgb_to_xyz};

type Mat = [[f64; 3]; 3];
type Rgb = [f64; 3];

pub(crate) const GAMUTS: [&str; 6] = [
    "Rec.709", "ACES AP1", "ARRI Wide Gamut 3", "DaVinci Wide Gamut",
    "Sony S-Gamut3", "Sony S-Gamut3.Cine",
];
pub(crate) const TRANSFERS: [&str; 7] = [
    "Linear", "Gamma 2.4", "Cineon", "S-Log3", "ARRI LogC3",
    "DaVinci Intermediate", "ACEScct",
];

const D65: [f64; 2] = [0.3127, 0.3290];
const ACES_WHITE: [f64; 2] = [0.32168, 0.33767];

// XYZ-D65 to linear BT.2020 RGB, shared with the color-core output path.
const XYZ_TO_REC2020: Mat = [
    [1.7166511879712680, -0.3556707837763925, -0.2533662813736599],
    [-0.6666843518324890, 1.6164812366349388, 0.0157685458139111],
    [0.0176398574453108, -0.0427706132578085, 0.9421031212354739],
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Gamut { Rec709, Ap1, Arri3, Davinci, Sony3, Sony3Cine }

impl Gamut {
    const VALUES: [Self; 6] = [
        Self::Rec709, Self::Ap1, Self::Arri3, Self::Davinci, Self::Sony3, Self::Sony3Cine,
    ];

    fn matrix(self) -> Mat {
        // Primaries from BT.709, SMPTE ST 2065-1/ACEScg, and the respective
        // camera or application color-space white papers.
        let (primaries, white) = match self {
            Self::Rec709 => ([[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]], D65),
            Self::Ap1 => ([[0.713, 0.293], [0.165, 0.830], [0.128, 0.044]], ACES_WHITE),
            Self::Arri3 => ([[0.684, 0.313], [0.221, 0.848], [0.0861, -0.102]], D65),
            Self::Davinci => ([[0.8000, 0.3130], [0.1682, 0.9877], [0.0790, -0.1155]], D65),
            Self::Sony3 => ([[0.730, 0.280], [0.140, 0.855], [0.100, -0.050]], D65),
            Self::Sony3Cine => ([[0.766, 0.275], [0.225, 0.800], [0.089, -0.087]], D65),
        };
        rgb_to_xyz(primaries, white)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Transfer { Linear, Gamma24, Cineon, SLog3, LogC3, Davinci, Acescct }

impl Transfer {
    const VALUES: [Self; 7] = [
        Self::Linear, Self::Gamma24, Self::Cineon, Self::SLog3, Self::LogC3,
        Self::Davinci, Self::Acescct,
    ];
}

const SLOG3_CUT: f64 = 0.01125;
const SLOG3_CODE_CUT: f64 = 171.2102946929;
const DI_CUT: f64 = 0.00262409;
const DI_CODE_CUT: f64 = DI_CUT * DI_M;
const DI_M: f64 = 10.44426855;
const DI_C: f64 = 0.07329248;
const ACESCCT_CUT: f64 = 0.0078125;
const ACESCCT_CODE_CUT: f64 = 0.155251141552511;
const ACESCCT_M: f64 = 10.5402377416545;
const ACESCCT_B: f64 = 0.0729055341958355;

const LOGC3_MIN_STOPS: f64 = -2.321928094887362;
const LOGC3_MAX_STOPS: f64 = 1.0;

// ARRI Log C Curve, SUP 3.x, scene exposure factor. The constant 5.555556
// multiplies scene exposure inside the log. Columns are cut, b, c, d, e, f.
const LOGC3_A: f64 = 5.555556;
const LOGC3: [(f64, [f64; 6]); 11] = [
    (160.0, [0.005561, 0.080216, 0.269036, 0.381991, 5.842037, 0.092778]),
    (200.0, [0.006208, 0.076621, 0.266007, 0.382478, 5.776265, 0.092782]),
    (250.0, [0.006871, 0.072941, 0.262978, 0.382966, 5.710494, 0.092786]),
    (320.0, [0.007622, 0.068768, 0.259627, 0.383508, 5.637732, 0.092791]),
    (400.0, [0.008318, 0.064901, 0.256598, 0.383999, 5.571960, 0.092795]),
    (500.0, [0.009031, 0.060939, 0.253569, 0.384493, 5.506188, 0.092800]),
    (640.0, [0.009840, 0.056443, 0.250219, 0.385040, 5.433426, 0.092805]),
    (800.0, [0.010591, 0.052272, 0.247190, 0.385537, 5.367655, 0.092809]),
    (1000.0, [0.011361, 0.047996, 0.244161, 0.386036, 5.301883, 0.092814]),
    (1280.0, [0.012235, 0.043137, 0.240810, 0.386590, 5.229121, 0.092819]),
    (1600.0, [0.013047, 0.038625, 0.237781, 0.387093, 5.163350, 0.092824]),
];

fn logc3(stops: f64) -> [f64; 6] {
    let ei = 800.0 * stops.exp2();
    let i = LOGC3.partition_point(|&(x, _)| x <= ei).clamp(1, LOGC3.len() - 1);
    let ((lo, mut a), (hi, b)) = (LOGC3[i - 1], LOGC3[i]);
    let t = ((ei / lo).log2() / (hi / lo).log2()).clamp(0.0, 1.0);
    a = std::array::from_fn(|i| a[i] + t * (b[i] - a[i]));
    // Preserve the published curves at their stated EIs. Interpolate the
    // coefficients between them and close the resulting join for those EIs.
    if t > 1.0e-12 && t < 1.0 - 1.0e-12 {
        let [cut, offset, c, d, e, _] = a;
        a[5] = c * (LOGC3_A * cut + offset).log10() + d - e * cut;
    }
    a
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Codec {
    gamut: Gamut,
    transfer: Transfer,
    ei_stops: f64,
    to_xyz: Mat,
    from_xyz: Mat,
    logc3: [f64; 6],
}

impl Codec {
    pub(crate) fn parse(gamut: &str, transfer: &str, ei_stops: f64) -> Result<Self, &'static str> {
        let gamut = GAMUTS.iter().position(|&x| x == gamut)
            .map(|i| Gamut::VALUES[i]).ok_or("Unknown RGB gamut")?;
        let transfer = TRANSFERS.iter().position(|&x| x == transfer)
            .map(|i| Transfer::VALUES[i]).ok_or("Unknown transfer function")?;
        let ei_stops = match transfer {
            Transfer::LogC3 => {
                if !ei_stops.is_finite() || !(LOGC3_MIN_STOPS - 1e-6..=LOGC3_MAX_STOPS).contains(&ei_stops) {
                    return Err("LogC3 EI must be between 160 and 1600");
                }
                ei_stops.clamp(LOGC3_MIN_STOPS, LOGC3_MAX_STOPS)
            }
            Transfer::SLog3 if (-3.0..=3.0).contains(&ei_stops) => ei_stops,
            Transfer::SLog3 => return Err("S-Log3 EI calibration must be within three stops of EI 800"),
            _ => 0.0,
        };
        let to_xyz = gamut.matrix();
        Ok(Self {
            gamut, transfer, ei_stops, to_xyz, from_xyz: inverse(to_xyz),
            logc3: if transfer == Transfer::LogC3 { logc3(ei_stops) } else { [0.0; 6] },
        })
    }

    pub(crate) fn decode(self, encoded: Rgb) -> Rgb {
        mat(self.to_xyz, encoded.map(|v| self.decode_channel(v)))
    }

    pub(crate) fn decode_to_rec2020(self, encoded: Rgb) -> Rgb {
        mat(XYZ_TO_REC2020, self.decode(encoded))
    }

    pub(crate) fn encode(self, xyz: Rgb) -> Rgb {
        mat(self.from_xyz, xyz).map(|v| self.encode_channel(v))
    }

    pub(crate) fn metadata(self) -> (&'static str, &'static str, f64) {
        (GAMUTS[self.gamut as usize], TRANSFERS[self.transfer as usize], self.ei_stops)
    }

    fn decode_channel(self, t: f64) -> f64 {
        match self.transfer {
            Transfer::Linear => t,
            Transfer::Gamma24 => t.abs().powf(2.4).copysign(t),
            Transfer::Cineon => cineon_decode(t),
            Transfer::SLog3 => {
                let code = 1023.0 * t;
                let light = if code >= SLOG3_CODE_CUT {
                    0.19 * 10.0_f64.powf((code - 420.0) / 261.5) - 0.01
                } else {
                    (code - 95.0) * SLOG3_CUT / (SLOG3_CODE_CUT - 95.0)
                };
                light * self.ei_stops.exp2()
            }
            Transfer::LogC3 => {
                let [cut, b, c, d, e, f] = self.logc3;
                if t > e * cut + f { (10.0_f64.powf((t - d) / c) - b) / LOGC3_A }
                else { (t - f) / e }
            }
            Transfer::Davinci => {
                if t <= DI_CODE_CUT { t / DI_M }
                else { (t / DI_C - 7.0).exp2() - 0.0075 }
            }
            Transfer::Acescct => {
                if t <= ACESCCT_CODE_CUT { (t - ACESCCT_B) / ACESCCT_M }
                else { (17.52 * t - 9.72).exp2() }
            }
        }
    }

    fn encode_channel(self, x: f64) -> f64 {
        match self.transfer {
            Transfer::Linear => x,
            Transfer::Gamma24 => x.abs().powf(1.0 / 2.4).copysign(x),
            Transfer::Cineon => cineon_encode(x),
            Transfer::SLog3 => {
                let x = x / self.ei_stops.exp2();
                let code = if x >= SLOG3_CUT {
                    261.5 * ((x + 0.01) / 0.19).log10() + 420.0
                } else {
                    (SLOG3_CODE_CUT - 95.0) * (x / SLOG3_CUT) + 95.0
                };
                code / 1023.0
            }
            Transfer::LogC3 => {
                let [cut, b, c, d, e, f] = self.logc3;
                if x > cut { c * (LOGC3_A * x + b).log10() + d }
                else { e * x + f }
            }
            Transfer::Davinci => {
                if x <= DI_CUT { DI_M * x }
                else { ((x + 0.0075).log2() + 7.0) * DI_C }
            }
            Transfer::Acescct => {
                if x <= ACESCCT_CUT { ACESCCT_M * x + ACESCCT_B }
                else { (x.log2() + 9.72) / 17.52 }
            }
        }
    }
}

// Cineon has no published linear toe. Continue its value and first derivative
// at code zero below that code. This keeps standard [0,1] decoding intact and
// gives a bijection for signed values below the logarithm's linear domain.
fn cineon_toe() -> (f64, f64, f64) {
    let black = 10.0_f64.powf((95.0 - 685.0) / 300.0);
    let at_zero = 10.0_f64.powf(-685.0 / 300.0);
    let scale = 1.0 - black;
    ((at_zero - black) / scale, at_zero * 1023.0 * std::f64::consts::LN_10 / (300.0 * scale), black)
}

fn cineon_decode(t: f64) -> f64 {
    let (toe, slope, black) = cineon_toe();
    if t < 0.0 { t * slope + toe }
    else { (10.0_f64.powf((1023.0 * t - 685.0) / 300.0) - black) / (1.0 - black) }
}

fn cineon_encode(x: f64) -> f64 {
    let (toe, slope, black) = cineon_toe();
    if x < toe { (x - toe) / slope }
    else { (685.0 + 300.0 * (x * (1.0 - black) + black).log10()) / 1023.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_gamuts_have_distinct_red_primaries_and_d65_white() {
        let sony = Codec::parse(GAMUTS[4], "Linear", 0.0).unwrap();
        let cine = Codec::parse(GAMUTS[5], "Linear", 0.0).unwrap();
        for (codec, chromaticity) in [(sony, 0.730), (cine, 0.766)] {
            let red = codec.decode([1.0, 0.0, 0.0]);
            assert!((red[0] / red.iter().sum::<f64>() - chromaticity).abs() < 1e-12);
            let [x, y] = D65;
            for (actual, expected) in codec.decode([1.0; 3]).into_iter().zip([x / y, 1.0, (1.0 - x - y) / y]) {
                assert!((actual - expected).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn d65_neutral_codes_remain_neutral_in_rec2020() {
        let codec = Codec::parse("Rec.709", "Linear", 0.0).unwrap();
        for gray in [0.0, 0.18, 1.0] {
            for channel in codec.decode_to_rec2020([gray; 3]) {
                assert!((channel - gray).abs() < 1e-12, "gray {gray} became {channel}");
            }
        }
    }

    #[test]
    fn every_codec_round_trips_signed_rgb_and_highlights() {
        for gamut in GAMUTS {
            for transfer in TRANSFERS {
                let codec = Codec::parse(gamut, transfer, -0.6).unwrap();
                let sample = [-0.25, 0.18, 3.0];
                let xyz = mat(codec.to_xyz, sample);
                for (actual, expected) in codec.decode(codec.encode(xyz)).into_iter().zip(xyz) {
                    assert!((actual - expected).abs() < 1e-9, "{gamut} {transfer}: {actual} != {expected}");
                }
            }
        }
    }

    #[test]
    fn library_compatible_and_camera_gray_codes() {
        let middle = [
            ("Cineon", 0.457319613085418),
            ("S-Log3", 420.0 / 1023.0),
            ("ARRI LogC3", 0.391006832034084),
        ];
        for (transfer, expected) in middle {
            let codec = Codec::parse("Rec.709", transfer, 0.0).unwrap();
            assert!((codec.encode_channel(0.18) - expected).abs() < 1e-9);
        }
        let sony = Codec::parse("Sony S-Gamut3", "S-Log3", 1.0).unwrap();
        assert!((sony.decode_channel(420.0 / 1023.0) - 0.36).abs() < 1e-12);
    }
}
