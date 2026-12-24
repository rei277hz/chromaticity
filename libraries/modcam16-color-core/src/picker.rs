//! View-dependent linear RGB gamut picker.
//! IDs 0, 1, 2, and 4 are the retained ACES 2.0 views. IDs 5 through 8 are
//! Rec.709 SDR, P3-D65 SDR, P3-D65 HDR, and Rec.2020 HDR RGB outputs.
//! Picker exports use absolute J_HK and centered Cartesian disk coordinates.
use super::*;

const HDR203_DIFFUSE_WHITE_SCALE: f64 = 2.03;
const AP1_CUBE_MAX: f64 = 1024.0;
const CUBE_RELATIVE_EPSILON: f64 = 1.0e-6;
#[cfg(test)]
const PICKER_J_HK_1000_NITS: f64 = 217.2768649129496;
const RGB_REC709_SDR: u32 = 5;
const RGB_P3_SDR: u32 = 6;
const RGB_P3_HDR: u32 = 7;
const RGB_REC2020_HDR: u32 = 8;
const RGB_SDR_PEAK: f64 = 1.0;
const RGB_HDR_PEAK: f64 = 10.0 / HDR203_DIFFUSE_WHITE_SCALE;

// D65 XYZ to ACEScg/AP1. Bradford adaptation maps D65 to the ACES white
// point (x=.32168, y=.33767) before the AP1 primary conversion.
const XYZ_D65_TO_ACESCG_BRADFORD: [[f64; 3]; 3] = [
    [1.6605853265287416, -0.3152955607506683, -0.2415093275604310],
    [-0.6599260632263850, 1.6083914694287633, 0.0172985946702109],
    [0.0090025690822110, -0.0035668763192724, 0.9136433127809256],
];
const ACESCG_TO_XYZ_D65_BRADFORD: [[f64; 3]; 3] = [
    [0.6522375418651740, 0.1282361359684296, 0.1699822491280834],
    [0.2676721801401013, 0.6743399888469594, 0.0579878310869835],
    [-0.0053818157471284, 0.0013690601649103, 1.0930705063021120],
];

fn ap1_from_xyz_d65(xyz: [f64; 3]) -> [f64; 3] {
    mat(&XYZ_D65_TO_ACESCG_BRADFORD, xyz)
}

fn xyz_d65_from_ap1(ap1: [f64; 3]) -> [f64; 3] {
    mat(&ACESCG_TO_XYZ_D65_BRADFORD, ap1)
}

fn clamp_rgb(rgb: [f64; 3], peak: f64) -> [f64; 3] {
    rgb.map(|value| value.clamp(0.0, peak))
}

#[derive(Clone, Copy)]
struct Gamut {
    xyz_to_rgb: &'static [[f64; 3]; 3],
    rgb_to_xyz: &'static [[f64; 3]; 3],
    peak: f64,
}

fn rgb_view_parameters(view: u32) -> Option<Gamut> {
    let (xyz_to_rgb, rgb_to_xyz, peak) = match view {
        RGB_REC709_SDR => (&XYZ_TO_REC709, &REC709_TO_XYZ, RGB_SDR_PEAK),
        RGB_P3_SDR => (&XYZ_TO_P3, &P3_TO_XYZ, RGB_SDR_PEAK),
        RGB_P3_HDR => (&XYZ_TO_P3, &P3_TO_XYZ, RGB_HDR_PEAK),
        RGB_REC2020_HDR => (&XYZ_TO_REC2020, &REC2020_TO_XYZ, RGB_HDR_PEAK),
        _ => return None,
    };
    Some(Gamut {
        xyz_to_rgb,
        rgb_to_xyz,
        peak,
    })
}

fn view_gamut(view: u32) -> Gamut {
    rgb_view_parameters(view).unwrap_or(Gamut {
        xyz_to_rgb: &XYZ_D65_TO_ACESCG_BRADFORD,
        rgb_to_xyz: &ACESCG_TO_XYZ_D65_BRADFORD,
        peak: AP1_CUBE_MAX,
    })
}

fn cube_contains(rgb: [f64; 3], peak: f64) -> bool {
    // The WebGPU mask uses the same tolerance for matrix and f32 roundoff.
    let tolerance = CUBE_RELATIVE_EPSILON * max3(rgb.map(f64::abs)).max(1.0);
    finite3(rgb) && min3(rgb) >= -tolerance && max3(rgb) <= peak + tolerance
}

fn view_domain_rgb(view: u32, xyz_d65: [f64; 3], acescg: [f64; 3]) -> [f64; 3] {
    rgb_view_parameters(view).map_or(acescg, |gamut| mat(gamut.xyz_to_rgb, xyz_d65))
}

fn domain_valid(view: u32, xyz_d65: [f64; 3], acescg: [f64; 3]) -> bool {
    cube_contains(view_domain_rgb(view, xyz_d65, acescg), view_gamut(view).peak)
}

fn linear_interval_max_abs(lo: [f64; 3], hi: [f64; 3], weights: [f64; 3]) -> f64 {
    let mut min: f64 = 0.0;
    let mut max: f64 = 0.0;
    for i in 0..3 {
        let a = weights[i] * lo[i];
        let b = weights[i] * hi[i];
        min += a.min(b);
        max += a.max(b);
    }
    min.abs().max(max.abs())
}

/// Return the usable J_HK maximum for the selected view's lightness ruler.
#[wasm_bindgen]
pub fn picker_j_hk_max(view: u32) -> f64 {
    // Round the highest measured AP1 peak-white crossing up to a tenth
    // and add 0.1 J_HK. Only the ruler stops here, not AP1 membership.
    match view {
        0 => return 14090.0, // HDR Rec.2020
        1 => return 4110.2,  // SDR Rec.709
        2 => return 14090.6, // HDR P3-D65
        4 => return 4110.4,  // SDR P3-D65
        _ => {}
    }
    let gamut = view_gamut(view);
    let model = normalized_model(2);
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    // Cone extrema occur on cube corners because the RGB-to-cone map is
    // linear. The response is monotone. Bound J_A and opponent components
    // over the enclosing response box so chroma in the interior is covered.
    for corner in 0..8 {
        let rgb = std::array::from_fn(|i| {
            if corner & (1 << i) == 0 { 0.0 } else { gamut.peak }
        });
        let xyz = mat(gamut.rgb_to_xyz, rgb).map(|v| v * 100.0);
        let cones = mat(&CAT16, xyz);
        for i in 0..3 {
            let value = response(cones[i] * model.adaptation[i], model.cam_f_l) - 0.1;
            lo[i] = lo[i].min(value);
            hi[i] = hi[i].max(value);
        }
    }
    let achromatic = linear_interval_max_abs(lo, hi, [2.0, 1.0, 0.05]);
    let j = 100.0 * (achromatic / model.cam_a_w).powf(SURROUND_C * model.cam_z);
    let a = linear_interval_max_abs(lo, hi, [1.0, -12.0 / 11.0, 1.0 / 11.0]);
    let b = linear_interval_max_abs(lo, hi, [1.0 / 9.0, 1.0 / 9.0, -2.0 / 9.0]);
    // Bound the eccentricity by the sum of the absolute Fourier coefficients.
    let max_eccentricity = 1.474;
    let chroma = (35.0 * 43.0 * SURROUND_N_C * max_eccentricity / model.cam_a_w) * a.hypot(b);
    (j * j + HK_COEFFICIENT * chroma).sqrt().ceil()
}

fn aces_view_profile(view: u32) -> u32 {
    match view {
        1 => 1,
        2 => 2,
        4 => 4,
        _ => 0,
    }
}

fn view_rgb(view: u32, xyz_d65: [f64; 3], acescg: [f64; 3]) -> [f64; 3] {
    if let Some(gamut) = rgb_view_parameters(view) {
        return clamp_rgb(mat(gamut.xyz_to_rgb, xyz_d65), gamut.peak);
    }
    let profile = aces_view_profile(view);
    let matrix = match profile {
        0 => &XYZ_TO_REC2020,
        2 | 4 => &XYZ_TO_P3,
        _ => &XYZ_TO_REC709,
    };
    mat(matrix, aces_output::forward(profile, acescg))
}

fn source_sample(view: u32, code: [f64; 3]) -> Sample {
    let xyz = match decode_cartesian_jhk(code) {
        Some((j, c, h)) => modcam_to_xyz(normalized_model(2), j, c, h),
        None => [f64::NAN; 3],
    };
    let candidate_acescg = ap1_from_xyz_d65(xyz);
    let source_rgb = view_domain_rgb(view, xyz, candidate_acescg);
    let valid = finite3(xyz) && cube_contains(source_rgb, view_gamut(view).peak);
    let acescg = if valid {
        candidate_acescg
    } else {
        [f64::NAN; 3]
    };
    Sample {
        xyz,
        source_rgb,
        acescg,
        valid: valid && finite3(acescg),
    }
}

fn neutral_xyz(j_hk: f64) -> [f64; 3] {
    modcam_to_xyz(normalized_model(2), j_hk, 0.0, 0.0)
}

/// Layout (all floating point):
/// 0 valid; 1..3 Bradford-adapted ACEScg/AP1; 4..6 source-preview display P3;
/// 7..9 source-preview sRGB; 10..12 sRGB-transfer-encoded AP1;
/// 13..18 reserved; 19 foreground-matching J_HK;
/// 20..22 J_HK and Cartesian disk coordinates; 23..25 selected cube linear RGB
/// (reference-white units, where 1.0 is 203 nits);
/// 26..28 picked view linear RGB (HDR reference-white units);
/// 29..31 surround view linear RGB (HDR reference-white units); 32 reserved.
#[wasm_bindgen]
pub fn picker_evaluate(view: u32, j_hk: f64, x: f64, y: f64, background_j_hk: f64) -> Vec<f64> {
    let sample = source_sample(view, [j_hk, x, y]);
    let requested_background_j = if background_j_hk.is_finite() {
        background_j_hk.max(0.0)
    } else {
        0.0
    };
    let background_xyz = neutral_xyz(requested_background_j);
    let background_scene = ap1_from_xyz_d65(background_xyz);
    let mut out = vec![if sample.valid { 1.0 } else { 0.0 }];
    out.extend(sample.acescg);
    out.extend(display_xyz_f64(sample.xyz, &XYZ_TO_P3));
    out.extend(display_xyz_f64(sample.xyz, &XYZ_TO_REC709));
    out.extend(encode_extended_rgb(sample.acescg));
    out.extend([0.0; 6]);
    out.extend([j_hk, j_hk, x, y]);
    out.extend(sample.source_rgb);
    out.extend(if sample.valid {
        view_rgb(view, sample.xyz, sample.acescg)
    } else {
        [0.0; 3]
    });
    out.extend(view_rgb(view, background_xyz, background_scene));
    out.push(0.0);
    out
}

fn rec709_preview_bytes(linear: [f64; 3]) -> [u8; 3] {
    // The browser writes the rendered color to an f32 buffer before encoding.
    encode_display_rgb(linear.map(|value| f64::from(value as f32)))
        .map(|value| (value * 255.0).round() as u8)
}

/// Import the displayed Rec.709 hex and return [valid, J_HK, disk x, disk y].
/// ACES SDR uses the canonical inverse for this explicit Set operation only.
#[wasm_bindgen]
pub fn picker_from_rec709_encoded(view: u32, red: f64, green: f64, blue: f64) -> Vec<f64> {
    let encoded = [red, green, blue];
    if !matches!(view, 1 | RGB_REC709_SDR)
        || !encoded.iter().all(|value| (0.0..=1.0).contains(value))
    {
        return vec![0.0, f64::NAN, f64::NAN, f64::NAN];
    }
    let linear = encoded.map(decode_srgb);
    let input_xyz = mat(&REC709_TO_XYZ, linear);
    let xyz = if view == 1 {
        let scene = aces_output::inverse_from_xyz_d65(1, input_xyz);
        xyz_d65_from_ap1(scene)
    } else {
        input_xyz
    };
    let (code, appearance_valid) = cartesian_jhk_from_xyz(xyz, 1.0e-8);
    let sample = source_sample(view, code);
    let valid = appearance_valid
        && sample.valid
        && encoded.map(|v| (v * 255.0).round() as u8)
            == rec709_preview_bytes(view_rgb(view, sample.xyz, sample.acescg));
    vec![if valid { 1.0 } else { 0.0 }, code[0], code[1], code[2]]
}

fn picker_analyze_xyz_d65_with_reference_white_encoded_as_linear_203_impl(
    raster_xyz: [f64; 3],
    reference_white_encoded_as_linear_203: bool,
    view: u32,
) -> Vec<f64> {
    let source_xyz = if reference_white_encoded_as_linear_203 {
        raster_xyz.map(|v| v / HDR203_DIFFUSE_WHITE_SCALE)
    } else {
        raster_xyz
    };
    let acescg = ap1_from_xyz_d65(source_xyz);
    let (code, valid) = solve_code(view, acescg, source_xyz);
    let mut out = Vec::with_capacity(7);
    out.push(if valid { 1.0 } else { 0.0 });
    out.extend(acescg);
    out.extend(code);
    out
}

/// Analyze a prepared display-referred XYZ-D65 sample. RGB sources are adapted
/// to XYZ-D65 before reaching it. The returned AP1 readout is derived with
/// Bradford adaptation to the ACES white, without an inverse view transform.
#[wasm_bindgen]
pub fn picker_analyze_xyz_d65_with_reference_white_encoded_as_linear_203(
    x: f64,
    y: f64,
    z: f64,
    reference_white_encoded_as_linear_203: bool,
    view: u32,
) -> Vec<f64> {
    picker_analyze_xyz_d65_with_reference_white_encoded_as_linear_203_impl(
        [x, y, z],
        reference_white_encoded_as_linear_203,
        view,
    )
}

#[wasm_bindgen]
pub fn picker_analyze_xyz_d65_with_display_linear_one_as_hdr203_white(
    x: f64,
    y: f64,
    z: f64,
    reference_white_encoded_as_linear_203: bool,
    view: u32,
) -> Vec<f64> {
    picker_analyze_xyz_d65_with_reference_white_encoded_as_linear_203(
        x,
        y,
        z,
        reference_white_encoded_as_linear_203,
        view,
    )
}

/// Analyze a prepared scene-linear ACES2065-1/AP0 sample. The AP0-to-ACEScg
/// matrix is applied directly: no display-linear multiplier, inverse view
/// transform, or RGB clamp is involved. Membership is checked against the
/// selected view's cube before making the sample an available snap target.
///
/// Return layout [valid coordinates, ACEScg R/G/B, J_HK, disk x, disk y].
#[wasm_bindgen]
pub fn picker_analyze_scene_ap0(red: f64, green: f64, blue: f64, view: u32) -> Vec<f64> {
    let ap0 = [red, green, blue];
    let acescg = aces_output::ap0_to_acescg(ap0);
    let (code, valid) = solve_code(view, acescg, xyz_d65_from_ap1(acescg));
    let mut out = Vec::with_capacity(7);
    out.push(if valid { 1.0 } else { 0.0 });
    out.extend(acescg);
    out.extend(code);
    out
}

/// Convert prepared display-referred XYZ-D65 pixels to the selected view.
#[wasm_bindgen]
pub fn picker_display_rgb_xyz_d65_batch(
    pixels: &[f32],
    view: u32,
    reference_white_encoded_as_linear_203: bool,
) -> Vec<f32> {
    if pixels.len() % 3 != 0 {
        return Vec::new();
    }
    let scale = if reference_white_encoded_as_linear_203 {
        1.0 / HDR203_DIFFUSE_WHITE_SCALE
    } else {
        1.0
    };
    let mut output = Vec::with_capacity(pixels.len());
    for pixel in pixels.chunks_exact(3) {
        let xyz = [
            pixel[0] as f64 * scale,
            pixel[1] as f64 * scale,
            pixel[2] as f64 * scale,
        ];
        let acescg = ap1_from_xyz_d65(xyz);
        output.extend(view_rgb(view, xyz, acescg).into_iter().map(|v| v as f32));
    }
    output
}

/// Present prepared scene-linear ACES2065-1/AP0 through the selected forward
/// ACES view. Input scene channels are matrix-converted to ACEScg without
/// clamping before the view transform.
#[wasm_bindgen]
pub fn picker_display_rgb_scene_ap0_batch(pixels: &[f32], view: u32) -> Vec<f32> {
    if pixels.len() % 3 != 0 {
        return Vec::new();
    }
    let mut output = Vec::with_capacity(pixels.len());
    for pixel in pixels.chunks_exact(3) {
        let ap0 = [pixel[0] as f64, pixel[1] as f64, pixel[2] as f64];
        let displayed = if let Some(gamut) = rgb_view_parameters(view) {
            clamp_rgb(
                mat(gamut.xyz_to_rgb, xyz_d65_from_ap1(aces_output::ap0_to_acescg(ap0))),
                gamut.peak,
            )
        } else {
            let profile = aces_view_profile(view);
            let xyz = aces_output::forward_from_ap0(profile, ap0);
            let matrix = match profile {
                0 => &XYZ_TO_REC2020,
                2 | 4 => &XYZ_TO_P3,
                _ => &XYZ_TO_REC709,
            };
            mat(matrix, xyz)
        };
        output.extend(displayed.into_iter().map(|v| v as f32));
    }
    output
}

/// Solve J_HK and Cartesian disk coordinates from an averaged ACEScg
/// scene-linear colour.  Image-locator averages are intentionally performed
/// in ACEScg before this nonlinear forward solve.
#[wasm_bindgen]
pub fn picker_code_from_acescg(red: f64, green: f64, blue: f64, view: u32) -> Vec<f64> {
    let acescg = [red, green, blue];
    let xyz = xyz_d65_from_ap1(acescg);
    let (code, valid) = solve_code(view, acescg, xyz);
    let mut out = Vec::with_capacity(4);
    out.push(if valid { 1.0 } else { 0.0 });
    out.extend(code);
    out
}

fn solve_code(view: u32, acescg: [f64; 3], xyz: [f64; 3]) -> ([f64; 3], bool) {
    let (code, appearance_valid) = cartesian_jhk_from_xyz(xyz, 1.0e-10);
    (
        code,
        finite3(acescg) && finite3(xyz) && appearance_valid && domain_valid(view, xyz, acescg),
    )
}

/// Render selected-view display-linear RGB for one Cartesian slice row range.
///
/// Each pixel is `[R, G, B, valid]`. This is the deterministic fallback for
/// the WebGPU slice renderer. The selected view supplies both the cube for
/// membership and the transform for rendering its colors.
#[wasm_bindgen]
pub fn picker_render_linear_rows(
    view: u32,
    j_hk: f64,
    width: u32,
    height: u32,
    y_start: u32,
    y_end: u32,
) -> Vec<f32> {
    let width = width.max(1) as usize;
    let height = height.max(1) as usize;
    let start = (y_start as usize).min(height);
    let end = (y_end as usize).min(height).max(start);
    let mut output = vec![0.0_f32; (end - start) * width * 4];
    for y in start..end {
        for x in 0..width {
            let sx = if width == 1 {
                0.0
            } else {
                2.0 * x as f64 / (width - 1) as f64 - 1.0
            };
            let sy = if height == 1 {
                0.0
            } else {
                1.0 - 2.0 * y as f64 / (height - 1) as f64
            };
            let sample = source_sample(view, [j_hk, sx, sy]);
            let index = ((y - start) * width + x) * 4;
            if sample.valid {
                let rgb = view_rgb(view, sample.xyz, sample.acescg);
                output[index] = rgb[0] as f32;
                output[index + 1] = rgb[1] as f32;
                output[index + 2] = rgb[2] as f32;
                output[index + 3] = 1.0;
            }
        }
    }
    output
}

/// ACES fixed-function parameters and reach/cusp tables for the WGSL slice
/// implementation. Values originate in the checked-in official OCIO config;
/// the CPU implementation and independent OCIO oracle define its ordering.
#[wasm_bindgen]
pub fn picker_gpu_parameters() -> Vec<f32> {
    aces_output::gpu_parameter_blob()
}

/// Fixed 18 seven-float records with J_HK, disk x/y, selected-view display
/// linear RGB for the dot fill, and membership in the selected cube.
#[wasm_bindgen]
pub fn picker_colorchecker_mode(view: u32) -> Vec<f64> {
    let mut output = Vec::with_capacity(126);
    for lab in COLORCHECKER_LAB_D50 {
        let scene = colorchecker_scene_target(lab);
        let xyz = xyz_d65_from_ap1(scene);
        let (code, valid) = solve_code(view, scene, xyz);
        output.extend(code);
        output.extend(view_rgb(view, xyz, scene));
        output.push(if valid { 1.0 } else { 0.0 });
    }
    output
}

#[wasm_bindgen]
pub fn picker_colorchecker() -> Vec<f64> {
    let mut output = Vec::with_capacity(180);
    for lab in COLORCHECKER_LAB_D50 {
        let scene = colorchecker_scene_target(lab);
        let xyz = xyz_d65_from_ap1(scene);
        let (code, valid) = solve_code(0, scene, xyz);
        output.extend(code);
        output.extend(display_xyz_f64(xyz, &XYZ_TO_P3));
        output.extend(display_xyz_f64(xyz, &XYZ_TO_REC709));
        output.push(if valid { 1.0 } else { 0.0 });
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn views_share_coordinates_scene_and_background_marker() {
        let base = picker_evaluate(2, 80.0, 0.0, 0.0, 32.0);
        for view in [0, 1, 2, 4, RGB_REC709_SDR, RGB_P3_SDR, RGB_P3_HDR, RGB_REC2020_HDR] {
            let other = picker_evaluate(view, 80.0, 0.0, 0.0, 32.0);
            assert_eq!(&other[..23], &base[..23]);
        }
    }

    #[test]
    fn picker_ap1_conversion_uses_bradford_between_d65_and_aces_white() {
        let d65_white = [0.9504559270516716, 1.0, 1.0890577507598784];
        let ap1_white = ap1_from_xyz_d65(d65_white);
        for channel in ap1_white {
            assert!((channel - 1.0).abs() < 2.0e-9, "AP1 white channel {channel}");
        }
        let sample = [0.08, 0.17, 0.31];
        let restored = xyz_d65_from_ap1(ap1_from_xyz_d65(sample));
        for channel in 0..3 {
            assert!((restored[channel] - sample[channel]).abs() < 2.0e-9);
        }
    }

    #[test]
    fn rgb_views_convert_xyz_and_clip_to_their_declared_ranges() {
        let xyz = [0.8, 0.5, 0.2];
        for (view, matrix, peak) in [
            (RGB_REC709_SDR, &XYZ_TO_REC709, RGB_SDR_PEAK),
            (RGB_P3_SDR, &XYZ_TO_P3, RGB_SDR_PEAK),
            (RGB_P3_HDR, &XYZ_TO_P3, RGB_HDR_PEAK),
            (RGB_REC2020_HDR, &XYZ_TO_REC2020, RGB_HDR_PEAK),
        ] {
            let expected = clamp_rgb(mat(matrix, xyz), peak);
            let actual = view_rgb(view, xyz, ap1_from_xyz_d65(xyz));
            for channel in 0..3 {
                assert!((actual[channel] - expected[channel]).abs() < 1.0e-12);
                assert!((0.0..=peak).contains(&actual[channel]));
            }
        }
        let high_xyz = mat(&REC2020_TO_XYZ, [RGB_HDR_PEAK; 3]);
        let rec709 = view_rgb(RGB_REC709_SDR, high_xyz, ap1_from_xyz_d65(high_xyz));
        assert_eq!(rec709, [RGB_SDR_PEAK; 3]);
    }

    #[test]
    fn physical_white_endpoints_and_neutral_surround_match() {
        for (nits, j) in [
            (0.0, 0.0),
            (100.0, 76.02655940839014),
            (203.0, 100.0),
            (1000.0, PICKER_J_HK_1000_NITS),
        ] {
            for view in [0, 1, 2, 4] {
                let value = picker_evaluate(view, j, 0.0, 0.0, j);
                assert_eq!(value[0], 1.0);
                for channel in 0..3 {
                    assert!((value[23 + channel] * 203.0 - nits).abs() < 1e-5);
                    assert!((value[26 + channel] - value[29 + channel]).abs() < 1e-7);
                }
            }
        }
    }

    #[test]
    fn background_j_is_absolute_and_invalid_picks_have_no_scene() {
        let zero = picker_evaluate(2, 60.0, 0.0, 0.0, 0.0);
        let peak = picker_evaluate(2, 60.0, 0.0, 0.0, 100.0);
        assert_eq!(zero[32], 0.0);
        assert_eq!(peak[32], 0.0);
        assert!(peak[29..32].iter().all(|v| v.is_finite()));
        assert!(peak[29] > zero[29]);
        let invalid = picker_evaluate(2, 90.0, -0.98, -0.98, 15.0);
        assert_eq!(invalid[0], 0.0);
        assert!(invalid[1..4].iter().all(|v| v.is_nan()));
    }

    #[test]
    fn direct_modes_test_selected_primaries_and_range() {
        for (source, narrower) in [
            (RGB_REC2020_HDR, RGB_P3_HDR),
            (RGB_P3_SDR, RGB_REC709_SDR),
        ] {
            let gamut = view_gamut(source);
            let xyz = mat(gamut.rgb_to_xyz, [0.0, 0.8, 0.0]);
            let (code, valid) = solve_code(source, ap1_from_xyz_d65(xyz), xyz);
            assert!(valid && source_sample(source, code).valid);
            assert!(!source_sample(narrower, code).valid);
        }
        assert!(source_sample(RGB_P3_HDR, [150.0, 0.0, 0.0]).valid);
        assert!(!source_sample(RGB_P3_SDR, [150.0, 0.0, 0.0]).valid);
        for view in [RGB_REC709_SDR, RGB_P3_SDR, RGB_P3_HDR, RGB_REC2020_HDR] {
            let gamut = view_gamut(view);
            let xyz = mat(gamut.rgb_to_xyz, [gamut.peak; 3]);
            let (code, valid) = solve_code(view, ap1_from_xyz_d65(xyz), xyz);
            assert!(valid && source_sample(view, code).valid);
            assert!(code[0] <= picker_j_hk_max(view));
            assert!(!source_sample(view, [code[0] + 1.0, 0.0, 0.0]).valid);
        }
    }

    #[test]
    fn all_aces_views_share_masks_and_include_the_ap1_cube_edges() {
        let primary = [800.0, 0.0, 0.0];
        let (code, valid) = solve_code(0, primary, xyz_d65_from_ap1(primary));
        assert!(valid);
        for view in [0, 1, 2, 4] {
            let sample = source_sample(view, code);
            assert!(sample.valid, "ACES view {view} rejected {:?}", sample.source_rgb);
            assert!((sample.acescg[0] - primary[0]).abs() < 1.0e-6);
        }
        assert!(!source_sample(RGB_REC2020_HDR, code).valid);

        let peak = [AP1_CUBE_MAX; 3];
        let (code, valid) = solve_code(0, peak, xyz_d65_from_ap1(peak));
        assert!(valid && code[0] > PICKER_J_HK_1000_NITS);
        for view in [0, 1, 2, 4] {
            assert!(code[0] > picker_j_hk_max(view), "the AP1 cube corner can exceed the ruler cap");
            assert!(source_sample(view, code).valid);
            let outside = [AP1_CUBE_MAX + 1.0; 3];
            assert!(!solve_code(view, outside, xyz_d65_from_ap1(outside)).1);
            let mask = |id| picker_render_linear_rows(id, 67.0, 15, 15, 0, 15)
                .into_iter().skip(3).step_by(4).collect::<Vec<_>>();
            assert_eq!(mask(view), mask(0));
        }
    }

    const ACES_PEAKS: [(u32, f64); 4] = [(0, 10.0), (1, 1.0), (2, 10.0), (4, 1.0)];

    fn at_peak(view: u32, ap1: [f64; 3], peak: f64) -> bool {
        // Compare after ACES target clipping, before the round trip through XYZ.
        aces_output::forward_target_rgb_from_ap0(view, aces_output::acescg_to_ap0(ap1)) == [peak; 3]
    }

    #[test]
    fn aces_ruler_caps_reach_peak_white_on_neutral() {
        for (view, peak) in ACES_PEAKS {
            let cap = picker_j_hk_max(view);
            let neutral = picker_evaluate(view, cap, 0.0, 0.0, 0.0);
            assert_eq!(neutral[0], 1.0, "neutral is valid in view {view}");
            for channel in &neutral[26..29] {
                assert!((*channel - peak).abs() < 1.0e-6, "view {view} channel {channel}");
            }
        }
    }

    #[test]
    fn aces_ruler_caps_include_a_tenth_above_ap1_peak_crossings() {
        // Sample rays from black through the three outer cube faces. Bisect
        // in scene-linear RGB so the test also reaches the pure primaries.
        let model = normalized_model(2);
        for (view, peak) in ACES_PEAKS {
            let mut highest: f64 = 0.0;
            let mut witness = [0.0; 3];
            for axis in 0..3 {
                for u in 0..=32 {
                    for v in 0..=32 {
                        let mut direction = [1.0, u as f64 / 32.0, v as f64 / 32.0];
                        direction.rotate_left(axis);
                        let ray = |scale: f64| direction.map(|x| x * scale);
                        let (mut lo, mut hi) = (0.0, AP1_CUBE_MAX);
                        for _ in 0..40 {
                            let mid = (lo + hi) / 2.0;
                            if at_peak(view, ray(mid), peak) {
                                hi = mid;
                            } else {
                                lo = mid;
                            }
                        }
                        let j = attributes(model, xyz_d65_from_ap1(ray(lo))).3;
                        if j > highest {
                            highest = j;
                            witness = ray(lo);
                        }
                    }
                }
            }
            let cap = picker_j_hk_max(view);
            assert_eq!(cap, ((highest * 10.0).ceil() + 1.0) / 10.0,
                "view {view} highest nonwhite J_HK {highest} at {witness:?}");
        }
    }

    #[test]
    fn aces_peak_white_j_caps_cover_a_dense_ap1_cube_grid() {
        const GRID_SIZE: usize = 129;
        let model = normalized_model(2);
        for red in 0..GRID_SIZE {
            for green in 0..GRID_SIZE {
                for blue in 0..GRID_SIZE {
                    let ap1 = [red, green, blue].map(|x| x as f64 * AP1_CUBE_MAX / (GRID_SIZE - 1) as f64);
                    let j = attributes(model, xyz_d65_from_ap1(ap1)).3;
                    for (view, peak) in ACES_PEAKS {
                        let cap = picker_j_hk_max(view);
                        assert!(
                            j < cap - 0.1 || at_peak(view, ap1, peak),
                            "view {view}, source {ap1:?} at J_HK {j} did not reach peak {peak}, cap {cap}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn rec709_set_imports_only_exact_display_hex_in_supported_views() {
        let encoded = [128.0 / 255.0; 3];
        for view in [1, RGB_REC709_SDR] {
            let result = picker_from_rec709_encoded(view, encoded[0], encoded[1], encoded[2]);
            assert_eq!(result[0], 1.0, "Rec.709 view {view} rejected neutral");
            let colors = picker_evaluate(view, result[1], result[2], result[3], 0.0);
            assert_eq!(rec709_preview_bytes([colors[26], colors[27], colors[28]]), [128; 3]);
        }
        assert_eq!(picker_from_rec709_encoded(2, 0.5, 0.5, 0.5)[0], 0.0);
        assert_eq!(picker_from_rec709_encoded(1, f64::NAN, 0.5, 0.5)[0], 0.0);
    }

    #[test]
    fn rec709_preview_bytes_narrow_before_rounding() {
        let boundary = 5.5 / (255.0 * 12.92);
        let linear = [boundary - 1.0e-13, boundary + 1.0e-13, 0.0];
        assert_eq!(encode_display_rgb(linear).map(|v| (v * 255.0).round() as u8), [5, 6, 0]);
        let preview = rec709_preview_bytes(linear);
        assert_eq!(preview[0], preview[1]);
    }

    #[test]
    fn colorchecker_mode_retains_every_patch() {
        let points = picker_colorchecker_mode(0);
        assert_eq!(points.len(), 18 * 7);
        assert!(points.chunks_exact(7).all(|record| {
            record[6] == 1.0
                && record[3..6].iter().all(|value| value.is_finite())
                && record[3..6].iter().any(|value| value.abs() > 1.0e-9)
        }));
    }

    #[test]
    fn image_unit_interpretation_preserves_physical_analysis() {
        let xyz = mat(&REC2020_TO_XYZ, [0.18, 0.07, 0.03]);
        let unchecked_analysis = picker_analyze_xyz_d65_with_display_linear_one_as_hdr203_white(
            xyz[0], xyz[1], xyz[2], false, 0,
        );
        assert_eq!(unchecked_analysis[0], 1.0);
        // The checked representation declares display-linear 2.03 as the
        // 203-nit diffuse white. Dividing it recovers the same canonical 1.0
        // reference-white representation before the AP1 conversion.
        let checked_physical = xyz.map(|v| v * HDR203_DIFFUSE_WHITE_SCALE);
        let checked_analysis = picker_analyze_xyz_d65_with_display_linear_one_as_hdr203_white(
            checked_physical[0],
            checked_physical[1],
            checked_physical[2],
            true,
            0,
        );
        for i in 1..7 {
            assert!(
                (checked_analysis[i] - unchecked_analysis[i]).abs() < 2.0e-8,
                "analysis channel {i}: {} vs {}",
                checked_analysis[i],
                unchecked_analysis[i]
            );
        }
        let unchecked_display = picker_display_rgb_xyz_d65_batch(
            &[xyz[0] as f32, xyz[1] as f32, xyz[2] as f32],
            4,
            false,
        );
        let checked_display = picker_display_rgb_xyz_d65_batch(
            &checked_physical.map(|value| value as f32),
            4,
            true,
        );
        for channel in 0..3 {
            assert!(
                (checked_display[channel] - unchecked_display[channel]).abs() < 2.0e-6,
                "display channel {channel}: {} vs {}",
                checked_display[channel],
                unchecked_display[channel]
            );
        }
    }

    #[test]
    fn scene_ap0_analysis_preserves_signed_acescg_outside_picker_range() {
        let expected = [1.4, -0.2, 0.25];
        let ap0 = aces_output::acescg_to_ap0(expected);
        let analysis = picker_analyze_scene_ap0(ap0[0], ap0[1], ap0[2], 0);
        assert_eq!(analysis[0], 0.0, "outside-AP1 coordinates are unavailable");
        for channel in 0..3 {
            assert!(
                (analysis[channel + 1] - expected[channel]).abs() < 2.0e-12,
                "scene channel {channel}: {} vs {}",
                analysis[channel + 1],
                expected[channel]
            );
        }
    }

    #[test]
    fn scene_ap0_display_uses_the_forward_view_directly() {
        let scene = [0.31, 0.12, 0.04];
        let ap0 = aces_output::acescg_to_ap0(scene);
        for view in [0, 1, 2, 4, RGB_REC709_SDR, RGB_P3_SDR, RGB_P3_HDR, RGB_REC2020_HDR] {
            let actual = picker_display_rgb_scene_ap0_batch(
                &[ap0[0] as f32, ap0[1] as f32, ap0[2] as f32],
                view,
            );
            let expected = view_rgb(view, xyz_d65_from_ap1(scene), scene);
            for channel in 0..3 {
                assert!(
                    (actual[channel] as f64 - expected[channel]).abs() < 2.0e-6,
                    "view {view} channel {channel}: {} vs {}",
                    actual[channel],
                    expected[channel]
                );
            }
        }
    }

    #[test]
    fn unchecked_unit_white_is_valid_but_above_peak_is_rejected() {
        // Both representations normalize to the authored 10/2.03 peak before
        // the Bradford AP1 conversion; the checked form stores that value
        // multiplied by 2.03.
        let rec2020_white = [RGB_HDR_PEAK; 3];
        let xyz_white = mat(&REC2020_TO_XYZ, rec2020_white);
        let valid = picker_analyze_xyz_d65_with_display_linear_one_as_hdr203_white(
            xyz_white[0],
            xyz_white[1],
            xyz_white[2],
            false,
            RGB_REC2020_HDR,
        );
        assert_eq!(valid[0], 1.0);
        let checked_xyz_white = xyz_white.map(|value| value * HDR203_DIFFUSE_WHITE_SCALE);
        let checked = picker_analyze_xyz_d65_with_display_linear_one_as_hdr203_white(
            checked_xyz_white[0],
            checked_xyz_white[1],
            checked_xyz_white[2],
            true,
            RGB_REC2020_HDR,
        );
        assert_eq!(checked[0], 1.0);
        let rounded_xyz = xyz_white.map(|value| value as f32 as f64);
        let rounded = picker_analyze_xyz_d65_with_display_linear_one_as_hdr203_white(
            rounded_xyz[0],
            rounded_xyz[1],
            rounded_xyz[2],
            false,
            RGB_REC2020_HDR,
        );
        assert_eq!(rounded[0], 1.0);
        let above = xyz_white.map(|v| v * 1.001);
        let invalid = picker_analyze_xyz_d65_with_display_linear_one_as_hdr203_white(
            above[0], above[1], above[2], false, RGB_REC2020_HDR,
        );
        assert_eq!(invalid[0], 0.0);
    }

    #[test]
    fn linear_slice_center_matches_picker_evaluation_in_every_view() {
        for view in [0, 1, 2, 4, RGB_REC709_SDR, RGB_P3_SDR, RGB_P3_HDR, RGB_REC2020_HDR] {
            let rows = picker_render_linear_rows(view, 80.0, 3, 3, 1, 2);
            let center = &rows[4..8];
            let evaluated = picker_evaluate(view, 80.0, 0.0, 0.0, 32.0);
            assert_eq!(center[3], 1.0);
            for channel in 0..3 {
                assert!((center[channel] as f64 - evaluated[26 + channel]).abs() < 2.0e-6);
            }
        }
    }
}
