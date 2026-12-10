// Export the SDR Rec.709 entry in aces_output::gpu_parameter_blob's documented layout.
use modcam16_color_core::aces_output::gpu_parameter_blob;
use std::io::{self, Write};

fn main() -> io::Result<()> {
    const PROFILE_STRIDE: usize = 56;
    const TABLE_SET_STRIDE: usize = 1815;
    let blob = gpu_parameter_blob();
    assert_eq!(blob.len(), 4 * (PROFILE_STRIDE + TABLE_SET_STRIDE));
    let profile = &blob[PROFILE_STRIDE..2 * PROFILE_STRIDE];
    assert_eq!(profile[55], 0.0); // Rec.709 uses the first table set.
    let tables = &blob[4 * PROFILE_STRIDE..4 * PROFILE_STRIDE + TABLE_SET_STRIDE];
    let mut out = io::BufWriter::new(io::stdout().lock());
    for value in profile.iter().chain(tables) {
        out.write_all(&value.to_le_bytes())?;
    }
    out.flush()
}
