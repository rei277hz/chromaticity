//! A bounded, red-fastest Resolve-compatible 33³ 3D LUT.

use std::fmt::Write as _;

pub(crate) const SIZE: usize = 33;
pub(crate) const ROWS: usize = SIZE * SIZE * SIZE;

#[derive(Debug)]
pub(crate) struct Cube {
    pub(crate) declared_range: Option<[f64; 2]>,
    pub(crate) values: Vec<[f64; 3]>,
}

impl Cube {
    pub(crate) fn parse(text: &str) -> Result<Self, String> {
        let mut size = None;
        let mut declared_range = None;
        let mut has_title = false;
        let mut values = Vec::with_capacity(ROWS);
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);

        for (i, line) in text.lines().enumerate() {
            let n = i + 1;
            let body = line.trim();
            if body.is_empty() || body.starts_with('#') { continue; }
            if let Some(title) = body.strip_prefix("TITLE").filter(|s| s.starts_with(char::is_whitespace)) {
                if has_title || !values.is_empty() || title.trim().is_empty() {
                    return Err(format!("Invalid or misplaced TITLE at line {n}"));
                }
                has_title = true;
                continue;
            }
            let mut fields = body.split('#').next().unwrap_or_default().split_whitespace();
            let Some(first) = fields.next() else { continue; };
            let float = |value: Option<&str>| -> Result<f64, String> {
                value.and_then(|s| s.parse().ok()).filter(|v: &f64| v.is_finite())
                    .ok_or_else(|| format!("Expected a finite number at line {n}"))
            };
            match first {
                "LUT_3D_SIZE" if size.is_none() && values.is_empty() => {
                    let listed = fields.next().and_then(|s| s.parse::<usize>().ok());
                    if listed != Some(SIZE) {
                        return Err(format!("Expected LUT_3D_SIZE {SIZE} at line {n}"));
                    }
                    size = listed;
                }
                "LUT_3D_INPUT_RANGE" if declared_range.is_none() && values.is_empty() => {
                    let min = float(fields.next())?;
                    let max = float(fields.next())?;
                    if min >= max {
                        return Err(format!("Input range must be strictly increasing at line {n}"));
                    }
                    declared_range = Some([min, max]);
                }
                "LUT_1D_SIZE" | "LUT_1D_INPUT_RANGE" => {
                    return Err(format!("1D and combined LUTs are unsupported at line {n}"));
                }
                _ if size.is_some() => {
                    if values.len() == ROWS {
                        return Err(format!("More than {ROWS} RGB rows at line {n}"));
                    }
                    values.push([float(Some(first))?, float(fields.next())?, float(fields.next())?]);
                }
                _ => return Err(format!("Expected LUT_3D_SIZE before data at line {n}")),
            }
            if fields.next().is_some() {
                return Err(format!("Unexpected trailing field at line {n}"));
            }
        }

        if size.is_none() || values.len() != ROWS {
            return Err(format!("Expected {ROWS} RGB rows, found {}", values.len()));
        }
        Ok(Self { declared_range, values })
    }

    pub(crate) fn range(&self) -> [f64; 2] { self.declared_range.unwrap_or([0.0, 1.0]) }

    pub(crate) fn coordinate(&self, i: usize) -> [f64; 3] {
        let [min, max] = self.range();
        [i % SIZE, (i / SIZE) % SIZE, i / (SIZE * SIZE)].map(|index| {
            let t = index as f64 / (SIZE - 1) as f64;
            // This interpolation avoids overflowing max − min when both
            // endpoints are finite and on opposite sides of zero.
            min * (1.0 - t) + max * t
        })
    }

    pub(crate) fn export(&self, comments: &[String], values: &[[f64; 3]]) -> Result<String, String> {
        if values.len() != ROWS || !values.iter().flatten().all(|v| v.is_finite()) {
            return Err("The current Grade cannot produce a finite full cube".into());
        }
        let mut result = String::with_capacity(2_200_000);
        for line in comments { let _ = writeln!(result, "# {line}"); }
        let _ = writeln!(result, "TITLE \"Perceptual Grade repaired LUT\"");
        let _ = writeln!(result, "LUT_3D_SIZE {SIZE}");
        let [min, max] = self.range();
        let _ = writeln!(result, "LUT_3D_INPUT_RANGE {min:e} {max:e}");
        for &[r, g, b] in values {
            let _ = writeln!(result, "{r:e} {g:e} {b:e}");
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_rows_and_red_fastest_range_on_round_trip() {
        let cube = Cube { declared_range: Some([-0.125, 2.0]), values: vec![[-0.125, 0.25, 3.0]; ROWS] };
        let encoded = cube.export(&[], &cube.values).unwrap();
        let parsed = Cube::parse(&encoded).unwrap();
        assert_eq!(parsed.declared_range, cube.declared_range);
        assert_eq!(parsed.values, cube.values);
        assert_eq!(parsed.coordinate(0), [-0.125, -0.125, -0.125]);
        assert_eq!(parsed.coordinate(32), [2.0, -0.125, -0.125]);
        assert_eq!(parsed.coordinate(32 * 33), [-0.125, 2.0, -0.125]);
        assert_eq!(parsed.coordinate(ROWS - 1), [2.0; 3]);
    }

    #[test]
    fn allows_standard_range_omission_and_rejects_malformed_rows() {
        let text = format!("LUT_3D_SIZE 33\n{}", "0 0 0\n".repeat(ROWS));
        assert_eq!(Cube::parse(&text).unwrap().declared_range, None);
        assert!(Cube::parse(&(text.clone() + "0 0 0\n")).is_err());
        assert!(Cube::parse(&text.replacen("0 0 0", "0 NaN 0", 1)).is_err());
        assert!(Cube::parse(&text.replacen("33", "17", 1)).is_err());
    }
}
