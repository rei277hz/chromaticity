//! Parsing, resampling, and encoding of red-fastest .cube LUT files.

use std::fmt::Write as _;

pub(crate) const DEFAULT_SIZE: usize = 33;
pub(crate) const SUPPORTED_SIZES: [usize; 3] = [17, 33, 65];

fn supported_3d_size(size: usize) -> bool { SUPPORTED_SIZES.contains(&size) }
fn rows(size: usize) -> usize { size * size * size }

#[derive(Debug, Clone)]
struct OneD {
    range: [f64; 2],
    values: Vec<[f64; 3]>,
}

#[derive(Debug, Clone)]
struct ThreeD {
    size: usize,
    range: [f64; 2],
    values: Vec<[f64; 3]>,
}

#[derive(Debug, Clone)]
struct Source {
    one_d: Option<OneD>,
    three_d: Option<ThreeD>,
    outer_range: [f64; 2],
}

#[derive(Debug, Clone)]
pub(crate) struct Cube {
    pub(crate) size: usize,
    pub(crate) declared_range: Option<[f64; 2]>,
    pub(crate) values: Vec<[f64; 3]>,
    source: Source,
}

impl Cube {
    pub(crate) fn parse(text: &str) -> Result<Self, String> {
        let mut title = false;
        let mut section = Section::None;
        let mut one_d_size = None;
        let mut one_d_range = None;
        let mut one_d_values = Vec::new();
        let mut three_d_size = None;
        let mut three_d_range = None;
        let mut three_d_values = Vec::new();
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);

        for (line_index, line) in text.lines().enumerate() {
            let line_number = line_index + 1;
            let body = line.trim();
            if body.is_empty() || body.starts_with('#') { continue; }
            if let Some(value) = body.strip_prefix("TITLE").filter(|s| s.starts_with(char::is_whitespace)) {
                if title || !matches!(section, Section::None) || value.trim().is_empty() {
                    return Err(format!("Invalid or misplaced TITLE at line {line_number}"));
                }
                title = true;
                continue;
            }
            let mut fields = body.split('#').next().unwrap_or_default().split_whitespace();
            let Some(first) = fields.next() else { continue; };
            let float = |value: Option<&str>| -> Result<f64, String> {
                value.and_then(|s| s.parse().ok()).filter(|v: &f64| v.is_finite())
                    .ok_or_else(|| format!("Expected a finite number at line {line_number}"))
            };
            match first {
                "LUT_1D_SIZE" => {
                    finish_section(&section, one_d_size, one_d_values.len(), three_d_size, three_d_values.len(), line_number)?;
                    if !matches!(section, Section::None) || one_d_size.is_some() || three_d_size.is_some() {
                        return Err(format!("LUT_1D_SIZE is duplicated or out of order at line {line_number}"));
                    }
                    let size = fields.next().and_then(|s| s.parse::<usize>().ok())
                        .filter(|size| *size >= 2).ok_or_else(|| format!("Expected LUT_1D_SIZE of at least 2 at line {line_number}"))?;
                    one_d_size = Some(size);
                    section = Section::OneD;
                }
                "LUT_1D_INPUT_RANGE" => {
                    if !matches!(section, Section::OneD) || one_d_range.is_some() || !one_d_values.is_empty() {
                        return Err(format!("Invalid LUT_1D_INPUT_RANGE at line {line_number}"));
                    }
                    one_d_range = Some(parse_range(&mut fields, &float, line_number)?);
                }
                "LUT_3D_SIZE" => {
                    if matches!(section, Section::OneD) {
                        finish_section(&section, one_d_size, one_d_values.len(), three_d_size, three_d_values.len(), line_number)?;
                    }
                    if !matches!(section, Section::None | Section::OneD) || three_d_size.is_some() {
                        return Err(format!("LUT_3D_SIZE is duplicated or out of order at line {line_number}"));
                    }
                    let size = fields.next().and_then(|s| s.parse::<usize>().ok())
                        .filter(|size| supported_3d_size(*size))
                        .ok_or_else(|| format!("Supported LUT_3D_SIZE values are 17, 33, and 65 at line {line_number}"))?;
                    three_d_size = Some(size);
                    section = Section::ThreeD;
                }
                "LUT_3D_INPUT_RANGE" => {
                    if !matches!(section, Section::ThreeD) || three_d_range.is_some() || !three_d_values.is_empty() {
                        return Err(format!("Invalid LUT_3D_INPUT_RANGE at line {line_number}"));
                    }
                    three_d_range = Some(parse_range(&mut fields, &float, line_number)?);
                }
                _ => match section {
                    Section::OneD => {
                        let size = one_d_size.ok_or_else(|| format!("Expected LUT_1D_SIZE before data at line {line_number}"))?;
                        if one_d_values.len() == size { return Err(format!("More than {size} 1D rows at line {line_number}")); }
                        one_d_values.push([float(Some(first))?, float(fields.next())?, float(fields.next())?]);
                    }
                    Section::ThreeD => {
                        let size = three_d_size.ok_or_else(|| format!("Expected LUT_3D_SIZE before data at line {line_number}"))?;
                        let expected = rows(size);
                        if three_d_values.len() == expected { return Err(format!("More than {expected} RGB rows at line {line_number}")); }
                        three_d_values.push([float(Some(first))?, float(fields.next())?, float(fields.next())?]);
                    }
                    Section::None => return Err(format!("Expected a LUT section before data at line {line_number}")),
                },
            }
            if fields.next().is_some() { return Err(format!("Unexpected trailing field at line {line_number}")); }
        }

        finish_section(&section, one_d_size, one_d_values.len(), three_d_size, three_d_values.len(), text.lines().count() + 1)?;
        if one_d_size.is_none() && three_d_size.is_none() {
            return Err("The file contains no LUT section".into());
        }
        let one_d = one_d_size.map(|_| OneD { range: one_d_range.unwrap_or([0.0, 1.0]), values: one_d_values });
        let three_d = three_d_size.map(|size| ThreeD { size, range: three_d_range.unwrap_or([0.0, 1.0]), values: three_d_values });
        let (outer_range, range_declared) = if let Some(table) = &one_d {
            (table.range, one_d_range.is_some())
        } else {
            let table = three_d.as_ref().expect("one section was checked");
            (table.range, three_d_range.is_some())
        };
        let source = Source { one_d, three_d, outer_range };
        let size = source.three_d.as_ref().map_or(DEFAULT_SIZE, |table| table.size);
        let mut cube = Self {
            size,
            declared_range: range_declared.then_some(outer_range),
            values: Vec::new(),
            source,
        };
        cube.resample(size)?;
        Ok(cube)
    }

    pub(crate) fn range(&self) -> [f64; 2] { self.source.outer_range }
    pub(crate) fn source_size(&self) -> Option<usize> { self.source.three_d.as_ref().map(|table| table.size) }
    pub(crate) fn source_1d_size(&self) -> Option<usize> { self.source.one_d.as_ref().map(|table| table.values.len()) }
    pub(crate) fn has_one_d(&self) -> bool { self.source.one_d.is_some() }

    pub(crate) fn resample(&mut self, size: usize) -> Result<(), String> {
        let values: Vec<[f64; 3]> = (0..rows(size)).map(|i| self.sample_coordinate(self.coordinate_for(size, i))).collect();
        if !values.iter().flatten().all(|value| value.is_finite()) {
            return Err("The composed LUT cannot be represented with finite values".into());
        }
        self.size = size;
        self.values = values;
        Ok(())
    }

    pub(crate) fn coordinate(&self, i: usize) -> [f64; 3] { self.coordinate_for(self.size, i) }

    fn coordinate_for(&self, size: usize, i: usize) -> [f64; 3] {
        let [min, max] = self.range();
        [i % size, (i / size) % size, i / (size * size)].map(|index| {
            let t = index as f64 / (size - 1) as f64;
            min * (1.0 - t) + max * t
        })
    }

    fn sample_coordinate(&self, coordinate: [f64; 3]) -> [f64; 3] {
        let transformed = self.source.one_d.as_ref().map_or(coordinate, |table| {
            [0, 1, 2].map(|channel| sample_1d(table, coordinate[channel], channel))
        });
        self.source.three_d.as_ref().map_or(transformed, |table| sample_3d(table, transformed))
    }

    pub(crate) fn export(&self, size: usize, comments: &[String], values: &[[f64; 3]]) -> Result<String, String> {
        if values.len() != rows(size) || !values.iter().flatten().all(|v| v.is_finite()) {
            return Err("The current Grade cannot produce a finite full cube".into());
        }
        let mut result = String::with_capacity(values.len() * 32);
        for line in comments { let _ = writeln!(result, "# {line}"); }
        let _ = writeln!(result, "TITLE \"Perceptual Grade repaired LUT\"");
        let _ = writeln!(result, "LUT_3D_SIZE {size}");
        let [min, max] = self.range();
        let _ = writeln!(result, "LUT_3D_INPUT_RANGE {min:e} {max:e}");
        for &[r, g, b] in values { let _ = writeln!(result, "{r:e} {g:e} {b:e}"); }
        Ok(result)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Section { None, OneD, ThreeD }

fn parse_range<'a>(fields: &mut impl Iterator<Item = &'a str>, float: &impl Fn(Option<&str>) -> Result<f64, String>, line: usize) -> Result<[f64; 2], String> {
    let min = float(fields.next())?;
    let max = float(fields.next())?;
    if min >= max { return Err(format!("Input range must be strictly increasing at line {line}")); }
    Ok([min, max])
}

fn finish_section(section: &Section, one_d_size: Option<usize>, one_d_rows: usize, three_d_size: Option<usize>, three_d_rows: usize, line: usize) -> Result<(), String> {
    match section {
        Section::OneD => {
            let expected = one_d_size.expect("one-dimensional section has a size");
            if one_d_rows != expected { return Err(format!("Expected {expected} 1D rows, found {one_d_rows} before line {line}")); }
        }
        Section::ThreeD => {
            let expected = rows(three_d_size.expect("three-dimensional section has a size"));
            if three_d_rows != expected { return Err(format!("Expected {expected} RGB rows, found {three_d_rows} before line {line}")); }
        }
        Section::None => {}
    }
    Ok(())
}

fn normalized(value: f64, [min, max]: [f64; 2]) -> f64 {
    if value <= min { return 0.0; }
    if value >= max { return 1.0; }
    let scale = min.abs().max(max.abs());
    ((value / scale - min / scale) / (max / scale - min / scale)).clamp(0.0, 1.0)
}

fn sample_1d(table: &OneD, value: f64, channel: usize) -> f64 {
    let t = normalized(value, table.range) * (table.values.len() - 1) as f64;
    let lo = t.floor() as usize;
    let hi = (lo + 1).min(table.values.len() - 1);
    table.values[lo][channel] * (1.0 - t.fract()) + table.values[hi][channel] * t.fract()
}

fn sample_3d(table: &ThreeD, coordinate: [f64; 3]) -> [f64; 3] {
    let last = table.size - 1;
    let position = coordinate.map(|value| normalized(value, table.range) * last as f64);
    let lo = position.map(|value| value.floor() as usize);
    let hi = lo.map(|value| (value + 1).min(last));
    let weight = position.map(f64::fract);
    let at = |r: usize, g: usize, b: usize| table.values[r + table.size * (g + table.size * b)];
    let mut output = [0.0; 3];
    for channel in 0..3 {
        let c000 = at(lo[0], lo[1], lo[2])[channel];
        let c100 = at(hi[0], lo[1], lo[2])[channel];
        let c010 = at(lo[0], hi[1], lo[2])[channel];
        let c110 = at(hi[0], hi[1], lo[2])[channel];
        let c001 = at(lo[0], lo[1], hi[2])[channel];
        let c101 = at(hi[0], lo[1], hi[2])[channel];
        let c011 = at(lo[0], hi[1], hi[2])[channel];
        let c111 = at(hi[0], hi[1], hi[2])[channel];
        let x00 = c000 * (1.0 - weight[0]) + c100 * weight[0];
        let x10 = c010 * (1.0 - weight[0]) + c110 * weight[0];
        let x01 = c001 * (1.0 - weight[0]) + c101 * weight[0];
        let x11 = c011 * (1.0 - weight[0]) + c111 * weight[0];
        output[channel] = (x00 * (1.0 - weight[1]) + x10 * weight[1]) * (1.0 - weight[2])
            + (x01 * (1.0 - weight[1]) + x11 * weight[1]) * weight[2];
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube(size: usize) -> String {
        let mut text = format!("TITLE identity\nLUT_3D_SIZE {size}\nLUT_3D_INPUT_RANGE -0.125 1.125\n");
        for b in 0..size { for g in 0..size { for r in 0..size {
            let t = |index| -0.125 + 1.25 * index as f64 / (size - 1) as f64;
            let _ = writeln!(text, "{} {} {}", t(r), t(g), t(b));
        }}}
        text
    }

    #[test]
    fn accepts_supported_sizes_and_resamples() {
        let parsed = Cube::parse(&cube(17)).unwrap();
        assert_eq!(parsed.size, 17);
        assert_eq!(parsed.values.len(), 17usize.pow(3));
        let mut resized = parsed.clone();
        resized.resample(65).unwrap();
        assert_eq!(resized.values.len(), 65usize.pow(3));
        assert_eq!(resized.coordinate(0), [-0.125; 3]);
        assert_eq!(Cube::parse(&cube(65)).unwrap().values.len(), 65usize.pow(3));
        assert!(Cube::parse("LUT_3D_SIZE 18\n").unwrap_err().contains("17, 33, and 65"));
    }

    #[test]
    fn flattens_one_d_channelwise_and_keeps_its_outer_range() {
        let one_d = "LUT_1D_SIZE 2\nLUT_1D_INPUT_RANGE -1 1\n0 0.2 0.4\n1 0.8 0.6\n";
        let parsed = Cube::parse(one_d).unwrap();
        assert!(parsed.has_one_d());
        assert_eq!(parsed.values.len(), DEFAULT_SIZE.pow(3));
        assert_eq!(parsed.range(), [-1.0, 1.0]);
        assert_eq!(parsed.values[0], [0.0, 0.2, 0.4]);
        assert_eq!(parsed.values[DEFAULT_SIZE.pow(3) - 1], [1.0, 0.8, 0.6]);
    }

    #[test]
    fn composes_shaper_before_three_d_and_exports_flattened_rows() {
        let mut combined = String::from("LUT_1D_SIZE 2\n0 0 0\n1 1 1\nLUT_3D_SIZE 17\n");
        combined.push_str(&cube(17).lines().skip(3).collect::<Vec<_>>().join("\n"));
        let parsed = Cube::parse(&combined).unwrap();
        assert_eq!(parsed.source_1d_size(), Some(2));
        assert_eq!(parsed.source_size(), Some(17));
        assert_eq!(parsed.values[0], [-0.125; 3]);
        assert_eq!(parsed.values[17usize.pow(3) - 1], [1.125; 3]);
        let exported = parsed.export(33, &[], &vec![[0.0; 3]; 33usize.pow(3)]).unwrap();
        assert!(exported.contains("LUT_3D_SIZE 33"));
        assert!(!exported.contains("LUT_1D_SIZE"));
        assert_eq!(exported.lines().filter(|line| {
            let fields = line.split_whitespace().collect::<Vec<_>>();
            fields.len() == 3 && fields.iter().all(|field| field.parse::<f64>().is_ok())
        }).count(), 33usize.pow(3));
    }
}
