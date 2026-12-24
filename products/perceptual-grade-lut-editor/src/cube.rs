//! Parsing, resampling, and encoding of red-fastest `.cube` LUT files.

use std::fmt::Write as _;

pub(crate) const DEFAULT_SIZE: usize = 33;
pub(crate) const SUPPORTED_SIZES: [usize; 3] = [17, 33, 65];
const MAX_1D_SIZE: usize = 65_536;
const MAX_3D_SIZE: usize = 256;

fn rows(size: usize) -> Result<usize, String> {
    size.checked_mul(size).and_then(|value| value.checked_mul(size))
        .ok_or_else(|| format!("LUT size {size} is too large to represent"))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Domain {
    pub(crate) min: [f64; 3],
    pub(crate) max: [f64; 3],
}

impl Domain {
    pub(crate) fn unit() -> Self { Self { min: [0.0; 3], max: [1.0; 3] } }
    fn scalar(min: f64, max: f64) -> Self { Self { min: [min; 3], max: [max; 3] } }
    fn valid(self) -> bool {
        self.min.into_iter().zip(self.max).all(|(min, max)| min.is_finite() && max.is_finite() && min < max)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RangeStyle { Assumed, Scalar, Domain }

#[derive(Debug, Clone)]
struct OneD { range: Domain, values: Vec<[f64; 3]> }

#[derive(Debug, Clone)]
struct ThreeD { size: usize, range: Domain, values: Vec<[f64; 3]> }

#[derive(Debug, Clone)]
struct Source {
    one_d: Option<OneD>,
    three_d: Option<ThreeD>,
    outer_range: Domain,
    range_style: RangeStyle,
    video_in: bool,
    video_out: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct Cube {
    pub(crate) size: usize,
    pub(crate) declared_range: Option<Domain>,
    pub(crate) values: Vec<[f64; 3]>,
    source: Source,
}

impl Cube {
    pub(crate) fn identity(size: usize) -> Self {
        let range = Domain::unit();
        let source_values = (0..size * size * size)
            .map(|i| {
                let r = i % size;
                let g = (i / size) % size;
                let b = i / (size * size);
                [r, g, b].map(|index| index as f64 / (size - 1) as f64)
            })
            .collect::<Vec<_>>();
        Self {
            size,
            declared_range: Some(range),
            values: source_values.clone(),
            source: Source {
                one_d: None,
                three_d: Some(ThreeD { size, range, values: source_values }),
                outer_range: range,
                range_style: RangeStyle::Domain,
                video_in: false,
                video_out: false,
            },
        }
    }

    pub(crate) fn parse(text: &str) -> Result<Self, String> {
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        let mut one_d_size = None;
        let mut three_d_size = None;
        let mut one_d_range = None;
        let mut three_d_range = None;
        let mut domain_min = None;
        let mut domain_max = None;
        let mut rows_data = Vec::new();
        let mut rows_started = false;
        let mut legacy_three_d_boundary = None;
        let mut video_in = false;
        let mut video_out = false;
        let mut end_line = 1;

        let mut lines = CubeLines::new(text);
        while let Some((line_number, line)) = lines.next() {
            end_line = line_number + 1;
            let body = line.trim();
            if body.is_empty() || body.starts_with('#') { continue; }

            let mut tokens = body.split_whitespace();
            let first = tokens.next().unwrap_or_default();
            if first.eq_ignore_ascii_case("TITLE") {
                if rows_started {
                    return Err(format!("Misplaced TITLE at line {line_number}"));
                }
                continue;
            }

            let code = body.split('#').next().unwrap_or_default();
            let mut fields = code.split_whitespace();
            let Some(first) = fields.next() else { continue; };
            let keyword = first.to_ascii_uppercase();
            match keyword.as_str() {
                "LUT_1D_SIZE" => {
                    if rows_started || one_d_size.is_some() { return Err(format!("LUT_1D_SIZE is duplicated or misplaced at line {line_number}")); }
                    let size = parse_size(&mut fields, 2, MAX_1D_SIZE, "LUT_1D_SIZE", line_number)?;
                    one_d_size = Some(size);
                }
                "LUT_3D_SIZE" => {
                    if three_d_size.is_some() { return Err(format!("LUT_3D_SIZE is duplicated at line {line_number}")); }
                    if rows_started {
                        let expected_one_d = one_d_size.ok_or_else(|| format!("LUT_3D_SIZE is misplaced at line {line_number}"))?;
                        if rows_data.len() != expected_one_d { return Err(format!("Expected {expected_one_d} 1D rows before line {line_number}, found {}", rows_data.len())); }
                        legacy_three_d_boundary = Some(rows_data.len());
                    }
                    let size = parse_size(&mut fields, 2, MAX_3D_SIZE, "LUT_3D_SIZE", line_number)?;
                    three_d_size = Some(size);
                }
                "LUT_1D_INPUT_RANGE" => {
                    if rows_started || one_d_range.is_some() { return Err(format!("LUT_1D_INPUT_RANGE is duplicated or misplaced at line {line_number}")); }
                    one_d_range = Some(parse_scalar_range(&mut fields, line_number)?);
                }
                "LUT_3D_INPUT_RANGE" => {
                    let legacy_header = legacy_three_d_boundary.is_some_and(|boundary| boundary == rows_data.len());
                    if rows_started && !legacy_header { return Err(format!("LUT_3D_INPUT_RANGE is misplaced at line {line_number}")); }
                    if three_d_range.is_some() { return Err(format!("LUT_3D_INPUT_RANGE is duplicated at line {line_number}")); }
                    three_d_range = Some(parse_scalar_range(&mut fields, line_number)?);
                }
                "DOMAIN_MIN" => {
                    if rows_started { return Err(format!("DOMAIN_MIN is misplaced at line {line_number}")); }
                    if domain_min.is_some() { return Err(format!("DOMAIN_MIN is duplicated at line {line_number}")); }
                    domain_min = Some(parse_vector(&mut fields, "DOMAIN_MIN", line_number)?);
                }
                "DOMAIN_MAX" => {
                    if rows_started { return Err(format!("DOMAIN_MAX is misplaced at line {line_number}")); }
                    if domain_max.is_some() { return Err(format!("DOMAIN_MAX is duplicated at line {line_number}")); }
                    domain_max = Some(parse_vector(&mut fields, "DOMAIN_MAX", line_number)?);
                }
                "LUT_IN_VIDEO_RANGE" => {
                    if rows_started || fields.next().is_some() { return Err(format!("Invalid LUT_IN_VIDEO_RANGE at line {line_number}")); }
                    video_in = true;
                }
                "LUT_OUT_VIDEO_RANGE" => {
                    if rows_started || fields.next().is_some() { return Err(format!("Invalid LUT_OUT_VIDEO_RANGE at line {line_number}")); }
                    video_out = true;
                }
                _ => {
                    if !rows_started && !looks_numeric(first) { continue; }
                    if one_d_size.is_none() && three_d_size.is_none() { return Err(format!("Expected a LUT size before data at line {line_number}")); }
                    let expected = match (one_d_size, three_d_size) {
                        (Some(one), Some(three)) => one.checked_add(rows(three)?).ok_or_else(|| "Combined LUT row count is too large".to_owned())?,
                        (Some(one), None) => one,
                        (None, Some(three)) => rows(three)?,
                        (None, None) => unreachable!(),
                    };
                    if rows_data.len() >= expected { return Err(format!("More than {expected} RGB rows at line {line_number}")); }
                    rows_started = true;
                    let row = parse_vector_values(first, &mut fields, line_number)?;
                    rows_data.try_reserve(1).map_err(|_| "The LUT is too large for this browser".to_owned())?;
                    rows_data.push(row);
                }
            }
            if fields.next().is_some() {
                return Err(format!("Unexpected trailing field at line {line_number}"));
            }
        }

        if one_d_size.is_none() && three_d_size.is_none() { return Err("The file contains no LUT section".into()); }
        if one_d_range.is_some() && one_d_size.is_none() { return Err("LUT_1D_INPUT_RANGE requires LUT_1D_SIZE".into()); }
        if three_d_range.is_some() && three_d_size.is_none() { return Err("LUT_3D_INPUT_RANGE requires LUT_3D_SIZE".into()); }
        if domain_min.is_some() != domain_max.is_some() { return Err("DOMAIN_MIN and DOMAIN_MAX must be declared together".into()); }
        let global_domain = match (domain_min, domain_max) {
            (Some(min), Some(max)) => Some(Domain { min, max }),
            _ => None,
        };
        if global_domain.is_some_and(|domain| !domain.valid()) { return Err("DOMAIN_MIN/MAX must be finite and strictly increasing".into()); }

        let one_d_domain = resolve_domain(one_d_range, global_domain, "1D")?;
        let three_d_domain = resolve_domain(three_d_range, global_domain, "3D")?;
        let (one_d_values, three_d_values) = match (one_d_size, three_d_size) {
            (Some(one_size), Some(three_size)) => {
                let split = legacy_three_d_boundary.unwrap_or(one_size);
                if split != one_size { return Err(format!("Expected {one_size} 1D rows before line {end_line}")); }
                let expected = rows(three_size)?;
                if rows_data.len() != split + expected {
                    return Err(format!("Expected {one_size} 1D rows and {expected} RGB rows before line {end_line}, found {} total rows", rows_data.len()));
                }
                let three = rows_data.split_off(split);
                (Some(rows_data), Some(three))
            }
            (Some(one_size), None) => {
                if rows_data.len() != one_size { return Err(format!("Expected {one_size} 1D rows before line {end_line}, found {}", rows_data.len())); }
                (Some(rows_data), None)
            }
            (None, Some(three_size)) => {
                let expected = rows(three_size)?;
                if rows_data.len() != expected { return Err(format!("Expected {expected} RGB rows before line {end_line}, found {}", rows_data.len())); }
                (None, Some(rows_data))
            }
            (None, None) => unreachable!(),
        };

        let one_d = one_d_values.map(|values| OneD { range: one_d_domain, values });
        let three_d = three_d_values.map(|values| ThreeD { size: three_d_size.expect("3D size exists"), range: three_d_domain, values });
        let outer_range = if let Some(table) = one_d.as_ref() { table.range } else { three_d.as_ref().expect("one section exists").range };
        let range_style = if global_domain.is_some() { RangeStyle::Domain } else if one_d_range.is_some() || three_d_range.is_some() { RangeStyle::Scalar } else { RangeStyle::Assumed };
        let outer_range_declared = if one_d.is_some() { global_domain.is_some() || one_d_range.is_some() } else { global_domain.is_some() || three_d_range.is_some() };
        let declared_range = outer_range_declared.then_some(outer_range);
        let source_size = three_d.as_ref().map_or(DEFAULT_SIZE, |table| table.size);
        let working_size = SUPPORTED_SIZES.iter().copied().find(|size| *size == source_size).unwrap_or(DEFAULT_SIZE);
        let source = Source { one_d, three_d, outer_range, range_style, video_in, video_out };
        let mut cube = Self { size: working_size, declared_range, values: Vec::new(), source };
        cube.resample(working_size)?;
        Ok(cube)
    }

    pub(crate) fn range(&self) -> Domain { self.source.outer_range }
    pub(crate) fn source_size(&self) -> Option<usize> { self.source.three_d.as_ref().map(|table| table.size) }
    pub(crate) fn source_1d_size(&self) -> Option<usize> { self.source.one_d.as_ref().map(|table| table.values.len()) }
    pub(crate) fn has_one_d(&self) -> bool { self.source.one_d.is_some() }
    pub(crate) fn video_flags(&self) -> (bool, bool) { (self.source.video_in, self.source.video_out) }

    pub(crate) fn resample(&mut self, size: usize) -> Result<(), String> {
        if !SUPPORTED_SIZES.contains(&size) { return Err("Working resolution must be 17, 33, or 65".into()); }
        let count = rows(size)?;
        let mut values = Vec::new();
        values.try_reserve(count).map_err(|_| "The LUT is too large for this browser".to_owned())?;
        for i in 0..count { values.push(self.sample_coordinate(self.coordinate_for(size, i))); }
        if !values.iter().flatten().all(|value| value.is_finite()) { return Err("The composed LUT cannot be represented with finite values".into()); }
        self.size = size;
        self.values = values;
        Ok(())
    }

    pub(crate) fn coordinate(&self, i: usize) -> [f64; 3] { self.coordinate_for(self.size, i) }

    pub(crate) fn coordinate_for(&self, size: usize, i: usize) -> [f64; 3] {
        let range = self.range();
        [0, 1, 2].map(|channel| {
            let index = match channel { 0 => i % size, 1 => (i / size) % size, _ => i / (size * size) };
            let t = index as f64 / (size - 1) as f64;
            range.min[channel] * (1.0 - t) + range.max[channel] * t
        })
    }

    fn sample_coordinate(&self, coordinate: [f64; 3]) -> [f64; 3] {
        let transformed = self.source.one_d.as_ref().map_or(coordinate, |table| {
            [0, 1, 2].map(|channel| sample_1d(table, coordinate[channel], channel))
        });
        self.source.three_d.as_ref().map_or(transformed, |table| sample_3d(table, transformed))
    }

    pub(crate) fn sample_tetrahedral(&self, coordinate: [f64; 3]) -> [f64; 3] {
        let transformed = self.source.one_d.as_ref().map_or(coordinate, |table| {
            [0, 1, 2].map(|channel| sample_1d(table, coordinate[channel], channel))
        });
        self.source.three_d.as_ref().map_or(transformed, |table| sample_3d_tetrahedral(table, transformed))
    }

    pub(crate) fn export(&self, size: usize, comments: &[String], values: &[[f64; 3]]) -> Result<String, String> {
        if values.len() != rows(size)? || !values.iter().flatten().all(|v| v.is_finite()) { return Err("The current Grade cannot produce a finite full cube".into()); }
        let mut result = String::with_capacity(values.len() * 32);
        for line in comments { let _ = writeln!(result, "# {line}"); }
        let _ = writeln!(result, "TITLE \"Perceptual Grade repaired LUT\"");
        let _ = writeln!(result, "LUT_3D_SIZE {size}");
        let range = self.range();
        match self.source.range_style {
            RangeStyle::Domain => {
                let _ = writeln!(result, "DOMAIN_MIN {} {} {}", range.min[0], range.min[1], range.min[2]);
                let _ = writeln!(result, "DOMAIN_MAX {} {} {}", range.max[0], range.max[1], range.max[2]);
            }
            RangeStyle::Assumed | RangeStyle::Scalar => { let _ = writeln!(result, "LUT_3D_INPUT_RANGE {} {}", range.min[0], range.max[0]); }
        }
        if self.source.video_in { let _ = writeln!(result, "LUT_IN_VIDEO_RANGE"); }
        if self.source.video_out { let _ = writeln!(result, "LUT_OUT_VIDEO_RANGE"); }
        for &[r, g, b] in values { let _ = writeln!(result, "{r:e} {g:e} {b:e}"); }
        Ok(result)
    }
}

struct CubeLines<'a> { text: &'a str, offset: usize, line: usize }

impl<'a> CubeLines<'a> {
    fn new(text: &'a str) -> Self { Self { text, offset: 0, line: 1 } }
}

impl<'a> Iterator for CubeLines<'a> {
    type Item = (usize, &'a str);

    fn next(&mut self) -> Option<Self::Item> {
        if self.offset >= self.text.len() { return None; }
        let remaining = &self.text[self.offset..];
        let end = remaining.find(|character| character == '\n' || character == '\r').unwrap_or(remaining.len());
        let line = &remaining[..end];
        let next_offset = if end == remaining.len() {
            self.text.len()
        } else if remaining.as_bytes()[end] == b'\r' && remaining.as_bytes().get(end + 1) == Some(&b'\n') {
            self.offset + end + 2
        } else {
            self.offset + end + 1
        };
        let current = self.line;
        self.line += 1;
        self.offset = next_offset;
        Some((current, line))
    }
}

fn parse_size<'a>(fields: &mut impl Iterator<Item = &'a str>, min: usize, max: usize, name: &str, line: usize) -> Result<usize, String> {
    let size = fields.next().and_then(|value| value.parse::<usize>().ok()).ok_or_else(|| format!("Expected {name} size at line {line}"))?;
    if fields.next().is_some() || !(min..=max).contains(&size) { return Err(format!("{name} must be between {min} and {max} at line {line}")); }
    Ok(size)
}

fn parse_finite(value: Option<&str>, line: usize) -> Result<f64, String> {
    value.and_then(|value| value.parse::<f64>().ok()).filter(|value| value.is_finite()).ok_or_else(|| format!("Expected a finite number at line {line}"))
}

fn parse_scalar_range<'a>(fields: &mut impl Iterator<Item = &'a str>, line: usize) -> Result<[f64; 2], String> {
    let min = parse_finite(fields.next(), line)?;
    let max = parse_finite(fields.next(), line)?;
    if fields.next().is_some() || min >= max { return Err(format!("Input range must be strictly increasing at line {line}")); }
    Ok([min, max])
}

fn parse_vector<'a>(fields: &mut impl Iterator<Item = &'a str>, name: &str, line: usize) -> Result<[f64; 3], String> {
    let values = [parse_finite(fields.next(), line)?, parse_finite(fields.next(), line)?, parse_finite(fields.next(), line)?];
    if fields.next().is_some() { return Err(format!("{name} must contain three values at line {line}")); }
    Ok(values)
}

fn parse_vector_values<'a>(first: &str, fields: &mut impl Iterator<Item = &'a str>, line: usize) -> Result<[f64; 3], String> {
    let values = [parse_finite(Some(first), line)?, parse_finite(fields.next(), line)?, parse_finite(fields.next(), line)?];
    if fields.next().is_some() { return Err(format!("RGB rows must contain three values at line {line}")); }
    Ok(values)
}

fn resolve_domain(scalar: Option<[f64; 2]>, global: Option<Domain>, name: &str) -> Result<Domain, String> {
    let scalar_domain = scalar.map(|[min, max]| Domain::scalar(min, max));
    if let (Some(section), Some(global)) = (scalar_domain, global) {
        if section != global { return Err(format!("{name} range conflicts with DOMAIN_MIN/MAX")); }
    }
    Ok(scalar_domain.or(global).unwrap_or_else(Domain::unit))
}

fn looks_numeric(value: &str) -> bool {
    if value.parse::<f64>().is_ok() || value.as_bytes().first().is_some_and(|byte| byte.is_ascii_digit() || matches!(byte, b'+' | b'-' | b'.')) { return true; }
    let without_sign = value.strip_prefix('+').or_else(|| value.strip_prefix('-')).unwrap_or(value);
    matches!(without_sign.to_ascii_lowercase().as_str(), "nan" | "inf" | "infinity")
}

fn normalized(value: f64, min: f64, max: f64) -> f64 {
    if value <= min { return 0.0; }
    if value >= max { return 1.0; }
    ((value - min) / (max - min)).clamp(0.0, 1.0)
}

fn sample_1d(table: &OneD, value: f64, channel: usize) -> f64 {
    let t = normalized(value, table.range.min[channel], table.range.max[channel]) * (table.values.len() - 1) as f64;
    let lo = t.floor() as usize;
    let hi = (lo + 1).min(table.values.len() - 1);
    table.values[lo][channel] * (1.0 - t.fract()) + table.values[hi][channel] * t.fract()
}

fn sample_3d(table: &ThreeD, coordinate: [f64; 3]) -> [f64; 3] {
    let last = table.size - 1;
    let position = [0, 1, 2].map(|channel| normalized(coordinate[channel], table.range.min[channel], table.range.max[channel]) * last as f64);
    let lo = position.map(|value| value.floor() as usize);
    let hi = lo.map(|value| (value + 1).min(last));
    let weight = position.map(f64::fract);
    let at = |r: usize, g: usize, b: usize| table.values[r + table.size * (g + table.size * b)];
    let mut output = [0.0; 3];
    for channel in 0..3 {
        let c000 = at(lo[0], lo[1], lo[2])[channel]; let c100 = at(hi[0], lo[1], lo[2])[channel];
        let c010 = at(lo[0], hi[1], lo[2])[channel]; let c110 = at(hi[0], hi[1], lo[2])[channel];
        let c001 = at(lo[0], lo[1], hi[2])[channel]; let c101 = at(hi[0], lo[1], hi[2])[channel];
        let c011 = at(lo[0], hi[1], hi[2])[channel]; let c111 = at(hi[0], hi[1], hi[2])[channel];
        let x00 = c000 * (1.0 - weight[0]) + c100 * weight[0]; let x10 = c010 * (1.0 - weight[0]) + c110 * weight[0];
        let x01 = c001 * (1.0 - weight[0]) + c101 * weight[0]; let x11 = c011 * (1.0 - weight[0]) + c111 * weight[0];
        output[channel] = (x00 * (1.0 - weight[1]) + x10 * weight[1]) * (1.0 - weight[2]) + (x01 * (1.0 - weight[1]) + x11 * weight[1]) * weight[2];
    }
    output
}

fn sample_3d_tetrahedral(table: &ThreeD, coordinate: [f64; 3]) -> [f64; 3] {
    let last = table.size - 1;
    let p = [0, 1, 2].map(|i| normalized(coordinate[i], table.range.min[i], table.range.max[i]) * last as f64);
    let lo = p.map(|v| v.floor() as usize);
    let hi = lo.map(|v| (v + 1).min(last));
    let f = [0, 1, 2].map(|i| if hi[i] == lo[i] { 0. } else { p[i] - lo[i] as f64 });
    let at = |r: usize, g: usize, b: usize| table.values[r + table.size * (g + table.size * b)];
    let mut axes = [0, 1, 2];
    axes.sort_by(|left, right| f[*right].total_cmp(&f[*left]));
    let mut vertex = lo;
    let mut output = at(vertex[0], vertex[1], vertex[2]);
    for axis in axes {
        let previous = at(vertex[0], vertex[1], vertex[2]);
        vertex[axis] = hi[axis];
        let next = at(vertex[0], vertex[1], vertex[2]);
        for channel in 0..3 { output[channel] += f[axis] * (next[channel] - previous[channel]); }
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
        let mut resized = parsed.clone(); resized.resample(65).unwrap();
        assert_eq!(resized.values.len(), 65usize.pow(3));
        assert_eq!(resized.coordinate(0), [-0.125; 3]);
        assert_eq!(Cube::parse(&cube(65)).unwrap().values.len(), 65usize.pow(3));
    }

    #[test]
    fn parses_domain_vectors_and_resolve_headers_before_rows() {
        let text = "\u{feff}title vector # title comment\rDOMAIN_MIN -1 -2 -3\rDOMAIN_MAX 1 2 3\rLUT_3D_SIZE 2\rVENDOR_TAG arbitrary metadata\r0 0 0 # first\r1 0 0\r0 1 0\r1 1 0\r0 0 1\r1 0 1\r0 1 1\r1 1 1\r";
        let parsed = Cube::parse(text).unwrap();
        assert_eq!(parsed.range(), Domain { min: [-1.0, -2.0, -3.0], max: [1.0, 2.0, 3.0] });
        assert_eq!(parsed.source_size(), Some(2));
        assert_eq!(parsed.size, DEFAULT_SIZE);
        assert_eq!(parsed.coordinate(0), [-1.0, -2.0, -3.0]);
        assert_eq!(parsed.values[0], [0.0; 3]);
        assert_eq!(parsed.values[DEFAULT_SIZE.pow(3) - 1], [1.0; 3]);
        let exported = parsed.export(17, &[], &vec![[0.0; 3]; 17usize.pow(3)]).unwrap();
        assert!(exported.contains("DOMAIN_MIN -1 -2 -3"));
        assert!(exported.contains("DOMAIN_MAX 1 2 3"));
    }

    #[test]
    fn accepts_arbitrary_stock_sizes_and_rejects_only_above_stock_bounds() {
        let parsed = Cube::parse(&cube(8)).unwrap();
        assert_eq!(parsed.source_size(), Some(8));
        assert_eq!(parsed.size, DEFAULT_SIZE);
        assert!(Cube::parse("LUT_1D_SIZE 65537\n").unwrap_err().contains("65536"));
        assert!(Cube::parse("LUT_3D_SIZE 257\n").unwrap_err().contains("256"));
    }

    #[test]
    fn uses_independent_input_ranges_for_each_axis() {
        let mut text = String::from("LUT_3D_SIZE 2\nDOMAIN_MIN -1 -2 -3\nDOMAIN_MAX 1 2 3\n");
        for b in 0..2 { for g in 0..2 { for r in 0..2 { let _ = writeln!(text, "{r} {g} {b}"); }}}
        let parsed = Cube::parse(&text).unwrap();
        assert_eq!(parsed.coordinate(DEFAULT_SIZE - 1), [1.0, -2.0, -3.0]);
        assert_eq!(parsed.coordinate(DEFAULT_SIZE * (DEFAULT_SIZE - 1)), [-1.0, 2.0, -3.0]);
        assert_eq!(parsed.coordinate(DEFAULT_SIZE * DEFAULT_SIZE * (DEFAULT_SIZE - 1)), [-1.0, -2.0, 3.0]);
        assert_eq!(parsed.values[DEFAULT_SIZE - 1], [1.0, 0.0, 0.0]);
        assert_eq!(parsed.values[DEFAULT_SIZE * (DEFAULT_SIZE - 1)], [0.0, 1.0, 0.0]);
        assert_eq!(parsed.values[DEFAULT_SIZE * DEFAULT_SIZE * (DEFAULT_SIZE - 1)], [0.0, 0.0, 1.0]);
    }

    #[test]
    fn tetrahedral_sampling_walks_each_fractional_axis_order() {
        let mut text = String::from("LUT_3D_SIZE 2\n");
        for b in 0..2 { for g in 0..2 { for r in 0..2 {
            let rg = (r * g) as f64;
            let _ = writeln!(text, "{rg} {r} {b}");
        }}}
        let parsed = Cube::parse(&text).unwrap();
        for [r, g, b] in [[0.8, 0.1, 0.3], [0.8, 0.3, 0.1], [0.3, 0.8, 0.1], [0.1, 0.8, 0.3], [0.3, 0.1, 0.8], [0.1, 0.3, 0.8], [0.5, 0.5, 0.5]] {
            let tetrahedral = parsed.sample_tetrahedral([r, g, b]);
            assert!((tetrahedral[0] - r.min(g)).abs() < 1e-12);
            assert!((tetrahedral[1] - r).abs() < 1e-12);
            assert!((tetrahedral[2] - b).abs() < 1e-12);
        }
        let tetrahedral = parsed.sample_tetrahedral([0.8, 0.1, 0.3]);
        assert!((parsed.sample_coordinate([0.8, 0.1, 0.3])[0] - 0.08).abs() < 1e-12);
        assert_eq!(parsed.sample_tetrahedral([0., 1., 0.]), [0., 0., 0.]);
        assert_eq!(tetrahedral, [0.1, 0.8, 0.3]);
    }

    #[test]
    fn composes_legacy_and_header_first_combined_luts() {
        let mut combined = String::from("LUT_1D_SIZE 2\nLUT_1D_INPUT_RANGE 0 1\nLUT_3D_SIZE 2\nLUT_3D_INPUT_RANGE 0 1\n0 0 0\n1 1 1\n");
        combined.push_str(&"0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n");
        let parsed = Cube::parse(&combined).unwrap();
        assert_eq!(parsed.source_1d_size(), Some(2));
        assert_eq!(parsed.source_size(), Some(2));
        let legacy = "LUT_1D_SIZE 2\n0 0 0\n1 1 1\nLUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1\n";
        assert!(Cube::parse(legacy).is_ok());
    }

    #[test]
    fn rejects_conflicting_ranges_and_preserves_video_flags() {
        let conflict = "DOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\nLUT_3D_SIZE 2\nLUT_3D_INPUT_RANGE -1 1\n";
        assert!(Cube::parse(conflict).unwrap_err().contains("conflicts"));
        let mut text = String::from("LUT_3D_SIZE 2\nLUT_IN_VIDEO_RANGE\nLUT_OUT_VIDEO_RANGE\n");
        text.push_str(&cube(2).lines().skip(3).collect::<Vec<_>>().join("\n"));
        let parsed = Cube::parse(&text).unwrap();
        assert_eq!(parsed.video_flags(), (true, true));
        let exported = parsed.export(17, &[], &vec![[0.0; 3]; 17usize.pow(3)]).unwrap();
        assert!(exported.contains("LUT_IN_VIDEO_RANGE"));
        assert!(exported.contains("LUT_OUT_VIDEO_RANGE"));
    }

    #[test]
    fn requires_complete_ranges_and_exact_row_counts() {
        assert!(Cube::parse("DOMAIN_MIN 0 0 0\nLUT_3D_SIZE 2\n").unwrap_err().contains("together"));
        assert!(Cube::parse("LUT_3D_SIZE 2\nLUT_3D_INPUT_RANGE 1 1\n").unwrap_err().contains("strictly increasing"));
        assert!(Cube::parse("LUT_3D_SIZE 2\n0 0 0\n").unwrap_err().contains("Expected 8 RGB rows"));
        assert!(Cube::parse("LUT_3D_SIZE 2\n0 0 0 1\n").unwrap_err().contains("three values"));
        assert!(Cube::parse("LUT_3D_SIZE 2\nNaN 0 0\n").unwrap_err().contains("finite number"));
    }
}
