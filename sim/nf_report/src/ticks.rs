//! Tick generation and number formatting.

fn round_dec(v: f64, dec: usize) -> f64 {
    format!("{:.*}", dec, v).parse().unwrap_or(v)
}

/// Step from the set {1,2,5} x 10^k that is the nearest not smaller than `raw`.
pub fn nice_step(raw: f64) -> f64 {
    if !(raw > 0.0) || !raw.is_finite() {
        return 1.0;
    }
    let k = raw.log10().floor();
    let base = 10f64.powf(k);
    let m = raw / base;
    let nice = if m <= 1.0 + 1e-9 { 1.0 } else if m <= 2.0 + 1e-9 { 2.0 } else if m <= 5.0 + 1e-9 { 5.0 } else { 10.0 };
    nice * base
}

fn decimals_for(step: f64) -> usize {
    ((-(step.log10() + 1e-9).floor()).max(0.0)) as usize
}

/// Nice tick values inside `[lo, hi]`, about `target` of them.
pub fn nice_ticks(lo: f64, hi: f64, target: usize) -> Vec<f64> {
    if !(hi > lo) {
        return vec![lo];
    }
    let step = nice_step((hi - lo) / target.max(1) as f64);
    let dec = decimals_for(step);
    let first = (lo / step - 1e-9).ceil() as i64;
    let last = (hi / step + 1e-9).floor() as i64;
    (first..=last).map(|i| round_dec(i as f64 * step, dec)).collect()
}

/// Domain widened to tick multiples, and the step used.
pub fn nice_domain(lo: f64, hi: f64, target: usize) -> (f64, f64, f64) {
    if !(hi > lo) {
        let d = if lo == 0.0 { 1.0 } else { lo.abs() * 0.1 };
        return (lo - d, hi + d, nice_step(d));
    }
    let step = nice_step((hi - lo) / target.max(1) as f64);
    let dec = decimals_for(step);
    (round_dec((lo / step + 1e-9).floor() * step, dec), round_dec((hi / step - 1e-9).ceil() * step, dec), step)
}

/// Decimal digits needed to print ticks that are `step` apart.
pub fn tick_decimals(step: f64) -> usize {
    decimals_for(step)
}

pub struct LogTicks {
    /// Labelled ticks.
    pub major: Vec<f64>,
    /// Unlabelled faint grid lines.
    pub minor: Vec<f64>,
}

/// Ticks for a log axis. Decades are always labelled (thinned to every 2nd/3rd above 8 decades);
/// 2 and 5 are labelled too when the span is two decades or less. 2..9 give minor lines up to a
/// five-decade span.
pub fn log_ticks(lo: f64, hi: f64) -> LogTicks {
    let (a, b) = (lo.log10(), hi.log10());
    let span = b - a;
    let k0 = (a - 1e-9).floor() as i32;
    let k1 = (b + 1e-9).ceil() as i32;
    let stride = if span > 16.0 { 3 } else if span > 8.0 { 2 } else { 1 };
    let mut major = vec![];
    let mut minor = vec![];
    for k in k0..=k1 {
        let base = 10f64.powi(k);
        let in_range = |v: f64| v >= lo * (1.0 - 1e-9) && v <= hi * (1.0 + 1e-9);
        if in_range(base) && (k - k0).rem_euclid(stride) == 0 {
            major.push(base);
        }
        for m in 2..=9 {
            let v = base * m as f64;
            if !in_range(v) {
                continue;
            }
            if span <= 2.2 && (m == 2 || m == 5) {
                major.push(v);
            } else if span <= 5.0 {
                minor.push(v);
            }
        }
    }
    major.sort_by(|a, b| a.partial_cmp(b).unwrap());
    minor.sort_by(|a, b| a.partial_cmp(b).unwrap());
    LogTicks { major, minor }
}

/// `1234567` -> `1,234,567` (integer part only).
pub fn group_thousands(int_part: &str) -> String {
    let (neg, digits) = match int_part.strip_prefix('-') {
        Some(d) => (true, d),
        None => (false, int_part),
    };
    let mut out = String::new();
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    if neg { format!("-{out}") } else { out }
}

/// Fixed decimals with thousands separators.
pub fn format_fixed(v: f64, dec: usize) -> String {
    let s = format!("{:.*}", dec, v);
    let s = if s.starts_with("-0") && s.trim_start_matches("-0").trim_start_matches('.').chars().all(|c| c == '0') {
        s.trim_start_matches('-').to_string()
    } else {
        s
    };
    match s.split_once('.') {
        Some((i, f)) => format!("{}.{}", group_thousands(i), f),
        None => group_thousands(&s),
    }
}

/// Label for a linear tick given the tick step.
pub fn format_tick(v: f64, step: f64) -> String {
    format_fixed(v, tick_decimals(step))
}

/// Label for a log tick: plain for 1e-3 <= v < 1e7, else `1e-5`.
pub fn format_log(v: f64) -> String {
    if v >= 1e-3 * (1.0 - 1e-9) && v < 1e7 {
        let dec = if v >= 1.0 { 0 } else { (-v.log10()).ceil() as usize };
        let dec = if v >= 1.0 && (v - v.round()).abs() > 1e-9 { 1 } else { dec };
        format_fixed(v, dec.min(6))
    } else {
        let k = v.log10().floor();
        let m = v / 10f64.powf(k);
        if (m - 1.0).abs() < 1e-9 { format!("1e{}", k as i32) } else { format!("{}e{}", format_fixed(m, 0), k as i32) }
    }
}

/// A value for a data label: three significant digits, thousands separators.
pub fn format_sig(v: f64) -> String {
    let a = v.abs();
    if a == 0.0 {
        return "0".into();
    }
    if a >= 1e7 || a < 1e-3 {
        let k = a.log10().floor() as i32;
        return format!("{:.1}e{}", v / 10f64.powi(k), k);
    }
    let dec = if a >= 100.0 { 0 } else if a >= 10.0 { 1 } else if a >= 1.0 { 2 } else if a >= 0.1 { 3 } else { 4 };
    let s = format_fixed(v, dec);
    if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nice_linear() {
        assert_eq!(nice_ticks(0.0, 10.0, 5), vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0]);
        assert_eq!(nice_ticks(0.0, 1.0, 5), vec![0.0, 0.2, 0.4, 0.6, 0.8, 1.0]);
        assert_eq!(nice_ticks(3.0, 97.0, 5), vec![20.0, 40.0, 60.0, 80.0]);
        let t = nice_ticks(0.0, 0.3, 6);
        assert_eq!(t, vec![0.0, 0.05, 0.1, 0.15000000000000002, 0.2, 0.25, 0.3].iter().map(|v: &f64| (v * 1e9).round() / 1e9).collect::<Vec<_>>());
    }

    #[test]
    fn domain_covers_data() {
        let (lo, hi, step) = nice_domain(0.13, 9.2, 5);
        assert!(lo <= 0.13 && hi >= 9.2);
        assert_eq!((lo, hi, step), (0.0, 10.0, 2.0));
        let (lo, hi, _) = nice_domain(5.0, 5.0, 5);
        assert!(lo < 5.0 && hi > 5.0);
    }

    #[test]
    fn steps_are_nice() {
        for raw in [0.013, 0.7, 1.0, 1.1, 2.0, 3.0, 5.5, 87.0, 12345.0] {
            let s = nice_step(raw);
            let m = s / 10f64.powf(s.log10().floor());
            assert!([1.0, 2.0, 5.0].iter().any(|v| (m - v).abs() < 1e-9) || (m - 10.0).abs() < 1e-9, "{raw} -> {s}");
            assert!(s >= raw * (1.0 - 1e-9));
        }
    }

    #[test]
    fn log_decades() {
        let t = log_ticks(1.0, 10_000.0);
        assert_eq!(t.major, vec![1.0, 10.0, 100.0, 1000.0, 10000.0]);
        assert!(t.minor.contains(&300.0));
        let t = log_ticks(0.5, 20.0);
        assert_eq!(t.major, vec![0.5, 1.0, 2.0, 5.0, 10.0, 20.0]);
        let t = log_ticks(1e-9, 1.0);
        assert!(t.minor.is_empty());
        assert!(t.major.len() <= 5, "{:?}", t.major);
    }

    #[test]
    fn formats() {
        assert_eq!(format_fixed(1234567.0, 0), "1,234,567");
        assert_eq!(format_fixed(-1234.5, 1), "-1,234.5");
        assert_eq!(format_fixed(-0.0004, 2), "0.00");
        assert_eq!(format_tick(2500.0, 500.0), "2,500");
        assert_eq!(format_tick(0.25, 0.05), "0.25");
        assert_eq!(format_log(0.001), "0.001");
        assert_eq!(format_log(1000.0), "1,000");
        assert_eq!(format_log(1e-5), "1e-5");
        assert_eq!(format_log(2e-5), "2e-5");
        assert_eq!(format_log(1e8), "1e8");
        assert_eq!(format_sig(1234.56), "1,235");
        assert_eq!(format_sig(0.5), "0.5");
        assert_eq!(format_sig(16.66), "16.7");
        assert_eq!(format_sig(2.0), "2");
    }
}
