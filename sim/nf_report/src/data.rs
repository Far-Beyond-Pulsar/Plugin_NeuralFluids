//! Long-format benchmark data: `bench,scene,variant,metric,value,unit` (see SCHEMA.md).

use std::collections::BTreeMap;
use std::path::Path;

#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub bench: String,
    pub scene: String,
    pub variant: String,
    pub metric: String,
    pub value: f64,
    pub unit: String,
}

/// All rows of one (bench, scene, variant): metric name to value.
#[derive(Clone, Debug)]
pub struct Record {
    pub scene: String,
    pub variant: String,
    pub metrics: BTreeMap<String, f64>,
    pub units: BTreeMap<String, String>,
}

impl Record {
    pub fn get(&self, m: &str) -> Option<f64> {
        self.metrics.get(m).cloned()
    }
}

#[derive(Clone, Debug, Default)]
pub struct Dataset {
    pub rows: Vec<Row>,
}

pub fn split_csv_line(line: &str) -> Vec<String> {
    let mut out = vec![];
    let mut cur = String::new();
    let mut q = false;
    let mut it = line.chars().peekable();
    while let Some(c) = it.next() {
        match (c, q) {
            ('"', true) if it.peek() == Some(&'"') => {
                cur.push('"');
                it.next();
            }
            ('"', _) => q = !q,
            (',', false) => out.push(std::mem::take(&mut cur).trim().to_string()),
            _ => cur.push(c),
        }
    }
    out.push(cur.trim().to_string());
    out
}

fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n']) { format!("\"{}\"", s.replace('"', "\"\"")) } else { s.to_string() }
}

impl Dataset {
    pub fn parse_csv(text: &str) -> Result<Dataset, String> {
        let mut lines = text.lines().filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with('#'));
        let head = split_csv_line(lines.next().ok_or("empty csv")?.trim_start_matches('\u{feff}'));
        let col = |n: &str| head.iter().position(|h| h.eq_ignore_ascii_case(n)).ok_or(format!("missing column '{n}'"));
        let (b, s, v, m, val) = (col("bench")?, col("scene")?, col("variant")?, col("metric")?, col("value")?);
        let u = head.iter().position(|h| h.eq_ignore_ascii_case("unit"));
        let mut rows = vec![];
        for (ln, l) in lines.enumerate() {
            let f = split_csv_line(l);
            let need = [b, s, v, m, val].into_iter().max().unwrap();
            if f.len() <= need {
                return Err(format!("row {}: too few fields", ln + 2));
            }
            let value: f64 = f[val].parse().map_err(|_| format!("row {}: bad value '{}'", ln + 2, f[val]))?;
            rows.push(Row {
                bench: f[b].clone(),
                scene: f[s].clone(),
                variant: f[v].clone(),
                metric: f[m].clone(),
                value,
                unit: u.and_then(|u| f.get(u)).cloned().unwrap_or_default(),
            });
        }
        Ok(Dataset { rows })
    }

    pub fn read_csv_file(path: &Path) -> Result<Dataset, String> {
        let t = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::parse_csv(&t).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Merge every `*.csv` in a directory (sorted by name), or a single file.
    pub fn read_path(path: &Path) -> Result<Dataset, String> {
        if path.is_file() {
            return Self::read_csv_file(path);
        }
        let mut files: Vec<_> = std::fs::read_dir(path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().map_or(false, |x| x == "csv"))
            .collect();
        files.sort();
        let mut ds = Dataset::default();
        for f in files {
            ds.rows.extend(Self::read_csv_file(&f)?.rows);
        }
        Ok(ds)
    }

    pub fn to_csv(&self) -> String {
        let mut s = String::from("bench,scene,variant,metric,value,unit\n");
        for r in &self.rows {
            s.push_str(&format!(
                "{},{},{},{},{},{}\n",
                csv_field(&r.bench), csv_field(&r.scene), csv_field(&r.variant), csv_field(&r.metric), r.value, csv_field(&r.unit)
            ));
        }
        s
    }

    pub fn push(&mut self, bench: &str, scene: &str, variant: &str, metric: &str, value: f64, unit: &str) {
        self.rows.push(Row { bench: bench.into(), scene: scene.into(), variant: variant.into(), metric: metric.into(), value, unit: unit.into() });
    }

    /// Records of a bench in order of first appearance.
    pub fn records(&self, bench: &str) -> Vec<Record> {
        let mut out: Vec<Record> = vec![];
        for r in self.rows.iter().filter(|r| r.bench == bench) {
            let i = match out.iter().position(|x| x.scene == r.scene && x.variant == r.variant) {
                Some(i) => i,
                None => {
                    out.push(Record { scene: r.scene.clone(), variant: r.variant.clone(), metrics: BTreeMap::new(), units: BTreeMap::new() });
                    out.len() - 1
                }
            };
            out[i].metrics.insert(r.metric.clone(), r.value);
            out[i].units.insert(r.metric.clone(), r.unit.clone());
        }
        out
    }

    /// Distinct scenes of records, in order of first appearance.
    pub fn scenes(recs: &[Record]) -> Vec<String> {
        let mut v: Vec<String> = vec![];
        for r in recs {
            if !v.contains(&r.scene) {
                v.push(r.scene.clone());
            }
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip() {
        let mut d = Dataset::default();
        d.push("b", "scene, with comma", "v", "ms_median", 1.5, "ms");
        d.push("b", "s2", "v", "ms_median", 2.0, "ms");
        let back = Dataset::parse_csv(&d.to_csv()).unwrap();
        assert_eq!(back.rows, d.rows);
        assert_eq!(back.records("b").len(), 2);
    }
    #[test]
    fn errors() {
        assert!(Dataset::parse_csv("bench,scene\nx,y").is_err());
        assert!(Dataset::parse_csv("bench,scene,variant,metric,value\na,b,c,d,notanumber").is_err());
        assert!(Dataset::parse_csv("# c\nbench,scene,variant,metric,value\na,b,c,d,1").is_ok());
    }
}
