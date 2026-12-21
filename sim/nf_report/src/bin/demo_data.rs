//! Writes synthetic benchmark CSVs: `demo_data [out_dir]` (default `sim/out/bench_demo`).
use std::path::PathBuf;

fn main() {
    let out = std::env::args().nth(1).map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../out/bench_demo"));
    std::fs::create_dir_all(&out).unwrap();
    let d = nf_report::demo::demo_dataset();
    // one file per bench, as the benchmark runner would write them
    let mut names: Vec<String> = d.rows.iter().map(|r| r.bench.clone()).collect();
    names.dedup();
    names.sort();
    names.dedup();
    for b in names {
        let part = nf_report::Dataset { rows: d.rows.iter().filter(|r| r.bench == b).cloned().collect() };
        std::fs::write(out.join(format!("{b}.csv")), part.to_csv()).unwrap();
    }
    println!("wrote demo csvs to {}", out.display());
}
