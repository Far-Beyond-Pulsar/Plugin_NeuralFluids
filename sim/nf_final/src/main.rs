//! `nf_final <group>...` (groups: step stages pareto presets render frame liquid mg dam upres; `all`).
//! Run from anywhere; writes `sim/out/bench_final/<group>.csv`. Run one group at a time, with nothing else on the GPU.
use nf_final::*;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "help" {
        eprintln!("groups: step stages pareto presets render frame liquid mg dam upres scenes cpu fingerprint | all; fpcmp <tagA> <tagB>");
        return;
    }
    if args[0] == "fpcmp" && args.len() == 3 {
        fingerprint::compare(&args[1], &args[2]);
        return;
    }
    let gpu = nf_core::Gpu::new().expect("no adapter");
    eprintln!("adapter {} timestamps {} f16 {}", gpu.adapter_name, gpu.timestamps, gpu.f16);
    assert!(gpu.timestamps, "timestamp queries are required");
    let all = ["step", "stages", "pareto", "presets", "render", "frame", "liquid", "mg", "dam", "upres", "scenes"];
    let groups: Vec<String> = if args[0] == "all" { all.iter().map(|s| s.to_string()).collect() } else { args };
    for g in groups {
        let t0 = std::time::Instant::now();
        match g.as_str() {
            "step" => step::run(&gpu),
            "cpu" => cpu::run(&gpu),
            "fingerprint" => fingerprint::run(&gpu),
            "stages" => stages::run(&gpu),
            "pareto" => pareto::run(&gpu),
            "presets" => presets::run(&gpu),
            "render" => render::run(&gpu),
            "frame" => frame::run(&gpu),
            "liquid" => liquid::run(&gpu),
            "mg" => mg::run(&gpu),
            "dam" => dam::run(&gpu),
            "upres" => upres::run(&gpu),
            "scenes" => recorded::run(&gpu),
            other => eprintln!("unknown group {other}"),
        }
        eprintln!("== {g} done in {:.0} s", t0.elapsed().as_secs_f64());
    }
}
