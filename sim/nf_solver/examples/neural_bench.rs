//! `cargo run --release -p nf_solver --example neural_bench` : GPU time of the neural pass, whole and per layer.
use nf_solver::neural::*;
use nf_solver::*;

fn main() {
    let gpu = nf_core::Gpu::new().expect("no adapter");
    println!("adapter {} timestamps {} f16 {}", gpu.adapter_name, gpu.timestamps, gpu.f16);
    for dims in [[64u32, 64, 64], [128, 64, 64], [128, 128, 128]] {
        let mut s = scenes::smoke_plume(&gpu, dims);
        s.cfg.substeps = Some(1);
        for _ in 0..10 {
            s.step(0.02);
        }
        gpu.sync();
        for (name, bytes) in [("budget", EMBEDDED_BUDGET), ("large", EMBEDDED_LARGE)] {
            if std::env::var("NF_NET").is_ok_and(|v| v != name) { continue; }
            let mut net = GpuNet::from_bytes(&gpu, bytes, dims).unwrap();
            let (med, lo, hi) = net.time_total(&s.g, 150);
            println!("\n{dims:?} {name}: total {med:.3} ms (min {lo:.3}, max {hi:.3}), {:.0} MAC/cell", net.macs_per_cell);
            if std::env::var("NF_LAYERS").is_ok() {
                for (n, ms, fl) in net.profile(&s.g, 30) {
                    println!("   {n:28} {ms:8.4} ms {}", if fl > 0.0 { format!("{:6.2} TFLOP/s", fl / ms / 1e9) } else { String::new() });
                }
            }
        }
    }
}
