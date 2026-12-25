//! `cargo run --release -p nf_solver --example neural_bench` : GPU time of the neural pass, whole and per layer.
//! `corr3588_shape` is a timing proxy of the round-2 correction net `pressure_real_3588.nfw`: the kernel takes 10
//! input channels, so its 11th input channel (the residual) is dropped and the delta output cleared. The kernel pads
//! the input to 12 channels either way, so the convolutions do the real net's work; the residual input (one stencil
//! pass) and the add of `q_prev` are not in it.
use nf_neural::net::Net;
use nf_solver::neural::*;
use nf_solver::*;

fn corr3588_proxy() -> Net {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../nf_neural/weights/pressure_real_3588.nfw");
    let real = Net::load(&path).expect("pressure_real_3588.nfw");
    let mut cfg = real.cfg.clone();
    cfg.in_ch = 10;
    cfg.delta = false;
    let mut p = Net::new(cfg, 0);
    for (lp, lr) in p.layers.clone().iter().zip(&real.layers) {
        let k3 = lr.k * lr.k * lr.k;
        for o in 0..lr.cout {
            for i in 0..lp.cin {
                for t in 0..k3 {
                    p.theta[lp.w_off + (o * lp.cin + i) * k3 + t] =
                        real.theta[lr.w_off + (o * lr.cin + i) * k3 + t];
                }
            }
            p.theta[lp.b_off + o] = real.theta[lr.b_off + o];
        }
    }
    p
}

fn main() {
    let gpu = nf_core::Gpu::new().expect("no adapter");
    println!(
        "adapter {} timestamps {} f16 {}",
        gpu.adapter_name, gpu.timestamps, gpu.f16
    );
    let corr = corr3588_proxy();
    for dims in [[64u32, 64, 64], [128, 64, 64], [128, 128, 128]] {
        let mut s = scenes::smoke_plume(&gpu, dims);
        s.cfg.substeps = Some(1);
        for _ in 0..10 {
            s.step(0.02);
        }
        gpu.sync();
        for name in ["budget", "large", "corr3588_shape"] {
            if std::env::var("NF_NET").is_ok_and(|v| v != name) {
                continue;
            }
            let mut net = match name {
                "budget" => GpuNet::from_bytes(&gpu, EMBEDDED_BUDGET, dims).unwrap(),
                "large" => GpuNet::from_bytes(&gpu, EMBEDDED_LARGE, dims).unwrap(),
                _ => GpuNet::new(&gpu, &corr, dims).unwrap(),
            };
            let (med, lo, hi) = net.time_total(&s.g, 150);
            println!(
                "\n{dims:?} {name}: total {med:.3} ms (min {lo:.3}, max {hi:.3}), {:.0} MAC/cell",
                net.macs_per_cell
            );
            if std::env::var("NF_LAYERS").is_ok() {
                for (n, ms, fl) in net.profile(&s.g, 30) {
                    println!(
                        "   {n:28} {ms:8.4} ms {}",
                        if fl > 0.0 {
                            format!("{:6.2} TFLOP/s", fl / ms / 1e9)
                        } else {
                            String::new()
                        }
                    );
                }
            }
        }
    }
}
