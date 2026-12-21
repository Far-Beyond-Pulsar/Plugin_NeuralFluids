//! (2) Per-stage breakdown of a step at 64^3 and 128^3, per projection kind.
use crate::step::kinds;
use crate::*;
use nf_neural::net::Net;
use nf_solver::neural::EMBEDDED_BUDGET;
use nf_solver::*;

const STAGES: [&str; 9] = ["advect_velocity", "advect_species", "forces", "divergence", "projection", "gradient", "cells_faces", "misc", "total_fine"];

pub fn run(gpu: &std::sync::Arc<Gpu>) {
    let mut csv = Csv::new("stage_breakdown", gpu);
    csv.comment("GPU time of each stage of a real step (FluidSystem::step_timed_fine: every stage is its own submit bracketed by timestamps; same kernels and order as step()). projection = the solve proper (for neural: network + polish sweeps), divergence and gradient separate, cells_faces = cell update + face update, misc = tile marking + max-velocity reduction. total_single_submit = step_timed of the same config in one encoder (bench stage_total).\nbench stage_breakdown = 128^3, stage_breakdown_64 = 64^3. 8 stages sum to the total_fine row.");
    let budget = Net::from_bytes(EMBEDDED_BUDGET).unwrap();
    let kinds = kinds();
    for n in [64u32, 128] {
        let bench = if n == 128 { "stage_breakdown" } else { "stage_breakdown_64" };
        let (ub, _) = quiet(gpu, &format!("stages n{n}"));
        let rounds = 3;
        let steps = if n >= 128 { 100 } else { 200 };
        // per kind: per stage, rounds of stats
        let mut acc: Vec<Vec<Vec<Stats>>> = vec![vec![vec![]; STAGES.len()]; kinds.len()];
        let mut tot_single: Vec<Vec<Stats>> = vec![vec![]; kinds.len()];
        for _ in 0..rounds {
            for (i, (name, kind, net)) in kinds.iter().enumerate() {
                let mut s = scenes::smoke_plume(gpu, [n, n, n]);
                s.cfg.substeps = Some(1);
                s.set_projection(*kind);
                if *net {
                    s.proj.install_neural(&budget).unwrap();
                }
                for _ in 0..60 {
                    s.step(0.02);
                }
                gpu.sync();
                let mut cols: Vec<Vec<f64>> = vec![vec![]; STAGES.len()];
                let mut single = vec![];
                for k in 0..steps {
                    let t = s.step_timed_fine(0.02);
                    let v = [t.advect_velocity_ms, t.advect_species_ms, t.forces_ms, t.divergence_ms, t.solve_ms, t.gradient_ms, t.cells_faces_ms, t.misc_ms, t.total_ms];
                    for (c, x) in cols.iter_mut().zip(v) {
                        c.push(x);
                    }
                    if k % 2 == 0 {
                        single.push(s.step_timed(0.02).total_ms);
                    }
                }
                for (j, c) in cols.iter().enumerate() {
                    acc[i][j].push(stats(c));
                }
                tot_single[i].push(stats(&single));
                let _ = name;
            }
        }
        let ua = gpu_util(3);
        for (i, (name, _, _)) in kinds.iter().enumerate() {
            eprint!("n{n:3} {name:18}");
            for (j, st) in STAGES.iter().enumerate() {
                let a = average_rounds(&acc[i][j]);
                if *st != "total_fine" {
                    csv.row(bench, name, st, "ms_median", a.median, "ms");
                    csv.row(bench, name, st, "ms_p95", a.p95, "ms");
                    csv.row(bench, name, st, "ms_min", a.min, "ms");
                    csv.row(bench, name, st, "ms_max", a.max, "ms");
                } else {
                    csv.row("stage_total", name, &format!("n{n}_fine_sum"), "ms_median", a.median, "ms");
                }
                eprint!(" {st}={:.3}", a.median);
            }
            let a = average_rounds(&tot_single[i]);
            csv.row("stage_total", name, &format!("n{n}_single_submit"), "ms_median", a.median, "ms");
            csv.row("stage_total", name, &format!("n{n}_single_submit"), "ms_min", a.min, "ms");
            csv.row("stage_total", name, &format!("n{n}_single_submit"), "ms_max", a.max, "ms");
            csv.util(bench, name, "all", ub, ua);
            eprintln!(" | single-submit {:.3}", a.median);
        }
        csv.save();
    }
}
