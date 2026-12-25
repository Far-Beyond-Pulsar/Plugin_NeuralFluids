//! Training loss (with exact gradients through the red-black polish) and the held-out evaluation table.
use crate::case::Case;
use crate::net::{features, fluid_mask, normalize_mode, Net};
use crate::operator::Operator;
use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct LossCfg {
    pub w_sup: f32,
    pub w_res: f32,
    pub w_pol: f32,
    pub polish_sweeps: usize,
    /// Use `ln(x + eps)` of each relative norm (scale-free: a 2x better case counts the same at 1e-1 and 1e-3).
    pub log: bool,
}

impl Default for LossCfg {
    fn default() -> Self {
        LossCfg {
            w_sup: 1.0,
            w_res: 1.0,
            w_pol: 1.0,
            polish_sweeps: 2,
            log: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LossOut {
    pub total: f64,
    pub sup: f64,
    pub res: f64,
    pub pol: f64,
}

/// Gradient factor of `ln(x + eps)` (or 1).
fn lf(log: bool, x: f64, eps: f64) -> f64 {
    if log {
        1.0 / (x + eps)
    } else {
        1.0
    }
}

fn l2(a: &[f32]) -> f64 {
    a.iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt()
}

/// Loss of one raw case (normalised internally) and its gradient accumulated into `grad`.
/// `L = w_sup |P(q_hat) - q_ref|/|q_ref| + w_res |A q_hat - D|/|D| + w_pol |A S(q_hat) - D|/|D|`
/// with `S` = `polish_sweeps` red-black Gauss-Seidel sweeps (differentiated exactly).
pub fn loss_and_grad(net: &Net, c: &Case, lc: &LossCfg, grad: &mut [f32]) -> LossOut {
    let (cn, _) = normalize_mode(c, net.cfg.delta);
    let n = cn.n();
    let feats = features(&cn, net.cfg.in_ch);
    let mask = fluid_mask(&cn);
    let cache = net.forward_cache(&feats, &mask, cn.dims);
    let qh = net.output(&cache).to_vec();
    let op = Operator::new(&cn, false);
    let lv = op.fine();
    let nd = l2(&cn.d);
    if nd < 1e-12 {
        return LossOut::default();
    }
    let mut gq = vec![0.0f32; n];
    let mut out = LossOut::default();
    // supervised
    if lc.w_sup > 0.0 && cn.has_ref() {
        let mut e: Vec<f32> = (0..n).map(|i| qh[i] - cn.q_ref[i]).collect();
        op.null.project(&mut e);
        let nref = if net.cfg.delta {
            l2(&(0..n)
                .map(|i| cn.q_ref[i] - cn.q_prev[i])
                .collect::<Vec<f32>>())
        } else {
            l2(&cn.q_ref)
        } + 1e-12;
        let ne = (e.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() + 1e-20).sqrt();
        out.sup = ne / nref;
        let s = lc.w_sup as f64 * lf(lc.log, out.sup, 1e-3) / (ne * nref);
        for i in 0..n {
            gq[i] += (e[i] as f64 * s) as f32;
        }
    }
    // residual of the net output
    let mut r = vec![0.0f32; n];
    if lc.w_res > 0.0 {
        lv.residual(&qh, &cn.d, &mut r); // D - A q
        let nr = (r.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() + 1e-20).sqrt();
        out.res = nr / nd;
        let lfr = lf(lc.log, out.res, 1e-4);
        let mut ar = vec![0.0f32; n];
        lv.apply(&r, &mut ar);
        // d|A q - D| / dq = -A (D - A q) / |.|
        let s = -(lc.w_res as f64) * lfr / (nr * nd);
        for i in 0..n {
            gq[i] += (ar[i] as f64 * s) as f32;
        }
    }
    // residual after the polish
    if lc.w_pol > 0.0 && lc.polish_sweeps > 0 {
        let mut q1 = qh.clone();
        lv.rbgs(&mut q1, &cn.d, lc.polish_sweeps);
        lv.residual(&q1, &cn.d, &mut r);
        let nr = (r.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() + 1e-20).sqrt();
        out.pol = nr / nd;
        let lfp = lf(lc.log, out.pol, 1e-4);
        let mut g = vec![0.0f32; n];
        lv.apply(&r, &mut g);
        let s = -(lc.w_pol as f64) * lfp / (nr * nd);
        for v in g.iter_mut() {
            *v = (*v as f64 * s) as f32;
        }
        for _ in 0..lc.polish_sweeps {
            lv.rbgs_color_adjoint(&mut g, 1);
            lv.rbgs_color_adjoint(&mut g, 0);
        }
        for i in 0..n {
            gq[i] += g[i];
        }
    }
    let tv = |x: f64, eps: f64| if lc.log { (x + eps).ln() } else { x };
    out.total = lc.w_sup as f64 * tv(out.sup, 1e-3)
        + lc.w_res as f64 * tv(out.res, 1e-4)
        + lc.w_pol as f64 * tv(out.pol, 1e-4);
    net.backward(&cache, &mask, &gq, grad);
    out
}

// ------------------------------------------------------------------ evaluation

pub struct Row {
    pub name: String,
    pub res_mean: f64,
    pub res_median: f64,
    pub err_mean: f64,
    pub err_median: f64,
    /// max|div after| / max|D| over fluid cells (= max|D - A q| / max|D|).
    pub div_mean: f64,
    pub div_median: f64,
}

pub struct EvalReport {
    pub rows: Vec<Row>,
    pub cases: usize,
    /// Fraction of cases where net + 2 RBGS has a smaller residual than plain 16 RBGS from the warm start.
    pub win_net2_vs_rbgs16: f64,
    pub win_net2_vs_rbgs8: f64,
    pub win_net2_vs_vcycle: f64,
}

fn median(v: &mut Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if v.is_empty() {
        0.0
    } else {
        v[v.len() / 2]
    }
}

/// Methods in table order. Baselines start from the same warm start `q_prev` the net sees.
pub const METHODS: [&str; 21] = [
    "zero guess (q=0)",
    "warm start q_prev",
    "net only",
    "net + 1 RBGS",
    "net + 2 RBGS",
    "net + 4 RBGS",
    "Jacobi x2",
    "Jacobi x4",
    "Jacobi x8",
    "Jacobi x16",
    "RBGS x1",
    "RBGS x2",
    "RBGS x4",
    "RBGS x8",
    "RBGS x16",
    "RBGS x32",
    "MG-PCG x1 (1 V-cycle, 2+2 Jacobi)",
    "MG-PCG x2",
    "MG-PCG x4",
    "V(2,2) x1 (stationary)",
    "V(2,2) x2 (stationary)",
];

pub fn evaluate(net: &Net, cases: &[Case]) -> EvalReport {
    let per: Vec<Vec<(f64, f64, f64)>> = cases
        .par_iter()
        .map(|c| {
            let (cn, _) = normalize_mode(c, net.cfg.delta);
            let n = cn.n();
            let op = Operator::new(&cn, true);
            let lv = op.fine();
            let nd = l2(&cn.d).max(1e-30);
            let qref = if cn.has_ref() {
                Some(cn.q_ref.clone())
            } else {
                None
            };
            let nref = qref.as_ref().map(|q| l2(q)).unwrap_or(1.0).max(1e-30);
            let dmax = cn.d.iter().fold(0.0f32, |a, &b| a.max(b.abs())).max(1e-30) as f64;
            let m = |q: &[f32]| -> (f64, f64, f64) {
                let mut r = vec![0.0; n];
                lv.residual(q, &cn.d, &mut r);
                let res = l2(&r) / nd;
                let div = r.iter().fold(0.0f32, |a, &b| a.max(b.abs())) as f64 / dmax;
                let err = match &qref {
                    Some(qr) => {
                        let mut e: Vec<f32> = (0..n).map(|i| q[i] - qr[i]).collect();
                        op.null.project(&mut e);
                        l2(&e) / nref
                    }
                    None => f64::NAN,
                };
                (res, err, div)
            };
            let mut out = Vec::with_capacity(METHODS.len());
            let zero = vec![0.0f32; n];
            out.push(m(&zero));
            let warm = cn.q_prev.clone();
            out.push(m(&warm));
            let feats = features(&cn, net.cfg.in_ch);
            let qh = net.forward(&feats, &fluid_mask(&cn), cn.dims);
            out.push(m(&qh));
            for k in [1usize, 2, 4] {
                let mut q = qh.clone();
                lv.rbgs(&mut q, &cn.d, k);
                out.push(m(&q));
            }
            for k in [2usize, 4, 8, 16] {
                let mut q = warm.clone();
                let mut s = Vec::new();
                for _ in 0..k {
                    lv.jacobi(&mut q, &cn.d, 1.0, &mut s);
                }
                out.push(m(&q));
            }
            for k in [1usize, 2, 4, 8, 16, 32] {
                let mut q = warm.clone();
                lv.rbgs(&mut q, &cn.d, k);
                out.push(m(&q));
            }
            // multigrid-preconditioned CG from the warm start: k iterations = k V-cycles (2+2 Jacobi) + CG recurrences
            for k in [1usize, 2, 4] {
                let r = op.cg(
                    &cn.d,
                    Some(&warm),
                    0.0,
                    k,
                    crate::operator::Precond::Multigrid,
                );
                out.push(m(&r.x));
            }
            let mut q = warm.clone();
            for k in 1..=2 {
                let mut r = vec![0.0; n];
                lv.residual(&q, &cn.d, &mut r);
                let e = op.vcycle(&r, 2, 2);
                for i in 0..n {
                    q[i] += e[i];
                }
                let _ = k;
                out.push(m(&q));
            }
            out
        })
        .collect();
    let mut rows = vec![];
    for (mi, name) in METHODS.iter().enumerate() {
        let mut rs: Vec<f64> = per.iter().map(|p| p[mi].0).collect();
        let mut es: Vec<f64> = per
            .iter()
            .map(|p| p[mi].1)
            .filter(|v| v.is_finite())
            .collect();
        let rm = rs.iter().sum::<f64>() / rs.len().max(1) as f64;
        let em = es.iter().sum::<f64>() / es.len().max(1) as f64;
        let mut ds: Vec<f64> = per.iter().map(|p| p[mi].2).collect();
        let dm = ds.iter().sum::<f64>() / ds.len().max(1) as f64;
        rows.push(Row {
            name: name.to_string(),
            res_mean: rm,
            res_median: median(&mut rs),
            err_mean: em,
            err_median: median(&mut es),
            div_mean: dm,
            div_median: median(&mut ds),
        });
    }
    let win = |a: usize, b: usize| {
        per.iter().filter(|p| p[a].0 < p[b].0).count() as f64 / per.len().max(1) as f64
    };
    EvalReport {
        rows,
        cases: cases.len(),
        win_net2_vs_rbgs16: win(4, 14),
        win_net2_vs_rbgs8: win(4, 13),
        win_net2_vs_vcycle: win(4, 16),
    }
}

impl EvalReport {
    pub fn markdown(&self, title: &str) -> String {
        let mut s = format!(
            "**{title}** ({} cases; residual = |A q - D|/|D|, q error = |q - q_cg|/|q_cg|)\n\n",
            self.cases
        );
        s += "| method | residual mean | residual median | q error mean | q error median | max div/max D mean | median |\n|---|---|---|---|---|---|---|\n";
        for r in &self.rows {
            s += &format!(
                "| {} | {:.3e} | {:.3e} | {:.3e} | {:.3e} | {:.3e} | {:.3e} |\n",
                r.name,
                r.res_mean,
                r.res_median,
                r.err_mean,
                r.err_median,
                r.div_mean,
                r.div_median
            );
        }
        s += &format!(
            "\nnet+2 RBGS has a smaller residual than: RBGS x16 in {:.0}% of cases, RBGS x8 in {:.0}%, MG-PCG x1 in {:.0}%.\n",
            100.0 * self.win_net2_vs_rbgs16,
            100.0 * self.win_net2_vs_rbgs8,
            100.0 * self.win_net2_vs_vcycle
        );
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::{generate, GenConfig};
    use crate::net::NetConfig;

    #[test]
    fn loss_gradient_matches_finite_difference() {
        let cfg = NetConfig::basic(vec![2, 3, 4, 4], vec![1; 4], vec![1; 4], 10);
        grad_check(cfg, LossCfg::default());
    }

    #[test]
    fn loss_gradient_delta_downconv_k1_log() {
        // the real-state configuration: residual channel, delta output, 2x2x2 down convs, 1x1 at level 0, log loss
        let mut cfg = NetConfig::basic(vec![2, 3, 4, 4], vec![1; 4], vec![1; 4], 11);
        cfg.delta = true;
        cfg.down_conv = true;
        cfg.ks = vec![1, 3, 3, 3];
        grad_check(
            cfg,
            LossCfg {
                log: true,
                polish_sweeps: 1,
                ..LossCfg::default()
            },
        );
    }

    fn grad_check(cfg: NetConfig, lc: LossCfg) {
        let mut net = Net::new(cfg, 3);
        let mut rng = crate::rng::Rng::new(11);
        for v in net.theta.iter_mut() {
            *v = if *v == 0.0 {
                rng.normal() * 0.5
            } else {
                *v * 0.3
            };
        }
        for l in net.layers.clone().iter() {
            for b in &mut net.theta[l.b_off..l.b_off + l.cout] {
                *b = 0.3 + 0.5 * rng.f32();
            }
        }
        let g = generate(4, &GenConfig::train([8, 8, 8]));
        let mut grad = vec![0.0f32; net.theta.len()];
        let l0 = loss_and_grad(&net, &g.case, &lc, &mut grad);

        let gmax = grad.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        let (mut worst, mut checked, mut rels) = (0.0f64, 0, Vec::new());
        for i in (0..net.theta.len()).step_by(9) {
            let h = 4e-3;
            let mut a = net.clone();
            a.theta[i] += h;
            let mut b = net.clone();
            b.theta[i] -= h;
            let mut dummy = vec![0.0f32; net.theta.len()];
            let fa = loss_and_grad(&a, &g.case, &lc, &mut dummy).total;
            let fb = loss_and_grad(&b, &g.case, &lc, &mut dummy).total;
            let fd = (fa - fb) / (2.0 * h as f64);
            let an = grad[i] as f64;
            let rel = (fd - an).abs() / fd.abs().max(an.abs()).max(1e-2 * gmax as f64);
            worst = worst.max(rel);
            rels.push(rel);
            checked += 1;
        }
        eprintln!("loss gradient check: {checked} params, worst rel err {worst:.3e}, loss {l0:?}");
        rels.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let (med, p90) = (rels[rels.len() / 2], rels[rels.len() * 9 / 10]);
        eprintln!("median {med:.2e} p90 {p90:.2e}");
        assert!(med < 3e-3 && p90 < 2e-2, "median {med} p90 {p90}");
    }

    #[test]
    fn evaluate_runs_and_baselines_order() {
        let net = Net::new(NetConfig::default_cfg(), 1);
        let cases: Vec<Case> = (0..6)
            .map(|s| generate(500 + s, &GenConfig::train([16, 16, 16])).case)
            .collect();
        let rep = evaluate(&net, &cases);
        eprintln!("{}", rep.markdown("untrained net, 16^3"));
        let get = |n: &str| rep.rows.iter().find(|r| r.name == n).unwrap().res_mean;
        // zero guess has residual exactly 1 (all-zero net output too)
        assert!((get("zero guess (q=0)") - 1.0).abs() < 1e-5);
        assert!((get("net only") - 1.0).abs() < 1e-5);
        // more sweeps -> smaller residual
        assert!(get("RBGS x16") < get("RBGS x4") && get("RBGS x4") < get("RBGS x1"));
        assert!(get("Jacobi x16") < get("Jacobi x2"));
        assert!(get("RBGS x8") < get("Jacobi x8"));
        assert!(get("MG-PCG x4") < get("MG-PCG x1 (1 V-cycle, 2+2 Jacobi)"));
    }
}
