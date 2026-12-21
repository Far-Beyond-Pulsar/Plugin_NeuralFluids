//! `charts [--in <dir|csv>] [--out <dir>] [--theme light|dark|both] [--scale 2] [--only name,name]`
//! Reads long-format CSVs (default `sim/out/bench`), writes `<recipe>.png|svg` (and `_dark`).
use nf_report::{recipes::RECIPES, render, Dataset, Theme};
use std::path::PathBuf;

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    let (mut input, mut out) = (root.join("out/bench"), root.join("out/charts"));
    let (mut theme, mut scale, mut only) = ("both".to_string(), 2.0f32, None::<Vec<String>>);
    let mut a = std::env::args().skip(1);
    while let Some(k) = a.next() {
        let mut v = || a.next().unwrap_or_else(|| panic!("{k} needs a value"));
        match k.as_str() {
            "--in" => input = PathBuf::from(v()),
            "--out" => out = PathBuf::from(v()),
            "--theme" => theme = v(),
            "--scale" => scale = v().parse().expect("scale"),
            "--only" => only = Some(v().split(',').map(String::from).collect()),
            _ => {
                eprintln!("unknown argument {k}");
                std::process::exit(2);
            }
        }
    }
    let ds = match Dataset::read_path(&input) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("cannot read {}: {e}", input.display());
            std::process::exit(1);
        }
    };
    std::fs::create_dir_all(&out).unwrap();
    let themes: Vec<(Theme, &str)> = match theme.as_str() {
        "light" => vec![(Theme::light(), "")],
        "dark" => vec![(Theme::dark(), "_dark")],
        _ => vec![(Theme::light(), ""), (Theme::dark(), "_dark")],
    };
    let mut made = 0;
    for (name, recipe) in RECIPES {
        if only.as_ref().map_or(false, |o| !o.iter().any(|x| x == name)) {
            continue;
        }
        for (th, suffix) in &themes {
            match recipe(&ds, th) {
                None => {
                    eprintln!("skip {name}: no data");
                    break;
                }
                Some(svg) => {
                    std::fs::write(out.join(format!("{name}{suffix}.svg")), &svg).unwrap();
                    match render::svg_to_png(&svg, scale) {
                        Ok(png) => std::fs::write(out.join(format!("{name}{suffix}.png")), png).unwrap(),
                        Err(e) => eprintln!("{name}{suffix}: png failed: {e}"),
                    }
                    made += 1;
                }
            }
        }
    }
    println!("wrote {made} charts to {}", out.display());
}
