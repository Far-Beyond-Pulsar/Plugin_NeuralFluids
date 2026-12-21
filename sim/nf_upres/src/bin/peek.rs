//! Contact sheet of the last frame of some scenes (max projection along z, grey; solids in red): `peek out.png file...`
use nf_upres::data::*;
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let out = &a[0];
    let files = &a[1..];
    let n = 128;
    let cols = 6.min(files.len());
    let rows = (files.len() + cols - 1) / cols;
    let mut img = image::RgbImage::new((cols * n) as u32, (rows * n) as u32);
    for (k, f) in files.iter().enumerate() {
        let s = SceneData::read(std::path::Path::new(f)).unwrap();
        let fr = s.frames.last().unwrap();
        let d = dequant_dens(&fr.dens);
        let (ox, oy) = ((k % cols) * n, (k / cols) * n);
        for y in 0..n {
            for x in 0..n {
                let mut m = 0.0f32;
                let mut sol = false;
                for z in 0..n {
                    m = m.max(d[x + n * (y + n * z)]);
                    sol |= s.solid[x + n * (y + n * z)] != 0;
                }
                let g = (m * 255.0) as u8;
                let px = if sol && g < 30 { image::Rgb([140, 40, 40]) } else { image::Rgb([g, g, g]) };
                img.put_pixel((ox + x) as u32, (oy + n - 1 - y) as u32, px);
            }
        }
    }
    img.save(out).unwrap();
}
