//! `cargo run -p nf_report --release --example sheet -- out.png "Title" columns frame1.png frame2.png ...`
use nf_report::{ContactSheet, Theme};
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut s = ContactSheet::new(&a[1], a[2].parse().unwrap(), 480);
    for f in &a[3..] {
        s.push_file(std::path::Path::new(f)).unwrap();
    }
    s.render(&Theme::light()).unwrap().save(&a[0]).unwrap();
}
