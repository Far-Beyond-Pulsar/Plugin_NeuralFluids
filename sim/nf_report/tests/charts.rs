use image::GenericImageView;
use nf_report::*;

fn demo() -> Dataset {
    // through CSV text, as the charts binary does
    Dataset::parse_csv(&demo::demo_dataset().to_csv()).unwrap()
}

#[test]
fn every_recipe_is_wellformed_svg_and_png_has_right_size() {
    let ds = demo();
    for th in [Theme::light(), Theme::dark()] {
        let mut drawn = 0;
        for (name, r) in recipes::RECIPES {
            // recipes of the final measurement pass need data the synthetic demo set does not carry
            let Some(svg) = r(&ds, &th) else { continue };
            drawn += 1;
            let tree = render::parse_svg(&svg).unwrap_or_else(|e| panic!("{name}: {e}"));
            let (w, h) = (tree.size().width(), tree.size().height());
            let png = svg_to_png(&svg, 2.0).unwrap();
            let img = image::load_from_memory(&png).unwrap();
            assert_eq!(img.dimensions(), ((w * 2.0).round() as u32, (h * 2.0).round() as u32), "{name}");
            // not blank: more than one colour
            let first = img.get_pixel(0, 0);
            assert!(img.pixels().any(|(_, _, p)| p != first), "{name} is blank");
        }
        assert!(drawn >= 10, "only {drawn} recipes drew on the demo data");
    }
}

#[test]
fn output_is_deterministic() {
    let ds = demo();
    let th = Theme::light();
    for (name, r) in recipes::RECIPES {
        let (Some(a), Some(b)) = (r(&ds, &th), r(&ds, &th)) else { continue };
        assert_eq!(a, b, "{name} svg");
        assert_eq!(svg_to_png(&a, 2.0).unwrap(), svg_to_png(&b, 2.0).unwrap(), "{name} png");
    }
}

#[test]
fn fonts_render_text() {
    assert!(!render::font_db().is_empty(), "no system fonts: text would not render");
    let mut s = svg::Svg::new(200.0, 60.0, "#ffffff");
    s.text(10.0, 40.0, "Hello 1,000 fps", &svg::TextStyle::new(24.0, "#000000"));
    let img = svg_to_rgba(&s.finish(), 1.0).unwrap();
    let dark = img.pixels().filter(|p| p.0[0] < 100).count();
    assert!(dark > 150, "text drew only {dark} dark pixels");
}

#[test]
fn missing_bench_gives_none() {
    let empty = Dataset::default();
    for (_, r) in recipes::RECIPES {
        assert!(r(&empty, &Theme::light()).is_none());
    }
}

#[test]
fn charts_survive_degenerate_data() {
    let th = Theme::light();
    // single point, non-positive values on log axes, empty series
    let c = LineChart { log_x: true, log_y: true, series: vec![Series { name: "a".into(), points: vec![(1.0, 1.0), (0.0, -1.0)], ..Default::default() }, Series::default()], ..Default::default() };
    render::parse_svg(&c.to_svg(&th)).unwrap();
    render::parse_svg(&LineChart::default().to_svg(&th)).unwrap();
    render::parse_svg(&BarChart::default().to_svg(&th)).unwrap();
    render::parse_svg(&Heatmap::default().to_svg(&th)).unwrap();
    render::parse_svg(&ParetoScatter::default().to_svg(&th)).unwrap();
}

#[test]
fn contact_sheet_and_gif() {
    let th = Theme::light();
    let mk = |c: u8| image::RgbaImage::from_pixel(160, 90, image::Rgba([c, 80, 200 - c, 255]));
    let mut sheet = ContactSheet::new("Frames", 2, 200);
    for i in 0..3 {
        sheet.push(mk(i * 60), &format!("frame {i}"));
    }
    let img = sheet.render(&th).unwrap();
    assert_eq!(img.width(), 24 * 2 + 2 * 200 + 14);
    assert_eq!(sheet.render(&th).unwrap().as_raw(), img.as_raw());

    let frames: Vec<_> = (0..4).map(|i| mk(i * 50)).collect();
    let gif = gif_from_frames(&frames, &GifOptions::default()).unwrap();
    assert_eq!(&gif[..6], b"GIF89a");
    let dec = image::codecs::gif::GifDecoder::new(std::io::Cursor::new(gif)).unwrap();
    use image::AnimationDecoder;
    assert_eq!(dec.into_frames().count(), 4);
    assert!(gif_from_frames(&[], &GifOptions::default()).is_err());
}
