//! Every kernel and variant, assembled as `Pipes::build` assembles it, parses and validates (no device needed).
use nf_solver::kernels::{splice, Pipes};

fn validate(name: &str, src: &str) {
    let module = naga::front::wgsl::parse_str(src)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{name}: {e:?}"));
}

#[test]
fn every_kernel_validates() {
    let kernels = Pipes::sources();
    assert!(!kernels.is_empty());
    for k in kernels {
        validate(k.name, &k.src);
    }
}

/// `// NAME` markers are spliced on any line ending; the CRLF checkout that left kernels without their code.
#[test]
fn a_marker_is_spliced_on_any_line_ending() {
    for ending in ["\n", "\r\n"] {
        let src = format!("a{ending}// HERE{ending}b{ending}");
        assert_eq!(splice(&src, "// HERE", "x"), "a\nx\nb\n");
    }
}

#[test]
#[should_panic(expected = "no `// HERE` line")]
fn a_missing_marker_is_not_silently_skipped() {
    splice("a\nb\n", "// HERE", "x");
}
