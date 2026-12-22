//! Every kernel and variant, assembled as `Pipes::build` assembles it, parses and validates (no device needed).
use nf_liquid::kernels::Pipes;

fn validate(name: &str, src: &str) {
    let module = naga::front::wgsl::parse_str(src)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::default(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{name}: {e:?}"));
}

#[test]
fn every_kernel_validates() {
    let kernels = Pipes::sources();
    assert!(!kernels.is_empty());
    for (name, _, src) in kernels {
        validate(&name, &src);
    }
}
