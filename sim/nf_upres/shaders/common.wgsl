struct P {
    cx: u32, cy: u32, cz: u32, r: u32,
    cin: u32, cout: u32, w_off: u32, b_off: u32,
    act: u32, flags: u32, fa: f32, fb: f32,
}
@group(0) @binding(0) var<storage, read> p: P;
