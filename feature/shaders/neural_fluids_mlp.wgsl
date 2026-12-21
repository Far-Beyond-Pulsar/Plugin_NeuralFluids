// The frozen multiple-scattering network, 12 -> 16 -> 16 -> 2, LeakyReLU(0.01),
// softplus outputs clamped to [0, 64]. Mirrors `weights::MlpWeights::eval_cpu`;
// the parity test runs both. Needs `mlp: MlpWeights` bound by the including shader.

struct MlpWeights {
    w1: array<vec4<f32>, 48>,
    b1: array<vec4<f32>, 4>,
    w2: array<vec4<f32>, 64>,
    b2: array<vec4<f32>, 4>,
    w3: array<vec4<f32>, 8>,
    b3: vec4<f32>,
}

fn mlp_softplus(v: f32) -> f32 {
    let av = min(abs(v), 60.0);
    return select(0.0, v, v > 0.0) + log(1.0 + exp(-av));
}

fn mlp_nonneg(v: f32) -> f32 {
    return select(0.0, min(v, 64.0), v > 0.0);
}

fn lrelu(v: f32) -> f32 {
    return select(v * 0.01, v, v >= 0.0);
}

fn mlp_eval(feat: array<f32, 12>) -> vec2<f32> {
    let x0 = vec4<f32>(feat[0], feat[1], feat[2], feat[3]);
    let x1 = vec4<f32>(feat[4], feat[5], feat[6], feat[7]);
    let x2 = vec4<f32>(feat[8], feat[9], feat[10], feat[11]);

    let h0_0 = lrelu(mlp.b1[0].x + dot(mlp.w1[0], x0) + dot(mlp.w1[1], x1) + dot(mlp.w1[2], x2));
    let h0_1 = lrelu(mlp.b1[0].y + dot(mlp.w1[3], x0) + dot(mlp.w1[4], x1) + dot(mlp.w1[5], x2));
    let h0_2 = lrelu(mlp.b1[0].z + dot(mlp.w1[6], x0) + dot(mlp.w1[7], x1) + dot(mlp.w1[8], x2));
    let h0_3 = lrelu(mlp.b1[0].w + dot(mlp.w1[9], x0) + dot(mlp.w1[10], x1) + dot(mlp.w1[11], x2));
    let h0_4 = lrelu(mlp.b1[1].x + dot(mlp.w1[12], x0) + dot(mlp.w1[13], x1) + dot(mlp.w1[14], x2));
    let h0_5 = lrelu(mlp.b1[1].y + dot(mlp.w1[15], x0) + dot(mlp.w1[16], x1) + dot(mlp.w1[17], x2));
    let h0_6 = lrelu(mlp.b1[1].z + dot(mlp.w1[18], x0) + dot(mlp.w1[19], x1) + dot(mlp.w1[20], x2));
    let h0_7 = lrelu(mlp.b1[1].w + dot(mlp.w1[21], x0) + dot(mlp.w1[22], x1) + dot(mlp.w1[23], x2));
    let h0_8 = lrelu(mlp.b1[2].x + dot(mlp.w1[24], x0) + dot(mlp.w1[25], x1) + dot(mlp.w1[26], x2));
    let h0_9 = lrelu(mlp.b1[2].y + dot(mlp.w1[27], x0) + dot(mlp.w1[28], x1) + dot(mlp.w1[29], x2));
    let h0_10 = lrelu(mlp.b1[2].z + dot(mlp.w1[30], x0) + dot(mlp.w1[31], x1) + dot(mlp.w1[32], x2));
    let h0_11 = lrelu(mlp.b1[2].w + dot(mlp.w1[33], x0) + dot(mlp.w1[34], x1) + dot(mlp.w1[35], x2));
    let h0_12 = lrelu(mlp.b1[3].x + dot(mlp.w1[36], x0) + dot(mlp.w1[37], x1) + dot(mlp.w1[38], x2));
    let h0_13 = lrelu(mlp.b1[3].y + dot(mlp.w1[39], x0) + dot(mlp.w1[40], x1) + dot(mlp.w1[41], x2));
    let h0_14 = lrelu(mlp.b1[3].z + dot(mlp.w1[42], x0) + dot(mlp.w1[43], x1) + dot(mlp.w1[44], x2));
    let h0_15 = lrelu(mlp.b1[3].w + dot(mlp.w1[45], x0) + dot(mlp.w1[46], x1) + dot(mlp.w1[47], x2));

    let y0 = vec4<f32>(h0_0, h0_1, h0_2, h0_3);
    let y1 = vec4<f32>(h0_4, h0_5, h0_6, h0_7);
    let y2 = vec4<f32>(h0_8, h0_9, h0_10, h0_11);
    let y3 = vec4<f32>(h0_12, h0_13, h0_14, h0_15);

    let h1_0 = lrelu(mlp.b2[0].x + dot(mlp.w2[0], y0) + dot(mlp.w2[1], y1) + dot(mlp.w2[2], y2) + dot(mlp.w2[3], y3));
    let h1_1 = lrelu(mlp.b2[0].y + dot(mlp.w2[4], y0) + dot(mlp.w2[5], y1) + dot(mlp.w2[6], y2) + dot(mlp.w2[7], y3));
    let h1_2 = lrelu(mlp.b2[0].z + dot(mlp.w2[8], y0) + dot(mlp.w2[9], y1) + dot(mlp.w2[10], y2) + dot(mlp.w2[11], y3));
    let h1_3 = lrelu(mlp.b2[0].w + dot(mlp.w2[12], y0) + dot(mlp.w2[13], y1) + dot(mlp.w2[14], y2) + dot(mlp.w2[15], y3));
    let h1_4 = lrelu(mlp.b2[1].x + dot(mlp.w2[16], y0) + dot(mlp.w2[17], y1) + dot(mlp.w2[18], y2) + dot(mlp.w2[19], y3));
    let h1_5 = lrelu(mlp.b2[1].y + dot(mlp.w2[20], y0) + dot(mlp.w2[21], y1) + dot(mlp.w2[22], y2) + dot(mlp.w2[23], y3));
    let h1_6 = lrelu(mlp.b2[1].z + dot(mlp.w2[24], y0) + dot(mlp.w2[25], y1) + dot(mlp.w2[26], y2) + dot(mlp.w2[27], y3));
    let h1_7 = lrelu(mlp.b2[1].w + dot(mlp.w2[28], y0) + dot(mlp.w2[29], y1) + dot(mlp.w2[30], y2) + dot(mlp.w2[31], y3));
    let h1_8 = lrelu(mlp.b2[2].x + dot(mlp.w2[32], y0) + dot(mlp.w2[33], y1) + dot(mlp.w2[34], y2) + dot(mlp.w2[35], y3));
    let h1_9 = lrelu(mlp.b2[2].y + dot(mlp.w2[36], y0) + dot(mlp.w2[37], y1) + dot(mlp.w2[38], y2) + dot(mlp.w2[39], y3));
    let h1_10 = lrelu(mlp.b2[2].z + dot(mlp.w2[40], y0) + dot(mlp.w2[41], y1) + dot(mlp.w2[42], y2) + dot(mlp.w2[43], y3));
    let h1_11 = lrelu(mlp.b2[2].w + dot(mlp.w2[44], y0) + dot(mlp.w2[45], y1) + dot(mlp.w2[46], y2) + dot(mlp.w2[47], y3));
    let h1_12 = lrelu(mlp.b2[3].x + dot(mlp.w2[48], y0) + dot(mlp.w2[49], y1) + dot(mlp.w2[50], y2) + dot(mlp.w2[51], y3));
    let h1_13 = lrelu(mlp.b2[3].y + dot(mlp.w2[52], y0) + dot(mlp.w2[53], y1) + dot(mlp.w2[54], y2) + dot(mlp.w2[55], y3));
    let h1_14 = lrelu(mlp.b2[3].z + dot(mlp.w2[56], y0) + dot(mlp.w2[57], y1) + dot(mlp.w2[58], y2) + dot(mlp.w2[59], y3));
    let h1_15 = lrelu(mlp.b2[3].w + dot(mlp.w2[60], y0) + dot(mlp.w2[61], y1) + dot(mlp.w2[62], y2) + dot(mlp.w2[63], y3));

    let z0 = vec4<f32>(h1_0, h1_1, h1_2, h1_3);
    let z1 = vec4<f32>(h1_4, h1_5, h1_6, h1_7);
    let z2 = vec4<f32>(h1_8, h1_9, h1_10, h1_11);
    let z3 = vec4<f32>(h1_12, h1_13, h1_14, h1_15);

    let o0 = mlp.b3.x + dot(mlp.w3[0], z0) + dot(mlp.w3[1], z1) + dot(mlp.w3[2], z2) + dot(mlp.w3[3], z3);
    let o1 = mlp.b3.y + dot(mlp.w3[4], z0) + dot(mlp.w3[5], z1) + dot(mlp.w3[6], z2) + dot(mlp.w3[7], z3);
    return vec2<f32>(mlp_nonneg(mlp_softplus(o0)), mlp_nonneg(mlp_softplus(o1)));
}
