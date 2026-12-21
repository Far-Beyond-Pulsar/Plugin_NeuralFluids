// Neural fluids volume rows' placement (`helio_scene_join::Placement`): the frame's
// space into the owner-placed box, and the half extents in metres.

// A volume needs a size on every axis: a flat box holds no medium.
fn placement_placed(row: u32) -> bool {
    return !any(source_size(row) == vec3<f32>(0.0));
}

// The source starts with the local size `vec4`, which the output row does not carry.
fn placement_source_header() -> u32 {
    return 4u;
}

// Words 0..11: three rows of the 3x4 affine matrix taking a point of the frame
// into the box's [-1, 1]^3; words 24..26: the half extents (the rest of the row
// is the source's).
fn placement_write(row: u32, output: u32) {
    let t = transforms[owners[row].owner_index];
    let r = object_rotation(t);
    let half = max(source_size(row) * abs(object_scale(t)) * 0.5, vec3<f32>(1e-4));
    let centre = placed_position(t);
    for (var i = 0u; i < 3u; i++) {
        let axis = r[i] / half[i];
        rows_out[output + i * 4u] = bitcast<u32>(axis.x);
        rows_out[output + i * 4u + 1u] = bitcast<u32>(axis.y);
        rows_out[output + i * 4u + 2u] = bitcast<u32>(axis.z);
        rows_out[output + i * 4u + 3u] = bitcast<u32>(-dot(axis, centre));
        rows_out[output + 24u + i] = bitcast<u32>(half[i]);
    }
}
