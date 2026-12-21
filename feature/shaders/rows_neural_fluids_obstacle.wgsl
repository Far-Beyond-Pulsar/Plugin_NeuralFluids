// Neural fluids obstacle rows' placement (`helio_scene_join::Placement`): a
// collider's source row (helio_neural_fog_api's layout) placed at its owner's
// transform into the rows the simulation reads.

// The whole row is written here: words 0..11 are three rows of the 3x4 affine
// matrix taking a point of the frame into the shape's local space (its origin
// at the shape's centre, in the owner's unscaled units), then the source's
// kind, dimensions and push. The same convention as the volume placement:
// row `i` is the rotation's column `i` over the owner's scale on that axis.
fn placement_write_row(row: u32, slot: u32, output: u32) -> bool {
    let t = transforms[owners[row].owner_index];
    let r = object_rotation(t);
    let s = max(abs(object_scale(t)), vec3<f32>(1e-6));
    let centre = placed_position(t);
    let source = source_base(row);
    // The shape's centre offset from the owner's origin, in the owner's space.
    let offset = vec3<f32>(
        bitcast<f32>(sources[source + 4u]),
        bitcast<f32>(sources[source + 5u]),
        bitcast<f32>(sources[source + 6u]),
    );
    for (var i = 0u; i < 3u; i++) {
        let axis = r[i] / s;
        rows_out[output + i * 4u] = bitcast<u32>(axis.x);
        rows_out[output + i * 4u + 1u] = bitcast<u32>(axis.y);
        rows_out[output + i * 4u + 2u] = bitcast<u32>(axis.z);
        rows_out[output + i * 4u + 3u] = bitcast<u32>(-(dot(axis, centre) + offset[i]));
    }
    // The shape kind and its dimensions (source words 3 and 8..10): a box's
    // half extents; a round shape's radius and length, then the axis it runs
    // along (source word 11: 0 X, 1 Y, 2 Z) in the row's third dimension.
    let kind = sources[source + 3u];
    rows_out[output + 12u] = kind;
    rows_out[output + 13u] = sources[source + 8u];
    rows_out[output + 14u] = sources[source + 9u];
    rows_out[output + 15u] = select(sources[source + 11u], sources[source + 10u], kind == 0u);
    // The push's softness and strength (source words 0 and 1).
    rows_out[output + 16u] = sources[source];
    rows_out[output + 17u] = sources[source + 1u];
    rows_out[output + 18u] = 0u;
    rows_out[output + 19u] = 0u;
    return true;
}