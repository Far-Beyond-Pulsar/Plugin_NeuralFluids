//! Levels saved with neural fog, the plugin this one took over: its volumes
//! become fluid volumes on load (`pulsar_class::records`).
//!
//! The two classes share every setting and its default. Only the simulated fog
//! has no exact counterpart: it drifted through its box on a wind of the
//! project's settings and never ran out. It becomes a gas as heavy as the air
//! that enters at the box's -X side and drifts along X, as that wind did by
//! default.

use serde_json::{Value, json};

const FOG: &str = "NeuralFogVolumeComponent";
const FLUID: &str = "FluidVolumeComponent";

/// What [`fog_to_fluid`] did, for reports.
pub const FOG_TO_FLUID: &str = "turned neural fog volumes into fluid volumes";

/// Turns every neural fog volume of `entries` into a fluid volume. Returns
/// whether there was one.
pub fn fog_to_fluid(entries: &mut Vec<Value>) -> bool {
    let mut changed = false;
    for entry in entries {
        if entry.get("class_name").and_then(Value::as_str) != Some(FOG) {
            continue;
        }
        changed = true;
        entry["class_name"] = FLUID.into();
        let Some(data) = entry.get_mut("data").and_then(Value::as_object_mut) else {
            continue;
        };
        if data.get("density_source").and_then(Value::as_str) != Some("Simulated") {
            continue;
        }
        let size = |axis: usize| {
            let size = data.get("size").and_then(|size| size.get(axis));
            size.and_then(Value::as_f64)
                .unwrap_or([10.0, 6.0, 10.0][axis])
        };
        let radius = (0.5 * size(1).min(size(2))).clamp(0.01, 20.0);
        let drift = json!({
            "gas_density": 1.0,
            "dissipation": 0.05,
            "initial_fill": 1.0,
            "open_top": true,
            "emitter_enabled": true,
            "emitter_position": [-0.8, 0.0, 0.0],
            "emitter_radius": radius,
            "emitter_velocity": [1.0, 0.0, 0.0],
        });
        data.extend(drift.as_object().expect("an object").clone());
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DensityPreset, DensitySource, FluidVolumeComponent};

    fn volume(data: Value) -> FluidVolumeComponent {
        let mut entries = vec![json!({ "class_name": FOG, "enabled": true, "data": data })];
        assert!(fog_to_fluid(&mut entries));
        assert!(!fog_to_fluid(&mut entries), "once is enough");
        assert_eq!(entries[0]["class_name"], FLUID);
        assert_eq!(entries[0]["enabled"], true);
        serde_json::from_value(entries[0]["data"].clone()).unwrap()
    }

    #[test]
    fn a_fog_volume_keeps_its_settings() {
        let fluid = volume(json!({
            "density": 1.5, "albedo": [0.1, 0.2, 0.3], "preset": "Smoke", "seed": 7,
            "size": [4.0, 5.0, 6.0], "edge_fade": 0.25,
        }));
        assert_eq!(fluid.density, 1.5);
        assert_eq!(fluid.albedo, [0.1, 0.2, 0.3]);
        assert_eq!((fluid.preset, fluid.seed), (DensityPreset::Smoke, 7));
        assert_eq!((fluid.size, fluid.edge_fade), ([4.0, 5.0, 6.0], 0.25));
        assert_eq!(fluid.density_source, DensitySource::Preset);
    }

    #[test]
    fn simulated_fog_keeps_drifting() {
        let fluid = volume(json!({ "density_source": "Simulated", "size": [8.0, 3.0, 4.0] }));
        assert_eq!(fluid.density_source, DensitySource::Simulated);
        assert_eq!(fluid.gas_density, 1.0, "it neither rises nor sinks");
        assert_eq!(fluid.emitter_radius, 1.5);
        assert!(fluid.emitter_enabled && fluid.emitter_velocity[0] > 0.0);
    }

    #[test]
    fn other_components_stay() {
        let mut entries = vec![json!({ "class_name": "LightComponent", "data": {} })];
        let before = entries.clone();
        assert!(!fog_to_fluid(&mut entries));
        assert_eq!(entries, before);
    }
}
