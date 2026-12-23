//! Neural fluids as a feature: one node at the frame's media slot, after the
//! froxel volumetrics' composite and before the ray-lit medium, present only
//! while the setting is on.

use helio_feature_api::{pass_node, Feature, FeatureRegistrar};
use helio_frame_api::history::{self, Need};
use helio_frame_api::{color, FrameNode, Slot};

use crate::{NeuralFluidsPass, NeuralFluidsSettings, NEURAL_FLUIDS_HDR};

pub struct NeuralFluidsFeature;

/// Where in the media slot neural fluids sits (froxel volumetrics 10, ray-lit medium 20).
pub const NEURAL_FLUIDS_ORDER: i32 = 15;

impl Feature for NeuralFluidsFeature {
    fn id(&self) -> &'static str {
        "helio.neural_fluids"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.swappable::<NeuralFluidsPass>();
        registrar.consumes(helio_light_api::SCENE_LIGHTS);
        registrar.consumes(crate::NEURAL_FLUIDS_VOLUME_ROWS);
        registrar.consumes(crate::NEURAL_FLUIDS_OBSTACLE_ROWS);
        registrar.node(
            pass_node(
                "neural_fluids",
                "Fluids: Neural Fluids",
                "Passes: Post",
                "Fluid volumes whose multiple scattering comes from a small network.",
                |build| {
                    let settings = build
                        .env
                        .setting::<NeuralFluidsSettings>()
                        .copied()
                        .unwrap_or_default();
                    if !settings.enabled {
                        return Ok(());
                    }
                    let has_reprojection = history::request(build, Need::Reprojection)?;
                    let input = color::current(build.env);
                    let alias = color::alias(build.env);
                    let format = build.env.scene_format();
                    let traced = helio_light_api::shadows_traced(build.env);
                    let (device, queue) = (build.env.device, build.env.queue);
                    let pass = if traced {
                        NeuralFluidsPass::traced(device, queue, format, settings, has_reprojection)
                    } else {
                        NeuralFluidsPass::new(device, format, settings, has_reprojection)
                    }
                    .with_color_input(input, alias);
                    build.graph.add_pass(Box::new(pass));
                    color::advance_aliasing(build.env, NEURAL_FLUIDS_HDR, input);
                    Ok(())
                },
            )
            .in_slot(Slot::Media, NEURAL_FLUIDS_ORDER),
        );
    }
}
