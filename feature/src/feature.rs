//! Neural fluids as a feature, present only while the setting is on: its
//! density and the shadow it casts early in the frame, and the volumes at the
//! frame's media slot. Their picture is a layer of the frame's media
//! (`helio_frame_api::media`).

use std::sync::Arc;

use helio_feature_api::{pass_node, BuildEnv, Feature, FeatureRegistrar};
use helio_frame_api::history::{self, Need};
use helio_frame_api::lighting::sun_transmittance::{self, LOW_MEDIA_ORDER};
use helio_frame_api::rays::stream::RegisterRayTracer;
use helio_frame_api::{air_light, media, FrameNode, Slot};

use crate::{
    NeuralFluidsDensityPass, NeuralFluidsPass, NeuralFluidsSettings, NEURAL_FLUIDS_LAYER,
    NEURAL_FLUIDS_LAYER_INFO, NEURAL_FLUIDS_VOLUMES,
};

pub struct NeuralFluidsFeature;

/// Where in the media slot neural fluids sits.
pub const NEURAL_FLUIDS_ORDER: i32 = 15;

fn settings(env: &BuildEnv<'_>) -> NeuralFluidsSettings {
    env.setting::<NeuralFluidsSettings>()
        .copied()
        .unwrap_or_default()
}

impl Feature for NeuralFluidsFeature {
    fn id(&self) -> &'static str {
        "helio.neural_fluids"
    }

    fn register(&self, registrar: &mut FeatureRegistrar<'_>) {
        registrar.swappable::<NeuralFluidsDensityPass>();
        registrar.swappable::<NeuralFluidsPass>();
        registrar.prepare(Arc::new(|env| {
            if settings(env).enabled {
                sun_transmittance::casts(env, &[NEURAL_FLUIDS_VOLUMES]);
            }
        }));
        registrar.medium_tracer(crate::rays::tracer());
        registrar.consumes(helio_light_api::SCENE_LIGHTS);
        registrar.consumes(crate::NEURAL_FLUIDS_VOLUME_ROWS);
        registrar.consumes(crate::NEURAL_FLUIDS_OBSTACLE_ROWS);
        registrar.node(
            pass_node(
                "neural_fluids_density",
                "Fluids: Density And Shadow",
                "Passes: Scene Prep",
                "Steps the simulated fluid volumes and draws the shadow every volume casts from the sun.",
                |build| {
                    let settings = settings(build.env);
                    if !settings.enabled {
                        return Ok(());
                    }
                    let device = build.env.device;
                    let (maps, _) = sun_transmittance::request(build.env);
                    let pass = NeuralFluidsDensityPass::new(device, settings).casting(device, maps);
                    build.graph.add_pass(Box::new(pass));
                    Ok(())
                },
            )
            .once_per_frame()
            .in_slot(Slot::Prepare, LOW_MEDIA_ORDER + 10),
        );
        registrar.node(
            pass_node(
                "neural_fluids",
                "Fluids: Neural Fluids",
                "Passes: Post",
                "Fluid volumes whose multiple scattering comes from a small network.",
                |build| {
                    let settings = settings(build.env);
                    if !settings.enabled {
                        return Ok(());
                    }
                    let has_reprojection = history::request(build, Need::Reprojection)?;
                    let air_light = air_light::request(build, &[NEURAL_FLUIDS_VOLUMES])?;
                    let sun = sun_transmittance::current(build.env);
                    let traced = helio_light_api::shadows_traced(build.env);
                    let (device, queue) = (build.env.device, build.env.queue);
                    let pass = if traced {
                        NeuralFluidsPass::traced(device, queue, settings, has_reprojection)
                    } else {
                        NeuralFluidsPass::new(device, settings, has_reprojection)
                    };
                    build.graph.add_pass(Box::new(
                        pass.with_air_light(air_light).with_sun_transmittance(sun),
                    ));
                    media::publish_layer(
                        build.env,
                        media::MediaLayer {
                            colour: NEURAL_FLUIDS_LAYER,
                            info: NEURAL_FLUIDS_LAYER_INFO,
                            metres: 1.0,
                            in_scene_colour: false,
                            rows: &[NEURAL_FLUIDS_VOLUMES],
                        },
                    )
                },
            )
            .in_slot(Slot::Media, NEURAL_FLUIDS_ORDER),
        );
    }
}
