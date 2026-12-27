//! What the neural fluids plugin registers for a game that draws (and the editor). A
//! dedicated server is built without it.

use engine_backend::scene::SceneRowsRegistration;
use engine_backend::subsystems::render::{AnimatedContentRegistration, RenderFeatureRegistration};

/// The pass's settings from the project's `neural_fluids` settings.
fn configure_renderer(config: helio::RendererConfig) -> helio::RendererConfig {
    use engine_backend::subsystems::render::helio_renderer::project_settings;
    config.with_feature(
        helio_pass_neural_fluids::NeuralFluidsSettings::from_settings(&project_settings::resolved(
            &helio_pass_neural_fluids::NEURAL_FLUIDS,
        )),
    )
}

pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    // The volumes' source rows and the join that places each at its owner.
    p.add(SceneRowsRegistration {
        origin: p.origin(),
        name: "neural_fluids.rows",
        register_columns: neural_fluids_component::register_columns,
        derivation: Some(neural_fluids_component::derivation),
    });

    // Simulated and liquid volumes run on the frame clock.
    p.add(AnimatedContentRegistration {
        origin: p.origin(),
        name: "neural_fluids.simulated",
        watch: neural_fluids_component::watch_simulation,
        animated: neural_fluids_component::simulation_live,
    });

    p.add(RenderFeatureRegistration {
        origin: p.origin(),
        features: neural_fluids_component::render_features,
        configure: configure_renderer,
    });

    p.add(
        pulsar_settings::project::rendering::SettingsGroupRegistration {
            origin: p.origin(),
            group: &helio_pass_neural_fluids::NEURAL_FLUIDS,
        },
    );
}
