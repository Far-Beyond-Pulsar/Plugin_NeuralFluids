//! What the neural fluids plugin registers for a game (and the editor).

use engine_backend::scene::SceneRowsRegistration;
use engine_backend::scene::{ClassSpec, ComponentsBuilder};
use engine_backend::subsystems::render::RenderFeatureRegistration;
use neural_fluids_component::FluidVolumeComponent;

/// The pass's settings from the project's `neural_fluids` settings.
fn configure_renderer(config: helio::RendererConfig) -> helio::RendererConfig {
    use engine_backend::subsystems::render::helio_renderer::project_settings;
    config.with_feature(helio_pass_neural_fluids::NeuralFluidsSettings::from_settings(
        &project_settings::resolved(&helio_pass_neural_fluids::NEURAL_FLUIDS),
    ))
}

pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    p.components()
        .class::<FluidVolumeComponent>(ClassSpec::default());

    // The volumes' source rows and the join that places each at its owner.
    p.add(SceneRowsRegistration {
        origin: p.origin(),
        name: "neural_fluids.rows",
        register_columns: neural_fluids_component::register_columns,
        derivation: Some(neural_fluids_component::derivation),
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

#[cfg(test)]
mod tests {
    #[test]
    fn registers_its_feature() {
        let features =
            engine_backend::subsystems::render::helio_renderer::render_features::plugin_features();
        assert!(
            features.ids().contains(&"helio.neural_fluids"),
            "features: {:?}",
            features.ids()
        );
    }

    #[test]
    fn every_registration_resolves_to_the_plugin() {
        let ours: Vec<_> = pulsar_plugins::contributions()
            .into_iter()
            .filter(|summary| summary.origin == pulsar_plugins::origin!())
            .collect();
        assert!(
            ours.iter()
                .any(|summary| summary.category == "component.class")
        );
        for summary in &ours {
            assert_eq!(
                pulsar_plugins::plugin_of(summary.origin).map(|plugin| plugin.id.as_str()),
                Some("pulsar.neural_fluids"),
                "{summary:?}"
            );
        }
    }
}
