//! What the neural fluids plugin registers for a game (and the editor).

use engine_backend::scene::{ClassSpec, ComponentsBuilder};
use neural_fluids_component::FluidVolumeComponent;

pub(crate) fn build(p: &mut pulsar_plugins::PluginBuilder) {
    p.components()
        .class::<FluidVolumeComponent>(ClassSpec::default());

    #[cfg(feature = "gpu")]
    crate::rendering::build(p);
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "gpu")]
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
