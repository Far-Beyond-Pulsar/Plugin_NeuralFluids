//! What the level editor calls this plugin's entries, in the current language (`locales/`).

pub fn fluid_volume() -> String {
    rust_i18n::t!("NeuralFluids.Label.FluidVolume").into_owned()
}
