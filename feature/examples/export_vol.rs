//! Writes a preset shape as a `.vol` file (`NVVOL001`, one volume):
//!
//! ```text
//! cargo run --release -p helio-pass-neural-fluids --example export_vol -- Cumulus 3 256 cloud.vol
//! ```

#![expect(clippy::disallowed_methods)]

use helio_pass_neural_fluids::presets::{generate_volume, VolumeKind};
use helio_pass_neural_fluids::volume::{VOL_MAGIC, VOL_VERSION};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [name, seed, dim, path] = args.as_slice() else {
        eprintln!("usage: export_vol <preset> <seed> <side> <file.vol>");
        std::process::exit(2);
    };
    let kind = VolumeKind::ALL
        .into_iter()
        .find(|k| format!("{k:?}").eq_ignore_ascii_case(name))
        .unwrap_or_else(|| panic!("no preset {name:?}; one of {:?}", VolumeKind::ALL));
    let dim: u32 = dim.parse().expect("side in voxels");
    let volume = generate_volume(kind, seed.parse().expect("seed"), dim);

    let mut bytes = VOL_MAGIC.to_vec();
    bytes.extend(VOL_VERSION.to_le_bytes());
    bytes.extend(1u32.to_le_bytes());
    bytes.resize(32, 0);
    let mut entry = volume.name.clone().into_bytes();
    entry.resize(32, 0);
    for side in volume.dims {
        entry.extend(side.to_le_bytes());
    }
    entry.extend((32u64 + 64).to_le_bytes());
    entry.extend((volume.data.len() as u64).to_le_bytes());
    entry.resize(64, 0);
    bytes.extend(entry);
    bytes.extend(&volume.data);
    std::fs::write(path, bytes).expect("write the file");
}
