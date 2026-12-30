//! A fluid volume as scripts see it, beside its properties: its emitter and
//! what is inside its box.

use glam::{DVec3, Vec3};
use pulsar_scene_model::attachments::owner_of;
use pulsar_scene_model::hierarchy_transform::world_matrix_of;
use pulsar_scenedb::{Entity, World, component_methods};

use crate::FluidVolumeComponent;

/// Where `point` of the world is in the volume's box, each axis -1..1 inside.
fn in_box(world: &World, instance: Entity, point: Vec3) -> Result<DVec3, String> {
    let size = world
        .get::<FluidVolumeComponent>(instance)
        .ok_or("FluidVolumeComponent is missing")?
        .size;
    let object = owner_of(world, instance).unwrap_or(instance);
    let at = world_matrix_of(world, object).ok_or("the volume has no Transform")?;
    let half = Vec3::from_array(size).as_dvec3().abs() * 0.5;
    Ok(at.inverse().transform_point3(point.as_dvec3()) / half.max(DVec3::splat(1e-6)))
}

#[component_methods]
impl FluidVolumeComponent {
    /// Starts or stops the emitter.
    #[world_method(category = "Fluid Volume")]
    fn set_emitting(world: &mut World, entity: Entity, emitting: bool) -> Result<(), String> {
        let mut volume = world
            .get_mut::<FluidVolumeComponent>(entity)
            .ok_or("FluidVolumeComponent is missing")?;
        volume.emitter_enabled = emitting;
        Ok(())
    }

    /// Moves the emitter to `point` of the world, or to the side of the box
    /// nearest to it.
    #[world_method(category = "Fluid Volume")]
    fn move_emitter_to(world: &mut World, entity: Entity, point: Vec3) -> Result<(), String> {
        let place = in_box(world, entity, point)?
            .clamp(DVec3::NEG_ONE, DVec3::ONE)
            .as_vec3();
        let mut volume = world
            .get_mut::<FluidVolumeComponent>(entity)
            .ok_or("FluidVolumeComponent is missing")?;
        volume.emitter_position = place.to_array();
        Ok(())
    }

    /// Whether `point` is inside the volume's box (not whether there is fluid
    /// there).
    #[world_method(pure, category = "Fluid Volume")]
    fn contains(world: &World, entity: Entity, point: Vec3) -> Result<bool, String> {
        Ok(in_box(world, entity, point)?.abs().max_element() <= 1.0)
    }
}
