//! The neural fluids plugin's join over the engine's rows: a collider physics
//! flags `fog_obstacle` becomes an obstacle row placed at its owner's
//! transform (the frame-to-shape-local matrix, the shape and its push), while
//! colliders that are not flagged, or are triggers, place nothing. Placement
//! and gating are read back from the join's output. Needs a GPU adapter
//! (lavapipe works); skips without one.

// The plugin as a game links it: its root, with every registration.
use neural_fluids_plugin as _;
// The colliders' obstacle source rows register through physics' root.
use physics_plugin as _;

use std::sync::Arc;

use engine_backend::scene::{SceneWorldExt, SpawnObject, Transform, TransformValue};
use helio_core::ENTITY_GENERATIONS_KEY;
use helio_scene_join::{
    BufferHandle, BufferKey, SceneBufferProjection, SceneDerivation, SceneDerivationContext,
};
use neural_fluids_component::FluidVolumeComponent;
use physics_plugin::{fog_obstacle, ColliderComponent};
use pulsar_scenedb::{Entity, SceneDb};

type ObstacleRow = helio_pass_neural_fluids::NeuralFluidsObstacleRow;

fn device() -> Option<(Arc<wgpu::Device>, Arc<wgpu::Queue>)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: helio::required_wgpu_limits(adapter.limits()),
        ..Default::default()
    }))
    .ok()?;
    Some((Arc::new(device), Arc::new(queue)))
}

struct Join {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    join: Box<dyn SceneDerivation>,
}

impl Join {
    fn run(&mut self, scene: &mut SceneDb) -> SceneBufferProjection {
        scene.step();
        let mirror = scene.world.gpu_mirror().expect("mirror attached").clone();
        let mut inputs = SceneBufferProjection::from_store_all(mirror.store());
        let mut generations = None;
        mirror
            .generations()
            .with_buffer(&mut |buffer| generations = Some(buffer.clone()));
        inputs.insert(
            ENTITY_GENERATIONS_KEY,
            BufferHandle {
                buffer: generations.unwrap(),
                epoch: mirror.generations().epoch(),
                row_bytes: 4,
                content_generation: 0,
            },
        );
        let mut encoder = self.device.create_command_encoder(&Default::default());
        let output = self.join.derive(
            &SceneDerivationContext {
                device: &self.device,
                queue: &self.queue,
                inputs: &inputs,
                world_origin: glam::DVec3::ZERO,
            },
            &mut encoder,
        );
        self.queue.submit([encoder.finish()]);
        for (key, handle) in output.buffers {
            inputs.insert(key, handle);
        }
        inputs
    }

    fn read<T: bytemuck::Pod>(&self, out: &SceneBufferProjection, key: &'static str) -> Vec<T> {
        let buffer = &out.get(BufferKey::of(key)).expect("published").buffer;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: buffer.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
        self.queue.submit([encoder.finish()]);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |r| r.unwrap());
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let out = bytemuck::cast_slice(&staging.slice(..).get_mapped_range().unwrap()).to_vec();
        staging.unmap();
        out
    }
}

fn place(scene: &mut SceneDb, name: &str, transform: Transform) -> Entity {
    let object = scene
        .world
        .spawn_object(SpawnObject::new(name))
        .expect("spawn object");
    *scene.world.get_mut::<Transform>(object).unwrap() = transform;
    object
}

fn at(position: [f64; 3]) -> Transform {
    Transform::new(TransformValue {
        position,
        ..TransformValue::default()
    })
}

/// A collider's placed row takes a frame point into the shape's local space.
fn local_of(row: &ObstacleRow, p: [f32; 3]) -> [f32; 3] {
    [
        row.inv[0][0] * p[0] + row.inv[0][1] * p[1] + row.inv[0][2] * p[2] + row.inv[0][3],
        row.inv[1][0] * p[0] + row.inv[1][1] * p[1] + row.inv[1][2] * p[2] + row.inv[1][3],
        row.inv[2][0] * p[0] + row.inv[2][1] * p[1] + row.inv[2][2] * p[2] + row.inv[2][3],
    ]
}

/// Fog obstacles: a collider flagged `fog_obstacle` becomes an obstacle row
/// placed at its owner; one that is not flagged, or is a trigger, places
/// nothing. The row follows its owner's moves and edits, and a simulated
/// volume's row keeps its marker key through the join.
#[test]
fn colliders_flagged_fog_obstacle_become_placed_obstacles() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut scene = SceneDb::new();
    // Not flagged: places nothing.
    let bystander = place(&mut scene, "bystander", at([-10.0, 0.0, 0.0]));
    pulsar_world_registry::attach_value(&mut scene.world, bystander, ColliderComponent::default())
        .unwrap();
    // A trigger: reports overlaps instead of blocking; places nothing.
    let sensor = place(&mut scene, "sensor", at([20.0, 0.0, 0.0]));
    let mut trigger = ColliderComponent::default();
    trigger.fog_obstacle = true;
    trigger.is_trigger = true;
    pulsar_world_registry::attach_value(&mut scene.world, sensor, trigger).unwrap();
    // Flagged: a box wall at its owner, offset up by half its height.
    let wall = place(
        &mut scene,
        "wall",
        Transform::new(TransformValue {
            position: [4.0, 1.0, -2.0],
            ..TransformValue::default()
        }),
    );
    let mut box_collider = ColliderComponent::default();
    box_collider.fog_obstacle = true;
    box_collider.half_extents = [0.5, 1.0, 3.0];
    box_collider.center = [0.0, 1.0, 0.0];
    let wall_box =
        pulsar_world_registry::attach_value(&mut scene.world, wall, box_collider).unwrap();

    engine_backend::scene::ensure_gpu_mirror(&mut scene, Arc::clone(&device), Arc::clone(&queue));
    let mut join = Join {
        join: engine_backend::scene::environment_join(&device),
        device,
        queue,
    };

    let out = join.run(&mut scene);
    let rows: Vec<ObstacleRow> = join.read(&out, "neural_fluids_obstacles");
    assert_eq!(rows.len(), helio_pass_neural_fluids::MAX_OBSTACLES as usize);
    // The wall takes the leading row.
    let placed = &rows[0];
    assert_eq!(placed.kind, helio_neural_fog_api::shape::BOX);
    assert_eq!(placed.dims, [0.5, 1.0, 3.0]);
    assert_eq!(placed.softness, fog_obstacle::FOG_OBSTACLE_EDGE_SOFTNESS);
    assert_eq!(placed.strength, fog_obstacle::FOG_OBSTACLE_STRENGTH);
    // The owner's origin lands on the shape's centre (its offset up by 1 m).
    let local = local_of(placed, [4.0, 2.0, -2.0]);
    assert!(
        local.iter().all(|v| v.abs() < 1e-4),
        "the owner's origin is the shape's centre: {local:?}"
    );
    // A point above the box's top is outside it on Y.
    let above = local_of(placed, [4.0, 3.5, -2.0]);
    assert!(above[1] > 1.0, "{above:?}");
    assert!(
        rows[1..].iter().all(|row| row.strength == 0.0),
        "unflagged colliders and triggers place nothing"
    );

    // The obstacle follows its owner.
    scene.world.get_mut::<Transform>(wall).unwrap().get_mut().position = [4.0, 1.0, 8.0];
    let out = join.run(&mut scene);
    let rows: Vec<ObstacleRow> = join.read(&out, "neural_fluids_obstacles");
    let local = local_of(&rows[0], [4.0, 2.0, 8.0]);
    assert!(
        local.iter().all(|v| v.abs() < 1e-4),
        "the moved owner is still the shape's centre: {local:?}"
    );

    // Unflagging it gives its row up; a simulated volume's row keeps its
    // marker key through the join.
    scene
        .world
        .get_mut::<ColliderComponent>(wall_box)
        .unwrap()
        .fog_obstacle = false;
    let fog = place(&mut scene, "fog", at([0.0, 3.0, 0.0]));
    let mut volume = FluidVolumeComponent::default();
    volume.density_source = neural_fluids_component::DensitySource::Simulated;
    pulsar_world_registry::attach_value(&mut scene.world, fog, volume.clone()).unwrap();
    // A capsule along Z: its row carries the axis in its third dimension.
    let post = place(&mut scene, "post", at([1.0, 0.0, 0.0]));
    let mut capsule = ColliderComponent::default();
    capsule.fog_obstacle = true;
    capsule.shape = physics_plugin::ColliderShape::Capsule;
    capsule.axis = physics_plugin::ColliderAxis::Z;
    capsule.radius = 0.25;
    capsule.height = 2.0;
    pulsar_world_registry::attach_value(&mut scene.world, post, capsule).unwrap();
    let out = join.run(&mut scene);
    let rows: Vec<ObstacleRow> = join.read(&out, "neural_fluids_obstacles");
    let placed: Vec<&ObstacleRow> = rows.iter().filter(|row| row.strength != 0.0).collect();
    assert_eq!(placed.len(), 1, "only the capsule: the wall is unflagged");
    assert_eq!(placed[0].kind, helio_neural_fog_api::shape::CAPSULE);
    assert_eq!(placed[0].dims, [0.25, 2.0, 2.0], "radius, length, axis Z");
    let volumes: Vec<helio_pass_neural_fluids::NeuralFluidsVolumeRow> =
        join.read(&out, "neural_fluids_volumes");
    assert_eq!(
        volumes[0].shape_key,
        helio_pass_neural_fluids::SIMULATED_SHAPE_KEY
    );
    assert_eq!(volumes[0].enabled, 1);
    // The simulation's authoring rides the row through the join.
    assert_eq!(volumes[0].sim, volume.sim_row());
    assert!(volumes[0].extent[0] > 0.0, "the join placed the box's half extents");
}