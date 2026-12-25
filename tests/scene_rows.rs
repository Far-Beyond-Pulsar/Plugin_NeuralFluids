//! The neural fluids plugin's join over the engine's rows: the frame's collision
//! sources flagged for fluids (physics derives them from colliders with
//! `affects_fluids`) become obstacle rows placed at their owners (the
//! frame-to-shape-local matrix, the shape, its centre and velocities), while
//! colliders that are not flagged, are triggers, or are meant for other
//! effects place nothing; with no producer nothing is placed. Placement and
//! gating are read back from the join's output. Needs a GPU adapter
//! (lavapipe works); skips without one.

// The plugin as a game links it: its root, with every registration.
use neural_fluids_plugin as _;
// The colliders' collision source rows register through physics' root.
use physics_plugin as _;

use std::sync::Arc;

use engine_backend::scene::{SceneWorldExt, SpawnObject, Transform, TransformValue};
use helio_core::ENTITY_GENERATIONS_KEY;
use helio_frame_api::collision::{self, CollisionSourceRow, effects, shape};
use helio_scene_join::{
    BufferHandle, BufferKey, SceneBufferProjection, SceneDerivation, SceneDerivationContext,
};
use neural_fluids_component::FluidVolumeComponent;
use physics_plugin::ColliderComponent;
use physics_plugin::collision_source::{ColliderSourceRow, write_velocities};
use pulsar_scenedb::{Entity, SceneDb};

type ObstacleRow = collision::PlacedCollider;

const OBSTACLES: &str = helio_pass_neural_fluids::NEURAL_FLUIDS_OBSTACLES;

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
    /// A buffer left out of the inputs, as a project without its producer.
    absent: Option<BufferKey>,
}

impl Join {
    fn run(&mut self, scene: &mut SceneDb) -> SceneBufferProjection {
        scene.step();
        let mirror = scene.world.gpu_mirror().expect("mirror attached").clone();
        let absent = self.absent;
        let keys: Vec<BufferKey> = mirror
            .store()
            .buffer_registry()
            .keys()
            .into_iter()
            .filter(|key| Some(*key) != absent)
            .collect();
        let mut inputs = SceneBufferProjection::from_store(mirror.store(), keys);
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

fn join(scene: &mut SceneDb, device: Arc<wgpu::Device>, queue: Arc<wgpu::Queue>) -> Join {
    engine_backend::scene::ensure_gpu_mirror(scene, Arc::clone(&device), Arc::clone(&queue));
    Join {
        join: engine_backend::scene::environment_join(&device),
        device,
        queue,
        absent: None,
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

fn near(a: [f32; 3], b: [f32; 3]) -> bool {
    a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-4)
}

/// A box wall flagged for fluids at (4, 1, -2), its shape offset up by 1 m.
fn wall(scene: &mut SceneDb) -> (Entity, Entity) {
    let owner = place(scene, "wall", at([4.0, 1.0, -2.0]));
    let mut collider = ColliderComponent::default();
    collider.affects_fluids = true;
    collider.half_extents = [0.5, 1.0, 3.0];
    collider.center = [0.0, 1.0, 0.0];
    let instance = pulsar_world_registry::attach_value(&mut scene.world, owner, collider).unwrap();
    (owner, instance)
}

/// Obstacles: a collider flagged for fluids becomes an obstacle row
/// placed at its owner, with its body's velocity; one that is not flagged, or
/// is a trigger, places nothing. The row follows its owner's moves and edits,
/// and a simulated volume's row keeps its marker key through the join.
#[test]
fn colliders_flagged_for_fluids_become_placed_obstacles() {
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
    trigger.affects_fluids = true;
    trigger.is_trigger = true;
    pulsar_world_registry::attach_value(&mut scene.world, sensor, trigger).unwrap();
    let (wall, wall_box) = wall(&mut scene);
    let mut join = join(&mut scene, device, queue);

    let out = join.run(&mut scene);
    let rows: Vec<ObstacleRow> = join.read(&out, OBSTACLES);
    assert_eq!(rows.len(), helio_pass_neural_fluids::MAX_OBSTACLES as usize);
    // The wall takes the leading row.
    let placed = &rows[0];
    assert_eq!(placed.kind, shape::BOX);
    assert_eq!(placed.dims, [0.5, 1.0, 3.0, 0.0]);
    assert_ne!(placed.effects & effects::FLUIDS, 0);
    assert_eq!(placed.linear_velocity, [0.0; 4], "a collider no body moves");
    // The owner's origin plus the offset is the shape's centre.
    assert!(near(placed.local([4.0, 2.0, -2.0]), [0.0; 3]), "{placed:?}");
    assert!(near(
        placed.centre[..3].try_into().unwrap(),
        [4.0, 2.0, -2.0]
    ));
    // A point above the box's top is outside it on Y.
    assert!(placed.local([4.0, 3.5, -2.0])[1] > 1.0);
    assert!(
        rows[1..].iter().all(|row| !row.is_placed()),
        "unflagged colliders and triggers place nothing"
    );

    // A moving body's collider: physics writes its velocities into the row.
    write_velocities(
        &scene.world,
        &[(wall_box, [1.0, 0.0, -2.0], [0.0, 0.5, 0.0])],
    );
    scene
        .world
        .get_mut::<Transform>(wall)
        .unwrap()
        .get_mut()
        .position = [4.0, 1.0, 8.0];
    let out = join.run(&mut scene);
    let rows: Vec<ObstacleRow> = join.read(&out, OBSTACLES);
    assert!(
        near(rows[0].local([4.0, 2.0, 8.0]), [0.0; 3]),
        "follows its owner"
    );
    assert_eq!(rows[0].linear_velocity, [1.0, 0.0, -2.0, 0.0]);
    assert_eq!(rows[0].angular_velocity, [0.0, 0.5, 0.0, 0.0]);

    // Unflagging it gives its row up; a simulated volume's row keeps its
    // marker key through the join.
    scene
        .world
        .get_mut::<ColliderComponent>(wall_box)
        .unwrap()
        .affects_fluids = false;
    let smoke = place(&mut scene, "smoke", at([0.0, 3.0, 0.0]));
    let mut volume = FluidVolumeComponent::default();
    volume.density_source = neural_fluids_component::DensitySource::Simulated;
    pulsar_world_registry::attach_value(&mut scene.world, smoke, volume.clone()).unwrap();
    // A capsule along Z: its row carries the axis.
    let post = place(&mut scene, "post", at([1.0, 0.0, 0.0]));
    let mut capsule = ColliderComponent::default();
    capsule.affects_fluids = true;
    capsule.shape = physics_plugin::ColliderShape::Capsule;
    capsule.axis = physics_plugin::ColliderAxis::Z;
    capsule.radius = 0.25;
    capsule.height = 2.0;
    pulsar_world_registry::attach_value(&mut scene.world, post, capsule).unwrap();
    let out = join.run(&mut scene);
    let rows: Vec<ObstacleRow> = join.read(&out, OBSTACLES);
    let placed: Vec<&ObstacleRow> = rows.iter().filter(|row| row.is_placed()).collect();
    assert_eq!(placed.len(), 1, "only the capsule: the wall is unflagged");
    assert_eq!(placed[0].kind, shape::CAPSULE);
    assert_eq!(placed[0].axis, collision::axis::Z);
    assert_eq!(placed[0].dims, [0.25, 2.0, 0.0, 0.0], "radius, length");
    let volumes: Vec<helio_pass_neural_fluids::NeuralFluidsVolumeRow> =
        join.read(&out, "neural_fluids_volumes");
    assert_eq!(
        volumes[0].shape_key,
        helio_pass_neural_fluids::SIMULATED_SHAPE_KEY
    );
    assert_eq!(volumes[0].enabled, 1);
    // The simulation's authoring rides the row through the join.
    assert_eq!(volumes[0].sim, volume.sim_row());
    assert!(
        volumes[0].extent[0] > 0.0,
        "the join placed the box's half extents"
    );
}

/// The effects mask decides: a source meant only for another effect places
/// nothing here, one meant for every effect is placed.
#[test]
fn only_sources_meant_for_fluids_are_placed() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut scene = SceneDb::new();
    let owner = place(&mut scene, "post", at([1.0, 0.0, 0.0]));
    let instance =
        pulsar_world_registry::attach_value(&mut scene.world, owner, ColliderComponent::default())
            .unwrap();
    let mut join = join(&mut scene, device, queue);
    join.run(&mut scene);
    let mirror = scene.world.gpu_mirror().unwrap().clone();
    let mut write = |effects: u32| {
        let row = CollisionSourceRow {
            effects,
            kind: shape::SPHERE,
            dims: [0.5, 0.0, 0.0, 0.0],
            ..CollisionSourceRow::default()
        };
        pulsar_scenedb::gpu::write_derived_row(
            &mirror,
            instance.index(),
            &ColliderSourceRow::from(row),
            false,
        );
        let out = join.run(&mut scene);
        join.read::<ObstacleRow>(&out, OBSTACLES)
    };
    assert!(write(effects::SOUND).iter().all(|row| !row.is_placed()));
    let rows = write(effects::ALL);
    assert_eq!(rows[0].kind, shape::SPHERE);
    assert_eq!(rows[0].effects, effects::ALL);
}

/// Without a producer (no physics in the project) the source buffer is
/// absent and nothing is placed; the volumes are placed as ever.
#[test]
fn without_a_producer_nothing_is_placed() {
    let Some((device, queue)) = device() else {
        eprintln!("skipping: no GPU adapter available");
        return;
    };
    let mut scene = SceneDb::new();
    wall(&mut scene);
    let smoke = place(&mut scene, "smoke", at([0.0, 3.0, 0.0]));
    pulsar_world_registry::attach_value(&mut scene.world, smoke, FluidVolumeComponent::default())
        .unwrap();
    let mut join = join(&mut scene, device, queue);
    join.absent = Some(collision::COLLISION_SOURCES.key());
    let out = join.run(&mut scene);
    let rows: Vec<ObstacleRow> = join.read(&out, OBSTACLES);
    assert!(rows.iter().all(|row| !row.is_placed()));
    let volumes: Vec<helio_pass_neural_fluids::NeuralFluidsVolumeRow> =
        join.read(&out, "neural_fluids_volumes");
    assert_eq!(volumes[0].enabled, 1);
}
