//! 3D viewport: snapshot in, pixels out.
//!
//! Games build a [`Frame3d`] per frame and mount [`Viewport3d`] as a Repose view.
//! The batch draws mesh groups with depth testing and reports orbit and pick events.
//! Camera state lives in game signals. Groups carry verts, indices, tint, normals, uvs.
//!
//! Beyond the mesh path the frame can carry:
//!
//! * [`ParticleFrame`] - GPU particle emitters ([`particles`]): a compute pass
//!   spawns/integrates/collides/sub-emits, and camera-facing billboards draw
//!   through the same depth buffer and pass chain as the scene.
//! * [`ProbeSettings`] - reflection probes ([`reflection`]): a cube captured
//!   at a point and sampled by the material path with a falloff volume.
//! * [`OcclusionCulling`] - hierarchical-Z occlusion from the previous frame's
//!   depth ([`occlusion`]), applied before the frustum phase. The viewport
//!   drives the readback itself with [`OcclusionFeedDesc`] (armed by default on
//!   frames that declare a depth pass), so games need no feed of their own.
//!   The feed is GPU work and exists only where [`GpuOcclusion`] says the
//!   device can run it; a device without it keeps the host-side path, a
//!   pyramid the game stages itself.
//! * [`PostProcess`] - bloom, DOF, camera motion blur, FXAA and ray-marched
//!   volumetric fog ([`postfx`]).
//! * [`LodGroup`] - distance/hysteresis mesh LOD ([`lod`]), with coarse voxel
//!   chunks from [`build_chunk_mesh_lod`].
//! * [`TextureResidency`] - streamed texture mip residency ([`texture_stream`]):
//!   a byte budget, desired levels from the projected on-screen size, level
//!   hysteresis, and background level loads whose stale arrivals drop exactly
//!   like stale chunk builds. The frame carries the drain
//!   ([`Frame3d::mip_uploads`]) and the resolved per-page levels
//!   ([`Frame3d::publish_page_level`]), so a streaming game needs no direct
//!   [`SceneBatch`] access.
//!
//! ```ignore
//! let mut frame = Frame3d::default();
//! frame.push(ground_group());
//! Viewport3d(frame, GeomHandle::new(), "scene.main", BatchDesc::default(), |ev| match ev {
//!     View3dEvent::Orbit { dx, dy } => cam.update(|c| c.orbit(dx, dy)),
//!     View3dEvent::GroundClick { x, z } => select(x, z),
//!     _ => {}
//! })
//! ```

macro_rules! camera_struct_wgsl {
    () => {
        r#"struct Camera {
    view_proj: mat4x4<f32>,
    light_dir: vec3<f32>,
    _pad0: f32,
    light_color: vec3<f32>,
    diffuse: f32,
    ambient: vec3<f32>,
    _pad1: f32,
    fog: vec4<f32>,
    fog_range: vec4<f32>,
    cam_pos: vec3<f32>,
    _pad2: f32,
    cam_forward: vec3<f32>,
    _pad3: f32,
    shadow_vp: mat4x4<f32>,
    shadow_params: vec4<f32>,
    shadow_texel: vec4<f32>,
    cascade_vp0: mat4x4<f32>,
    cascade_vp1: mat4x4<f32>,
    cascade_vp2: mat4x4<f32>,
    cascade_vp3: mat4x4<f32>,
    cascade_splits: vec4<f32>,
    cascade_params: vec4<f32>,
    point_pos0: vec4<f32>,
    point_pos1: vec4<f32>,
    point_col0: vec4<f32>,
    point_col1: vec4<f32>,
    point_pos2: vec4<f32>,
    point_pos3: vec4<f32>,
    point_col2: vec4<f32>,
    point_col3: vec4<f32>,
    point_pos4: vec4<f32>,
    point_pos5: vec4<f32>,
    point_col4: vec4<f32>,
    point_col5: vec4<f32>,
    point_pos6: vec4<f32>,
    point_pos7: vec4<f32>,
    point_col6: vec4<f32>,
    point_col7: vec4<f32>,
    point_params: vec4<f32>,
    // Reflection probes: (xyz position, w range) and
    // (intensity, ambient, specular, enabled).
    probe_pos: array<vec4<f32>, 4>,
    probe_params: array<vec4<f32>, 4>,
    // (near, far, cluster enabled, cube caster slot + 1).
    cluster_params: vec4<f32>,
    // (defer tonemap to post, disable material fog, 0, 0).
    render_params: vec4<f32>,
};"#
    };
}

macro_rules! tonemap_wgsl {
    () => {
        r#"
fn repame_pbr_neutral(c: vec3<f32>) -> vec3<f32> {
    let start_compression = 0.8 - 0.04;
    let desaturation = 0.15;
    var color = c;
    let x = min(color.r, min(color.g, color.b));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    color = color - vec3<f32>(offset);
    let peak = max(color.r, max(color.g, color.b));
    if (peak < start_compression) {
        return color;
    }
    let d = 1.0 - start_compression;
    let new_peak = 1.0 - d * d / (peak + d - start_compression);
    color = color * (new_peak / peak);
    let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    return mix(color, vec3<f32>(new_peak), g);
}

fn repame_aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn repame_tonemap(c: vec3<f32>, exposure: f32, method: f32) -> vec3<f32> {
    let m = i32(round(method));
    if (m == 0) {
        return c;
    }
    if (m == 2) {
        return repame_pbr_neutral(c * exposure);
    }
    let reinhard = (c * exposure) / (c * (exposure - 1.0) + vec3<f32>(1.0));
    if (m == 3) {
        return repame_aces(c * exposure);
    }
    return reinhard;
}
"#
    };
}

pub mod buffer_arena;
pub mod camera;
pub mod chunk;
pub mod cluster;
pub mod descriptor_table;
pub mod gizmos;
pub mod gltf;
pub mod gpu_pick;
pub mod gpu_timing;
pub mod lod;
pub mod material;
pub mod mesh;
pub mod morph_gpu;
pub mod occlusion;
pub mod particles;
pub mod pass;
pub mod pick;
pub mod pipeline_cache_io;
pub mod postfx;
pub mod probe_prefilter;
pub mod reflection;
pub mod render;
pub mod shader_compat;
pub mod shading;
pub mod shadow;
pub mod skin;
pub mod stats;
pub mod stream;
pub mod tev;
pub mod texfmt;
pub mod texture_stream;
pub mod textures;
pub mod vertex;
pub mod viewport;
pub mod voxel;

pub use buffer_arena::{Alloc, ArenaError, BufferArena, GpuArena};
pub use camera::{
    AabbColliders, CameraAttributes, CameraCollision, DampValue, FAR, NEAR, NoCollision,
    OPENGL_TO_WGPU, OrbitCamera, Smoothed, SmoothedCamera, SpringArm, SpringArmState, exp_decay,
    exp_decay_alpha, ray_aabb_entry, wrap_pi,
};
pub use chunk::{ChunkCache, ChunkDraw, ChunkEntry, validate_group};
pub use cluster::{
    CLUSTER_COUNT, GRID_X, GRID_Y, GRID_Z, GpuClusterLight, GpuClusters, MAX_CLUSTER_LIGHTS,
    MAX_LIGHTS_PER_CLUSTER, cluster_at, cluster_coords_at, cluster_index, grid_xy_from_ndc,
    light_cluster_range, slice_from_depth,
};
pub use descriptor_table::{
    DEFAULT_PROBE_LIMIT, DescriptorTable, DescriptorTableError, FALLBACK_INDEX, fnv1a64,
};
pub use gizmos::{AXIS_X, AXIS_Y, AXIS_Z, GizmoColor, Gizmos, WHITE, YELLOW};
pub use gltf::{
    ImportSkip, ImportedMesh, alpha_mode, fan_to_list, flatten_imported, import_slice, material_of,
    strip_to_list,
};
pub use gpu_pick::{
    GpuPicker, PickFeed, PickKind, PickRequest, PickResult, PickTriangle, PickTriangles,
};
pub use gpu_timing::{DEFAULT_STATS, FrameTiming, GpuProfiler, ProfilerSupport};
pub use lod::{LodError, LodGroup, LodSelector, MAX_LOD_LEVELS, select_level};
pub use material::{
    DEFAULT_KCOLORS, KColors, Light, MAX_KCOLORS, MAX_LIGHTS, MAX_TEV_STAGES, MAX_TEX_UNITS,
    MaterialFog, Rgba, ShadingError, ShadingModel, TevArg, TevBias, TevDest, TevMode, TevOp,
    TevScale, TevStage,
};
pub use mesh::{CullMode, Material, MeshGroup, Rgb, shade, shade_for_dir};
pub use morph_gpu::{
    MAX_MORPH_DELTAS, MAX_MORPH_DRAWS, MAX_MORPH_TARGETS, MORPH_BINDING_WGSL, MORPH_BODY_WGSL,
    MORPH_POS_FN_PASSTHROUGH_WGSL, MORPH_POS_FN_WGSL, MORPH_POS_WGSL, MORPH_STRUCT_WGSL,
    MorphDelta, MorphDraw, MorphSlot, MorphStore, WEIGHT_SLOTS,
};
pub use occlusion::{
    DEFAULT_BIAS, DEFAULT_TILE, DepthPyramid, DepthSource, GpuOcclusion, MAX_TILE,
    OcclusionCulling, OcclusionFeedDesc, aabb_ndc, decode_f16, nearest_view_depth,
};
pub use particles::{
    Attractor, CollisionMode, EmitterShape, MAX_ATTRACTORS, MAX_COLLIDER_BOXES, MAX_CURVE_KEYS,
    MAX_REQUEST_RING, PARTICLE_BILLBOARD_WGSL, PARTICLE_BYTES, PARTICLE_COMPUTE_WGSL, Particle,
    ParticleColliders, ParticleCurve, ParticleDisplay, ParticleError, ParticleFrame,
    ParticleGradient, ParticleSystem, ParticleVoxels, SIMULATE_WORKGROUP, SUB_REQUEST_BYTES,
    SubEmitter, SubEmitterMode, bounce_velocity, curve_sample, gradient_sample, hash_u32,
    integrate_step, random01, sample_cone, segment_box, segment_voxels,
};
pub use pass::{
    MAX_PASS_TARGETS, PassError, PassKind, RenderPass, RenderTarget, RenderTargetFormat,
    TargetSemantics, pass_order, validate_passes,
};
pub use pick::{MeshHit, group_bounds, pick_ray, pick_screen, ray_aabb, ray_triangle};
pub use pipeline_cache_io::{
    flush as flush_pipeline_cache, flush_blocking as flush_pipeline_cache_blocking,
    prepare as prepare_pipeline_cache,
};
pub use postfx::{
    AntiAliasing, BloomSettings, DEPTH_TARGET, DofSettings, FxaaSettings, MAX_BLOOM_LEVELS,
    MotionBlurSettings, PostChain, PostEffect, PostError, PostProcess, PostStage, SCENE_TARGET,
    TonemapSettings, VolumetricFogSettings, bloom_pyramid, coc_radius, fxaa_direction,
    fxaa_edge_applies, fxaa_luma,
};
pub use reflection::{
    MAX_PROBE_RESOLUTION, MAX_PROBES, MIN_PROBE_RESOLUTION, ProbeError, ProbeSettings, probe_weight,
};
pub use render::{
    BatchDesc, LightRig, MAX_RESIDENT_PAGES, MipUpload, SceneBatch, SceneFilter, SceneLight,
    SceneUpload, TonemapMethod,
};
pub use render::{
    bind_texture_page, last_gpu_timing, load_pipeline_cache, paint_scene_with_id,
    pipeline_cache_data, prepare_scene_with_id, release_texture_page, resolve_texture_page,
};
pub use shading::{ShadedBatch, ShadedGroup, ShaderCache, ShadingUniform, kcolor_view};
pub use shadow::{
    CascadeDesc, CascadeSlice, PointLight, ShadowDesc, light_view_proj, shadow_extent,
};
pub use shadow::{MAX_CASCADES, MAX_POINTS, MAX_SKIN_JOINTS};
pub use skin::{
    Animation, GpuSkinning, Interp, JointPose, MorphSet, MorphTrack, NodePose, SkeletalAdvance,
    Skeleton, SkeletonLoop, SkeletonPlayer, SkinnedDraw, SkinnedMesh, attach_to_joint,
    import_animations, import_morphs, import_skeleton, import_skinned,
};
pub use stats::{FrameStats, LatestFrame, RollingAverage, StatsSink};
pub use stream::{ChunkBuild, ChunkPriority, ChunkStreamer, StreamPlan, plan_stream};
pub use tev::{TexInput, evaluate, evaluate_lights, evaluate_stages, fog_factor, wgsl_program};
pub use texfmt::{
    Palette, PaletteBits, TexError, TexFormat, TextureOverrides, TextureSource, decode_palette,
    decode_texels, mip_chain, palettize_rgba, resample_half, rgba_from_texel, texel_from_rgba,
};
pub use texture_stream::{
    MAX_MIP_LEVELS, MipArrival, MipEviction, MipLevelDesc, MipPayload, MipPriority, MipRequest,
    MipStreamer, ProjectedSize, StreamError, StreamTuning, TextureChain, TextureResidency,
    TextureStreamPlan, TextureStreamStats, desired_level, project_bounds, select_mip_level,
};
pub use textures::{
    ImageSkip, PlacedPage, TextureImage, TexturedImport, decode_document_images,
    decode_image_bytes, decode_slice_images, import_slice_textured,
};
pub use vertex::{
    IndexFormat, LayoutError, VertexAttribute, VertexFormat, VertexLayout, VertexSemantic,
};
pub use viewport::{
    CLICK_SLOP_PX, Frame3d, GeomHandle, PageLevel, View3dEvent, Viewport3d, ViewportGeom,
};
pub use voxel::{
    CHUNK_SIZE, Cell, ChunkMeshInput, ChunkMeshOutput, DIRS, FaceKind, THIN_HEIGHT, VoxelShape,
    VoxelSource, build_chunk_mesh, build_chunk_mesh_lod, neighbor_occludes, world_dir_to_local,
};
