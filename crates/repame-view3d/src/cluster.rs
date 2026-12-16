//! Clustered forward point-light culling.
//!
//! The view frustum is split into a fixed grid of clusters: x and y are
//! linear screen tiles and z slices are exponential between the frame's near
//! and far planes. A compute scatter pass walks each point light once and
//! appends its index to every cluster its sphere can touch; fragment shaders
//! look up their own cluster and shade only the lights listed there.

use std::sync::atomic::{AtomicBool, Ordering};

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

pub const GRID_X: u32 = 16;
pub const GRID_Y: u32 = 9;
pub const GRID_Z: u32 = 24;
pub const CLUSTER_COUNT: u32 = GRID_X * GRID_Y * GRID_Z;
pub const MAX_LIGHTS_PER_CLUSTER: u32 = 128;
pub const MAX_CLUSTER_LIGHTS: usize = 4096;
pub const WORKGROUP: u32 = 64;

/// Packed point light for the cluster storage buffer:
/// `pos_range = (xyz position, range)`, `color_intensity = (rgb, intensity)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuClusterLight {
    pub pos_range: [f32; 4],
    pub color_intensity: [f32; 4],
}

/// Whether the device can run the clustered light pass: compute shaders and
/// fragment-stage storage buffers, read from the adapter at device creation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuClusters {
    Supported,
    Unsupported,
}

impl GpuClusters {
    pub fn from_downlevel_flags(flags: wgpu::DownlevelFlags) -> Self {
        if flags.contains(
            wgpu::DownlevelFlags::COMPUTE_SHADERS | wgpu::DownlevelFlags::FRAGMENT_STORAGE,
        ) {
            Self::Supported
        } else {
            Self::Unsupported
        }
    }

    pub const fn is_supported(self) -> bool {
        matches!(self, Self::Supported)
    }
}

pub(crate) fn warn_unavailable(source: &str) {
    static WARNED: AtomicBool = AtomicBool::new(false);
    if WARNED.swap(true, Ordering::Relaxed) {
        return;
    }
    log::warn!(
        "{source}: clustered point lights unavailable (needs the COMPUTE_SHADERS and FRAGMENT_STORAGE downlevel flags); shading the brightest {} point lights only",
        crate::MAX_POINTS
    );
}

pub(crate) fn clamp_planes(near: f32, far: f32) -> (f32, f32) {
    let near = if near.is_finite() && near > 0.0 {
        near.clamp(1e-6, 1e6)
    } else {
        crate::NEAR
    };
    let fallback = near + (near * 0.001).max(1e-3);
    let far = if far.is_finite() && far > near {
        far
    } else {
        fallback
    };
    (near, far.max(fallback))
}

/// Z slice containing `depth` for the exponential split.
pub fn slice_from_depth(depth: f32, near: f32, far: f32) -> u32 {
    let (near, far) = clamp_planes(near, far);
    if !depth.is_finite() {
        return 0;
    }
    let d = depth.clamp(near, far);
    let k = ((d / near).ln() / (far / near).ln() * GRID_Z as f32).floor();
    k.clamp(0.0, (GRID_Z - 1) as f32) as u32
}

pub fn cluster_index(x: u32, y: u32, z: u32) -> u32 {
    x + y * GRID_X + z * GRID_X * GRID_Y
}

pub fn grid_xy_from_ndc(ndc: [f32; 2]) -> [u32; 2] {
    let scaled = [
        (ndc[0] * 0.5 + 0.5) * GRID_X as f32,
        (ndc[1] * 0.5 + 0.5) * GRID_Y as f32,
    ];
    [
        scaled[0].floor().clamp(0.0, (GRID_X - 1) as f32) as u32,
        scaled[1].floor().clamp(0.0, (GRID_Y - 1) as f32) as u32,
    ]
}

pub fn cluster_coords_at(
    world: Vec3,
    view_proj: Mat4,
    cam_pos: Vec3,
    cam_forward: Vec3,
    near: f32,
    far: f32,
) -> [u32; 3] {
    let clip = view_proj * world.extend(1.0);
    let w = clip.w.max(1e-6);
    let ndc = [clip.x / w, clip.y / w];
    let xy = grid_xy_from_ndc(ndc);
    let forward = cam_forward.normalize_or_zero();
    let depth = (world - cam_pos).dot(forward);
    [xy[0], xy[1], slice_from_depth(depth, near, far)]
}

pub fn cluster_at(
    world: Vec3,
    view_proj: Mat4,
    cam_pos: Vec3,
    cam_forward: Vec3,
    near: f32,
    far: f32,
) -> u32 {
    let c = cluster_coords_at(world, view_proj, cam_pos, cam_forward, near, far);
    cluster_index(c[0], c[1], c[2])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LightClusterRange {
    pub min: [u32; 3],
    pub max: [u32; 3],
}

/// Conservative cluster range a point light's sphere can touch, or `None`
/// when the sphere is outside the frame's depth range or screen.
pub fn light_cluster_range(
    center: Vec3,
    radius: f32,
    view_proj: Mat4,
    cam_pos: Vec3,
    cam_forward: Vec3,
    near: f32,
    far: f32,
) -> Option<LightClusterRange> {
    if !center.is_finite() || !radius.is_finite() || !(radius > 0.0) {
        return None;
    }
    let (near, far) = clamp_planes(near, far);
    let forward = cam_forward.normalize_or_zero();
    if forward.length_squared() < 0.5 {
        return None;
    }
    let depth = (center - cam_pos).dot(forward);
    if depth + radius < near || depth - radius > far {
        return None;
    }
    let z_min = slice_from_depth((depth - radius).max(near), near, far);
    let z_max = slice_from_depth((depth + radius).min(far), near, far);
    let (mut xy_min, mut xy_max) = ([0u32, 0u32], [GRID_X - 1, GRID_Y - 1]);
    if depth - radius > 0.0 {
        let mut ndc_min = [f32::INFINITY; 2];
        let mut ndc_max = [f32::NEG_INFINITY; 2];
        for i in 0..8u32 {
            let corner = center
                + Vec3::new(
                    if i & 1 != 0 { radius } else { -radius },
                    if i & 2 != 0 { radius } else { -radius },
                    if i & 4 != 0 { radius } else { -radius },
                );
            let clip = view_proj * corner.extend(1.0);
            if clip.w <= 1e-6 {
                return Some(LightClusterRange {
                    min: [0, 0, z_min],
                    max: [GRID_X - 1, GRID_Y - 1, z_max],
                });
            }
            let ndc = [clip.x / clip.w, clip.y / clip.w];
            ndc_min[0] = ndc_min[0].min(ndc[0]);
            ndc_min[1] = ndc_min[1].min(ndc[1]);
            ndc_max[0] = ndc_max[0].max(ndc[0]);
            ndc_max[1] = ndc_max[1].max(ndc[1]);
        }
        if ndc_max[0] < -1.0 || ndc_max[1] < -1.0 || ndc_min[0] > 1.0 || ndc_min[1] > 1.0 {
            return None;
        }
        xy_min = grid_xy_from_ndc(ndc_min);
        xy_max = grid_xy_from_ndc(ndc_max);
    }
    Some(LightClusterRange {
        min: [xy_min[0], xy_min[1], z_min],
        max: [xy_max[0], xy_max[1], z_max],
    })
}

pub(crate) fn pack_lights(points: &[super::shadow::PointLight]) -> Vec<GpuClusterLight> {
    points
        .iter()
        .map(|p| {
            let pos_ok = p.position.iter().all(|v| v.is_finite());
            let color_ok = p.color.iter().all(|v| v.is_finite());
            let intensity = if p.intensity.is_finite() {
                p.intensity.max(0.0)
            } else {
                0.0
            };
            if !pos_ok || !color_ok || intensity <= 0.0 {
                return GpuClusterLight {
                    pos_range: [0.0; 4],
                    color_intensity: [0.0; 4],
                };
            }
            GpuClusterLight {
                pos_range: [
                    p.position[0],
                    p.position[1],
                    p.position[2],
                    p.clamped_range(),
                ],
                color_intensity: [p.color[0], p.color[1], p.color[2], intensity],
            }
        })
        .collect()
}

pub fn scatter_wgsl() -> String {
    format!(
        r#"
struct Camera {{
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
    probe_pos: array<vec4<f32>, 4>,
    probe_params: array<vec4<f32>, 4>,
    cluster_params: vec4<f32>,
    render_params: vec4<f32>,
}};

struct ClusterLight {{
    pos_range: vec4<f32>,
    color_intensity: vec4<f32>,
}};

@group(0) @binding(0) var<uniform> camera: Camera;
@group(0) @binding(1) var<storage, read> lights: array<ClusterLight>;
@group(0) @binding(2) var<storage, read_write> counts: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> indices: array<u32>;

const GRID_X: u32 = {grid_x}u;
const GRID_Y: u32 = {grid_y}u;
const GRID_Z: u32 = {grid_z}u;
const CLUSTER_COUNT: u32 = {cluster_count}u;
const MAX_PER_CLUSTER: u32 = {max_per_cluster}u;

fn cluster_slice(depth: f32, near: f32, far: f32) -> u32 {{
    let d = clamp(depth, near, far);
    let k = floor(log(d / near) / log(far / near) * f32(GRID_Z));
    return u32(clamp(k, 0.0, f32(GRID_Z - 1u)));
}}

fn grid_xy_from_ndc(ndc: vec2<f32>) -> vec2<u32> {{
    let scaled = (ndc * 0.5 + vec2<f32>(0.5, 0.5)) * vec2<f32>(f32(GRID_X), f32(GRID_Y));
    return vec2<u32>(clamp(
        floor(scaled),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(f32(GRID_X - 1u), f32(GRID_Y - 1u)),
    ));
}}

fn cluster_index(x: u32, y: u32, z: u32) -> u32 {{
    return x + y * GRID_X + z * GRID_X * GRID_Y;
}}

@compute @workgroup_size({workgroup})
fn clear(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let i = gid.x;
    if (i < CLUSTER_COUNT) {{
        atomicStore(&counts[i], 0u);
    }}
}}

@compute @workgroup_size({workgroup})
fn scatter(@builtin(global_invocation_id) gid: vec3<u32>) {{
    let li = gid.x;
    let light_count = u32(camera.point_params.x + 0.5);
    if (li >= light_count) {{
        return;
    }}
    let light = lights[li];
    let center = light.pos_range.xyz;
    let radius = light.pos_range.w;
    if (!(radius > 0.0)) {{
        return;
    }}
    let near = max(camera.cluster_params.x, 1e-6);
    let far = max(camera.cluster_params.y, near * 1.001);
    let forward = normalize(camera.cam_forward);
    let depth = dot(center - camera.cam_pos, forward);
    if (depth + radius < near || depth - radius > far) {{
        return;
    }}
    let z_min = cluster_slice(max(depth - radius, near), near, far);
    let z_max = cluster_slice(min(depth + radius, far), near, far);
    var xy_min = vec2<u32>(0u, 0u);
    var xy_max = vec2<u32>(GRID_X - 1u, GRID_Y - 1u);
    if (depth - radius > 0.0) {{
        var ndc_min = vec2<f32>(1e30, 1e30);
        var ndc_max = vec2<f32>(-1e30, -1e30);
        var behind = false;
        for (var i: u32 = 0u; i < 8u; i = i + 1u) {{
            let corner = center + radius * vec3<f32>(
                select(-1.0, 1.0, (i & 1u) != 0u),
                select(-1.0, 1.0, (i & 2u) != 0u),
                select(-1.0, 1.0, (i & 4u) != 0u),
            );
            let clip = camera.view_proj * vec4<f32>(corner, 1.0);
            if (clip.w <= 1e-6) {{
                behind = true;
                break;
            }}
            let ndc = clip.xy / clip.w;
            ndc_min = min(ndc_min, ndc);
            ndc_max = max(ndc_max, ndc);
        }}
        if (!behind) {{
            if (any(ndc_max < vec2<f32>(-1.0, -1.0)) || any(ndc_min > vec2<f32>(1.0, 1.0))) {{
                return;
            }}
            xy_min = grid_xy_from_ndc(ndc_min);
            xy_max = grid_xy_from_ndc(ndc_max);
        }}
    }}
    for (var z: u32 = z_min; z <= z_max; z = z + 1u) {{
        for (var y: u32 = xy_min.y; y <= xy_max.y; y = y + 1u) {{
            for (var x: u32 = xy_min.x; x <= xy_max.x; x = x + 1u) {{
                let index = cluster_index(x, y, z);
                let slot = atomicAdd(&counts[index], 1u);
                if (slot < MAX_PER_CLUSTER) {{
                    indices[index * MAX_PER_CLUSTER + slot] = li;
                }}
            }}
        }}
    }}
}}
"#,
        grid_x = GRID_X,
        grid_y = GRID_Y,
        grid_z = GRID_Z,
        cluster_count = CLUSTER_COUNT,
        max_per_cluster = MAX_LIGHTS_PER_CLUSTER,
        workgroup = WORKGROUP,
    )
}

/// Cluster storage bindings and lookup helpers for a fragment shader module.
/// Scene-family modules bind them in group 0 starting at binding 3; the
/// deferred lighting pass starts at binding 6 (its G-buffer and camera take
/// bindings 0..5).
pub fn fragment_wgsl(base_binding: u32) -> String {
    format!(
        r#"
const REPAME_CLUSTER_GRID_X: u32 = {grid_x}u;
const REPAME_CLUSTER_GRID_Y: u32 = {grid_y}u;
const REPAME_CLUSTER_GRID_Z: u32 = {grid_z}u;
const REPAME_CLUSTER_MAX_LIGHTS: u32 = {max_per_cluster}u;

struct RepameClusterLight {{
    pos_range: vec4<f32>,
    color_intensity: vec4<f32>,
}};

@group(0) @binding({b0}) var<storage, read> repame_cluster_lights: array<RepameClusterLight>;
@group(0) @binding({b1}) var<storage, read> repame_cluster_counts: array<u32>;
@group(0) @binding({b2}) var<storage, read> repame_cluster_indices: array<u32>;

fn repame_cluster_slice(depth: f32) -> u32 {{
    let near = max(camera.cluster_params.x, 1e-6);
    let far = max(camera.cluster_params.y, near * 1.001);
    let d = clamp(depth, near, far);
    let k = floor(log(d / near) / log(far / near) * f32(REPAME_CLUSTER_GRID_Z));
    return u32(clamp(k, 0.0, f32(REPAME_CLUSTER_GRID_Z - 1u)));
}}

fn repame_cluster_at(world_pos: vec3<f32>) -> u32 {{
    let clip = camera.view_proj * vec4<f32>(world_pos, 1.0);
    let ndc = clip.xy / max(clip.w, 1e-6);
    let scaled = (ndc * 0.5 + vec2<f32>(0.5, 0.5))
        * vec2<f32>(f32(REPAME_CLUSTER_GRID_X), f32(REPAME_CLUSTER_GRID_Y));
    let xy = vec2<u32>(clamp(
        floor(scaled),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(f32(REPAME_CLUSTER_GRID_X - 1u), f32(REPAME_CLUSTER_GRID_Y - 1u)),
    ));
    let forward = normalize(camera.cam_forward);
    let depth = dot(world_pos - camera.cam_pos, forward);
    let z = repame_cluster_slice(depth);
    return xy.x + xy.y * REPAME_CLUSTER_GRID_X
        + z * REPAME_CLUSTER_GRID_X * REPAME_CLUSTER_GRID_Y;
}}
"#,
        grid_x = GRID_X,
        grid_y = GRID_Y,
        grid_z = GRID_Z,
        max_per_cluster = MAX_LIGHTS_PER_CLUSTER,
        b0 = base_binding,
        b1 = base_binding + 1,
        b2 = base_binding + 2,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exponential_slices_cover_the_clip_range() {
        let near = 0.1;
        let far = 500.0;
        assert_eq!(slice_from_depth(-10.0, near, far), 0);
        assert_eq!(slice_from_depth(near, near, far), 0);
        assert_eq!(slice_from_depth(far, near, far), GRID_Z - 1);
        assert_eq!(slice_from_depth(f32::INFINITY, near, far), 0);
        let mut prev = 0;
        for step in 0..1001 {
            let t = step as f32 / 1000.0;
            let depth = near * (far / near).powf(t);
            let slice = slice_from_depth(depth, near, far);
            assert!(slice >= prev, "slices are monotonic at depth {depth}");
            assert!(slice < GRID_Z);
            prev = slice;
        }
    }

    #[test]
    fn cluster_index_is_xyz_row_major() {
        assert_eq!(cluster_index(0, 0, 0), 0);
        assert_eq!(cluster_index(1, 0, 0), 1);
        assert_eq!(cluster_index(0, 1, 0), GRID_X);
        assert_eq!(
            cluster_index(GRID_X - 1, GRID_Y - 1, GRID_Z - 1),
            CLUSTER_COUNT - 1
        );
    }

    #[test]
    fn light_range_covers_sphere_samples() {
        use glam::camera::rh::proj::opengl::perspective;
        let near = 0.1;
        let far = 100.0;
        let view_proj = perspective(60f32.to_radians(), 16.0 / 9.0, near, far);
        let cam_pos = Vec3::ZERO;
        let forward = Vec3::new(0.0, 0.0, -1.0);
        let center = Vec3::new(0.5, 0.2, -12.0);
        let radius = 2.0;
        let range = light_cluster_range(center, radius, view_proj, cam_pos, forward, near, far)
            .expect("sphere in front of camera is clustered");
        for i in 0..64 {
            let a = i as f32;
            let dir =
                Vec3::new((a * 0.7).sin(), (a * 1.3).cos(), (a * 0.31).sin() + 0.2).normalize();
            let point = center + dir * radius * 0.95;
            let c = cluster_coords_at(point, view_proj, cam_pos, forward, near, far);
            assert!(
                c[0] >= range.min[0] && c[0] <= range.max[0],
                "{c:?} {range:?}"
            );
            assert!(
                c[1] >= range.min[1] && c[1] <= range.max[1],
                "{c:?} {range:?}"
            );
            assert!(
                c[2] >= range.min[2] && c[2] <= range.max[2],
                "{c:?} {range:?}"
            );
        }
    }

    #[test]
    fn lights_behind_or_outside_the_clip_are_handled() {
        use glam::camera::rh::proj::opengl::perspective;
        let view_proj = perspective(60f32.to_radians(), 1.0, 0.1, 100.0);
        let cam_pos = Vec3::ZERO;
        let forward = Vec3::new(0.0, 0.0, -1.0);
        let behind = light_cluster_range(
            Vec3::new(0.0, 0.0, 1.0),
            2.0,
            view_proj,
            cam_pos,
            forward,
            0.1,
            100.0,
        )
        .expect("sphere touching the camera covers the frustum");
        assert_eq!(behind.min[0], 0);
        assert_eq!(behind.max[0], GRID_X - 1);
        assert_eq!(behind.min[1], 0);
        assert_eq!(behind.max[1], GRID_Y - 1);
        assert!(
            light_cluster_range(
                Vec3::new(0.0, 0.0, 200.0),
                1.0,
                view_proj,
                cam_pos,
                forward,
                0.1,
                100.0,
            )
            .is_none(),
            "far behind the camera is culled"
        );
        assert!(
            light_cluster_range(
                Vec3::new(100.0, 0.0, -5.0),
                1.0,
                view_proj,
                cam_pos,
                forward,
                0.1,
                100.0,
            )
            .is_none(),
            "off-screen is culled"
        );
    }

    #[test]
    fn packed_lights_sanitize_invalid_entries() {
        use super::super::shadow::PointLight;
        let points = vec![
            PointLight {
                position: [1.0, 2.0, 3.0],
                color: [1.0, 0.5, 0.25],
                intensity: 4.0,
                range: 10.0,
                ..PointLight::default()
            },
            PointLight {
                position: [f32::NAN, 0.0, 0.0],
                intensity: 4.0,
                ..PointLight::default()
            },
            PointLight {
                intensity: f32::NAN,
                ..PointLight::default()
            },
        ];
        let packed = pack_lights(&points);
        assert_eq!(packed[0].pos_range, [1.0, 2.0, 3.0, 10.0]);
        assert_eq!(packed[0].color_intensity, [1.0, 0.5, 0.25, 4.0]);
        assert_eq!(packed[1].pos_range[3], 0.0);
        assert_eq!(packed[2].pos_range[3], 0.0);
    }

    #[test]
    fn capability_flags_gate_clusters() {
        assert_eq!(
            GpuClusters::from_downlevel_flags(wgpu::DownlevelFlags::all()),
            GpuClusters::Supported
        );
        assert_eq!(
            GpuClusters::from_downlevel_flags(wgpu::DownlevelFlags::COMPUTE_SHADERS),
            GpuClusters::Unsupported
        );
        assert_eq!(
            GpuClusters::from_downlevel_flags(
                wgpu::DownlevelFlags::COMPUTE_SHADERS | wgpu::DownlevelFlags::FRAGMENT_STORAGE
            ),
            GpuClusters::Supported
        );
    }

    #[test]
    fn scatter_wgsl_parses() {
        let src = scatter_wgsl();
        naga::front::wgsl::parse_str(&src).expect("scatter WGSL parses");
        assert!(src.contains("fn clear("));
        assert!(src.contains("fn scatter("));
        assert!(src.contains("atomicAdd(&counts[index], 1u)"));
    }
}
