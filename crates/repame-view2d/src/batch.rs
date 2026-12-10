//! GPU sprite batch: instanced textured quads as a [`WgpuCallback`].
//! Owns the atlas texture array and instance buffer. Feeds from
//! [`AtlasUpload`]s, draws through a caller-supplied camera matrix.
//!
//! ```ignore
//! let mut batch = SpriteBatch::new(BatchDesc::default());
//! batch.set_camera(screen_camera([1920.0, 1080.0]));
//! for s in &input.sprites {
//!     batch.push_sprite(s);
//! }
//! Embedded(Modifier::new().fill_max_size(), Callback::new(batch))
//! ```
//!
//! NOTE: World space is y-down (canvas/snapshot convention). Instance rows map
//! quad corners to world coords; the camera uniform maps world to clip.
//! Draw order is `z`-sorted stable (Bevy `z` semantics) *within* each blend
//! range, then ranges draw alpha, multiply, additive: push order across
//! blend modes is NOT preserved (an additive muzzle flash pushed under an
//! alpha smoke sprite still composites over it). Budget `z` knowing the
//! ranges reorder: interleaved alpha/additive scenes cannot rely on push
//! order across the blend boundary. Each batch id owns its pipelines in
//! `CallbackResources` (like `FullscreenPass`'s id map), so viewports +
//! minimaps coexist.
//!
//! Lighting: group(2) carries a light map, always bound (the identity map when
//! a batch names none), and the fragment shader consumes it as
//! `color * modulate * map.a + map.rgb`. Name one with
//! [`SpriteBatch::set_light_source`] and put a [`Light2dPass`] with the same id
//! and camera in the same scene and target; the light pass publishes its map
//! before any batch paints, whatever the node order.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use repose_render_wgpu::{CallbackRenderPass, CallbackResources, ScreenDescriptor, WgpuCallback};
use wgpu::util::DeviceExt;

use super::{SpriteBlend, SpriteInstance};

/// Texture sampling for atlas layers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextureFilter {
    /// Pixel-art crisp (nt default).
    #[default]
    Nearest,
    Linear,
}

/// Batch construction parameters. Pages map 1:1 onto array layers.
#[derive(Clone, Copy, Debug)]
pub struct BatchDesc {
    /// Square atlas layer edge in pixels.
    pub layer_size: u32,
    /// Array layer count (= max atlas pages).
    pub layers: u32,
    pub filter: TextureFilter,
    /// Atlas content generation behind the uploads.
    pub uploads_gen: u64,
}

impl Default for BatchDesc {
    fn default() -> Self {
        Self {
            layer_size: 2048,
            layers: 4,
            filter: TextureFilter::Nearest,
            uploads_gen: 0,
        }
    }
}

/// One pending atlas upload: blit `rgba` (tight `w`*`h`*4 bytes) into
/// `page` at (`x`, `y`). Built from a `repame-atlas` drain by the game.
#[derive(Clone, Debug)]
pub struct AtlasUpload {
    pub page: u32,
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
    pub rgba: Vec<u8>,
}

impl AtlasUpload {
    /// Bridge an atlas placement to a GPU upload. `rgba` must hold the
    /// sprite's pixels row-major, `w`*`h`*4 bytes; mismatches are dropped
    /// with a warning at `prepare` time.
    pub fn from_write(write: &repame_atlas::AtlasWrite, rgba: Vec<u8>) -> Self {
        Self {
            page: write.page,
            x: write.x,
            y: write.y,
            w: write.w,
            h: write.h,
            rgba,
        }
    }

    /// 1x1 white texel upload for [`repame_atlas::Atlas::ensure_white`]:
    /// pair with the drained write for the white key (usually 1x1 at the
    /// returned `x/y/page`). Sampling it gives solid tint (particles,
    /// untextured quads) instead of random atlas art.
    pub fn white(page: u32, x: u32, y: u32) -> Self {
        Self {
            page,
            x,
            y,
            w: 1,
            h: 1,
            rgba: vec![255, 255, 255, 255],
        }
    }

    /// White upload built straight from the drained [`repame_atlas::AtlasWrite`]
    /// for the white key.
    pub fn white_for(write: &repame_atlas::AtlasWrite) -> Self {
        Self {
            page: write.page,
            x: write.x,
            y: write.y,
            w: write.w.max(1),
            h: write.h.max(1),
            rgba: vec![255; write.w.max(1) as usize * write.h.max(1) as usize * 4],
        }
    }
}

/// Transform rows mapping quad corners (-0.5..0.5) to world coords,
/// honoring size, rotation, anchor, and mirror. Matches the canvas path
/// pixel-for-pixel at the default anchor: corner (-0.5,-0.5) lands on
/// `center - size / 2`.
pub fn instance_rows(
    center: [f32; 2],
    size: [f32; 2],
    rotation: f32,
    anchor: [f32; 2],
    flip_x: bool,
    flip_y: bool,
) -> ([f32; 4], [f32; 4]) {
    let (c, s) = (rotation.cos(), rotation.sin());
    let sx = if flip_x { -size[0] } else { size[0] };
    let sy = if flip_y { -size[1] } else { size[1] };
    // Normalized offset of the anchor from the quad middle: the anchor
    // point itself must land on `center`.
    let (ax, ay) = (0.5 - anchor[0], 0.5 - anchor[1]);
    (
        [c * sx, -s * sy, 0.0, center[0] + c * sx * ax - s * sy * ay],
        [s * sx, c * sy, 0.0, center[1] + s * sx * ax + c * sy * ay],
    )
}

/// UV rect for one cell of a sprite-sheet grid: `hframes` columns by
/// `vframes` rows, `frame` counted row-major from the top-left.
///
/// Returns `(uv_min, uv_max)` normalized to `0..1`, ready for
/// [`SpriteInstance`] `uv_min`/`uv_max`. The grid
/// covers the whole texture: cell `(col, row)` spans
/// `col/hframes..(col+1)/hframes` by `row/vframes..(row+1)/vframes`.
///
/// - Out-of-range `frame` values clamp to the last cell instead of
///   wrapping; advance the frame index with your animation clock.
/// - Degenerate grids (`hframes` or `vframes` of `0`) yield the full
///   texture, matching a single-frame sprite.
///
/// ```rust
/// use repame_view2d::{frame_uv, sprite_aabb};
///
/// // 4x2 sheet: frame 5 is column 1, row 1.
/// let (mn, mx) = frame_uv(4, 2, 5);
/// assert_eq!(mn, [0.25, 0.5]);
/// assert_eq!(mx, [0.5, 1.0]);
/// ```
pub fn frame_uv(hframes: u32, vframes: u32, frame: u32) -> ([f32; 2], [f32; 2]) {
    let hf = hframes.max(1);
    let vf = vframes.max(1);
    let f = frame.min(hf * vf - 1);
    let col = f % hf;
    let row = f / hf;
    (
        [col as f32 / hf as f32, row as f32 / vf as f32],
        [(col + 1) as f32 / hf as f32, (row + 1) as f32 / vf as f32],
    )
}

/// World-space axis-aligned bounds of a sprite quad.
///
/// Returns `([min_x, min_y], [max_x, max_y])` through the same
/// [`instance_rows`] math as the GPU batch, so the box matches the drawn
/// quad: exact for unrotated sprites, the outer box for rotated ones.
/// `flip_x`/`flip_y` do not change the box (mirroring preserves extents).
///
/// Useful for click hit-testing and layout: a press at world point `p`
/// hits the sprite when `min <= p <= max`.
///
/// ```rust
/// use repame_view2d::{frame_uv, sprite_aabb};
///
/// let (mn, mx) = sprite_aabb([400.0, 300.0], [64.0, 80.0], 0.0, [0.5, 0.5], false, false);
/// assert_eq!(mn, [368.0, 260.0]);
/// assert_eq!(mx, [432.0, 340.0]);
/// ```
pub fn sprite_aabb(
    center: [f32; 2],
    size: [f32; 2],
    rotation: f32,
    anchor: [f32; 2],
    flip_x: bool,
    flip_y: bool,
) -> ([f32; 2], [f32; 2]) {
    let (row0, row1) = instance_rows(center, size, rotation, anchor, flip_x, flip_y);
    let mut min = [f32::INFINITY, f32::INFINITY];
    let mut max = [f32::NEG_INFINITY, f32::NEG_INFINITY];
    for corner in [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]] {
        let x = row0[0] * corner[0] + row0[1] * corner[1] + row0[3];
        let y = row1[0] * corner[0] + row1[1] * corner[1] + row1[3];
        min[0] = min[0].min(x);
        min[1] = min[1].min(y);
        max[0] = max[0].max(x);
        max[1] = max[1].max(y);
    }
    (min, max)
}

/// Y-down orthographic camera: world (0,0) is the top-left of the
/// viewport, matching canvas orientation by construction. Standalone
/// batches and tests use this directly; viewport snapshots frame through
/// `fit_view_proj` (contain-fit + look) instead.
pub fn screen_camera(viewport_px: [f32; 2]) -> Mat4 {
    // Right-handed, 0..1 depth: matches wgpu NDC.
    glam::camera::rh::proj::directx::orthographic(
        0.0,
        viewport_px[0].max(1.0),
        viewport_px[1].max(1.0),
        0.0,
        -1000.0,
        1000.0,
    )
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BatchInstance {
    row0: [f32; 4],
    row1: [f32; 4],
    uv_min: [f32; 2],
    uv_max: [f32; 2],
    tint: [f32; 4],
    page: f32,
    z: f32,
    flags: u32,
    /// Half a texel in normalized UV, used to inset the UV rect to texel
    /// centres in the vertex shader. Zero disables the inset.
    texel: f32,
    /// Light layer to sample, resolved from the mask on push. `32` reads the
    /// identity layer.
    layer: u32,
}

// Locked to `shaders/sprite.wgsl::Instance` (row0@0, row1@16,
// uv_min@32, uv_max@40, tint@48, page@64, z@68, flags@72, texel@76,
// layer@80; stride 84).
// If this fires, update the WGSL offsets and the vertex buffer layout
// below together.
const _: () = assert!(size_of::<BatchInstance>() == 84);

/// Group 2 of the sprite shaders: the light map an instance's layer reads.
/// Matches the WGSL `Lightmap` struct (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LightmapUniform {
    /// `world * xform.xy + xform.zw` is the light map uv.
    xform: [f32; 4],
    /// rgb modulates the item colour before light; a is unused.
    modulate: [f32; 4],
    /// x: highest layer an instance may sample (the identity layer).
    layer: [u32; 4],
}

const _: () = assert!(size_of::<LightmapUniform>() == 48);

/// Identity light map: `(rgb = 0, a = 1)` on every texel, so an unlit batch
/// multiplies by one and adds nothing. Two layers because a one-layer array
/// texture is unsafe to sample on GL/ANGLE (see [`atlas_shape`]).
const IDENTITY_LIGHTMAP_LAYERS: u32 = 2;

/// Per-frame snapshot batch. `Send + Sync` so it can cross into the
/// compositor thread via [`repose_render_wgpu::Callback`].
///
/// Each batch id owns its pipelines/instances in `CallbackResources`
/// (like `FullscreenPass`'s id map). Re-keying the atlas (a new
/// [`BatchDesc`] or `uploads_gen`) drops its contents; the game re-fills
/// it with the uploads that came with the new descriptor.
pub struct SpriteBatch {
    id: String,
    desc: BatchDesc,
    camera: [[f32; 4]; 4],
    instances: Vec<BatchInstance>,
    static_instances: Vec<BatchInstance>,
    uploads: Vec<AtlasUpload>,
    light_source: Option<String>,
    light_modulate: [f32; 3],
}

impl SpriteBatch {
    pub fn new(desc: BatchDesc) -> Self {
        Self::with_id("sprite_batch.default", desc)
    }

    pub fn with_id(id: impl Into<String>, desc: BatchDesc) -> Self {
        Self {
            id: id.into(),
            desc,
            camera: Mat4::IDENTITY.to_cols_array_2d(),
            instances: Vec::new(),
            static_instances: Vec::new(),
            uploads: Vec::new(),
            light_source: None,
            light_modulate: [1.0, 1.0, 1.0],
        }
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn clear(&mut self) {
        self.instances.clear();
        self.static_instances.clear();
        self.uploads.clear();
    }

    pub fn len(&self) -> usize {
        self.instances.len()
    }

    pub fn is_empty(&self) -> bool {
        self.instances.is_empty()
    }

    /// View-projection matrix, y-down screen convention (see
    /// [`screen_camera`]).
    pub fn set_camera(&mut self, view_proj: Mat4) {
        self.camera = view_proj.to_cols_array_2d();
    }

    /// Queue atlas uploads, applied in the next `prepare`.
    pub fn upload(&mut self, upload: AtlasUpload) {
        self.uploads.push(upload);
    }

    /// Queue several uploads at once (per-frame atlas drains).
    pub fn extend_uploads(&mut self, uploads: impl IntoIterator<Item = AtlasUpload>) {
        self.uploads.extend(uploads);
    }

    /// Light every sprite in this batch from the light map of the
    /// [`Light2dPass`](crate::Light2dPass) with this id.
    ///
    /// The pass and the batch must share one camera
    /// ([`set_camera`](Self::set_camera) on both); the light map is published
    /// as a world-space rect, so a batch drawn into any rectangle of the same
    /// target lines up without further setup. A batch whose pass has not
    /// prepared yet draws unlit for that frame.
    pub fn set_light_source(&mut self, id: impl Into<String>) {
        self.light_source = Some(id.into());
    }

    /// Draw unlit: the identity light map, modulation ignored.
    pub fn clear_light_source(&mut self) {
        self.light_source = None;
    }

    /// Scene darkness for this batch: multiplies every sprite's colour before
    /// the light map adds light. `[1.0; 3]` (default) is neutral and `[0.0; 3]`
    /// is black; a batch with no light source ignores it. Values are clamped to
    /// `0..` and a non-finite channel falls back to `1.0`, so one bad frame
    /// cannot blacken or NaN the whole batch.
    pub fn set_light_modulate(&mut self, rgb: [f32; 3]) {
        self.light_modulate = rgb.map(|c| if c.is_finite() { c.max(0.0) } else { 1.0 });
    }

    /// Push one textured quad.
    #[allow(clippy::too_many_arguments)]
    pub fn push(
        &mut self,
        center: [f32; 2],
        size: [f32; 2],
        rotation: f32,
        anchor: [f32; 2],
        flip_x: bool,
        flip_y: bool,
        uv_min: [f32; 2],
        uv_max: [f32; 2],
        tint: [f32; 4],
        page: u32,
    ) {
        self.push_blended(
            center,
            size,
            rotation,
            anchor,
            flip_x,
            flip_y,
            uv_min,
            uv_max,
            tint,
            page,
            0.0,
            SpriteBlend::Alpha,
        );
    }

    /// Push one textured quad on an explicit light layer.
    #[allow(clippy::too_many_arguments)]
    pub fn push_masked(
        &mut self,
        center: [f32; 2],
        size: [f32; 2],
        rotation: f32,
        anchor: [f32; 2],
        flip_x: bool,
        flip_y: bool,
        uv_min: [f32; 2],
        uv_max: [f32; 2],
        tint: [f32; 4],
        page: u32,
        light_mask: u32,
    ) {
        self.push_blended_masked(
            center,
            size,
            rotation,
            anchor,
            flip_x,
            flip_y,
            uv_min,
            uv_max,
            tint,
            page,
            0.0,
            SpriteBlend::Alpha,
            light_mask,
        );
    }

    /// Push with explicit `z` + blend; lit by layer 0 (light mask `1`). Use
    /// [`Self::push_blended_masked`] to put the sprite on another layer.
    #[allow(clippy::too_many_arguments)]
    pub fn push_blended(
        &mut self,
        center: [f32; 2],
        size: [f32; 2],
        rotation: f32,
        anchor: [f32; 2],
        flip_x: bool,
        flip_y: bool,
        uv_min: [f32; 2],
        uv_max: [f32; 2],
        tint: [f32; 4],
        page: u32,
        z: f32,
        blend: SpriteBlend,
    ) {
        self.push_blended_masked(
            center, size, rotation, anchor, flip_x, flip_y, uv_min, uv_max, tint, page, z, blend, 1,
        );
    }

    /// Push with explicit `z`, blend, and light layer bits.
    #[allow(clippy::too_many_arguments)]
    pub fn push_blended_masked(
        &mut self,
        center: [f32; 2],
        size: [f32; 2],
        rotation: f32,
        anchor: [f32; 2],
        flip_x: bool,
        flip_y: bool,
        uv_min: [f32; 2],
        uv_max: [f32; 2],
        tint: [f32; 4],
        page: u32,
        z: f32,
        blend: SpriteBlend,
        light_mask: u32,
    ) {
        Self::push_instance(
            &mut self.instances,
            self.desc.layer_size,
            center,
            size,
            rotation,
            anchor,
            flip_x,
            flip_y,
            uv_min,
            uv_max,
            tint,
            page,
            z,
            blend,
            light_mask,
        );
    }

    /// Push a sprite that does not move between frames. Static instances
    /// upload to their own buffer only when their sorted content changes and
    /// draw before dynamic instances, so a mostly-static scene re-uploads
    /// only its movers.
    #[allow(clippy::too_many_arguments)]
    pub fn push_static(
        &mut self,
        center: [f32; 2],
        size: [f32; 2],
        rotation: f32,
        anchor: [f32; 2],
        flip_x: bool,
        flip_y: bool,
        uv_min: [f32; 2],
        uv_max: [f32; 2],
        tint: [f32; 4],
        page: u32,
    ) {
        Self::push_instance(
            &mut self.static_instances,
            self.desc.layer_size,
            center,
            size,
            rotation,
            anchor,
            flip_x,
            flip_y,
            uv_min,
            uv_max,
            tint,
            page,
            0.0,
            SpriteBlend::Alpha,
            1,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn push_instance(
        instances: &mut Vec<BatchInstance>,
        layer_size: u32,
        center: [f32; 2],
        size: [f32; 2],
        rotation: f32,
        anchor: [f32; 2],
        flip_x: bool,
        flip_y: bool,
        uv_min: [f32; 2],
        uv_max: [f32; 2],
        tint: [f32; 4],
        page: u32,
        z: f32,
        blend: SpriteBlend,
        light_mask: u32,
    ) {
        let (row0, row1) = instance_rows(center, size, rotation, anchor, flip_x, flip_y);
        let flags = match blend {
            SpriteBlend::Alpha => 0,
            SpriteBlend::Additive => 1,
            SpriteBlend::Multiply => 2,
        };
        instances.push(BatchInstance {
            row0,
            row1,
            uv_min,
            uv_max,
            tint,
            page: page as f32,
            z,
            flags,
            texel: 0.5 / layer_size.max(1) as f32,
            layer: light_mask.trailing_zeros(),
        });
    }

    /// Bridge a snapshot sprite into the batch.
    ///
    /// The atlas and the render target are both `Rgba8UnormSrgb`, so the
    /// sampled texel and the written pixel are already in linear space and
    /// the tint has to be linearized here; [`Self::push`] takes one
    /// directly.
    pub fn push_sprite(&mut self, s: &SpriteInstance) {
        self.push_blended_masked(
            [s.center.x, s.center.y],
            [s.size.x, s.size.y],
            s.rotation,
            [s.anchor.x, s.anchor.y],
            s.flip_x,
            s.flip_y,
            [s.uv_min.x, s.uv_min.y],
            [s.uv_max.x, s.uv_max.y],
            super::rgba8(s.color).to_linear(),
            s.page,
            s.z,
            s.blend,
            s.light_mask,
        );
    }

    /// Bridge a snapshot sprite that does not move between frames into the
    /// static range; see [`Self::push_static`].
    pub fn push_sprite_static(&mut self, s: &SpriteInstance) {
        Self::push_instance(
            &mut self.static_instances,
            self.desc.layer_size,
            [s.center.x, s.center.y],
            [s.size.x, s.size.y],
            s.rotation,
            [s.anchor.x, s.anchor.y],
            s.flip_x,
            s.flip_y,
            [s.uv_min.x, s.uv_min.y],
            [s.uv_max.x, s.uv_max.y],
            super::rgba8(s.color).to_linear(),
            s.page,
            s.z,
            s.blend,
            s.light_mask,
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct AtlasDescriptor {
    layer_size: u32,
    layers: u32,
    filter: TextureFilter,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct AtlasKey {
    descriptor: AtlasDescriptor,
    generation: u64,
}

struct AtlasLayout {
    tex_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
}

struct AtlasResources {
    texture: wgpu::Texture,
    tex_bind: wgpu::BindGroup,
    applied_gen: Arc<Mutex<Option<u64>>>,
    /// Generation already reported as unfilled, so the report lands once per
    /// generation rather than once per frame.
    starved_gen: Arc<Mutex<Option<u64>>>,
}

struct BatchEntry {
    key: (wgpu::TextureFormat, u32, u32, u32, TextureFilter),
    pipeline_alpha: wgpu::RenderPipeline,
    pipeline_multiply: wgpu::RenderPipeline,
    pipeline_additive: wgpu::RenderPipeline,
    corners: wgpu::Buffer,
    instances: wgpu::Buffer,
    instance_cap: usize,
    /// Sorted ranges: `0..alpha` alpha, `alpha..multiply_end` multiply,
    /// `multiply_end..total` additive.
    last_alpha: u32,
    last_multiply_end: u32,
    last_total: u32,
    camera: wgpu::Buffer,
    cam_bind: wgpu::BindGroup,
    atlas: Arc<AtlasResources>,
    atlas_key: AtlasKey,
    /// Per-batch light uniforms (world -> uv, modulate, layer clamp).
    light_uniform: wgpu::Buffer,
    /// Group 2 for the sprite pipelines: the light map this batch reads, or
    /// the shared identity map when it has no light source.
    light_bind: Arc<wgpu::BindGroup>,
    /// What `light_bind` was built from, so it is rebuilt only when the light
    /// map's texture changes (the rect rides in the uniform instead).
    light_key: Option<(String, u64)>,
    /// Whether the missing-light-map warning was already logged, so a broken
    /// setup is loud once instead of every frame.
    light_starved: bool,
    sorted_scratch: Vec<BatchInstance>,
    last_instances: Vec<BatchInstance>,
    last_camera: [[f32; 4]; 4],
    camera_uploaded: bool,
    stats_instances: usize,
    stats_uploaded_bytes: u64,
    stats_skipped_uploads: u64,
    stats_prepare_ms: f32,
    static_instances: wgpu::Buffer,
    static_cap: usize,
    static_last: Vec<BatchInstance>,
    static_last_alpha: u32,
    static_last_multiply_end: u32,
    static_last_total: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BatchStats {
    pub instances: usize,
    pub uploaded_bytes: u64,
    pub skipped_uploads: u64,
    pub prepare_ms: f32,
}

pub fn batch_stats(resources: &CallbackResources, id: &str) -> Option<BatchStats> {
    let all = resources.get::<BatchResources>()?;
    let entry = all.batches.get(id)?;
    Some(BatchStats {
        instances: entry.stats_instances,
        uploaded_bytes: entry.stats_uploaded_bytes,
        skipped_uploads: entry.stats_skipped_uploads,
        prepare_ms: entry.stats_prepare_ms,
    })
}

struct BatchResources {
    batches: HashMap<String, BatchEntry>,
    atlases: HashMap<AtlasKey, Arc<AtlasResources>>,
    layouts: HashMap<AtlasDescriptor, Arc<AtlasLayout>>,
    light_layout: wgpu::BindGroupLayout,
    light_sampler: wgpu::Sampler,
    /// Kept alive for `identity_bind`, which holds only the view.
    #[allow(dead_code)]
    identity_lightmap: wgpu::Texture,
    identity_bind: Arc<wgpu::BindGroup>,
}

impl BatchResources {
    fn prune_atlases(&mut self) {
        let live: HashSet<AtlasKey> = self.batches.values().map(|entry| entry.atlas_key).collect();
        self.atlases.retain(|key, _| live.contains(key));
    }
}

const CORNERS: &[f32] = &[
    -0.5, -0.5, //
    0.5, -0.5, //
    0.5, 0.5, //
    -0.5, -0.5, //
    0.5, 0.5, //
    -0.5, 0.5, //
];

fn sampler_desc(filter: TextureFilter) -> wgpu::SamplerDescriptor<'static> {
    let f = match filter {
        TextureFilter::Nearest => wgpu::FilterMode::Nearest,
        TextureFilter::Linear => wgpu::FilterMode::Linear,
    };
    let m = match filter {
        TextureFilter::Nearest => wgpu::MipmapFilterMode::Nearest,
        TextureFilter::Linear => wgpu::MipmapFilterMode::Linear,
    };
    wgpu::SamplerDescriptor {
        label: Some("sprite_batch_sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: f,
        min_filter: f,
        mipmap_filter: m,
        lod_min_clamp: 0.0,
        lod_max_clamp: 1.0,
        compare: None,
        anisotropy_clamp: 1,
        border_color: None,
    }
}

/// The atlas view dimension and the shader that matches it.
///
/// A single-layer atlas is a plain `D2` texture. GL/ANGLE (which is what a
/// browser actually hands wgpu) assumes `D2` for a one-layer texture and
/// misreports a `D2Array` view of it, after which sampling returns black and
/// every sprite disappears with no validation error anywhere. So a one-layer
/// atlas is never made an array in the first place.
pub(crate) fn atlas_shape(layers: u32) -> (wgpu::TextureViewDimension, bool) {
    if layers <= 1 {
        (wgpu::TextureViewDimension::D2, false)
    } else {
        (wgpu::TextureViewDimension::D2Array, true)
    }
}

pub(crate) fn sprite_shader(layers: u32) -> &'static str {
    if atlas_shape(layers).1 {
        include_str!("../shaders/sprite.wgsl")
    } else {
        include_str!("../shaders/sprite_single.wgsl")
    }
}

/// Group 2 layout shared by every batch: the light map array, its sampler, and
/// the per-batch light uniform.
fn create_light_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("sprite_batch_light_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    })
}

/// The identity light map every batch binds until it names a real one: a
/// `1x1` texel of `(rgb = 0, a = 1)`, which the sprite shader's
/// `color * modulate * a + rgb` turns into plain `color`.
fn create_identity_lightmap(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
) -> (wgpu::Texture, Arc<wgpu::BindGroup>) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("sprite_batch_identity_lightmap"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: IDENTITY_LIGHTMAP_LAYERS,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &[0, 0, 0, 255, 0, 0, 0, 255],
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4),
            rows_per_image: Some(1),
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: IDENTITY_LIGHTMAP_LAYERS,
        },
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    });
    let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("sprite_batch_identity_light"),
        contents: bytemuck::bytes_of(&LightmapUniform {
            xform: [0.0; 4],
            modulate: [1.0, 1.0, 1.0, 0.0],
            layer: [0; 4],
        }),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let sampler = device.create_sampler(&sampler_desc(TextureFilter::Nearest));
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sprite_batch_identity_light_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&sampler),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: uniform.as_entire_binding(),
            },
        ],
    });
    (texture, Arc::new(bind))
}

fn create_atlas_layout(device: &wgpu::Device, filter: TextureFilter, layers: u32) -> AtlasLayout {
    let (dimension, _) = atlas_shape(layers);
    let sampler = device.create_sampler(&sampler_desc(filter));
    let tex_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("sprite_batch_tex_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: dimension,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    });
    AtlasLayout {
        tex_layout,
        sampler,
    }
}

fn create_atlas(device: &wgpu::Device, key: AtlasKey, layout: &AtlasLayout) -> AtlasResources {
    let descriptor = key.descriptor;
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("sprite_batch_atlas"),
        size: wgpu::Extent3d {
            width: descriptor.layer_size,
            height: descriptor.layer_size,
            depth_or_array_layers: descriptor.layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let (dimension, _) = atlas_shape(descriptor.layers);
    let view = texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(dimension),
        ..Default::default()
    });
    let tex_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("sprite_batch_tex_bg"),
        layout: &layout.tex_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&layout.sampler),
            },
        ],
    });
    AtlasResources {
        texture,
        tex_bind,
        applied_gen: Arc::new(Mutex::new(None)),
        starved_gen: Arc::new(Mutex::new(None)),
    }
}

impl SpriteBatch {
    fn ensure_resources(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        screen: &ScreenDescriptor,
        resources: &mut CallbackResources,
    ) {
        let descriptor = AtlasDescriptor {
            layer_size: self.desc.layer_size,
            layers: self.desc.layers,
            filter: self.desc.filter,
        };
        let atlas_key = AtlasKey {
            descriptor,
            generation: self.desc.uploads_gen,
        };
        let key = (
            screen.target_format,
            screen.sample_count,
            self.desc.layer_size,
            self.desc.layers,
            self.desc.filter,
        );
        if resources.get::<BatchResources>().is_none() {
            let light_layout = create_light_layout(device);
            let (identity_lightmap, identity_bind) =
                create_identity_lightmap(device, queue, &light_layout);
            resources.insert(BatchResources {
                batches: HashMap::new(),
                atlases: HashMap::new(),
                layouts: HashMap::new(),
                light_layout,
                light_sampler: device.create_sampler(&sampler_desc(TextureFilter::Linear)),
                identity_lightmap,
                identity_bind,
            });
        }
        let layout = resources
            .get_mut::<BatchResources>()
            .expect("batch resources initialized")
            .layouts
            .entry(descriptor)
            .or_insert_with(|| {
                Arc::new(create_atlas_layout(
                    device,
                    descriptor.filter,
                    descriptor.layers,
                ))
            })
            .clone();
        let atlas = resources
            .get_mut::<BatchResources>()
            .expect("batch resources initialized")
            .atlases
            .entry(atlas_key)
            .or_insert_with(|| Arc::new(create_atlas(device, atlas_key, &layout)))
            .clone();
        let needs = resources
            .get::<BatchResources>()
            .expect("batch resources initialized")
            .batches
            .get(self.id.as_str())
            .is_none_or(|entry| entry.key != key);
        if !needs {
            if let Some(all) = resources.get_mut::<BatchResources>()
                && let Some(entry) = all.batches.get_mut(self.id.as_str())
            {
                entry.atlas = atlas;
                entry.atlas_key = atlas_key;
                all.prune_atlases();
            }
            return;
        }
        if resources
            .get::<BatchResources>()
            .is_some_and(|all| all.batches.contains_key(self.id.as_str()))
        {
            log::warn!(
                "sprite_batch[{}]: rebuilding pipeline for format/sample/descriptor change",
                self.id
            );
        }
        let light_layout = resources
            .get::<BatchResources>()
            .expect("batch resources initialized")
            .light_layout
            .clone();
        let light_uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sprite_batch_light_uniforms"),
            contents: bytemuck::bytes_of(&LightmapUniform {
                xform: [0.0; 4],
                modulate: [1.0, 1.0, 1.0, 0.0],
                layer: [0; 4],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let light_bind = resources
            .get::<BatchResources>()
            .expect("batch resources initialized")
            .identity_bind
            .clone();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sprite_batch"),
            source: wgpu::ShaderSource::Wgsl(sprite_shader(self.desc.layers).into()),
        });
        let corners = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sprite_batch_corners"),
            contents: bytemuck::cast_slice(CORNERS),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let camera = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sprite_batch_camera"),
            size: 64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let instances = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sprite_batch_instances"),
            size: (self.instances.len().max(1) * size_of::<BatchInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let static_instances = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sprite_batch_static_instances"),
            size: (self.static_instances.len().max(1) * size_of::<BatchInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cam_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sprite_batch_cam_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let cam_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sprite_batch_cam_bg"),
            layout: &cam_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera.as_entire_binding(),
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sprite_batch_pl"),
            bind_group_layouts: &[
                Some(&cam_layout),
                Some(&layout.tex_layout),
                Some(&light_layout),
            ],
            immediate_size: 0,
        });
        let vertex_buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: 8,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 0,
                    shader_location: 0,
                }],
            }),
            Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<BatchInstance>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &[
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x4,
                        offset: 0,
                        shader_location: 2,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x4,
                        offset: 16,
                        shader_location: 3,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x2,
                        offset: 32,
                        shader_location: 4,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x2,
                        offset: 40,
                        shader_location: 5,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x4,
                        offset: 48,
                        shader_location: 6,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32,
                        offset: 64,
                        shader_location: 7,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32,
                        offset: 68,
                        shader_location: 8,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Uint32,
                        offset: 72,
                        shader_location: 9,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32,
                        offset: 76,
                        shader_location: 10,
                    },
                    wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Uint32,
                        offset: 80,
                        shader_location: 11,
                    },
                ],
            }),
        ];
        let mk_pipeline = |label: &'static str, blend: wgpu::BlendState| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &vertex_buffers,
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: screen.target_format,
                        blend: Some(blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth24PlusStencil8,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: wgpu::StencilState {
                        front: wgpu::StencilFaceState {
                            compare: wgpu::CompareFunction::LessEqual,
                            ..Default::default()
                        },
                        back: wgpu::StencilFaceState {
                            compare: wgpu::CompareFunction::LessEqual,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: screen.sample_count,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview_mask: None,
                cache: None,
            })
        };
        let pipeline_alpha = mk_pipeline("sprite_batch_pipeline", wgpu::BlendState::ALPHA_BLENDING);
        let pipeline_multiply = mk_pipeline(
            "sprite_batch_pipeline_mul",
            wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Dst,
                    dst_factor: wgpu::BlendFactor::Zero,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent::OVER,
            },
        );
        let pipeline_additive = mk_pipeline(
            "sprite_batch_pipeline_add",
            wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::SrcAlpha,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            },
        );
        let entry = BatchEntry {
            key,
            pipeline_alpha,
            pipeline_multiply,
            pipeline_additive,
            corners,
            instances,
            instance_cap: self.instances.len().max(1),
            last_alpha: 0,
            last_multiply_end: 0,
            last_total: 0,
            camera,
            cam_bind,
            atlas,
            atlas_key,
            light_uniform,
            light_bind,
            light_key: None,
            light_starved: false,
            sorted_scratch: Vec::new(),
            last_instances: Vec::new(),
            last_camera: [[0.0; 4]; 4],
            camera_uploaded: false,
            stats_instances: 0,
            stats_uploaded_bytes: 0,
            stats_skipped_uploads: 0,
            stats_prepare_ms: 0.0,
            static_instances,
            static_cap: self.static_instances.len().max(1),
            static_last: Vec::new(),
            static_last_alpha: 0,
            static_last_multiply_end: 0,
            static_last_total: 0,
        };
        resources
            .get_mut::<BatchResources>()
            .expect("batch resources initialized")
            .batches
            .insert(self.id.clone(), entry);
        resources
            .get_mut::<BatchResources>()
            .expect("batch resources initialized")
            .prune_atlases();
    }

    /// Record this batch's instance counts after uploading. Split out so
    /// sibling payloads (e.g. viewport views rebuilding the batch per
    /// frame) can share one prepared pipeline.
    fn finish_prepare(
        &self,
        alpha: u32,
        multiply_end: u32,
        total: u32,
        resources: &mut CallbackResources,
    ) {
        if let Some(all) = resources.get_mut::<BatchResources>()
            && let Some(res) = all.batches.get_mut(self.id.as_str())
        {
            res.last_alpha = alpha;
            res.last_multiply_end = multiply_end;
            res.last_total = total;
        }
    }

    /// Point this batch at the light map the renderer's `finish_prepare` hook
    /// makes visible after every `prepare` has run, so scene order between a
    /// light pass and its consumers does not matter.
    ///
    /// Runs on the renderer's `finish_prepare`; also safe to call directly.
    pub fn resolve_lightmap(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        resources: &mut CallbackResources,
    ) {
        let source = self.light_source.as_deref();
        let info = source.and_then(|id| super::lightpass::lookup_lightmap(resources, id));
        let Some(all) = resources.get_mut::<BatchResources>() else {
            return;
        };
        let Some(res) = all.batches.get_mut(self.id.as_str()) else {
            return;
        };
        if let Some(id) = source
            && info.is_none()
            && !res.light_starved
        {
            res.light_starved = true;
            log::warn!(
                "sprite_batch[{}]: no light map published by pass '{id}'; drawing unlit. \
                 The pass must be in the same scene and render into the same target as this batch.",
                self.id
            );
        }
        if info.is_some() {
            res.light_starved = false;
        }
        let key = match (&info, source) {
            (Some(info), Some(id)) => Some((id.to_string(), info.generation)),
            _ => None,
        };
        if res.light_key != key {
            res.light_key = key;
            res.light_bind = match &info {
                Some(info) => Arc::new(device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("sprite_batch_light_bg"),
                    layout: &all.light_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&info.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&all.light_sampler),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: res.light_uniform.as_entire_binding(),
                        },
                    ],
                })),
                None => all.identity_bind.clone(),
            };
        }
        // The world rect moves with the camera, so the uv transform is written
        // every frame; the bind group only changes when the map is recreated.
        let uniform = match &info {
            Some(info) => LightmapUniform {
                xform: [
                    1.0 / info.world_rect[2],
                    1.0 / info.world_rect[3],
                    -info.world_rect[0] / info.world_rect[2],
                    -info.world_rect[1] / info.world_rect[3],
                ],
                modulate: [
                    self.light_modulate[0],
                    self.light_modulate[1],
                    self.light_modulate[2],
                    0.0,
                ],
                layer: [info.layer_clamp, 0, 0, 0],
            },
            None => LightmapUniform {
                xform: [0.0; 4],
                modulate: [1.0, 1.0, 1.0, 0.0],
                layer: [0; 4],
            },
        };
        queue.write_buffer(&res.light_uniform, 0, bytemuck::bytes_of(&uniform));
    }

    fn blend_group(flags: u32) -> u32 {
        match flags {
            1 => 2, // additive last
            2 => 1, // multiply middle
            _ => 0, // alpha first
        }
    }

    /// Painter's order within one blend range: `z` ascending, with the
    /// push index breaking ties (stable for the producer's draw order).
    /// Across ranges the blend group dominates: all alpha draws before any
    /// multiply, all multiply before any additive, regardless of `z` or
    /// push order.
    /// `page` must NEVER participate: atlas page is a packing accident,
    /// and sorting on it reorders same-z sprites (bandit guns under
    /// bodies, bullet layers misaligned, camp floors over the vortex).
    fn sort_instances(v: &mut [BatchInstance]) {
        v.sort_by(|a, b| {
            Self::blend_group(a.flags)
                .cmp(&Self::blend_group(b.flags))
                .then_with(|| a.z.total_cmp(&b.z))
        });
    }

    fn blend_ranges(v: &[BatchInstance]) -> (u32, u32) {
        let alpha = v
            .iter()
            .take_while(|i| Self::blend_group(i.flags) == 0)
            .count() as u32;
        let multiply_end = alpha
            + v[alpha as usize..]
                .iter()
                .take_while(|i| Self::blend_group(i.flags) == 1)
                .count() as u32;
        (alpha, multiply_end)
    }

    #[cfg(test)]
    fn sorted_instances(&self) -> (Vec<BatchInstance>, u32, u32) {
        let mut v = self.instances.clone();
        Self::sort_instances(&mut v);
        let (alpha, multiply_end) = Self::blend_ranges(&v);
        (v, alpha, multiply_end)
    }

    /// Game-owned passes can drive this batch into their OWN
    /// render target instead.
    pub fn prepare_with_uploads(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _encoder: &mut wgpu::CommandEncoder,
        screen: &ScreenDescriptor,
        resources: &mut CallbackResources,
        uploads: &[AtlasUpload],
    ) -> Vec<wgpu::CommandBuffer> {
        self.ensure_resources(device, queue, screen, resources);
        let prepare_start = web_time::Instant::now();
        let Some(all) = resources.get_mut::<BatchResources>() else {
            return Vec::new();
        };
        let Some(res) = all.batches.get_mut(self.id.as_str()) else {
            return Vec::new();
        };
        res.sorted_scratch.clear();
        res.sorted_scratch.extend_from_slice(&self.static_instances);
        Self::sort_instances(&mut res.sorted_scratch);
        let (static_alpha, static_multiply_end) = Self::blend_ranges(&res.sorted_scratch);
        let static_total = res.sorted_scratch.len() as u32;
        if res.sorted_scratch.len() > res.static_cap {
            let new_cap = res.sorted_scratch.len().next_power_of_two().max(64);
            res.static_instances = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sprite_batch_static_instances"),
                size: (new_cap * size_of::<BatchInstance>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            res.static_cap = new_cap;
            res.static_last.clear();
        }
        let static_dirty = bytemuck::cast_slice::<BatchInstance, u8>(&res.static_last)
            != bytemuck::cast_slice::<BatchInstance, u8>(&res.sorted_scratch);
        let mut uploaded_bytes: u64 = 0;
        if static_dirty {
            if !res.sorted_scratch.is_empty() {
                queue.write_buffer(
                    &res.static_instances,
                    0,
                    bytemuck::cast_slice(&res.sorted_scratch),
                );
                uploaded_bytes += (res.sorted_scratch.len() * size_of::<BatchInstance>()) as u64;
            }
            res.static_last.clear();
            res.static_last.extend_from_slice(&res.sorted_scratch);
        }
        res.static_last_alpha = static_alpha;
        res.static_last_multiply_end = static_multiply_end;
        res.static_last_total = static_total;

        res.sorted_scratch.clear();
        res.sorted_scratch.extend_from_slice(&self.instances);
        Self::sort_instances(&mut res.sorted_scratch);
        let (alpha, multiply_end) = Self::blend_ranges(&res.sorted_scratch);
        let total = res.sorted_scratch.len() as u32;

        if res.sorted_scratch.len() > res.instance_cap {
            let new_cap = res.sorted_scratch.len().next_power_of_two().max(64);
            res.instances = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sprite_batch_instances"),
                size: (new_cap * size_of::<BatchInstance>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            res.instance_cap = new_cap;
            res.last_instances.clear();
        }
        let camera_dirty = !res.camera_uploaded || res.last_camera != self.camera;
        if camera_dirty {
            queue.write_buffer(
                &res.camera,
                0,
                bytemuck::cast_slice(&[CameraUniform {
                    view_proj: self.camera,
                }]),
            );
            res.last_camera = self.camera;
            res.camera_uploaded = true;
        }
        let instances_dirty = bytemuck::cast_slice::<BatchInstance, u8>(&res.last_instances)
            != bytemuck::cast_slice::<BatchInstance, u8>(&res.sorted_scratch);
        res.stats_instances = static_total as usize + res.sorted_scratch.len();
        if instances_dirty {
            if !res.sorted_scratch.is_empty() {
                queue.write_buffer(&res.instances, 0, bytemuck::cast_slice(&res.sorted_scratch));
            }
            res.stats_uploaded_bytes =
                uploaded_bytes + (res.sorted_scratch.len() * size_of::<BatchInstance>()) as u64;
            res.last_instances.clear();
            res.last_instances.extend_from_slice(&res.sorted_scratch);
        } else {
            res.stats_skipped_uploads += 1;
            res.stats_uploaded_bytes = uploaded_bytes;
        }
        let atlas = res.atlas.clone();
        // The atlas trails `desc.uploads_gen` until the generation's uploads
        // have been written, and it cannot be drawn from before then.
        let atlas_behind = atlas
            .applied_gen
            .lock()
            .map(|generation| *generation != Some(self.desc.uploads_gen))
            .unwrap_or(true);
        if atlas_behind && uploads.is_empty() {
            self.report_atlas_starved(&atlas);
            res.stats_prepare_ms =
                (web_time::Instant::now() - prepare_start).as_secs_f32() * 1000.0;
            self.finish_prepare(alpha, multiply_end, total, resources);
            return Vec::new();
        }
        let mut wrote_any = false;
        for up in uploads {
            if !atlas_behind {
                continue;
            }
            let expected = up.w as usize * up.h as usize * 4;
            if up.page >= self.desc.layers
                || up.x + up.w > self.desc.layer_size
                || up.y + up.h > self.desc.layer_size
                || up.rgba.len() != expected
            {
                log::warn!(
                    "sprite_batch: dropping out-of-range upload page={} {}x{}+{}+{} ({} bytes)",
                    up.page,
                    up.w,
                    up.h,
                    up.x,
                    up.y,
                    up.rgba.len()
                );
                continue;
            }
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &atlas.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: up.x,
                        y: up.y,
                        z: up.page,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                &up.rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(up.w * 4),
                    rows_per_image: Some(up.h),
                },
                wgpu::Extent3d {
                    width: up.w,
                    height: up.h,
                    depth_or_array_layers: 1,
                },
            );
            wrote_any = true;
        }
        if atlas_behind
            && wrote_any
            && let Ok(mut generation) = atlas.applied_gen.lock()
        {
            *generation = Some(self.desc.uploads_gen);
        }
        res.stats_prepare_ms = (web_time::Instant::now() - prepare_start).as_secs_f32() * 1000.0;
        self.finish_prepare(alpha, multiply_end, total, resources);
        Vec::new()
    }

    /// The atlas trails its descriptor and nothing is queued to fill it, so the
    /// batch draws nothing at all.
    fn report_atlas_starved(&self, atlas: &AtlasResources) {
        let Ok(mut reported) = atlas.starved_gen.lock() else {
            return;
        };
        if *reported == Some(self.desc.uploads_gen) {
            return;
        }
        *reported = Some(self.desc.uploads_gen);
        log::error!(
            "sprite_batch[{}]: atlas generation {} is unfilled and no uploads arrived, \
             drawing nothing; pass that generation's uploads on every frame until \
             the batch applies them, because the first frame carrying them may be \
             built before the view is prepared and then discarded",
            self.id,
            self.desc.uploads_gen
        );
    }
}

trait BatchRenderPass {
    fn set_bind_group(&mut self, index: u32, bind_group: &wgpu::BindGroup, offsets: &[u32]);
    fn set_vertex_buffer(&mut self, slot: u32, buffer: wgpu::BufferSlice<'_>);
    fn set_pipeline(&mut self, pipeline: &wgpu::RenderPipeline);
    fn draw(&mut self, vertices: std::ops::Range<u32>, instances: std::ops::Range<u32>);
}

impl BatchRenderPass for wgpu::RenderPass<'_> {
    fn set_bind_group(&mut self, index: u32, bind_group: &wgpu::BindGroup, offsets: &[u32]) {
        self.set_bind_group(index, bind_group, offsets);
    }

    fn set_vertex_buffer(&mut self, slot: u32, buffer: wgpu::BufferSlice<'_>) {
        self.set_vertex_buffer(slot, buffer);
    }

    fn set_pipeline(&mut self, pipeline: &wgpu::RenderPipeline) {
        self.set_pipeline(pipeline);
    }

    fn draw(&mut self, vertices: std::ops::Range<u32>, instances: std::ops::Range<u32>) {
        self.draw(vertices, instances);
    }
}

impl BatchRenderPass for CallbackRenderPass<'_, '_> {
    fn set_bind_group(&mut self, index: u32, bind_group: &wgpu::BindGroup, offsets: &[u32]) {
        self.set_bind_group(index, bind_group, offsets);
    }

    fn set_vertex_buffer(&mut self, slot: u32, buffer: wgpu::BufferSlice<'_>) {
        self.set_vertex_buffer(slot, buffer);
    }

    fn set_pipeline(&mut self, pipeline: &wgpu::RenderPipeline) {
        self.set_pipeline(pipeline);
    }

    fn draw(&mut self, vertices: std::ops::Range<u32>, instances: std::ops::Range<u32>) {
        self.draw(vertices, instances);
    }
}

fn draw_batch_with_pass<P: BatchRenderPass>(
    id: &str,
    rpass: &mut P,
    resources: &CallbackResources,
) {
    let Some(all) = resources.get::<BatchResources>() else {
        return;
    };
    let Some(res) = all.batches.get(id) else {
        return;
    };
    if res.last_total == 0 && res.static_last_total == 0 {
        return;
    }
    rpass.set_bind_group(0, &res.cam_bind, &[]);
    rpass.set_bind_group(1, &res.atlas.tex_bind, &[]);
    rpass.set_bind_group(2, res.light_bind.as_ref(), &[]);
    rpass.set_vertex_buffer(0, res.corners.slice(..));
    if res.static_last_total > 0 {
        rpass.set_vertex_buffer(1, res.static_instances.slice(..));
        if res.static_last_alpha > 0 {
            rpass.set_pipeline(&res.pipeline_alpha);
            rpass.draw(0..6, 0..res.static_last_alpha);
        }
        if res.static_last_multiply_end > res.static_last_alpha {
            rpass.set_pipeline(&res.pipeline_multiply);
            rpass.draw(0..6, res.static_last_alpha..res.static_last_multiply_end);
        }
        if res.static_last_total > res.static_last_multiply_end {
            rpass.set_pipeline(&res.pipeline_additive);
            rpass.draw(0..6, res.static_last_multiply_end..res.static_last_total);
        }
    }
    rpass.set_vertex_buffer(1, res.instances.slice(..));
    if res.last_alpha > 0 {
        rpass.set_pipeline(&res.pipeline_alpha);
        rpass.draw(0..6, 0..res.last_alpha);
    }
    if res.last_multiply_end > res.last_alpha {
        rpass.set_pipeline(&res.pipeline_multiply);
        rpass.draw(0..6, res.last_alpha..res.last_multiply_end);
    }
    if res.last_total > res.last_multiply_end {
        rpass.set_pipeline(&res.pipeline_additive);
        rpass.draw(0..6, res.last_multiply_end..res.last_total);
    }
}

/// Draw the prepared batch for one id. Shared by [`SpriteBatch`] and
/// viewport payloads so all GPU consumers issue identical draw calls.
pub fn draw_batch_with_id(
    id: &str,
    rpass: &mut wgpu::RenderPass<'_>,
    resources: &CallbackResources,
) {
    draw_batch_with_pass(id, rpass, resources);
}

pub(crate) fn draw_batch_with_id_callback(
    id: &str,
    rpass: &mut CallbackRenderPass<'_, '_>,
    resources: &CallbackResources,
) {
    draw_batch_with_pass(id, rpass, resources);
}

/// Draw the default batch (backward compat for single-batch apps).
pub fn draw_batch(rpass: &mut wgpu::RenderPass<'_>, resources: &CallbackResources) {
    draw_batch_with_id("sprite_batch.default", rpass, resources);
}

impl WgpuCallback for SpriteBatch {
    fn resource_key(&self) -> Option<&str> {
        Some(super::lightpass::SHARED_CALLBACK_KEY)
    }

    fn resource_type_id(&self) -> std::any::TypeId {
        std::any::TypeId::of::<super::lightpass::LightScope>()
    }

    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        screen: &ScreenDescriptor,
        resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        self.prepare_with_uploads(device, queue, encoder, screen, resources, &self.uploads)
    }

    fn finish_prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _encoder: &mut wgpu::CommandEncoder,
        _screen: &ScreenDescriptor,
        resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        self.resolve_lightmap(device, queue, resources);
        Vec::new()
    }

    fn paint(
        &self,
        _info: repose_core::PaintCallbackInfo,
        rpass: &mut CallbackRenderPass<'_, '_>,
        resources: &CallbackResources,
    ) {
        draw_batch_with_id_callback(self.id.as_str(), rpass, resources);
    }
}

/// One view's worth of atlas draws: the sprite rows for this frame plus the
/// shared atlas uploads. Each scene node owns its frame, so several views can
/// batch from one atlas without sharing (and clobbering) one batch; the pixel
/// data itself rides an `Arc` and is never cloned.
pub struct BatchFrame {
    batch: SpriteBatch,
    uploads: std::sync::Arc<[AtlasUpload]>,
}

impl BatchFrame {
    pub fn new(batch: SpriteBatch, uploads: std::sync::Arc<[AtlasUpload]>) -> Self {
        Self { batch, uploads }
    }

    pub fn node(self, rect: repose_core::Rect) -> repose_core::SceneNode {
        repose_core::SceneNode::Callback {
            rect,
            payload: repose_render_wgpu::Callback::new(self),
        }
    }
}

impl WgpuCallback for BatchFrame {
    fn resource_key(&self) -> Option<&str> {
        Some(super::lightpass::SHARED_CALLBACK_KEY)
    }

    fn resource_type_id(&self) -> std::any::TypeId {
        std::any::TypeId::of::<super::lightpass::LightScope>()
    }

    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        screen: &ScreenDescriptor,
        resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        self.batch
            .prepare_with_uploads(device, queue, encoder, screen, resources, &self.uploads)
    }

    fn finish_prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _encoder: &mut wgpu::CommandEncoder,
        _screen: &ScreenDescriptor,
        resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        self.batch.resolve_lightmap(device, queue, resources);
        Vec::new()
    }

    fn paint(
        &self,
        _info: repose_core::PaintCallbackInfo,
        rpass: &mut CallbackRenderPass<'_, '_>,
        resources: &CallbackResources,
    ) {
        draw_batch_with_id_callback(&self.batch.id, rpass, resources);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn apply(rows: ([f32; 4], [f32; 4]), corner: [f32; 2]) -> [f32; 2] {
        let (r0, r1) = rows;
        [
            r0[0] * corner[0] + r0[1] * corner[1] + r0[3],
            r1[0] * corner[0] + r1[1] * corner[1] + r1[3],
        ]
    }

    #[test]
    fn default_rows_match_canvas_top_left() {
        let rows = instance_rows([400.0, 300.0], [64.0, 80.0], 0.0, [0.5, 0.5], false, false);
        let tl = apply(rows, [-0.5, -0.5]);
        let br = apply(rows, [0.5, 0.5]);
        assert_eq!(tl, [368.0, 260.0]);
        assert_eq!(br, [432.0, 340.0]);
    }

    #[test]
    fn frame_uv_indexes_row_major() {
        // 4x2 sheet: frame 5 is column 1, row 1.
        let (mn, mx) = frame_uv(4, 2, 5);
        assert_eq!(mn, [0.25, 0.5]);
        assert_eq!(mx, [0.5, 1.0]);
        // First cell starts at the origin; clamping holds the last cell.
        assert_eq!(frame_uv(4, 2, 0).0, [0.0, 0.0]);
        assert_eq!(frame_uv(4, 2, 99), frame_uv(4, 2, 7));
        assert_eq!(frame_uv(0, 0, 3), ([0.0, 0.0], [1.0, 1.0]));
    }

    #[test]
    fn sprite_aabb_matches_unrotated_quad() {
        let (mn, mx) = sprite_aabb([400.0, 300.0], [64.0, 80.0], 0.0, [0.5, 0.5], false, false);
        assert_eq!(mn, [368.0, 260.0]);
        assert_eq!(mx, [432.0, 340.0]);
        // A quarter turn swaps the footprint: 64x80 becomes 80x64.
        let (mn, mx) = sprite_aabb(
            [0.0, 0.0],
            [64.0, 80.0],
            std::f32::consts::FRAC_PI_2,
            [0.5, 0.5],
            false,
            false,
        );
        assert!((mn[0] + 40.0).abs() < 1e-4 && (mn[1] + 32.0).abs() < 1e-4);
        assert!((mx[0] - 40.0).abs() < 1e-4 && (mx[1] - 32.0).abs() < 1e-4);
    }

    #[test]
    fn quarter_turn_rotates_footprint() {
        let rows = instance_rows(
            [0.0, 0.0],
            [64.0, 80.0],
            std::f32::consts::FRAC_PI_2,
            [0.5, 0.5],
            false,
            false,
        );
        // Local top-left (-32,-40) rotates to (40,-32) in y-down space.
        let p = apply(rows, [-0.5, -0.5]);
        assert!(
            (p[0] - 40.0).abs() < 1e-4 && (p[1] + 32.0).abs() < 1e-4,
            "got {p:?}"
        );
    }

    #[test]
    fn top_left_anchor_pins_corner() {
        let rows = instance_rows([100.0, 100.0], [64.0, 80.0], 0.0, [0.0, 0.0], false, false);
        let tl = apply(rows, [-0.5, -0.5]);
        assert_eq!(tl, [100.0, 100.0]);
    }

    #[test]
    fn flip_x_mirrors_around_anchor() {
        let plain = instance_rows([0.0, 0.0], [64.0, 8.0], 0.0, [0.5, 0.5], false, false);
        let flipped = instance_rows([0.0, 0.0], [64.0, 8.0], 0.0, [0.5, 0.5], true, false);
        let a = apply(plain, [-0.5, 0.0]);
        let b = apply(flipped, [-0.5, 0.0]);
        assert_eq!(a, [-32.0, 0.0]);
        assert_eq!(b, [32.0, 0.0]);
    }

    #[test]
    fn screen_camera_is_y_down() {
        let cam = screen_camera([800.0, 600.0]);
        let top_left = cam.project_point3(glam::Vec3::new(0.0, 0.0, 0.0));
        let bottom_right = cam.project_point3(glam::Vec3::new(800.0, 600.0, 0.0));
        let center = cam.project_point3(glam::Vec3::new(400.0, 300.0, 0.0));
        // NDC y-up: screen top is +1, screen bottom is -1.
        assert!((top_left.x + 1.0).abs() < 1e-5 && (top_left.y - 1.0).abs() < 1e-5);
        assert!((bottom_right.x - 1.0).abs() < 1e-5 && (bottom_right.y + 1.0).abs() < 1e-5);
        assert!(center.x.abs() < 1e-5 && center.y.abs() < 1e-5);
    }

    #[test]
    fn push_sprite_bridges_snapshot_fields() {
        let mut batch = SpriteBatch::new(BatchDesc::default());
        batch.push_sprite(&SpriteInstance {
            center: glam::Vec2::new(10.0, 20.0),
            size: glam::Vec2::new(4.0, 6.0),
            uv_min: glam::Vec2::new(0.25, 0.5),
            uv_max: glam::Vec2::new(0.5, 0.75),
            color: [1.0, 0.5, 0.25, 0.8],
            page: 3,
            ..Default::default()
        });
        assert_eq!(batch.len(), 1);
        let inst = batch.instances[0];
        assert_eq!(inst.uv_min, [0.25, 0.5]);
        assert_eq!(inst.uv_max, [0.5, 0.75]);
        // The snapshot tint is display-referred; the batch linearizes it.
        assert_eq!(
            inst.tint,
            crate::rgba8([1.0, 0.5, 0.25, 0.8]).to_linear(),
            "tint reaches the batch in linear space"
        );
        assert_eq!(inst.page, 3.0);
        // Default anchor centers: top-left at (8, 17).
        let p = apply((inst.row0, inst.row1), [-0.5, -0.5]);
        assert_eq!(p, [8.0, 17.0]);
        assert_eq!(inst.layer, 0, "sprites default to light layer 0");
    }

    #[test]
    fn z_and_blend_sort_into_ranges() {
        use super::super::SpriteBlend;
        let mut batch = SpriteBatch::with_id("test.sort", BatchDesc::default());
        let quad = |z: f32, blend: SpriteBlend| SpriteInstance {
            center: glam::Vec2::new(0.0, 0.0),
            size: glam::Vec2::new(1.0, 1.0),
            z,
            blend,
            ..Default::default()
        };
        batch.push_sprite(&quad(5.0, SpriteBlend::Alpha));
        batch.push_sprite(&quad(1.0, SpriteBlend::Additive));
        batch.push_sprite(&quad(3.0, SpriteBlend::Multiply));
        batch.push_sprite(&quad(2.0, SpriteBlend::Alpha));
        batch.push_sprite(&quad(0.0, SpriteBlend::Multiply));
        let (sorted, alpha, mul_end) = batch.sorted_instances();
        assert_eq!((alpha, mul_end, sorted.len() as u32), (2, 4, 5));
        assert_eq!([sorted[0].z, sorted[1].z], [2.0, 5.0]);
        assert_eq!([sorted[2].z, sorted[3].z], [0.0, 3.0]);
        assert_eq!(sorted[4].z, 1.0);
        assert_eq!(sorted[4].flags, 1);
    }

    /// Atlas page is a packing accident, not a draw key: same-z
    /// same-blend sprites keep push order regardless of page (bandit
    /// guns over bodies, bullet layers aligned, camp floors under the
    /// vortex — all same-z pairs the old page tiebreak reordered).
    #[test]
    fn same_z_keeps_push_order_across_pages() {
        use super::super::SpriteBlend;
        let mut batch = SpriteBatch::with_id("test.pages", BatchDesc::default());
        let quad = |page: u32| SpriteInstance {
            center: glam::Vec2::new(0.0, 0.0),
            size: glam::Vec2::new(1.0, 1.0),
            z: 0.0,
            blend: SpriteBlend::Alpha,
            page,
            ..Default::default()
        };
        batch.push_sprite(&quad(1));
        batch.push_sprite(&quad(0));
        let (sorted, _, _) = batch.sorted_instances();
        assert_eq!([sorted[0].page, sorted[1].page], [1.0, 0.0]);
    }

    #[test]
    fn white_upload_is_1x1_white() {
        let up = AtlasUpload::white(2, 5, 7);
        assert_eq!((up.page, up.x, up.y, up.w, up.h), (2, 5, 7, 1, 1));
        assert_eq!(up.rgba, vec![255, 255, 255, 255]);
    }

    #[test]
    fn single_layer_atlas_draws_tinted_sprites() {
        // A one-layer atlas must be a plain D2 texture, not a one-element
        // D2Array: GL/ANGLE assumes D2 for it and then samples the array view
        // as black, which silently erases every sprite with no validation
        // error. Guards the shape choice for the layout, the view and the
        // shader together, since they only agree as a set.
        assert_eq!(
            crate::batch::atlas_shape(1),
            (wgpu::TextureViewDimension::D2, false)
        );
        assert_eq!(
            crate::batch::atlas_shape(4),
            (wgpu::TextureViewDimension::D2Array, true)
        );
        assert!(
            crate::batch::sprite_shader(1)
                .contains("@group(1) @binding(0) var atlas: texture_2d<f32>")
                && !crate::batch::sprite_shader(1)
                    .contains("@group(1) @binding(0) var atlas: texture_2d_array"),
            "single-layer shader samples a 2d atlas"
        );
        assert!(
            crate::batch::sprite_shader(4)
                .contains("@group(1) @binding(0) var atlas: texture_2d_array"),
            "multi-layer shader samples an array atlas"
        );
        // The light map is an array in both variants; a one-layer light map
        // would hit the same GL/ANGLE trap, so batches always allocate two.
        assert!(
            crate::batch::sprite_shader(1)
                .contains("@group(2) @binding(0) var lightmap: texture_2d_array<f32>"),
            "the light map is sampled as an array regardless of atlas shape"
        );
    }

    /// End-to-end GPU proof: upload atlas pages, draw textured quads
    /// offscreen, and assert exact pixels (positions, colors, page,
    /// mirror). sRGB primaries are transfer-function fixed points, so
    /// asserts are exact. Skips gracefully where no GPU exists.
    #[test]
    fn offscreen_batch_draws_oriented_textured_quads() {
        use repose_core::{Color, Rect, Scene, SceneNode};
        use repose_render_wgpu::{Callback, offscreen::OffscreenRenderer};

        let mut renderer = match OffscreenRenderer::new_blocking(256, 256, 1) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("SKIP offscreen batch test (no GPU): {e}");
                return;
            }
        };
        // Page 0 (2x2, row-major top first): R G / B W.
        let page0 = vec![
            255, 0, 0, 255, //
            0, 255, 0, 255, //
            0, 0, 255, 255, //
            255, 255, 255, 255,
        ];
        // Page 1: solid magenta.
        let page1 = [255, 0, 255, 255].repeat(4);
        let mut batch = SpriteBatch::new(BatchDesc {
            layer_size: 2,
            layers: 2,
            filter: TextureFilter::Nearest,
            ..Default::default()
        });
        batch.upload(AtlasUpload {
            page: 0,
            x: 0,
            y: 0,
            w: 2,
            h: 2,
            rgba: page0,
        });
        batch.upload(AtlasUpload {
            page: 1,
            x: 0,
            y: 0,
            w: 2,
            h: 2,
            rgba: page1,
        });
        batch.set_camera(screen_camera([256.0, 256.0]));
        // Big quad over the middle sampling page 0 fully.
        batch.push(
            [128.0, 128.0],
            [128.0, 128.0],
            0.0,
            [0.5, 0.5],
            false,
            false,
            [0.0, 0.0],
            [1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            0,
        );
        // Small quad bottom-right sampling page 1.
        batch.push(
            [224.0, 224.0],
            [32.0, 32.0],
            0.0,
            [0.5, 0.5],
            false,
            false,
            [0.0, 0.0],
            [1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            1,
        );
        let scene = Scene {
            clear_color: Color::from_rgba(0, 0, 0, 255),
            nodes: vec![SceneNode::Callback {
                rect: Rect {
                    x: 0.0,
                    y: 0.0,
                    w: 256.0,
                    h: 256.0,
                },
                payload: Callback::new(batch),
            }],
        };
        let px = renderer
            .render_rgba(&scene, Some([0.0, 0.0, 0.0, 1.0]))
            .expect("offscreen render");
        let at = |x: u32, y: u32| -> [u8; 4] {
            let i = ((y * 256 + x) * 4) as usize;
            [px[i], px[i + 1], px[i + 2], px[i + 3]]
        };
        // Orientation: uv (0,0) is the PNG top-left.
        assert_eq!(at(64, 64), [255, 0, 0, 255], "top-left red");
        assert_eq!(at(191, 64), [0, 255, 0, 255], "top-right green");
        assert_eq!(at(64, 191), [0, 0, 255, 255], "bottom-left blue");
        assert_eq!(at(191, 191), [255, 255, 255, 255], "bottom-right white");
        assert_eq!(at(224, 224), [255, 0, 255, 255], "page 1 magenta");
        assert_eq!(at(8, 8), [0, 0, 0, 255], "background clear");

        // Mirror check: same quad flipped samples the opposite column.
        let mut flipped = SpriteBatch::new(BatchDesc {
            layer_size: 2,
            layers: 2,
            filter: TextureFilter::Nearest,
            ..Default::default()
        });
        flipped.set_camera(screen_camera([256.0, 256.0]));
        flipped.push(
            [128.0, 128.0],
            [128.0, 128.0],
            0.0,
            [0.5, 0.5],
            true,
            false,
            [0.0, 0.0],
            [1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            0,
        );
        let scene = Scene {
            clear_color: Color::from_rgba(0, 0, 0, 255),
            nodes: vec![SceneNode::Callback {
                rect: Rect {
                    x: 0.0,
                    y: 0.0,
                    w: 256.0,
                    h: 256.0,
                },
                payload: Callback::new(flipped),
            }],
        };
        let px = renderer
            .render_rgba(&scene, Some([0.0, 0.0, 0.0, 1.0]))
            .expect("offscreen render");
        let at = |x: u32, y: u32| -> [u8; 4] {
            let i = ((y * 256 + x) * 4) as usize;
            [px[i], px[i + 1], px[i + 2], px[i + 3]]
        };
        assert_eq!(at(64, 64), [0, 255, 0, 255], "flipped top-left green");
        assert_eq!(at(191, 191), [0, 0, 255, 255], "flipped bottom-right blue");
    }

    /// Sibling batch nodes with distinct ids draw independently. GPU
    /// resources are keyed by batch id, so two runs sharing one id would
    /// collide and only the last prepared run would paint; the unified
    /// producer gives every run its own id for exactly this reason.
    #[test]
    fn distinct_batch_ids_compose_in_one_scene() {
        use repose_core::{Color, Rect, Scene};
        use repose_render_wgpu::offscreen::OffscreenRenderer;
        use std::sync::Arc;

        let mut renderer = match OffscreenRenderer::new_blocking(256, 256, 1) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("SKIP batch compose test (no GPU): {e}");
                return;
            }
        };
        let page = vec![
            255, 0, 0, 255, //
            0, 255, 0, 255, //
            0, 0, 255, 255, //
            255, 255, 255, 255,
        ];
        let uploads: Arc<[AtlasUpload]> = Arc::from(vec![AtlasUpload {
            page: 0,
            x: 0,
            y: 0,
            w: 2,
            h: 2,
            rgba: page,
        }]);
        let desc = BatchDesc {
            layer_size: 2,
            layers: 1,
            filter: TextureFilter::Nearest,
            ..Default::default()
        };
        let mut left = SpriteBatch::with_id("test.compose.left", desc.clone());
        left.set_camera(screen_camera([256.0, 256.0]));
        left.push(
            [64.0, 128.0],
            [64.0, 64.0],
            0.0,
            [0.5, 0.5],
            false,
            false,
            [0.0, 0.0],
            [1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            0,
        );
        let mut right = SpriteBatch::with_id("test.compose.right", desc.clone());
        right.set_camera(screen_camera([256.0, 256.0]));
        right.push(
            [192.0, 128.0],
            [64.0, 64.0],
            0.0,
            [0.5, 0.5],
            false,
            false,
            [0.0, 0.0],
            [1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            0,
        );
        let full = Rect {
            x: 0.0,
            y: 0.0,
            w: 256.0,
            h: 256.0,
        };
        let scene = Scene {
            clear_color: Color::from_rgba(0, 0, 0, 255),
            nodes: vec![
                BatchFrame::new(left, uploads.clone()).node(full),
                BatchFrame::new(right, uploads.clone()).node(full),
            ],
        };
        let px = renderer
            .render_rgba(&scene, Some([0.0, 0.0, 0.0, 1.0]))
            .expect("offscreen render");
        let at = |x: u32, y: u32| -> [u8; 4] {
            let i = ((y * 256 + x) * 4) as usize;
            [px[i], px[i + 1], px[i + 2], px[i + 3]]
        };
        assert_eq!(at(40, 104), [255, 0, 0, 255], "left run red");
        assert_eq!(at(168, 104), [255, 0, 0, 255], "right run red");
    }
}
