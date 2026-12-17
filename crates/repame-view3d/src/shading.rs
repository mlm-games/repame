//! Bridges [`ShadingModel`] onto [`MeshGroup`], the batch and the GPU path.
//!
//! A group that carries a shading model routes through the material path:
//! the batch picks the lowered WGSL variant keyed by the model's cache key,
//! binds its constant registers, and the fragment stage evaluates the same
//! combinator chain [`crate::tev::evaluate`] defines. Groups without a model
//! keep the legacy PBR-lite path untouched, so existing games see no change.

use std::collections::HashMap;

use crate::material::{KColors, ShadingError, ShadingModel};
use crate::mesh::MeshGroup;
use crate::stats::FrameStats;
use crate::tev::wgsl_program;

/// Uniform block a material binds: constant colors, ambient and fog.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadingUniform {
    pub kcolors: [[f32; 4]; 4],
    pub tev_regs: [[f32; 4]; 4],
    pub ambient: f32,
    pub ao: f32,
    pub fog: [f32; 4],
    pub fog_range: [f32; 2],
    pub light_count: u32,
    pub _pad: u32,
}

impl ShadingUniform {
    /// Packs a model plus its resolved light state for upload.
    pub fn pack(model: &ShadingModel, light_colors: &[[f32; 3]], fog_enabled: bool) -> Self {
        let mut kcolors = [[0.0_f32; 4]; 4];
        for (slot, entry) in model.kcolors.iter().enumerate() {
            kcolors[slot] = *entry;
        }
        Self {
            kcolors,
            tev_regs: model.tev_regs,
            ambient: model.ambient as f32,
            ao: model.ao,
            fog: [
                model.material_fog.color[0],
                model.material_fog.color[1],
                model.material_fog.color[2],
                if fog_enabled { 1.0 } else { 0.0 },
            ],
            fog_range: [model.material_fog.near, model.material_fog.far],
            light_count: light_colors.len() as u32,
            _pad: 0,
        }
    }
}

/// Cache of lowered WGSL variants, keyed by [`ShadingModel::cache_key`].
#[derive(Default)]
pub struct ShaderCache {
    variants: HashMap<u64, String>,
}

impl ShaderCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Lowered WGSL for a model, compiled at most once per distinct program.
    pub fn get(&mut self, model: &ShadingModel) -> Result<&str, ShadingError> {
        model.validate()?;
        let key = model.cache_key();
        let source = self
            .variants
            .entry(key)
            .or_insert_with(|| wgsl_program(model));
        Ok(source.as_str())
    }

    pub fn len(&self) -> usize {
        self.variants.len()
    }

    pub fn is_empty(&self) -> bool {
        self.variants.is_empty()
    }

    pub fn clear(&mut self) {
        self.variants.clear();
    }
}

/// A mesh group plus the material it shades with.
#[derive(Clone, Debug)]
pub struct ShadedGroup {
    pub group: MeshGroup,
    pub model: ShadingModel,
    /// Texture units sampled by the program, in declaration order.
    pub texture_pages: Vec<u32>,
}

impl ShadedGroup {
    /// Wraps a group, taking the pages each stage samples.
    pub fn new(group: MeshGroup, model: ShadingModel) -> Result<Self, ShadingError> {
        model.validate()?;
        let texture_pages = model
            .stages
            .iter()
            .map(|stage| stage.tex_unit as u32)
            .collect();
        Ok(Self {
            group,
            model,
            texture_pages,
        })
    }

    /// Triangles the group will submit.
    pub fn tri_count(&self) -> usize {
        self.group.tri_count()
    }

    pub fn is_empty(&self) -> bool {
        self.group.is_empty()
    }

    /// Uniform block for the batch to bind.
    pub fn uniform(&self, light_colors: &[[f32; 3]]) -> ShadingUniform {
        ShadingUniform::pack(&self.model, light_colors, self.model.material_fog.enabled)
    }
}

/// A frame's shaded groups, with the per-frame stats they contribute.
#[derive(Default)]
pub struct ShadedBatch {
    pub groups: Vec<ShadedGroup>,
    pub stats: FrameStats,
}

impl ShadedBatch {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a group, skipping empty ones and counting what it costs.
    pub fn push(&mut self, shaded: ShadedGroup) {
        if shaded.is_empty() {
            self.stats.culled_groups += 1;
            return;
        }
        self.stats.draw_calls += 1;
        self.stats.triangles += shaded.tri_count() as u32;
        self.stats.vertices += shaded.group.positions.len() as u32;
        self.stats.indices += shaded.group.indices.len() as u32;
        self.groups.push(shaded);
    }

    pub fn len(&self) -> usize {
        self.groups.len()
    }

    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }
}

/// Fragment stage for one material program, ready to append to the renderer's
/// shared shader prefix.
///
/// The stage samples the texels the program reads, lights the vertex color
/// with the frame's sun (same inputs the legacy path uses, no shadow term),
/// then runs the combinator chain over that result and applies material fog,
/// matching [`tev::evaluate`]. Each unit samples its page's finest resident
/// level (level 0 keeps the historical implicit-LOD sample byte for byte), so
/// a streamed page never reads an unwritten mip. The exposure curve below is
/// frame state, not model state, so it has no place in that reference.
pub fn material_fragment(model: &ShadingModel) -> Result<String, ShadingError> {
    model.validate()?;
    if let Some(fragment) = model.forward_fragment {
        return Ok(fragment.to_owned());
    }
    let mut units: Vec<u8> = Vec::new();
    for stage in &model.stages {
        if !units.contains(&stage.tex_unit) {
            units.push(stage.tex_unit);
        }
    }
    let mut body = String::from("    var outColor: vec4<f32>;\n");
    for unit in &units {
        // The sampled page plus its finest resident level. A fully resident
        // page (level 0) keeps the historical implicit-LOD `textureSample`
        // byte for byte; a partially resident page samples exactly its finest
        // resident level through `textureSampleLevel`; a page with nothing
        // resident contributes the identity texel (the untextured program
        // result) instead of a fabricated or unwritten mip.
        body.push_str(&format!(
            "    let page{unit} = i32(page_of({unit}u) + 0.5);\n"
        ));
        body.push_str(&format!(
            "    let resident{unit} = repame_resident_level(page_of({unit}u));\n"
        ));
        body.push_str(&format!("    var tex{unit}: vec4<f32>;\n"));
        body.push_str(&format!(
            "    if (resident{unit} < 0.0) {{\n        tex{unit} = vec4<f32>(1.0);\n    }} else if (resident{unit} > 0.0) {{\n        tex{unit} = textureSampleLevel(scene_tex, scene_smp, in.uv, page{unit}, resident{unit});\n    }} else {{\n        tex{unit} = textureSample(scene_tex, scene_smp, in.uv, page{unit});\n    }}\n"
        ));
        body.push_str(&format!("    let lod{unit} = 0.0;\n"));
    }
    body.push_str("    let kcolor = material.kcolors;\n");
    body.push_str("    var lit_in = vec4<f32>(in.color, in.alpha);\n");
    body.push_str("    if (in.lit_flag > 0.5) {\n");
    body.push_str("        let n = normalize(in.normal);\n");
    body.push_str("        let v = normalize(camera.cam_pos - in.world_pos);\n");
    body.push_str("        let probe = repame_probe(in.world_pos, n, v, in.color, in.metallic, in.roughness);\n");
    body.push_str("        let sun = repame_direct_radiance(n, v, camera.light_dir, in.color, in.metallic, in.roughness, camera.light_color) * camera.diffuse;\n");
    body.push_str("        let points = repame_point_accum(in.world_pos, n, v, in.color, in.metallic, in.roughness, in.lit_flag);\n");
    body.push_str(
        "        lit_in = vec4<f32>(in.color * camera.ambient + sun + probe + points, in.alpha);\n",
    );
    body.push_str("    }\n");
    for line in wgsl_program(model).lines() {
        if !line.trim().is_empty() {
            body.push_str(&format!("    {line}\n"));
        }
    }
    body.push_str("    if (in.lit_flag > 0.5) {\n");
    body.push_str("        outColor = vec4<f32>(outColor.rgb + in.emissive, outColor.a);\n");
    body.push_str("    }\n");
    body.push_str("    if (camera.render_params.y < 0.5) {\n");
    body.push_str("        let view = length(in.world_pos - camera.cam_pos);\n");
    body.push_str("        let range = clamp((view - material.fog_range.x) / max(material.fog_range.y - material.fog_range.x, 1e-6), 0.0, 1.0);\n");
    body.push_str("        let curve = u32(material.fog_curve + 0.5);\n");
    body.push_str("        var fog_t = range;\n");
    body.push_str("        if (curve == 4u) { fog_t = 1.0 - exp2(-8.0 * range); }\n");
    body.push_str("        else if (curve == 5u) { fog_t = 1.0 - exp2(-8.0 * range * range); }\n");
    body.push_str("        else if (curve == 6u) { fog_t = exp2(-8.0 * (1.0 - range)); }\n");
    body.push_str(
        "        else if (curve == 7u) { fog_t = exp2(-8.0 * (1.0 - range) * (1.0 - range)); }\n",
    );
    body.push_str("        fog_t = fog_t * material.fog.a;\n");
    body.push_str(
        "        outColor = mix(outColor, vec4<f32>(material.fog.rgb, outColor.a), fog_t);\n",
    );
    body.push_str("    }\n");
    body.push_str("    var rgb = outColor.rgb;\n");
    body.push_str("    let view_fog = clamp((in.view_depth - camera.fog_range.x) / max(camera.fog_range.y - camera.fog_range.x, 1e-6), 0.0, 1.0) * clamp(camera.fog.x, 0.0, 1.0) * in.lit_flag;\n");
    body.push_str("    rgb = mix(rgb, camera.fog.yzw, view_fog);\n");
    body.push_str("    if (camera.render_params.x < 0.5) {\n");
    body.push_str("        rgb = repame_tonemap(rgb, camera.fog_range.z, camera.fog_range.w);\n");
    body.push_str("    }\n");
    body.push_str("    outColor = vec4<f32>(rgb, outColor.a);\n");
    Ok(format!(
        "@fragment\nfn fs_main(in: VsOut) -> @location(0) vec4<f32> {{\n{body}    return outColor;\n}}\n"
    ))
}

/// Fragment stage that writes a G-buffer, using the material's combinator
/// chain to produce albedo. Lighting, probes, material fog and tone mapping
/// are left to the deferred pass, so only the pre-light colour enters the
/// G-buffer.
pub fn gbuffer_fragment(model: &ShadingModel) -> Result<String, ShadingError> {
    model.validate()?;
    let mut units: Vec<u8> = Vec::new();
    for stage in &model.stages {
        if !units.contains(&stage.tex_unit) {
            units.push(stage.tex_unit);
        }
    }
    let mut body = String::from("    var outColor: vec4<f32>;\n");
    for unit in &units {
        body.push_str(&format!(
            "    let page{unit} = i32(page_of({unit}u) + 0.5);\n"
        ));
        body.push_str(&format!(
            "    let resident{unit} = repame_resident_level(page_of({unit}u));\n"
        ));
        body.push_str(&format!("    var tex{unit}: vec4<f32>;\n"));
        body.push_str(&format!(
            "    if (resident{unit} < 0.0) {{\n        tex{unit} = vec4<f32>(1.0);\n    }} else if (resident{unit} > 0.0) {{\n        tex{unit} = textureSampleLevel(scene_tex, scene_smp, in.uv, page{unit}, resident{unit});\n    }} else {{\n        tex{unit} = textureSample(scene_tex, scene_smp, in.uv, page{unit});\n    }}\n"
        ));
        body.push_str(&format!("    let lod{unit} = 0.0;\n"));
    }
    body.push_str("    let kcolor = material.kcolors;\n");
    body.push_str("    var lit_in = vec4<f32>(in.color, in.alpha);\n");
    for line in wgsl_program(model).lines() {
        if !line.trim().is_empty() {
            body.push_str(&format!("    {line}\n"));
        }
    }
    body.push_str("    var out: GbufferOut;\n");
    body.push_str("    out.albedo = outColor;\n");
    body.push_str("    let world_n = normalize(in.normal);\n");
    body.push_str("    let forward = normalize(camera.cam_forward);\n");
    body.push_str("    let axis = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(forward.y) > 0.99);\n");
    body.push_str("    let right = normalize(cross(axis, forward));\n");
    body.push_str("    let up = cross(forward, right);\n");
    body.push_str("    out.normal = vec4<f32>(dot(world_n, right), dot(world_n, up), dot(world_n, forward), in.lit_flag);\n");
    body.push_str("    out.material = vec4<f32>(in.metallic, in.roughness, 0.0, in.view_depth);\n");
    body.push_str("    out.emissive = vec4<f32>(in.emissive, 1.0);\n");
    Ok(format!(
        "@fragment\nfn fs_main(in: VsOut) -> GbufferOut {{\n{body}    return out;\n}}\n"
    ))
}

/// Constant colors a model reads, for uniform packing.
pub fn kcolor_view(model: &ShadingModel) -> &KColors {
    &model.kcolors
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A caller-supplied forward fragment replaces the lowered stage
    /// program verbatim; the gbuffer path still lowers the stages.
    #[test]
    fn forward_fragment_replaces_the_lowered_program() {
        let mut model = ShadingModel::default();
        model.forward_fragment = Some("@fragment\nfn fs_main() {}\n");
        assert_eq!(
            material_fragment(&model).expect("valid model"),
            "@fragment\nfn fs_main() {}\n"
        );
        assert!(
            gbuffer_fragment(&model)
                .expect("valid model")
                .contains("GbufferOut")
        );
    }

    #[test]
    fn forward_material_keeps_emissive_and_camera_fog() {
        let fragment =
            material_fragment(&ShadingModel::default()).expect("default model validates");
        assert!(fragment.contains("+ in.emissive"), "{fragment}");
        assert!(fragment.contains("camera.fog.yzw"), "{fragment}");
        assert!(fragment.contains("material.fog_curve"), "{fragment}");
        assert!(fragment.contains("curve == 7u"), "{fragment}");
        assert!(
            fragment.contains("length(in.world_pos - camera.cam_pos)"),
            "material fog matches the CPU reference distance: {fragment}"
        );
        assert!(
            fragment.contains("repame_tonemap(rgb, camera.fog_range.z, camera.fog_range.w)"),
            "camera fog must feed the tonemap input: {fragment}"
        );
    }
}
