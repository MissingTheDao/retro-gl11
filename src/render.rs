//! Draws `state::State` frames with retro-wgpu (window or headless with readback).
use std::collections::HashMap;
use retro_wgpu::{self as rw, Gpu, Renderer, SceneSettings, TexFormat, TextureId, LayoutId, Draw, DrawParams,
                 RenderState, Stage, Sampler, Topology, Vertices, Indices, View, VertexLayout, Attribute,
                 Semantic, AttrFormat, AlphaTest, DepthState, Blend, BlendEq, Image, TARGET_FORMAT};
use crate::state::{Vertex, Op, PipelineKey};

fn gpu_of(dev: &Device) -> &Gpu {
    match dev {
        Device::Window(p) => &p.gpu,
        Device::Headless(g) => g,
    }
}

pub enum Device { Window(rw::present::Presenter), Headless(Gpu) }

thread_local! { static FRAMES_SINCE: std::cell::Cell<(u32, usize)> = const { std::cell::Cell::new((0, 0)) }; }
/// bytes per vertex in vertex_bytes (pos 3 + color 4 + uv 2 floats)
const VSTRIDE: usize = 36;
/// A 2D overlay vertex: position in output pixels (top-left origin), RGBA colour 0..1, texture coordinate.
#[derive(Clone, Copy, Debug, Default)]
pub struct OverlayVertex { pub pos: [f32; 2], pub color: [f32; 4], pub uv: [f32; 2] }
pub struct GlRenderer {
    dev: Device,
    r: Renderer,
    layout: LayoutId,
    textures: HashMap<u32, (TextureId, u32, u32)>, // GL name -> (id, w, h)
    /// the fog texture (State::fog_copy) and its size (the scene target's)
    fog_tex: Option<(TextureId, (u32, u32))>,
    /// host choice: the next frames' height haze (retro_wgpu::Haze; viewport filled in by `frame`), for fogged draws
    /// and a hazed background drawn at each FogCopy; None = off
    pub haze: Option<rw::Haze>,
    /// with haze: the unhazed backdrop copy (the background pass reads it), and the last frame's wgpu projection and
    /// viewport (scene target pixels, y from the top)
    sky_tex: Option<(TextureId, (u32, u32))>,
    last_proj: [f32; 16],
    last_vp: [f32; 4],
    size: (u32, u32),
    surface: (u32, u32),
    aa: (u32, u32),
    out: Option<(rw::wgpu::Texture, rw::wgpu::TextureView)>, // headless output target
}

fn vertex_layout() -> VertexLayout {
    VertexLayout {
        stride: 36,
        attributes: vec![
            Attribute { semantic: Semantic::Position, format: AttrFormat::F32x3, offset: 0 },
            Attribute { semantic: Semantic::Color, format: AttrFormat::F32x4, offset: 12 },
            Attribute { semantic: Semantic::TexCoord(0), format: AttrFormat::F32x2, offset: 28 },
        ],
    }
}

impl GlRenderer {
    pub unsafe fn new_window(backend: rw::Backend, handles: rw::present::WindowHandles, w: u32, h: u32, vsync: bool) -> Result<GlRenderer, String> {
        let p = unsafe { rw::present::Presenter::new(backend, handles, w, h, vsync, &rw::GpuOptions::default())? };
        let mut r = Renderer::new(&p.gpu, p.format(), SceneSettings { internal_size: Some((w, h)), supersample: 1, msaa: 1 });
        let layout = r.create_layout(&p.gpu, vertex_layout())?;
        Ok(GlRenderer {
            dev: Device::Window(p),
            r,
            layout,
            textures: HashMap::new(),
            fog_tex: None,
            haze: None,
            sky_tex: None,
            last_proj: rw::IDENTITY,
            last_vp: [0.0; 4],
            size: (w, h),
            surface: (w, h),
            aa: (1, 1),
            out: None,
        })
    }

    pub fn new_headless(backend: rw::Backend, w: u32, h: u32) -> Result<GlRenderer, String> {
        let gpu = Gpu::headless(backend)?;
        let mut r = Renderer::new(&gpu, TARGET_FORMAT, SceneSettings { internal_size: Some((w, h)), supersample: 1, msaa: 1 });
        let layout = r.create_layout(&gpu, vertex_layout())?;
        Ok(GlRenderer {
            dev: Device::Headless(gpu),
            r,
            layout,
            textures: HashMap::new(),
            fog_tex: None,
            haze: None,
            sky_tex: None,
            last_proj: rw::IDENTITY,
            last_vp: [0.0; 4],
            size: (w, h),
            surface: (w, h),
            aa: (1, 1),
            out: None,
        })
    }

    pub fn gpu(&self) -> &Gpu {
        gpu_of(&self.dev)
    }

    pub fn resize(&mut self, w: u32, h: u32) {
        self.size = (w, h);
        self.surface = (w, h);
        if let Device::Window(p) = &mut self.dev {
            p.resize(w, h);
        }
        self.r.set_scene(gpu_of(&self.dev), SceneSettings { internal_size: Some((w, h)), supersample: self.aa.1, msaa: self.aa.0 });
    }

    /// Window only: vsync on (AutoVsync) or off (AutoNoVsync), applied at once (retro-wgpu `Presenter::set_vsync`).
    pub fn set_vsync(&mut self, vsync: bool) {
        if let Device::Window(p) = &mut self.dev {
            p.set_vsync(vsync);
        }
    }

    /// Window only: frames the presentation engine may queue ahead (see retro-wgpu `Presenter::set_frame_latency`).
    pub fn set_frame_latency(&mut self, frames: u32) {
        if let Device::Window(p) = &mut self.dev {
            p.set_frame_latency(frames);
        }
    }

    pub fn resize_surface(&mut self, w: u32, h: u32) {
        self.surface = (w, h);
        if let Device::Window(p) = &mut self.dev {
            p.resize(w, h);
        }
    }

    pub fn set_internal_size(&mut self, w: u32, h: u32) {
        if (w, h) == self.size || w == 0 || h == 0 {
            return;
        }
        self.size = (w, h);
        self.r.set_scene(gpu_of(&self.dev), SceneSettings { internal_size: Some((w, h)), msaa: self.aa.0, supersample: self.aa.1 });
        self.r.output.display_aspect = Some(w as f32 / h as f32);
    }

    pub fn internal_size(&self) -> (u32, u32) {
        self.size
    }

    pub fn surface_size(&self) -> (u32, u32) {
        self.surface
    }

    pub fn tex_image(&mut self, name: u32, w: u32, h: u32, rgba: &[u8]) -> Result<(), String> {
        if let Some(&(id, ow, oh)) = self.textures.get(&name) {
            if ow == w && oh == h {
                self.r.write_texture(gpu_of(&self.dev), id, 0, rgba, None)?;
                return Ok(());
            }
            self.r.destroy_texture(id);
            self.textures.remove(&name);
        }
        let id = self.r.upload_texture(gpu_of(&self.dev), w, h, TexFormat::Rgba8, &[rgba], None, false)?;
        self.textures.insert(name, (id, w, h));
        Ok(())
    }

    pub fn delete_texture(&mut self, name: u32) {
        if let Some((id, _, _)) = self.textures.remove(&name) {
            self.r.destroy_texture(id);
        }
    }

    pub fn rgb_to_rgba(rgb: &[u8]) -> Vec<u8> {
        let mut res = Vec::with_capacity(rgb.len() * 4 / 3);
        let mut i = 0;
        while i < rgb.len() {
            if i + 2 < rgb.len() {
                res.push(rgb[i]);
                res.push(rgb[i+1]);
                res.push(rgb[i+2]);
                res.push(255);
                i += 3;
            } else {
                break;
            }
        }
        res
    }

    pub fn render_state(key: &PipelineKey, texture: Option<TextureId>) -> RenderState {
        let mut state = RenderState::default();
        
        // Blend
        state.blend = match key.blend {
            None => None,
            Some((src, dst)) => {
                let to_blend_factor = |v: u32| -> rw::BlendFactor {
                    match v {
                        0 => rw::BlendFactor::Zero,
                        1 => rw::BlendFactor::One,
                        0x300 => rw::BlendFactor::Src,
                        0x301 => rw::BlendFactor::OneMinusSrc,
                        0x302 => rw::BlendFactor::SrcAlpha,
                        0x303 => rw::BlendFactor::OneMinusSrcAlpha,
                        0x304 => rw::BlendFactor::DstAlpha,
                        0x305 => rw::BlendFactor::OneMinusDstAlpha,
                        0x306 => rw::BlendFactor::Dst,
                        0x307 => rw::BlendFactor::OneMinusDst,
                        _ => rw::BlendFactor::One,
                    }
                };
                let src_f = to_blend_factor(src);
                let dst_f = to_blend_factor(dst);
                let eq = BlendEq { src: src_f, dst: dst_f, op: rw::BlendOperation::Add };
                Some(Blend::same(eq))
            }
        };

        // host blend override (a console's semi-transparency modes): additive, reverse-subtractive, quarter-additive
        if matches!(key.blend_mode, 1 | 2 | 3) { state.ps1_mode = key.blend_mode; }
        match key.blend_mode {
            1 => state.blend = Some(Blend::same(BlendEq { src: rw::BlendFactor::One, dst: rw::BlendFactor::One, op: rw::BlendOperation::Add })),
            // dst x (1 - a) - src: the shader's ps1_mode 2 gives dark shape texels alpha (they darken) and colour texels colour
            2 => state.blend = Some(Blend::same(BlendEq { src: rw::BlendFactor::One, dst: rw::BlendFactor::OneMinusSrcAlpha, op: rw::BlendOperation::ReverseSubtract })),
            3 => { state.blend = Some(Blend::same(BlendEq { src: rw::BlendFactor::Constant, dst: rw::BlendFactor::One, op: rw::BlendOperation::Add })); state.blend_constant = [0.25; 4]; }
            _ => {}
        }

        // Depth
        state.depth = match key.depth_test {
            None => DepthState { compare: rw::CompareFunction::Always, write: false },
            Some(f) => {
                let cmp = match f {
                    0x200 => rw::CompareFunction::Never,
                    0x201 => rw::CompareFunction::Less,
                    0x202 => rw::CompareFunction::Equal,
                    0x203 => rw::CompareFunction::LessEqual,
                    0x204 => rw::CompareFunction::Greater,
                    0x205 => rw::CompareFunction::NotEqual,
                    0x206 => rw::CompareFunction::GreaterEqual,
                    0x207 => rw::CompareFunction::Always,
                    _ => rw::CompareFunction::Always,
                };
                DepthState { compare: cmp, write: key.depth_write }
            }
        };

        // Alpha Test
        state.alpha_test = match key.alpha_test {
            None => AlphaTest::OFF,
            Some((func, bits)) => {
                let cmp = match func {
                    0x200 => rw::CompareFunction::Never,
                    0x201 => rw::CompareFunction::Less,
                    0x202 => rw::CompareFunction::Equal,
                    0x203 => rw::CompareFunction::LessEqual,
                    0x204 => rw::CompareFunction::Greater,
                    0x205 => rw::CompareFunction::NotEqual,
                    0x206 => rw::CompareFunction::GreaterEqual,
                    0x207 => rw::CompareFunction::Always,
                    _ => rw::CompareFunction::Always,
                };
                AlphaTest { compare: cmp, reference: f32::from_bits(bits) }
            }
        };

        // Stages
        for s in state.stages.iter_mut() {
            *s = Stage::OFF;
        }
        state.dither_hide = key.fade.min(16) as f32 / 16.0;
        if key.offset { state.depth_bias = rw::DepthBias { constant: -4, slope: -1.0, clamp: 0.0 }; }
        match key.stencil {
            1 => { state.stencil = rw::StencilState::both(rw::StencilFace { compare: rw::CompareFunction::Always, fail: rw::StencilOperation::Keep, depth_fail: rw::StencilOperation::Keep, pass: rw::StencilOperation::Replace }, 0xff, 0xff); state.stencil_reference = 1; }
            2 => { state.stencil = rw::StencilState::both(rw::StencilFace { compare: rw::CompareFunction::Equal, fail: rw::StencilOperation::Keep, depth_fail: rw::StencilOperation::Keep, pass: rw::StencilOperation::Keep }, 0xff, 0); state.stencil_reference = 1; }
            // stencil groups (0.1.2): 0x40 | g writes group g's value 0x40 | g where drawn (0x40: writes 0); 0x80 | g draws
            // only where the stencil holds group g, without the depth test; 0xC0 | g draws everywhere else, depth as set
            s @ 0x40..=0x7f => {
                state.stencil = rw::StencilState::both(rw::StencilFace { compare: rw::CompareFunction::Always, fail: rw::StencilOperation::Keep, depth_fail: rw::StencilOperation::Keep, pass: rw::StencilOperation::Replace }, 0xff, 0xff);
                state.stencil_reference = if s == 0x40 { 0 } else { s };
            }
            s @ 0x80..=0xff => {
                let compare = if s < 0xc0 { rw::CompareFunction::Equal } else { rw::CompareFunction::NotEqual };
                state.stencil = rw::StencilState::both(rw::StencilFace { compare, fail: rw::StencilOperation::Keep, depth_fail: rw::StencilOperation::Keep, pass: rw::StencilOperation::Keep }, 0xff, 0);
                state.stencil_reference = 0x40 | (s & 0x3f);
                if s < 0xc0 { state.depth.compare = rw::CompareFunction::Always; }
            }
            _ => {}
        }
        if key.textured {
            if let Some(id) = texture {
                let base = if key.clamp { Sampler { address_u: rw::Address::Clamp, address_v: rw::Address::Clamp, ..Sampler::BILINEAR_WRAP } } else { Sampler::BILINEAR_WRAP };
                state.stages[0] = Stage::modulate(id, if key.nearest { Sampler { min: rw::Filter::Nearest, mag: rw::Filter::Nearest, ..base } } else { base });
            }
        }

        state
    }

    /// Uploads an overlay texture (RGBA8, own namespace, not a GL name).
    pub fn overlay_texture(&mut self, w: u32, h: u32, rgba: &[u8]) -> Result<TextureId, String> {
        self.r.upload_texture(gpu_of(&self.dev), w, h, TexFormat::Rgba8, &[rgba], None, false)
    }

    pub fn overlay_texture_free(&mut self, id: TextureId) {
        self.r.destroy_texture(id);
    }

    /// Draws a 2D overlay over this frame: triangles in output pixels (top-left origin), alpha blended, no depth test,
    /// drawn on the output-size image after the game's frame is scaled to it (crisp at the output resolution, untouched
    /// by the frame's own GL state). Call after the frame's draws and before `present`; several calls per frame stack in
    /// call order. With `texture` None the vertex colours are drawn untextured.
    pub fn overlay(&mut self, texture: Option<TextureId>, tris: &[OverlayVertex]) {
        if tris.is_empty() { return; }
        self.r.begin_overlay();
        let (w, h) = (self.surface.0.max(1) as f32, self.surface.1.max(1) as f32);
        // GL-style column-major ortho (0..w, 0..h top-down) then the GL -> wgpu depth range
        let ortho = [2.0 / w, 0.0, 0.0, 0.0, 0.0, -2.0 / h, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, -1.0, 1.0, 0.0, 1.0];
        self.r.set_view(&View::new(rw::IDENTITY, Self::gl_to_wgpu_proj(&ortho)));
        self.r.set_viewport(None);
        let mut bytes = Vec::with_capacity(tris.len() * VSTRIDE);
        for v in tris {
            for f in [v.pos[0], v.pos[1], 0.0].iter().chain(v.color.iter()).chain(v.uv.iter()) { bytes.extend_from_slice(&f.to_le_bytes()); }
        }
        let mut state = RenderState::default();
        state.blend = Some(Blend::same(BlendEq { src: rw::BlendFactor::SrcAlpha, dst: rw::BlendFactor::OneMinusSrcAlpha, op: rw::BlendOperation::Add }));
        state.depth = DepthState::OFF;
        state.alpha_test = AlphaTest::OFF;
        for st in state.stages.iter_mut() { *st = Stage::OFF; }
        if let Some(id) = texture { state.stages[0] = Stage::modulate(id, Sampler { min: rw::Filter::Linear, mag: rw::Filter::Linear, ..Sampler::POINT_CLAMP }); }
        let params = DrawParams::default();
        self.r.draw(gpu_of(&self.dev), &Draw {
            layout: self.layout, topology: Topology::TriangleList, vertices: Vertices::Slice(&bytes), indices: Indices::None,
            range: Some((0, tris.len() as u32)), base_vertex: 0, state: &state, params: &params, bones: None,
        });
    }

    /// With haze: the mean colour (0..1) of the unhazed backdrop copy of the last drawn frame in the 64-pixel band
    /// (aligned to 64, as mip level 6) holding the screen row of eye-space y `eye_y`, over the 64-aligned columns of the
    /// world viewport (a horizon colour for the haze). Reads back (waits for the GPU); None without a copy.
    /// a host's own draws into the frame being recorded (a front end's shader programs): the device, the renderer, the
    /// GL texture names' textures (name -> id, width, height), the fog copy texture and the scene target's size
    pub fn host_draw(&mut self) -> (&Gpu, &mut Renderer, &HashMap<u32, (TextureId, u32, u32)>, Option<TextureId>, (u32, u32)) {
        let gpu = match &self.dev { Device::Window(p) => &p.gpu, Device::Headless(g) => g };
        let ss = self.r.scene_settings().supersample.max(1);
        (gpu, &mut self.r, &self.textures, self.fog_tex.map(|t| t.0), (self.size.0 * ss, self.size.1 * ss))
    }

    pub fn haze_band_mean(&mut self, eye_y: f32) -> Option<[f32; 3]> {
        let (t, (tw, th)) = self.sky_tex?;
        let p = self.last_proj;
        let vp = self.last_vp;
        let ndc_y = p[5] * eye_y + p[13];
        let py = vp[1] + (1.0 - ndc_y) * 0.5 * vp[3];
        let row = (py.clamp(vp[1], vp[1] + vp[3] - 1.0) / 64.0).floor().max(0.0) as u32;
        let (x0, x1) = ((vp[0] / 64.0).floor().max(0.0) as u32, ((vp[0] + vp[2]) / 64.0).floor() as u32);
        let (lw, lh) = (tw >> 6, th >> 6);
        let x1 = x1.min(lw);
        if row >= lh || x1 <= x0 { return None; }
        let tex = self.r.texture(t)?;
        let img = rw::readback::read_texture_rect(gpu_of(&self.dev), tex, [x0 * 64, row * 64, (x1 - x0) * 64, 64]).ok()?;
        if img.rgba.is_empty() { return None; }
        let mut s = [0f64; 3];
        for px in img.rgba.chunks_exact(4) { for k in 0..3 { s[k] += px[k] as f64; } }
        let n = (img.rgba.len() / 4) as f64 * 255.0;
        Some([(s[0] / n) as f32, (s[1] / n) as f32, (s[2] / n) as f32])
    }

    pub fn gl_to_wgpu_proj(p: &[f32; 16]) -> [f32; 16] {
        // D * P
        // D = [1,0,0,0, 0,1,0,0, 0,0,0.5,0, 0,0,0.5,1]
        let d = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 1.0];
        rw::mat_mul(&d, p)
    }

    pub fn vertex_bytes(v: &[Vertex]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(v.len() * 36);
        for vert in v {
            for f in vert.pos.iter().chain(vert.color.iter()).chain(vert.uv.iter()) {
                bytes.extend_from_slice(&f.to_le_bytes());
            }
        }
        bytes
    }

    pub fn frame(&mut self, vertices: &[Vertex], ops: &[Op], projection: &[f32; 16], viewport: (i32, i32, i32, i32)) {
        let proj = Self::gl_to_wgpu_proj(projection);
        let (x, y, w, h) = viewport;
        // the haze's viewport in scene target pixels (y from the top)
        let ssf = self.r.scene_settings().supersample.max(1) as f32;
        let haze = self.haze.map(|mut hz| {
            hz.viewport = if w > 0 && h > 0 { [x as f32 * ssf, (self.size.1 as i32 - y - h) as f32 * ssf, w as f32 * ssf, h as f32 * ssf] }
                else { [0.0, 0.0, self.size.0 as f32 * ssf, self.size.1 as f32 * ssf] };
            hz
        });
        self.last_proj = proj;
        self.last_vp = haze.map(|h| h.viewport).unwrap_or(if w > 0 && h > 0 { [x as f32 * ssf, (self.size.1 as i32 - y - h) as f32 * ssf, w as f32 * ssf, h as f32 * ssf] } else { [0.0, 0.0, self.size.0 as f32 * ssf, self.size.1 as f32 * ssf] });
        self.r.set_view(&View { haze, ..View::new(rw::IDENTITY, proj) });
        
        if w > 0 && h > 0 {
            self.r.set_viewport(Some([x as f32, (self.size.1 as i32 - y - h) as f32, w as f32, h as f32, 0.0, 1.0]));
        } else {
            self.r.set_viewport(None);
        }

        // diagnostics: frames drawn since the last present (the stream buffer grows until one)
        FRAMES_SINCE.with(|c| { let (n, b) = c.get(); let n2 = (n + 1, b + vertices.len()); c.set(n2); if n2.0 % 50 == 0 { eprintln!("[retro-gl11] {} frames / {} vertices since the last present", n2.0, n2.1); } });
        if vertices.len() > 2_000_000 { eprintln!("[retro-gl11] frame with {} vertices, {} ops (stream buffer limit ~7.4M)", vertices.len(), ops.len()); }
        let bytes = Self::vertex_bytes(vertices);
        
        let gpu_ref = match &self.dev {
            Device::Window(p) => &p.gpu,
            Device::Headless(g) => g,
        };

        for op in ops {
            match op {
                Op::Clear(c) => {
                    let color = c.color.map(|col| col.map(|x| x as f64));
                    self.r.clear(color, c.depth, None);
                }
                Op::StencilClear => self.r.clear(None, None, Some(0)),
                Op::FogCopy => {
                    // the scene target's size (internal size x supersampling)
                    let ss = self.r.scene_settings().supersample.max(1);
                    let want = (self.size.0.max(1) * ss, self.size.1.max(1) * ss);
                    if self.fog_tex.map(|(_, sz)| sz) != Some(want) {
                        if let Some((t, _)) = self.fog_tex.take() { self.r.destroy_texture(t); }
                        let t = self.r.create_texture(gpu_ref, rw::TextureDesc::render_target(want.0, want.1));
                        self.fog_tex = Some((t, want));
                    }
                    if let Some((t, _)) = self.fog_tex { self.r.copy_to_texture(rw::Target::Scene, None, t, [0, 0]); }
                    // with haze: the backdrop copy drawn back over the whole viewport, hazed below the horizon
                    // (FogMode::HazeBackground), then copied again, so the fog fades toward the hazed background
                    if self.haze.is_some() && self.sky_tex.map(|(_, sz)| sz) != Some(want) {
                        if let Some((t, _)) = self.sky_tex.take() { self.r.destroy_texture(t); }
                        let t = self.r.create_texture(gpu_ref, rw::TextureDesc::render_target(want.0, want.1));
                        self.sky_tex = Some((t, want));
                    }
                    if let (Some(_), Some((t, _)), Some((sky, _))) = (self.haze, self.fog_tex, self.sky_tex) {
                        self.r.copy_to_texture(rw::Target::Scene, None, sky, [0, 0]);
                        // a triangle covering clip space, in eye coordinates of this orthographic projection
                        let (sx, tx, sy, ty, sz, tz) = (proj[0], proj[12], proj[5], proj[13], proj[10], proj[14]);
                        let ez = if sz != 0.0 { (0.5 - tz) / sz } else { 0.0 };
                        let mut tri = Vec::with_capacity(3 * VSTRIDE);
                        for (nx, ny) in [(-1.0f32, -1.0f32), (3.0, -1.0), (-1.0, 3.0)] {
                            let (ex, ey) = (if sx != 0.0 { (nx - tx) / sx } else { 0.0 }, if sy != 0.0 { (ny - ty) / sy } else { 0.0 });
                            for f in [ex, ey, ez, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0] { tri.extend_from_slice(&f.to_le_bytes()); }
                        }
                        let mut state = RenderState::default();
                        state.blend = None;
                        state.depth = DepthState::OFF;
                        state.alpha_test = AlphaTest::OFF;
                        for st in state.stages.iter_mut() { *st = Stage::OFF; }
                        state.stages[3] = Stage { texture: Some(sky), ..Stage::OFF };
                        state.fog = rw::Fog { mode: rw::FogMode::HazeBackground, color: [0.0; 4] };
                        let params = DrawParams::default();
                        self.r.draw(gpu_ref, &Draw {
                            layout: self.layout, topology: Topology::TriangleList, vertices: Vertices::Slice(&tri), indices: Indices::None,
                            range: Some((0, 3)), base_vertex: 0, state: &state, params: &params, bones: None,
                        });
                        self.r.copy_to_texture(rw::Target::Scene, None, t, [0, 0]);
                    }
                }
                Op::Draw(dc) => {
                    let mut state = Self::render_state(&dc.key, self.textures.get(&dc.texture).map(|t| t.0));
                    if let (Some((a, b)), Some((ft, _))) = (dc.key.fog, self.fog_tex) {
                        let (a, b) = (f32::from_bits(a), f32::from_bits(b));
                        // additive and subtractive blends fade to black, i.e. toward no effect (fogged additive geometry fades), the rest toward the fog texture
                        let additive = matches!(dc.key.blend, Some((_, 1))) || matches!(dc.key.blend_mode, 1 | 2 | 3);   // additive, subtractive, quarter: fade to no effect
                        let hz = self.haze.is_some();
                        if additive { state.fog = rw::Fog { mode: if hz { rw::FogMode::LinearHaze { start: a, end: b } } else { rw::FogMode::Linear { start: a, end: b } }, color: [0.0, 0.0, 0.0, 1.0] }; }
                        else {
                            state.fog = rw::Fog { mode: if hz { rw::FogMode::LinearScreenHaze { start: a, end: b } } else { rw::FogMode::LinearScreen { start: a, end: b } }, color: [0.0; 4] };
                            state.stages[3] = Stage { texture: Some(ft), ..Stage::OFF };
                        }
                    }
                    let params = DrawParams::default();
                    self.r.draw(gpu_ref, &Draw {
                        layout: self.layout,
                        topology: Topology::TriangleList,
                        // only this draw's vertices (the whole frame's bytes per draw were once
                        // copied into the renderer's stream once per draw call = frame size x draws; a cutscene with many
                        // draws passed the 256 MB buffer limit and every later frame stayed black)
                        vertices: Vertices::Slice(&bytes[(dc.first as usize * VSTRIDE).min(bytes.len())..((dc.first + dc.count) as usize * VSTRIDE).min(bytes.len())]),
                        indices: Indices::None,
                        range: Some((0, dc.count)),
                        base_vertex: 0,
                        state: &state,
                        params: &params,
                        bones: None,
                    });
                }
            }
        }
    }

    pub fn present(&mut self) -> Result<Option<Image>, String> {
        self.present_capture(false)
    }

    /// Like `present`; with `capture` a window frame is also read back (the image before the output
    /// stage, at the internal size), for picture tests against a reference.
    pub fn present_capture(&mut self, capture: bool) -> Result<Option<Image>, String> {
        FRAMES_SINCE.with(|c| c.set((0, 0)));
        match &mut self.dev {
            Device::Window(p) => match p.present(&mut self.r, capture) {
                Ok(img) => Ok(img),
                Err(e) => {
                    self.r.end_frame();
                    Err(e)
                }
            },
            Device::Headless(gpu) => {
                let (w, h) = self.size;
                if self.out.as_ref().is_none_or(|(t, _)| t.width() != w || t.height() != h) {
                    let tex = gpu.device.create_texture(&rw::wgpu::TextureDescriptor {
                        size: rw::wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: rw::wgpu::TextureDimension::D2,
                        format: TARGET_FORMAT,
                        usage: rw::wgpu::TextureUsages::RENDER_ATTACHMENT | rw::wgpu::TextureUsages::COPY_SRC,
                        label: None,
                        view_formats: &[],
                    });
                    let view = tex.create_view(&rw::wgpu::TextureViewDescriptor::default());
                    self.out = Some((tex, view));
                }
                
                let (_, view) = self.out.as_ref().unwrap();
                
                let mut encoder = gpu.device.create_command_encoder(&rw::wgpu::CommandEncoderDescriptor::default());
                self.r.encode(gpu, &mut encoder, view, self.size);
                gpu.queue.submit(std::iter::once(encoder.finish()));
                self.r.end_frame();
                
                let final_tex = self.r.final_image();
                if let Some(tex) = final_tex {
                    Ok(Some(rw::readback::read_texture(gpu, tex)?))
                } else {
                    Ok(None)
                }
            }
        }
    }
}

// ---- output options ----
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutputConfig {
    pub scale: rw::ScaleMode,     // default Fit
    pub filter: rw::ScaleFilter,  // default Bilinear
    pub gamma: f32,               // default 1.0 (rw OutputSettings.gamma: rgb^(1/gamma))
    pub msaa: u32,                // default 1
    pub supersample: u32,         // default 1
    pub post: PostAa,             // default PostAa::None
    /// 15-bit colour with the PS1's 4x4 ordered dither after the AA pass (crate::dither, host option); default false
    pub dither15: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PostAa {
    None,
    Fxaa,
    Smaa,
}

impl Default for OutputConfig {
    fn default() -> Self {
        OutputConfig {
            scale: rw::ScaleMode::Fit,
            filter: rw::ScaleFilter::Bilinear,
            gamma: 1.0,
            msaa: 1,
            supersample: 1,
            post: PostAa::None,
            dither15: false,
        }
    }
}

impl GlRenderer {
    pub fn set_output(&mut self, cfg: OutputConfig, last_post: &mut Option<PostAa>) {
        let gpu = gpu_of(&self.dev);
        let (w, h) = self.size;

        self.aa = (cfg.msaa.max(1), cfg.supersample.max(1));

        self.r.output.mode = cfg.scale;
        self.r.output.filter = cfg.filter;
        self.r.output.display_aspect = Some(w as f32 / h.max(1) as f32);
        self.r.output.gamma = cfg.gamma;

        self.r.set_scene(
            gpu,
            SceneSettings {
                internal_size: Some(self.size),
                supersample: self.aa.1,
                msaa: self.aa.0,
            },
        );

        let rebuild = *last_post != Some(cfg.post) || self.r.post_chain().iter().any(|p| p.name() == "dither15") != cfg.dither15;
        if rebuild {
            let mut chain: Vec<Box<dyn rw::PostPass>> = match cfg.post {
                PostAa::None => vec![],
                PostAa::Fxaa => vec![Box::new(rw::Fxaa::new(gpu))],
                PostAa::Smaa => vec![Box::new(rw::Smaa::new(gpu))],
            };
            if cfg.dither15 { chain.push(Box::new(crate::dither::Dither15::new(gpu))); }
            self.r.set_post_chain(chain);
            *last_post = Some(cfg.post);
        }
    }
}

#[cfg(test)]
mod output_tests {
    use super::*;

    #[test]
    fn test_output_config_defaults() {
        let cfg = OutputConfig::default();
        assert_eq!(cfg.scale, rw::ScaleMode::Fit);
        assert_eq!(cfg.filter, rw::ScaleFilter::Bilinear);
        assert_eq!(cfg.gamma, 1.0);
        assert_eq!(cfg.msaa, 1);
        assert_eq!(cfg.supersample, 1);
        assert_eq!(cfg.post, PostAa::None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{PipelineKey, Vertex};

    #[test]
    fn test_render_state_default() {
        let key = PipelineKey {
            textured: false,
            blend: None,
            alpha_test: None,
            depth_test: None,
            depth_write: false,
            nearest: false,
            clamp: false,
            fade: 0,
            stencil: 0,
            offset: false,
            fog: None,
            blend_mode: 0xff,
        };
        let state = GlRenderer::render_state(&key, None);
        assert!(state.blend.is_none());
        assert_eq!(state.depth.compare, rw::CompareFunction::Always);
        assert!(!state.depth.write);
        assert!(matches!(state.alpha_test, AlphaTest { compare: rw::CompareFunction::Always, .. }));
        assert_eq!(state.stages[0], Stage::OFF);
    }

    #[test]
    fn test_render_state_specific() {
        let key = PipelineKey {
            textured: true,
            blend: Some((0x302, 0x303)),
            alpha_test: Some((0x204, 0.0f32.to_bits())),
            depth_test: Some(0x203),
            depth_write: true,
            nearest: false,
            clamp: false,
            fade: 0,
            stencil: 0,
            offset: false,
            fog: None,
            blend_mode: 0xff,
        };
        let state = GlRenderer::render_state(&key, Some(TextureId(5)));
        
        assert!(state.blend.is_some());
        let blend = state.blend.unwrap();
        assert_eq!(blend.color.src, rw::BlendFactor::SrcAlpha);
        assert_eq!(blend.color.dst, rw::BlendFactor::OneMinusSrcAlpha);
        
        assert_eq!(state.depth.compare, rw::CompareFunction::LessEqual);
        assert!(state.depth.write);
        
        assert_eq!(state.alpha_test.compare, rw::CompareFunction::Greater);
        assert_eq!(state.alpha_test.reference, 0.0f32);
        
        assert_eq!(state.stages[0].texture, Some(TextureId(5)));
    }

    #[test]
    fn test_render_state_stencil_groups() {
        let base = PipelineKey { textured: false, blend: None, alpha_test: None, depth_test: Some(0x203), depth_write: true,
            nearest: false, clamp: false, fade: 0, stencil: 0, offset: false, fog: None, blend_mode: 0xff };
        let st = |s: u8| GlRenderer::render_state(&PipelineKey { stencil: s, ..base }, None);
        // write group 5 / write 0
        let w = st(0x45);
        assert_eq!((w.stencil.front.compare, w.stencil.front.pass, w.stencil.write_mask, w.stencil_reference),
                   (rw::CompareFunction::Always, rw::StencilOperation::Replace, 0xff, 0x45));
        assert_eq!(w.depth.compare, rw::CompareFunction::LessEqual);
        assert_eq!(st(0x40).stencil_reference, 0);
        // inside group 5: no depth test, no stencil write
        let i = st(0x85);
        assert_eq!((i.stencil.front.compare, i.stencil.write_mask, i.stencil_reference), (rw::CompareFunction::Equal, 0, 0x45));
        assert_eq!(i.depth.compare, rw::CompareFunction::Always);
        // outside group 5: the key's depth test
        let o = st(0xc5);
        assert_eq!((o.stencil.front.compare, o.stencil.write_mask, o.stencil_reference), (rw::CompareFunction::NotEqual, 0, 0x45));
        assert_eq!(o.depth.compare, rw::CompareFunction::LessEqual);
        // the existing modes unchanged
        assert_eq!((st(1).stencil_reference, st(2).stencil_reference), (1, 1));
        assert_eq!(st(0).stencil, GlRenderer::render_state(&base, None).stencil);
    }

    #[test]
    fn test_gl_to_wgpu_proj_identity() {
        let id = rw::IDENTITY;
        let res = GlRenderer::gl_to_wgpu_proj(&id);
        assert_eq!(res[10], 0.5);
        assert_eq!(res[14], 0.5);
        assert_eq!(res[15], 1.0);
        assert_eq!(res[0], 1.0);
        assert_eq!(res[5], 1.0);
    }

    #[test]
    fn test_vertex_bytes() {
        let v = vec![Vertex {
            src: u32::MAX,
            pos: [1.0, 2.0, 3.0],
            uv: [0.5, 0.5],
            color: [1.0, 0.0, 0.0, 1.0],
        }];
        let bytes = GlRenderer::vertex_bytes(&v);
        assert_eq!(bytes.len(), 36);
        let mut pos_x_bytes = [0u8; 4];
        pos_x_bytes.copy_from_slice(&bytes[0..4]);
        let pos_x = f32::from_le_bytes(pos_x_bytes);
        assert_eq!(pos_x, 1.0);
    }

    #[test]
    fn test_rgb_to_rgba() {
        let input = [1u8, 2, 3, 4, 5, 6];
        let output = GlRenderer::rgb_to_rgba(&input);
        let expected = [1u8, 2, 3, 255, 4, 5, 6, 255];
        assert_eq!(output, expected);
    }
}
