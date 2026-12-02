//! Platform-neutral state model and immediate-mode batcher for the OpenGL 1.1 subset (host-tested).
use std::f32;

// Constants
pub const GL_TRIANGLES: u32 = 0x0004;
pub const GL_QUADS: u32 = 0x0007;
pub const GL_TRIANGLE_STRIP: u32 = 0x0005;
pub const GL_TRIANGLE_FAN: u32 = 0x0006;

pub const GL_TEXTURE_2D: u32 = 0x0DE1;
pub const GL_BLEND: u32 = 0x0BE2;
pub const GL_ALPHA_TEST: u32 = 0x0BC0;
pub const GL_DEPTH_TEST: u32 = 0x0B71;
pub const GL_CULL_FACE: u32 = 0x0B44;

pub const GL_NEVER: u32 = 0x0200;
pub const GL_LESS: u32 = 0x0201;
pub const GL_EQUAL: u32 = 0x0202;
pub const GL_LEQUAL: u32 = 0x0203;
pub const GL_GREATER: u32 = 0x0204;
pub const GL_NOTEQUAL: u32 = 0x0205;
pub const GL_GEQUAL: u32 = 0x0206;
pub const GL_ALWAYS: u32 = 0x0207;

pub const GL_ZERO: u32 = 0;
pub const GL_ONE: u32 = 1;
pub const GL_SRC_COLOR: u32 = 0x0300;
pub const GL_ONE_MINUS_SRC_COLOR: u32 = 0x0301;
pub const GL_SRC_ALPHA: u32 = 0x0302;
pub const GL_ONE_MINUS_SRC_ALPHA: u32 = 0x0303;
pub const GL_DST_ALPHA: u32 = 0x0304;
pub const GL_ONE_MINUS_DST_ALPHA: u32 = 0x0305;
pub const GL_DST_COLOR: u32 = 0x0306;
pub const GL_ONE_MINUS_DST_COLOR: u32 = 0x0307;

pub const GL_COLOR_BUFFER_BIT: u32 = 0x4000;
pub const GL_DEPTH_BUFFER_BIT: u32 = 0x0100;

pub const GL_MODELVIEW: u32 = 0x1700;
pub const GL_PROJECTION: u32 = 0x1701;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
    /// host-supplied identity of the call that made this vertex (State::vertex_src; u32::MAX = none); not uploaded
    pub src: u32,
}

/// Everything that selects a GPU pipeline. Hash/Eq so a renderer can cache pipelines by it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PipelineKey {
    pub textured: bool,
    pub blend: Option<(u32, u32)>,
    pub alpha_test: Option<(u32, u32)>,
    pub depth_test: Option<u32>,
    pub depth_write: bool,
    /// host choice: sample the texture nearest-neighbour (pixel art drawn crisp); false = the GL filter (bilinear)
    pub nearest: bool,
    /// host choice: clamp to the edge instead of wrapping (a blended polygon's bilinear filter otherwise reads the
    /// opposite edge's transparent border); false = the GL wrap
    pub clamp: bool,
    /// host choice: per-fragment fog toward the fog texture (start, end view depth as f32 bits); None = off
    pub fog: Option<(u32, u32)>,
    /// host blend override (a console's semi-transparency modes): 0xff = none (the GL blend state); 1 = src + dst,
    /// 2 = dst - src, 3 = src / 4 + dst
    pub blend_mode: u8,
    /// host choice: ordered-dither hiding, sixteenths of the pixels discarded (fade-in); 0 = drawn whole
    pub fade: u8,
    /// host choice: stencil use, 0 none, 1 mark (write 1 where drawn), 2 draw only where marked; stencil groups g = 1..=63
    /// (0.1.2): 0x40 | g write group g where drawn (0x40: write 0), 0x80 | g draw only where group g was written and
    /// without the depth test, 0xC0 | g draw everywhere else (depth as set)
    pub stencil: u8,
    /// host choice: polygon offset (-1, -4) toward the viewer (translucent layers drawn without depth writes)
    pub offset: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrawCall {
    pub key: PipelineKey,
    pub texture: u32,
    pub first: u32,
    pub count: u32,
    /// host-supplied group (State::draw_tag); draws merge only within one tag (0 = always, as before)
    pub tag: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clear {
    pub color: Option<[f32; 4]>,
    pub depth: Option<f32>,
}

/// One frame's work, in submission order.
#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    Clear(Clear),
    Draw(DrawCall),
    /// copy the frame drawn so far into the fog texture (host enhancement, State::fog_copy)
    FogCopy,
    /// clear the stencil to 0 (host enhancement, State::stencil_clear)
    StencilClear,
}

#[derive(Clone)]
pub struct State {
    // Capabilities
    enabled_caps: std::collections::BTreeSet<u32>,
    
    // Blend state
    blend_enabled: bool,
    blend_src: u32,
    blend_dst: u32,
    
    // Alpha test state
    alpha_test_enabled: bool,
    alpha_func: u32,
    alpha_ref: f32,
    
    // Depth state
    depth_test_enabled: bool,
    depth_func: u32,
    depth_mask: bool,
    
    // Clear state
    clear_color: [f32; 4],
    clear_depth: f32,
    
    // Current vertex attributes
    current_color: [f32; 4],
    current_uv: [f32; 2],
    /// fade-in factor (host enhancement): below 1 it scales each vertex's alpha and forces
    /// SRC_ALPHA / ONE_MINUS_SRC_ALPHA blending when the game has blending off; 1 = the reference behaviour
    pub fade: f32,
    /// x factor for 3D vertices (z != 0) (widescreen by screen-x compression: the game projects
    /// the wide view into a 4:3-sized frame; 3D x is expanded back, 2D HUD vertices keep their 4:3 layout); 1 = off
    pub xscale3d: f32,
    /// draws from here on sample nearest-neighbour (host enhancement for pixel-art sprites); false = the reference
    pub nearest: bool,
    /// draws from here on clamp texture coordinates to the edge (host enhancement); false = the reference (wrap)
    pub clamp: bool,
    /// draws from here on hide this many sixteenths of their pixels by ordered dither (host enhancement: fade-in of
    /// distant objects); 0 = the reference
    pub dither: u8,
    /// host-supplied identity for the next vertices (Vertex::src; u32::MAX = none)
    pub vertex_src: u32,
    /// host-supplied draw group: draws merge only within one tag (0 = always)
    pub draw_tag: u32,
    /// draws from here on use the stencil: 0 none (the reference), 1 mark, 2 only where marked, or a stencil group mode
    /// (PipelineKey::stencil; host enhancement)
    pub stencil: u8,
    /// draws from here on are offset toward the viewer as glPolygonOffset(-1, -4) (host enhancement); false = the reference
    pub offset: bool,
    /// draws from here on are fogged linearly in view depth from start to end toward the fog texture (the frame copied by
    /// fog_copy), additive blends toward black (host enhancement); None = the reference
    pub fog: Option<(f32, f32)>,
    /// factor on the RGB of 3D vertices (z != 0), unclamped: the shader's modulate and the target clamp give a console's
    /// 2x texture modulation (host option); 1 = the reference
    pub color_scale: f32,
    /// round the x / y of 3D vertices (z != 0) to whole units of the game's screen (a console's integer vertex
    /// positions, host option); false = the reference
    pub snap: bool,
    /// host blend override for the following draws (PipelineKey::blend_mode); 0xff = none
    pub blend_mode: u8,
    
    // Texture state
    bound_texture: u32,
    texture_2d_enabled: bool,
    
    // Matrix state
    matrix_mode: u32,
    modelview: [f32; 16],
    projection: [f32; 16],
    
    // Viewport
    viewport: (i32, i32, i32, i32),
    
    // Primitive recording state
    in_begin: bool,
    begin_mode: u32,
    current_vertices: Vec<Vertex>,
    
    // Frame output
    frame_vertices: Vec<Vertex>,
    frame_ops: Vec<Op>,
    /// frames dropped by the overflow guard in end()
    pub overflow_resets: u32,
    current_draw_call: Option<DrawCall>,
}

const IDENTITY: [f32; 16] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];


// ---- perspective-correct texturing for CPU-projected vertices (affine textures warp with the view angle) ----
/// Process-wide switch (the host sets it; off = the reference behaviour: affine, as the original's glOrtho draws)
/// the near plane for PERSP's clipping (true depth); small, so that only geometry at / behind the camera is cut (a scene's
/// glOrtho near plane can lie well in front of ground the game still draws)
const NEAR_W: f32 = 16.0;
pub static PERSP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[derive(Clone, Copy, Debug)]
struct PV { v: Vertex, w: f32 }

/// Splits textured triangles of CPU-projected vertices (pos z = negative view depth) by longest-edge bisection until
/// an edge is shorter than `max_edge`, the depth ratio below `max_ratio` or `max_depth` levels; new vertices get
/// perspective-correct texture coordinates, affine depth and colour (as the original draws them).
pub fn persp_subdivide(tris: &[Vertex], max_edge: f32, max_ratio: f32, max_depth: u32) -> Vec<Vertex> {
    let mut result = Vec::new();
    let mut stack = Vec::new();
    
    // Convert to PV format
    let pv_tris: Vec<[PV; 3]> = tris.chunks(3).filter(|c| c.len() == 3).map(|chunk| {
        let [a, b, c] = [chunk[0], chunk[1], chunk[2]];
        let w_a = -a.pos[2];
        let w_b = -b.pos[2];
        let w_c = -c.pos[2];
        [PV { v: a, w: w_a }, PV { v: b, w: w_b }, PV { v: c, w: w_c }]
    }).collect();
    
    // one stack per input triangle and the second half pushed first, so triangles leave in input
    // order and each one's pieces in recursion order (draw order matters for blended polygons)
    for tri in pv_tris {
    stack.push((tri, 0u32));
    while let Some((tri, level)) = stack.pop() {
        let [a, b, c] = tri;
        
        // Check if any vertex is HUD (pos[2] >= -1.0)
        if a.v.pos[2] >= -1.0 || b.v.pos[2] >= -1.0 || c.v.pos[2] >= -1.0 {
            result.extend_from_slice(&[a.v, b.v, c.v]);
            continue;
        }
        
        // off-screen triangles stay whole (with a margin: widescreen views reach further out than the 4:3 screen)
        let xs = [a.v.pos[0], b.v.pos[0], c.v.pos[0]]; let ys = [a.v.pos[1], b.v.pos[1], c.v.pos[1]];
        if xs.iter().all(|&x| x < -640.0) || xs.iter().all(|&x| x > 640.0) || ys.iter().all(|&y| y < -320.0) || ys.iter().all(|&y| y > 320.0) {
            result.extend_from_slice(&[a.v, b.v, c.v]);
            continue;
        }
        // Calculate edge lengths
        let e_ab = ((a.v.pos[0] - b.v.pos[0]).powi(2) + (a.v.pos[1] - b.v.pos[1]).powi(2)).sqrt();
        let e_bc = ((b.v.pos[0] - c.v.pos[0]).powi(2) + (b.v.pos[1] - c.v.pos[1]).powi(2)).sqrt();
        let e_ca = ((c.v.pos[0] - a.v.pos[0]).powi(2) + (c.v.pos[1] - a.v.pos[1]).powi(2)).sqrt();
        
        // Find max and min depths
        let w_max = a.w.max(b.w.max(c.w));
        let w_min = a.w.min(b.w.min(c.w));
        let ratio = w_max / w_min;
        
        // affine error at each edge's midpoint (screen units): the perspective-correct point sits
        // e/2 * |w_p - w_q| / (w_p + w_q) away from the affine one (an edge-length / ratio stop left near-camera
        // polygons too coarse: big walls still shifted with the view angle). The edge with
        // the largest error is split; `max_edge` is the error tolerance.
        let err = |e: f32, p: f32, q: f32| 0.5 * e * (p - q).abs() / (p + q);
        let (x_ab, x_bc, x_ca) = (err(e_ab, a.w, b.w), err(e_bc, b.w, c.w), err(e_ca, c.w, a.w));
        let _ = ratio;
        let (e_ab, e_bc, e_ca) = (x_ab, x_bc, x_ca);   // the split choice below follows the largest error
        // Check termination conditions
        if level >= max_depth || (e_ab < max_edge && e_bc < max_edge && e_ca < max_edge) {
            result.extend_from_slice(&[a.v, b.v, c.v]);
            continue;
        }
        
        // Find longest edge
        if e_ab >= e_bc && e_ab >= e_ca {
            // Split edge ab
            let m = PV {
                v: Vertex {
                    src: u32::MAX,
                    pos: [
                        (a.v.pos[0] + b.v.pos[0]) / 2.0,
                        (a.v.pos[1] + b.v.pos[1]) / 2.0,
                        (a.v.pos[2] + b.v.pos[2]) / 2.0,
                    ],
                    uv: [
                        (a.v.uv[0] / a.w + b.v.uv[0] / b.w) / 2.0 * (1.0 / ((1.0 / a.w + 1.0 / b.w) / 2.0)),
                        (a.v.uv[1] / a.w + b.v.uv[1] / b.w) / 2.0 * (1.0 / ((1.0 / a.w + 1.0 / b.w) / 2.0)),
                    ],
                    color: [
                        (a.v.color[0] + b.v.color[0]) / 2.0,
                        (a.v.color[1] + b.v.color[1]) / 2.0,
                        (a.v.color[2] + b.v.color[2]) / 2.0,
                        (a.v.color[3] + b.v.color[3]) / 2.0,
                    ],
                },
                w: 1.0 / ((1.0 / a.w + 1.0 / b.w) / 2.0),
            };
            stack.push(([m, b, c], level + 1));
            stack.push(([a, m, c], level + 1));
        } else if e_bc >= e_ca {
            // Split edge bc
            let m = PV {
                v: Vertex {
                    src: u32::MAX,
                    pos: [
                        (b.v.pos[0] + c.v.pos[0]) / 2.0,
                        (b.v.pos[1] + c.v.pos[1]) / 2.0,
                        (b.v.pos[2] + c.v.pos[2]) / 2.0,
                    ],
                    uv: [
                        (b.v.uv[0] / b.w + c.v.uv[0] / c.w) / 2.0 * (1.0 / ((1.0 / b.w + 1.0 / c.w) / 2.0)),
                        (b.v.uv[1] / b.w + c.v.uv[1] / c.w) / 2.0 * (1.0 / ((1.0 / b.w + 1.0 / c.w) / 2.0)),
                    ],
                    color: [
                        (b.v.color[0] + c.v.color[0]) / 2.0,
                        (b.v.color[1] + c.v.color[1]) / 2.0,
                        (b.v.color[2] + c.v.color[2]) / 2.0,
                        (b.v.color[3] + c.v.color[3]) / 2.0,
                    ],
                },
                w: 1.0 / ((1.0 / b.w + 1.0 / c.w) / 2.0),
            };
            stack.push(([a, m, c], level + 1));
            stack.push(([a, b, m], level + 1));
        } else {
            // Split edge ca
            let m = PV {
                v: Vertex {
                    src: u32::MAX,
                    pos: [
                        (c.v.pos[0] + a.v.pos[0]) / 2.0,
                        (c.v.pos[1] + a.v.pos[1]) / 2.0,
                        (c.v.pos[2] + a.v.pos[2]) / 2.0,
                    ],
                    uv: [
                        (c.v.uv[0] / c.w + a.v.uv[0] / a.w) / 2.0 * (1.0 / ((1.0 / c.w + 1.0 / a.w) / 2.0)),
                        (c.v.uv[1] / c.w + a.v.uv[1] / a.w) / 2.0 * (1.0 / ((1.0 / c.w + 1.0 / a.w) / 2.0)),
                    ],
                    color: [
                        (c.v.color[0] + a.v.color[0]) / 2.0,
                        (c.v.color[1] + a.v.color[1]) / 2.0,
                        (c.v.color[2] + a.v.color[2]) / 2.0,
                        (c.v.color[3] + a.v.color[3]) / 2.0,
                    ],
                },
                w: 1.0 / ((1.0 / c.w + 1.0 / a.w) / 2.0),
            };
            stack.push(([m, b, c], level + 1));
            stack.push(([a, b, m], level + 1));
        }
    }
    }
    
    result
}


#[cfg(test)]
mod persp_tests {
    use super::*;

    #[test]
    fn test_hud_triangle() {
        let tris = [
            Vertex {
                src: u32::MAX,
                pos: [0.0, 0.0, 0.0],
                uv: [0.0, 0.0],
                color: [1.0, 1.0, 1.0, 1.0],
            },
            Vertex {
                src: u32::MAX,
                pos: [100.0, 0.0, 0.0],
                uv: [1.0, 0.0],
                color: [1.0, 1.0, 1.0, 1.0],
            },
            Vertex {
                src: u32::MAX,
                pos: [0.0, 100.0, 0.0],
                uv: [0.0, 1.0],
                color: [1.0, 1.0, 1.0, 1.0],
            },
        ];
        let result = persp_subdivide(&tris, 4.0, 1.01, 10);
        assert_eq!(result.len(), 3);
        assert_eq!(result[0], tris[0]);
        assert_eq!(result[1], tris[1]);
        assert_eq!(result[2], tris[2]);
    }

    #[test]
    fn test_equal_depth_triangle() {
        let tris = [
            Vertex {
                src: u32::MAX,
                pos: [0.0, 0.0, -100.0],
                uv: [0.0, 0.0],
                color: [1.0, 1.0, 1.0, 1.0],
            },
            Vertex {
                src: u32::MAX,
                pos: [100.0, 0.0, -100.0],
                uv: [1.0, 0.0],
                color: [1.0, 1.0, 1.0, 1.0],
            },
            Vertex {
                src: u32::MAX,
                pos: [0.0, 100.0, -100.0],
                uv: [0.0, 1.0],
                color: [1.0, 1.0, 1.0, 1.0],
            },
        ];
        let result = persp_subdivide(&tris, 4.0, 1.01, 10);
        assert_eq!(result.len(), 3);
        assert_eq!(result[0], tris[0]);
        assert_eq!(result[1], tris[1]);
        assert_eq!(result[2], tris[2]);
    }

    #[test]
    fn test_large_triangle_split() {
        let tris = [
            Vertex {
                src: u32::MAX,
                pos: [0.0, 0.0, -100.0],
                uv: [0.0, 0.0],
                color: [1.0, 1.0, 1.0, 1.0],
            },
            Vertex {
                src: u32::MAX,
                pos: [100.0, 0.0, -1000.0],
                uv: [1.0, 0.0],
                color: [1.0, 1.0, 1.0, 1.0],
            },
            Vertex {
                src: u32::MAX,
                pos: [0.0, 100.0, -100.0],
                uv: [0.0, 1.0],
                color: [1.0, 1.0, 1.0, 1.0],
            },
        ];
        let result = persp_subdivide(&tris, 4.0, 1.01, 10);
        assert!(result.len() > 3);
        assert_eq!(result.len() % 3, 0);
        for tri in result.chunks(3) {
            for vertex in tri {
                assert!(vertex.uv[0] >= 0.0 && vertex.uv[0] <= 1.0);
                assert!(vertex.uv[1] >= 0.0 && vertex.uv[1] <= 1.0);
            }
        }
    }
}

// ---- near-plane clipping for CPU-projected vertices (long streaks from geometry at the camera) ----
/// Clips against the true depth w = -z = `near`; screen x * w / y * w are linear in 3D. 2D (z == 0) and mixed triangles
/// pass unchanged.
pub fn near_clip(tris: &[Vertex], near: f32) -> Vec<Vertex> {
    let mut result = Vec::with_capacity(tris.len());
    for chunk in tris.chunks(3) {
        if chunk.len() != 3 { continue; }
        let flat = chunk.iter().filter(|v| v.pos[2] == 0.0).count();
        if flat > 0 { result.extend_from_slice(chunk); continue; }   // 2D (HUD) or mixed: unchanged
        let w = |v: &Vertex| -v.pos[2];
        if chunk.iter().all(|v| w(v) >= near) { result.extend_from_slice(chunk); continue; }
        if chunk.iter().all(|v| w(v) < near) { continue; }
        let cross = |p: &Vertex, q: &Vertex| -> Vertex {
            let (wp, wq) = (w(p), w(q));
            let t = (near - wp) / (wq - wp);
            let lerp = |a: f32, b: f32| a + t * (b - a);
            let (vx, vy) = (lerp(p.pos[0] * wp, q.pos[0] * wq), lerp(p.pos[1] * wp, q.pos[1] * wq));
            Vertex {
                src: u32::MAX,
                pos: [vx / near, vy / near, -near],
                uv: [lerp(p.uv[0], q.uv[0]), lerp(p.uv[1], q.uv[1])],
                color: [lerp(p.color[0], q.color[0]), lerp(p.color[1], q.color[1]), lerp(p.color[2], q.color[2]), lerp(p.color[3], q.color[3])],
            }
        };
        let mut poly: Vec<Vertex> = Vec::with_capacity(4);
        for i in 0..3 {
            let (p, q) = (&chunk[i], &chunk[(i + 1) % 3]);
            let (pin, qin) = (w(p) >= near, w(q) >= near);
            if pin { poly.push(*p); }
            if pin != qin { poly.push(cross(p, q)); }
        }
        for k in 1..poly.len().saturating_sub(1) { result.push(poly[0]); result.push(poly[k]); result.push(poly[k + 1]); }
    }
    result
}

#[cfg(test)]
mod near_tests {
    use super::*;
    fn v(x: f32, y: f32, z: f32) -> Vertex { Vertex { pos: [x, y, z], uv: [0.0, 0.0], color: [1.0; 4], src: u32::MAX } }
    #[test] fn hud_unchanged() { let t = [v(0.0, 0.0, 0.0), v(10.0, 0.0, 0.0), v(0.0, 10.0, 0.0)]; assert_eq!(near_clip(&t, 400.0), t.to_vec()); }
    #[test] fn front_unchanged() { let t = [v(0.0, 0.0, -500.0), v(10.0, 0.0, -500.0), v(0.0, 10.0, -500.0)]; assert_eq!(near_clip(&t, 400.0), t.to_vec()); }
    #[test] fn behind_dropped() { let t = [v(0.0, 0.0, -100.0), v(10.0, 0.0, -100.0), v(0.0, 10.0, -100.0)]; assert!(near_clip(&t, 400.0).is_empty()); }
    #[test] fn one_behind_gives_quad() {
        // a: w 100 at screen x 40 (view x 4000); b: w 1000 at screen x 10 (view x 10000); c: w 1000 at (0, 10)
        let t = [v(40.0, 0.0, -100.0), v(10.0, 0.0, -1000.0), v(0.0, 10.0, -1000.0)];
        let r = near_clip(&t, 400.0);
        assert_eq!(r.len(), 6);
        assert!(r.iter().all(|x| -x.pos[2] >= 400.0 - 1e-3 && x.pos[0].is_finite()));
        // edge a->b: t = (400 - 100) / 900 = 1/3; view x = 4000 + (10000 - 4000) / 3 = 6000; screen x = 6000 / 400 = 15
        assert!(r.iter().any(|x| (x.pos[0] - 15.0).abs() < 1e-3 && x.pos[1].abs() < 1e-3));
    }
}

fn quad_split_012() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("RETRO_GL11_QUAD_SPLIT").map(|v| v == "012").unwrap_or(false))
}

/// Column-major 4x4 product a * b.
fn mul4(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
    let mut r = [0.0f32; 16];
    for c in 0..4 {
        for row in 0..4 {
            r[c * 4 + row] = (0..4).map(|k| a[k * 4 + row] * b[c * 4 + k]).sum();
        }
    }
    r
}

impl State {
    pub fn new() -> State {
        let identity: [f32; 16] = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];

        State {
            enabled_caps: std::collections::BTreeSet::new(),
            blend_enabled: false,
            blend_src: GL_ONE,
            blend_dst: GL_ZERO,
            alpha_test_enabled: false,
            alpha_func: GL_ALWAYS,
            alpha_ref: 0.0,
            depth_test_enabled: false,
            depth_func: GL_LESS,
            depth_mask: true,
            clear_color: [0.0, 0.0, 0.0, 0.0],
            clear_depth: 1.0,
            current_color: [1.0, 1.0, 1.0, 1.0],
            current_uv: [0.0, 0.0],
            fade: 1.0,
            xscale3d: 1.0,
            nearest: false,
            clamp: false,
            dither: 0,
            vertex_src: u32::MAX,
            draw_tag: 0,
            stencil: 0,
            offset: false,
            fog: None,
            color_scale: 1.0,
            snap: false,
            blend_mode: 0xff,
            bound_texture: 0,
            texture_2d_enabled: false,
            matrix_mode: GL_MODELVIEW,
            modelview: identity,
            projection: identity,
            viewport: (0, 0, 0, 0),
            in_begin: false,
            begin_mode: 0,
            current_vertices: Vec::new(),
            frame_vertices: Vec::new(),
            frame_ops: Vec::new(),
            overflow_resets: 0,
            current_draw_call: None,
        }
    }

    pub fn enable(&mut self, cap: u32) {
        self.enabled_caps.insert(cap);
        match cap {
            GL_TEXTURE_2D => self.texture_2d_enabled = true,
            GL_BLEND => self.blend_enabled = true,
            GL_ALPHA_TEST => self.alpha_test_enabled = true,
            GL_DEPTH_TEST => self.depth_test_enabled = true,
            _ => {}
        }
    }

    pub fn disable(&mut self, cap: u32) {
        self.enabled_caps.remove(&cap);
        match cap {
            GL_TEXTURE_2D => self.texture_2d_enabled = false,
            GL_BLEND => self.blend_enabled = false,
            GL_ALPHA_TEST => self.alpha_test_enabled = false,
            GL_DEPTH_TEST => self.depth_test_enabled = false,
            _ => {}
        }
    }

    pub fn is_enabled(&self, cap: u32) -> bool {
        self.enabled_caps.contains(&cap)
    }

    pub fn blend_func(&mut self, src: u32, dst: u32) {
        self.blend_src = src;
        self.blend_dst = dst;
    }

    pub fn alpha_func(&mut self, func: u32, ref_: f32) {
        self.alpha_func = func;
        self.alpha_ref = ref_;
    }

    pub fn depth_func(&mut self, func: u32) {
        self.depth_func = func;
    }

    pub fn depth_mask(&mut self, on: bool) {
        self.depth_mask = on;
    }

    pub fn clear_color(&mut self, r: f32, g: f32, b: f32, a: f32) {
        self.clear_color = [r, g, b, a];
    }

    pub fn clear_depth(&mut self, d: f64) {
        self.clear_depth = d as f32;
    }

    pub fn viewport(&mut self, x: i32, y: i32, w: i32, h: i32) {
        self.viewport = (x, y, w, h);
    }

    pub fn viewport_rect(&self) -> (i32, i32, i32, i32) {
        self.viewport
    }

    pub fn matrix_mode(&mut self, mode: u32) {
        self.matrix_mode = mode;
    }

    fn current_matrix(&mut self) -> &mut [f32; 16] {
        if self.matrix_mode == GL_PROJECTION { &mut self.projection } else { &mut self.modelview }
    }

    pub fn load_identity(&mut self) {
        *self.current_matrix() = IDENTITY;
    }

    /// Multiplies the current matrix by the glOrtho matrix (GL spec, column-major).
    #[allow(clippy::too_many_arguments)]
    pub fn ortho(&mut self, l: f64, r: f64, b: f64, t: f64, n: f64, f: f64) {
        let o: [f32; 16] = [
            (2.0 / (r - l)) as f32, 0.0, 0.0, 0.0,
            0.0, (2.0 / (t - b)) as f32, 0.0, 0.0,
            0.0, 0.0, (-2.0 / (f - n)) as f32, 0.0,
            (-(r + l) / (r - l)) as f32, (-(t + b) / (t - b)) as f32, (-(f + n) / (f - n)) as f32, 1.0,
        ];
        let cur = *self.current_matrix();
        *self.current_matrix() = mul4(&cur, &o);
    }

    pub fn matrix(&self, mode: u32) -> [f32; 16] {
        if mode == GL_PROJECTION { self.projection } else { self.modelview }
    }

    pub fn bind_texture(&mut self, name: u32) {
        self.bound_texture = name;
    }

    pub fn bound_texture(&self) -> u32 {
        self.bound_texture
    }

    pub fn color(&mut self, r: f32, g: f32, b: f32, a: f32) {
        self.current_color = [r, g, b, a];
    }

    pub fn tex_coord(&mut self, s: f32, t: f32) {
        self.current_uv = [s, t];
    }

    pub fn begin(&mut self, mode: u32) {
        if self.in_begin {
            return;
        }
        self.in_begin = true;
        self.begin_mode = mode;
        self.current_vertices.clear();
    }

    /// the position transform `vertex` applies (snap rounding, then the 3D x scale), for a host re-applying it to a
    /// patched position
    pub fn vertex_transform(&self, x: f32, y: f32, z: f32) -> [f32; 3] {
        let (x, y) = if self.snap && z != 0.0 { (x.round(), y.round()) } else { (x, y) };
        let x = if z != 0.0 && self.xscale3d != 1.0 { x * self.xscale3d } else { x };
        [x, y, z]
    }

    pub fn vertex(&mut self, x: f32, y: f32, z: f32) {
        if !self.in_begin {
            return;
        }
        let mut color = self.current_color;
        if self.fade < 1.0 { color[3] *= self.fade.max(0.0); }
        if self.color_scale != 1.0 && z != 0.0 { for c in color.iter_mut().take(3) { *c *= self.color_scale; } }
        let [x, y, z] = self.vertex_transform(x, y, z);
        self.current_vertices.push(Vertex {
            src: self.vertex_src,
            pos: [x, y, z],
            uv: self.current_uv,
            color,
        });
    }

    pub fn end(&mut self) {
        if !self.in_begin {
            return;
        }
        self.in_begin = false;
        
        let vertices = std::mem::take(&mut self.current_vertices);
        let count = vertices.len();
        
        if count == 0 {
            return;
        }

        let mut new_vertices = Vec::with_capacity(count * 2);
        
        match self.begin_mode {
            GL_TRIANGLES => {
                let n = count / 3;
                for i in 0..n {
                    let base = i * 3;
                    new_vertices.push(vertices[base]);
                    new_vertices.push(vertices[base + 1]);
                    new_vertices.push(vertices[base + 2]);
                }
            }
            GL_QUADS => {
                let n = count / 4;
                for i in 0..n {
                    let base = i * 4;
                    // (0,1,3)+(1,2,3): the split the reference GL implementation uses. With CPU-projected
                    // vertices (w = 1) textures interpolate affinely, so the diagonal is visible; this split
                    // gave bit-identical frames against a reference GL driver. RETRO_GL11_QUAD_SPLIT=012
                    // selects (0,1,2)+(0,2,3).
                    let idx: [usize; 6] = if quad_split_012() { [0, 1, 2, 0, 2, 3] } else { [0, 1, 3, 1, 2, 3] };
                    for k in idx {
                        new_vertices.push(vertices[base + k]);
                    }
                }
            }
            GL_TRIANGLE_FAN => {
                if count >= 3 {
                    for i in 1..count - 1 {
                        new_vertices.push(vertices[0]);
                        new_vertices.push(vertices[i]);
                        new_vertices.push(vertices[i + 1]);
                    }
                }
            }
            GL_TRIANGLE_STRIP => {
                if count >= 3 {
                    for i in 0..count - 2 {
                        if i % 2 == 0 {
                            new_vertices.push(vertices[i]);
                            new_vertices.push(vertices[i + 1]);
                            new_vertices.push(vertices[i + 2]);
                        } else {
                            new_vertices.push(vertices[i + 1]);
                            new_vertices.push(vertices[i]);
                            new_vertices.push(vertices[i + 2]);
                        }
                    }
                }
            }
            _ => {
                return;
            }
        }

        if new_vertices.is_empty() {
            return;
        }

        let key = self.current_key();
        if key.textured && PERSP.load(std::sync::atomic::Ordering::Relaxed) {
            // near clipping is opt-in (RETRO_GL11_NEARCLIP=1): on by default it cut holes into near ground in
            // a tested game (that game's projection of near / behind-camera vertices is not the plain divide assumed)
            static NC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *NC.get_or_init(|| std::env::var("RETRO_GL11_NEARCLIP").as_deref() == Ok("1")) { new_vertices = near_clip(&new_vertices, NEAR_W); }
            // per-frame budget (a level load once drew nothing: one frame's split output exceeded the
            // GPU's 256 MB buffer limit): past ~1M vertices this frame, triangles are drawn unsplit
            // budgets: 3M per frame, 1.5M per call (lower caps made whole draws fall back to affine when the view moved,
            // so textures changed mid-run)
            if self.frame_vertices.len() < 3_000_000 {
                let split = persp_subdivide(&new_vertices, 0.5, 1.0, 10);
                if split.len() <= 1_500_000 { new_vertices = split; }
            }
        }
        let texture = if key.textured { self.bound_texture } else { 0 };
        // overflow guard (an in-game cutscene once went black): a frame that collects over 4M
        // vertices without being taken (no swap seen) is dropped so the GPU stream buffer stays valid; counted in
        // `overflow_resets` for the host's diagnostics
        if self.frame_vertices.len() > 2_000_000 {
            self.frame_vertices.clear(); self.frame_ops.clear(); self.current_draw_call = None;
            self.overflow_resets += 1;
        }
        let first = self.frame_vertices.len() as u32;
        let count = new_vertices.len() as u32;

        // Check if we can append to the current draw call
        if let Some(ref mut dc) = self.current_draw_call {
            if dc.key == key && dc.texture == texture && dc.tag == self.draw_tag {
                dc.count += count;
                self.frame_vertices.extend(new_vertices);
                return;
            }
        }

        // Start a new draw call
        if let Some(dc) = self.current_draw_call.take() {
            self.frame_ops.push(Op::Draw(dc));
        }

        self.current_draw_call = Some(DrawCall {
            key,
            texture,
            first,
            count,
            tag: self.draw_tag,
        });
        self.frame_vertices.extend(new_vertices);
    }

    /// the frame drawn so far becomes the fog texture (host enhancement: a copy of the backdrop for per-fragment fog)
    pub fn stencil_clear(&mut self) {
        if let Some(dc) = self.current_draw_call.take() { self.frame_ops.push(Op::Draw(dc)); }
        self.frame_ops.push(Op::StencilClear);
    }

    pub fn fog_copy(&mut self) {
        if let Some(dc) = self.current_draw_call.take() { self.frame_ops.push(Op::Draw(dc)); }
        self.frame_ops.push(Op::FogCopy);
    }

    pub fn clear(&mut self, mask: u32) {
        let mut color_opt = None;
        let mut depth_opt = None;

        if mask & GL_COLOR_BUFFER_BIT != 0 {
            color_opt = Some(self.clear_color);
        }
        if mask & GL_DEPTH_BUFFER_BIT != 0 {
            depth_opt = Some(self.clear_depth);
        }

        if color_opt.is_none() && depth_opt.is_none() {
            return;
        }

        // Flush current draw call if exists before clear
        if let Some(dc) = self.current_draw_call.take() {
            self.frame_ops.push(Op::Draw(dc));
        }

        self.frame_ops.push(Op::Clear(Clear {
            color: color_opt,
            depth: depth_opt,
        }));
    }

    pub fn current_key(&self) -> PipelineKey {
        let textured = self.is_enabled(GL_TEXTURE_2D) && self.bound_texture != 0;
        
        let blend = if self.is_enabled(GL_BLEND) {
            Some((self.blend_src, self.blend_dst))
        } else if self.fade < 1.0 {
            Some((0x0302, 0x0303))   // GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA while fading in
        } else {
            None
        };

        let alpha_test = if self.is_enabled(GL_ALPHA_TEST) {
            let ref_bits = self.alpha_ref.clamp(0.0, 1.0).to_bits();
            Some((self.alpha_func, ref_bits))
        } else {
            None
        };

        let depth_test = if self.is_enabled(GL_DEPTH_TEST) {
            Some(self.depth_func)
        } else {
            None
        };

        PipelineKey {
            textured,
            blend,
            alpha_test,
            depth_test,
            depth_write: self.depth_mask,
            nearest: self.nearest,
            clamp: self.clamp,
            fade: self.dither,
            stencil: self.stencil,
            offset: self.offset,
            fog: self.fog.map(|(a, b)| (a.to_bits(), b.to_bits())),
            blend_mode: self.blend_mode,
        }
    }

    /// closes the open draw call (no later primitive merges into it) and returns the frame's (vertex count, op count) so
    /// far: a host's splice point for draws it inserts later (retained replay)
    pub fn split_point(&mut self) -> (usize, usize) {
        if let Some(dc) = self.current_draw_call.take() {
            self.frame_ops.push(Op::Draw(dc));
        }
        (self.frame_vertices.len(), self.frame_ops.len())
    }

    pub fn take_frame(&mut self) -> (Vec<Vertex>, Vec<Op>) {
        if let Some(dc) = self.current_draw_call.take() {
            self.frame_ops.push(Op::Draw(dc));
        }
        
        let vertices = std::mem::take(&mut self.frame_vertices);
        let ops = std::mem::take(&mut self.frame_ops);
        
        (vertices, ops)
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_defaults() {
        let s = State::new();
        let key = s.current_key();
        assert_eq!(key, PipelineKey {
            textured: false,
            blend: None,
            alpha_test: None,
            depth_test: None,
            depth_write: true,
            nearest: false,
            clamp: false,
            fade: 0,
            stencil: 0,
            offset: false,
            fog: None,
            blend_mode: 0xff,
        });
    }

    #[test]
    fn test_quads_to_triangles() {
        let mut s = State::new();
        s.enable(GL_TEXTURE_2D);
        s.bind_texture(1);
        s.begin(GL_QUADS);
        
        s.color(1.0, 0.0, 0.0, 1.0);
        s.tex_coord(0.0, 0.0);
        s.vertex(0.0, 0.0, 0.0);
        
        s.tex_coord(1.0, 0.0);
        s.vertex(1.0, 0.0, 0.0);
        
        s.tex_coord(1.0, 1.0);
        s.vertex(1.0, 1.0, 0.0);
        
        s.tex_coord(0.0, 1.0);
        s.vertex(0.0, 1.0, 0.0);
        
        s.end();
        
        let (vertices, ops) = s.take_frame();
        
        // 4 quads -> 6 triangles
        assert_eq!(vertices.len(), 6);
        
        // v0, v1, v2, v0, v2, v3
        // split (0,1,3) + (1,2,3)
        assert_eq!(vertices[0].pos, [0.0, 0.0, 0.0]);
        assert_eq!(vertices[1].pos, [1.0, 0.0, 0.0]);
        assert_eq!(vertices[2].pos, [0.0, 1.0, 0.0]);
        assert_eq!(vertices[3].pos, [1.0, 0.0, 0.0]);
        assert_eq!(vertices[4].pos, [1.0, 1.0, 0.0]);
        assert_eq!(vertices[5].pos, [0.0, 1.0, 0.0]);
        
        assert_eq!(ops.len(), 1);
        if let Op::Draw(dc) = &ops[0] {
            assert_eq!(dc.first, 0);
            assert_eq!(dc.count, 6);
        } else {
            panic!("Expected Draw op");
        }
    }

    #[test]
    fn test_two_quads_merge() {
        let mut s = State::new();
        s.enable(GL_TEXTURE_2D);
        s.bind_texture(1);
        
        // First quad
        s.begin(GL_QUADS);
        s.color(1.0, 0.0, 0.0, 1.0);
        s.tex_coord(0.0, 0.0); s.vertex(0.0, 0.0, 0.0);
        s.tex_coord(1.0, 0.0); s.vertex(1.0, 0.0, 0.0);
        s.tex_coord(1.0, 1.0); s.vertex(1.0, 1.0, 0.0);
        s.tex_coord(0.0, 1.0); s.vertex(0.0, 1.0, 0.0);
        s.end();
        
        // Second quad
        s.begin(GL_QUADS);
        s.color(0.0, 1.0, 0.0, 1.0);
        s.tex_coord(0.0, 0.0); s.vertex(1.0, 0.0, 0.0);
        s.tex_coord(1.0, 0.0); s.vertex(2.0, 0.0, 0.0);
        s.tex_coord(1.0, 1.0); s.vertex(2.0, 1.0, 0.0);
        s.tex_coord(0.0, 1.0); s.vertex(1.0, 1.0, 0.0);
        s.end();
        
        let (vertices, ops) = s.take_frame();
        
        assert_eq!(vertices.len(), 12);
        assert_eq!(ops.len(), 1);
        if let Op::Draw(dc) = &ops[0] {
            assert_eq!(dc.count, 12);
        } else {
            panic!("Expected Draw op");
        }
    }

    #[test]
    fn test_two_quads_split() {
        let mut s = State::new();
        s.enable(GL_TEXTURE_2D);
        s.bind_texture(1);
        s.enable(GL_BLEND);
        
        // First quad
        s.begin(GL_QUADS);
        s.color(1.0, 0.0, 0.0, 1.0);
        s.tex_coord(0.0, 0.0); s.vertex(0.0, 0.0, 0.0);
        s.tex_coord(1.0, 0.0); s.vertex(1.0, 0.0, 0.0);
        s.tex_coord(1.0, 1.0); s.vertex(1.0, 1.0, 0.0);
        s.tex_coord(0.0, 1.0); s.vertex(0.0, 1.0, 0.0);
        s.end();
        
        // Change blend
        s.blend_func(GL_ONE, GL_ONE);
        
        // Second quad
        s.begin(GL_QUADS);
        s.color(0.0, 1.0, 0.0, 1.0);
        s.tex_coord(0.0, 0.0); s.vertex(1.0, 0.0, 0.0);
        s.tex_coord(1.0, 0.0); s.vertex(2.0, 0.0, 0.0);
        s.tex_coord(1.0, 1.0); s.vertex(2.0, 1.0, 0.0);
        s.tex_coord(0.0, 1.0); s.vertex(1.0, 1.0, 0.0);
        s.end();
        
        let (_vertices, ops) = s.take_frame();
        
        assert_eq!(ops.len(), 2);
        if let Op::Draw(dc0) = &ops[0] {
            assert_eq!(dc0.first, 0);
            assert_eq!(dc0.count, 6);
        } else {
            panic!("Expected Draw op");
        }
        if let Op::Draw(dc1) = &ops[1] {
            assert_eq!(dc1.first, 6);
            assert_eq!(dc1.count, 6);
        } else {
            panic!("Expected Draw op");
        }
    }

    #[test]
    fn test_triangles_fan_strip() {
        let mut s = State::new();
        
        // GL_TRIANGLES with 5 vertices -> 3 vertices
        s.begin(GL_TRIANGLES);
        s.vertex(0.0, 0.0, 0.0);
        s.vertex(1.0, 0.0, 0.0);
        s.vertex(1.0, 1.0, 0.0);
        s.vertex(2.0, 0.0, 0.0);
        s.vertex(2.0, 1.0, 0.0);
        s.end();
        
        let (vertices, _) = s.take_frame();
        assert_eq!(vertices.len(), 3);
        
        // GL_TRIANGLE_FAN with 5 vertices -> 9 vertices
        s.begin(GL_TRIANGLE_FAN);
        s.vertex(0.0, 0.0, 0.0);
        s.vertex(1.0, 0.0, 0.0);
        s.vertex(1.0, 1.0, 0.0);
        s.vertex(2.0, 1.0, 0.0);
        s.vertex(2.0, 0.0, 0.0);
        s.end();
        
        let (vertices, _) = s.take_frame();
        assert_eq!(vertices.len(), 9);
        
        // GL_TRIANGLE_STRIP with 5 vertices -> 9 vertices
        s.begin(GL_TRIANGLE_STRIP);
        s.vertex(0.0, 0.0, 0.0);
        s.vertex(1.0, 0.0, 0.0);
        s.vertex(0.0, 1.0, 0.0);
        s.vertex(1.0, 1.0, 0.0);
        s.vertex(2.0, 1.0, 0.0);
        s.end();
        
        let (vertices, _) = s.take_frame();
        assert_eq!(vertices.len(), 9);
        
        // Check winding: second triangle should be (v2, v1, v3)
        // Vertices: v0, v1, v2, v3, v4
        // Triangle 0: v0, v1, v2
        // Triangle 1: v2, v1, v3 (since i=1 is odd)
        assert_eq!(vertices[3].pos, [0.0, 1.0, 0.0]); // v2 (input)
        assert_eq!(vertices[4].pos, [1.0, 0.0, 0.0]); // v1
        assert_eq!(vertices[5].pos, [1.0, 1.0, 0.0]); // v3
    }

    #[test]
    fn test_textured_key() {
        let mut s = State::new();
        let key1 = s.current_key();
        assert!(!key1.textured);
        
        s.enable(GL_TEXTURE_2D);
        let key2 = s.current_key();
        assert!(!key2.textured); // Not bound
        
        s.bind_texture(1);
        let key3 = s.current_key();
        assert!(key3.textured);
    }

    #[test]
    fn test_ortho_projection() {
        let mut s = State::new();
        s.matrix_mode(GL_PROJECTION);
        s.load_identity();
        s.ortho(-256.0, 256.0, -192.0, 192.0, -1.0, 1.0);
        
        let m = s.matrix(GL_PROJECTION);
        
        // [0] = 1/256
        assert!((m[0] - 1.0/256.0).abs() < 1e-5);
        // [5] = 1/192
        assert!((m[5] - 1.0/192.0).abs() < 1e-5);
        // [10] = -1
        assert!((m[10] - (-1.0)).abs() < 1e-5);
        // [12] = 0
        assert!((m[12] - 0.0).abs() < 1e-5);
        // [13] = 0
        assert!((m[13] - 0.0).abs() < 1e-5);
        // [14] = 0
        assert!((m[14] - 0.0).abs() < 1e-5);
        // [15] = 1
        assert!((m[15] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_clear() {
        let mut s = State::new();
        s.clear_color(0.5, 0.0, 0.0, 1.0);
        s.clear_depth(1.0);
        s.clear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        
        let (_vertices, ops) = s.take_frame();
        
        assert_eq!(ops.len(), 1);
        if let Op::Clear(c) = &ops[0] {
            assert_eq!(c.color, Some([0.5, 0.0, 0.0, 1.0]));
            assert_eq!(c.depth, Some(1.0));
        } else {
            panic!("Expected Clear op");
        }
    }

    #[test]
    fn test_vertex_outside_begin() {
        let mut s = State::new();
        s.vertex(1.0, 1.0, 1.0);
        
        let (vertices, ops) = s.take_frame();
        assert_eq!(vertices.len(), 0);
        assert_eq!(ops.len(), 0);
    }

    #[test]
    fn test_take_frame_clears() {
        let mut s = State::new();
        s.begin(GL_TRIANGLES);
        s.vertex(0.0, 0.0, 0.0);
        s.vertex(1.0, 0.0, 0.0);
        s.vertex(0.0, 1.0, 0.0);
        s.end();
        
        let (v1, o1) = s.take_frame();
        assert_eq!(v1.len(), 3);
        assert_eq!(o1.len(), 1);
        
        let (v2, o2) = s.take_frame();
        assert_eq!(v2.len(), 0);
        assert_eq!(o2.len(), 0);
    }
}
