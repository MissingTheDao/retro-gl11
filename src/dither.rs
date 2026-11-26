//! 15-bit colour with the PlayStation GPU's 4x4 ordered dither as a retro-wgpu post pass (host option, e.g. a PS1 look).

use retro_wgpu::{self as rw, Gpu, PostPass, TARGET_FORMAT};
use rw::wgpu;

const DITHER_WGSL: &str = r#"
@group(0) @binding(0) var src: texture_2d<f32>;

@vertex
fn vs(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0)
    );
    return vec4<f32>(pos[vertex_index], 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(floor(pos.xy));
    let c = textureLoad(src, p, 0);
    
    let m = array<i32, 16>(-4, 0, -3, 1, 2, -2, 3, -1, -3, 1, -4, 0, 3, -1, 2, -2);
    let d = f32(m[(p.y & 3) * 4 + (p.x & 3)]);
    
    let v = clamp(floor(c.rgb * 255.0 + 0.5) + vec3<f32>(d), vec3<f32>(0.0), vec3<f32>(255.0));
    let q = floor(v / 8.0);
    
    let out = (q * 8.0 + floor(q / 4.0)) / 255.0;   // q << 3 | q >> 2, as the console's DAC
    return vec4<f32>(out, c.a);
}
"#;

fn tex_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture { 
            sample_type: wgpu::TextureSampleType::Float { filterable: false }, 
            view_dimension: wgpu::TextureViewDimension::D2, 
            multisampled: false 
        },
        count: None,
    }
}

pub struct Dither15 { 
    layout: wgpu::BindGroupLayout, 
    pipeline: wgpu::RenderPipeline 
}

impl Dither15 {
    pub fn new(gpu: &Gpu) -> Dither15 {
        let d = &gpu.device;
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { 
            label: Some("dither15"), 
            entries: &[tex_entry(0)] 
        });
        let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor { 
            label: Some("dither15"), 
            source: wgpu::ShaderSource::Wgsl(DITHER_WGSL.into()) 
        });
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { 
            label: Some("dither15"), 
            bind_group_layouts: &[Some(&layout)], 
            immediate_size: 0 
        });
        let pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("dither15"),
            layout: Some(&pl),
            vertex: wgpu::VertexState { 
                module: &shader, 
                entry_point: Some("vs"), 
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState { 
                module: &shader, 
                entry_point: Some("fs"), 
                targets: &[Some(TARGET_FORMAT.into())],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        Dither15 { layout, pipeline }
    }
}

impl PostPass for Dither15 {
    fn name(&self) -> &str {
        "dither15"
    }

    fn run(&mut self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, input: &wgpu::Texture, output: &wgpu::TextureView) {
        let view = input.create_view(&Default::default());
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dither15"),
            layout: &self.layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }],
        });
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("dither15"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment { 
                view: output, 
                resolve_target: None, 
                depth_slice: None, 
                ops: wgpu::Operations { 
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), 
                    store: wgpu::StoreOp::Store 
                } 
            })],
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.draw(0..3, 0..1);
    }
}
