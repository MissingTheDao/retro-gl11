# Changelog

## 0.1.2
- Stencil groups: `PipelineKey::stencil` / `State::stencil` values `0x40 | g` (write group g, 1..=63, where drawn;
  `0x40` writes 0), `0x80 | g` (draw only where group g was written, without the depth test) and `0xC0 | g` (draw
  everywhere else, depth as set). For hosts that draw a layer over its own surface in order rather than by depth.
  The existing values 0, 1 and 2 are unchanged.

## 0.1.1
- `set_vsync` / `set_frame_latency` on the window device; retro-wgpu 0.4.1.

## 0.1.0
- First release.
