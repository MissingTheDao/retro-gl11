# retro-gl11

A game-agnostic translator for the OpenGL 1.1 immediate-mode subset that old fixed-function PC
games use (CPU-side transforms, `glBegin` / `glEnd`, a few textures and blend states), drawn with
[retro-wgpu](https://github.com/MissingTheDao/retro-wgpu).

- `state`: a platform-neutral GL state model and immediate-mode batcher (host-tested): matrices,
  capabilities, textures, blending, fog, quads and strips into triangle lists, draw batching.
- `render`: draws the batched frames with retro-wgpu, in a window or headless with readback.
- `dither`: 15-bit colour with a 4x4 ordered dither as an optional post pass.

Host options on top of the reference behaviour (all off by default): perspective-correct
texturing and near-plane clipping for CPU-projected vertices, widescreen x expansion of 3D
vertices, nearest-neighbour sampling, fade-in by alpha or ordered dither, per-fragment and
screen-space fog, height haze, PS1-style semi-transparency, stencil marking, polygon offset, and
host draws with their own shader programs into the recorded frame.

No game data or game code is in this crate.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option. Copyright (c) 2026 The retro-gl11 contributors.
