//! Game-agnostic translator for the OpenGL 1.1 immediate-mode subset of old fixed-function games
//! (CPU-side transforms, glBegin/glEnd, a few textures and blend states) onto retro-wgpu.
//! `state`: the platform-neutral GL state model and batcher (host-tested).
pub mod render;
pub mod state;
pub mod dither;
