#![forbid(unsafe_op_in_unsafe_fn)]

pub mod backend;
pub mod backend_accelerate;
pub mod backend_amx;
pub mod batched_biquad;
pub mod biquad;
pub mod biquad_block_lift;
pub mod block_lift;
pub mod cascade;
pub mod cascade_backend;
pub mod cascade_block_lift;
pub mod layout;
pub mod smoother;
#[cfg(feature = "ffi")]
pub mod ffi;

pub trait AudioKernel {
    fn reset(&mut self);
    fn process_block_in_place(&mut self, block: &mut [f32]);
}
