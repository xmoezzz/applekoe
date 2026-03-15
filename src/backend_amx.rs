use crate::backend::{BackendKind, BiquadBatchBackend, SampleMajorScratch};
use crate::biquad::BiquadCoeffs;
use crate::biquad_block_lift::{build_biquad_block_transform, BiquadBlockTransform};
use crate::layout::BatchLayout;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AmxImplKind {
    Matfp2x2DoubleBufferedK2AugmentedState,
}

#[derive(Clone, Debug)]
pub struct AmxBiquadBackend {
    coeffs: BiquadCoeffs,
    lanes: usize,
    block_len: usize,
    packed_augmented_kernel: Vec<f32>,
    state_z1: Vec<f32>,
    state_z2: Vec<f32>,
    scratch: SampleMajorScratch,
    gemm_input: Vec<f32>,
    gemm_output: Vec<f32>,
    implementation: AmxImplKind,
}

impl AmxBiquadBackend {
    #[inline]
    pub fn new_external_shim(coeffs: BiquadCoeffs, lanes: usize, block_len: usize) -> Self {
        assert!(lanes > 0);
        assert!(block_len > 0);
        let transform = build_biquad_block_transform(coeffs, block_len);
        let gemm_rows = block_len.checked_add(2).expect("block_len + 2 overflow");
        let gemm_cols = gemm_rows;
        let augmented_kernel = build_augmented_kernel(&transform, block_len);
        let gemm_buffer_len = gemm_rows.checked_mul(lanes).expect("(block_len + 2) * lanes overflow");
        Self {
            coeffs,
            lanes,
            block_len,
            packed_augmented_kernel: pack_row_major_a_for_matfp(&augmented_kernel, gemm_rows, gemm_cols),
            state_z1: vec![0.0; lanes],
            state_z2: vec![0.0; lanes],
            scratch: SampleMajorScratch::new(lanes, block_len),
            gemm_input: vec![0.0; gemm_buffer_len],
            gemm_output: vec![0.0; gemm_buffer_len],
            implementation: AmxImplKind::Matfp2x2DoubleBufferedK2AugmentedState,
        }
    }

    #[inline(always)]
    pub fn implementation(&self) -> AmxImplKind {
        self.implementation
    }

    #[inline(always)]
    pub fn packed_kernel_len(&self) -> usize {
        self.packed_augmented_kernel.len()
    }

    #[inline(always)]
    pub fn states(&self) -> (&[f32], &[f32]) {
        (&self.state_z1, &self.state_z2)
    }
}

impl BiquadBatchBackend for AmxBiquadBackend {
    #[inline(always)]
    fn backend_kind(&self) -> BackendKind {
        BackendKind::AmxExperimental
    }

    #[inline(always)]
    fn lanes(&self) -> usize {
        self.lanes
    }

    #[inline(always)]
    fn block_len(&self) -> usize {
        self.block_len
    }

    #[inline(always)]
    fn coeffs(&self) -> BiquadCoeffs {
        self.coeffs
    }

    #[inline(always)]
    fn preferred_layout(&self) -> BatchLayout {
        BatchLayout::SampleMajor
    }

    #[inline]
    fn reset_state(&mut self) {
        self.state_z1.fill(0.0);
        self.state_z2.fill(0.0);
    }

    #[inline]
    fn process_lane_major_in_place(&mut self, blocks: &mut [f32]) {
        assert_eq!(blocks.len(), self.lanes * self.block_len);
        self.scratch.pack_from_lane_major(blocks);
        process_sample_major_core_impl(
            self.lanes,
            self.block_len,
            &self.packed_augmented_kernel,
            &mut self.state_z1,
            &mut self.state_z2,
            &mut self.gemm_input,
            &mut self.gemm_output,
            self.scratch.packed_mut(),
        );
        self.scratch.unpack_to_lane_major(blocks);
    }

    #[inline]
    fn process_sample_major_in_place(&mut self, blocks: &mut [f32]) {
        assert_eq!(blocks.len(), self.lanes * self.block_len);
        process_sample_major_core_impl(
            self.lanes,
            self.block_len,
            &self.packed_augmented_kernel,
            &mut self.state_z1,
            &mut self.state_z2,
            &mut self.gemm_input,
            &mut self.gemm_output,
            blocks,
        );
    }
}

#[inline]
fn process_sample_major_core_impl(
    lanes: usize,
    block_len: usize,
    packed_augmented_kernel: &[f32],
    state_z1: &mut [f32],
    state_z2: &mut [f32],
    gemm_input: &mut [f32],
    gemm_output: &mut [f32],
    blocks_sample_major: &mut [f32],
) {
    let gemm_rows = block_len + 2;
    let gemm_cols = gemm_rows;
    let needed = gemm_rows.checked_mul(lanes).expect("(block_len + 2) * lanes overflow");
    assert_eq!(gemm_input.len(), needed);
    assert_eq!(gemm_output.len(), needed);

    let (input_rows, state_rows) = gemm_input.split_at_mut(block_len * lanes);
    input_rows.copy_from_slice(blocks_sample_major);
    let (z1_row, z2_row) = state_rows.split_at_mut(lanes);
    z1_row.copy_from_slice(state_z1);
    z2_row.copy_from_slice(state_z2);

    unsafe {
        amx_matmul_prepacked_a_external(
            packed_augmented_kernel.as_ptr(),
            gemm_input.as_ptr(),
            gemm_output.as_mut_ptr(),
            gemm_rows,
            lanes,
            gemm_cols,
            lanes,
            lanes,
        );
    }

    blocks_sample_major.copy_from_slice(&gemm_output[..block_len * lanes]);
    let (next_state_rows, _) = gemm_output[block_len * lanes..].split_at_mut(2 * lanes);
    let (next_z1_row, next_z2_row) = next_state_rows.split_at_mut(lanes);
    state_z1.copy_from_slice(next_z1_row);
    state_z2.copy_from_slice(next_z2_row);
}

#[inline]
fn build_augmented_kernel(transform: &BiquadBlockTransform, block_len: usize) -> Vec<f32> {
    let rows = block_len.checked_add(2).expect("block_len + 2 overflow");
    let cols = rows;
    let mut augmented = vec![0.0_f32; rows.checked_mul(cols).expect("(block_len + 2)^2 overflow")];

    for row in 0..block_len {
        let dst = &mut augmented[row * cols..row * cols + block_len];
        let src = &transform.out_kernel[row * block_len..(row + 1) * block_len];
        dst.copy_from_slice(src);
        augmented[row * cols + block_len] = transform.out_from_state[row][0];
        augmented[row * cols + block_len + 1] = transform.out_from_state[row][1];
    }

    for col in 0..block_len {
        augmented[block_len * cols + col] = transform.next_state_from_input[col][0];
        augmented[(block_len + 1) * cols + col] = transform.next_state_from_input[col][1];
    }

    let a = transform.next_state_from_state;
    augmented[block_len * cols + block_len] = a[0][0];
    augmented[block_len * cols + block_len + 1] = a[0][1];
    augmented[(block_len + 1) * cols + block_len] = a[1][0];
    augmented[(block_len + 1) * cols + block_len + 1] = a[1][1];

    augmented
}

#[inline]
fn pack_row_major_a_for_matfp(a: &[f32], m: usize, k: usize) -> Vec<f32> {
    assert_eq!(a.len(), m.checked_mul(k).expect("m * k overflow"));
    let m_tiles = m.div_ceil(16);
    let mut out = vec![0.0_f32; m_tiles.checked_mul(k).and_then(|v| v.checked_mul(16)).expect("packed size overflow")];
    for mt in 0..m_tiles {
        for kk in 0..k {
            let dst_base = (mt * k + kk) * 16;
            for i in 0..16 {
                let row = mt * 16 + i;
                if row < m {
                    out[dst_base + i] = a[row * k + kk];
                }
            }
        }
    }
    out
}

#[cfg(all(feature = "amx-experimental", target_arch = "aarch64", target_vendor = "apple", target_os = "macos"))]
unsafe fn amx_matmul_prepacked_a_external(
    a_packed: *const f32,
    b_row_major: *const f32,
    c_row_major: *mut f32,
    m: usize,
    n: usize,
    k: usize,
    b_row_stride: usize,
    c_row_stride: usize,
) {
    unsafe extern "C" {
        fn applekoe_amx_f32_gemm_prepacked_a(
            a_packed: *const f32,
            b_row_major: *const f32,
            c_row_major: *mut f32,
            m: usize,
            n: usize,
            k: usize,
            b_row_stride: usize,
            c_row_stride: usize,
        );
    }

    unsafe {
        applekoe_amx_f32_gemm_prepacked_a(a_packed, b_row_major, c_row_major, m, n, k, b_row_stride, c_row_stride);
    }
}

#[cfg(not(all(feature = "amx-experimental", target_arch = "aarch64", target_vendor = "apple", target_os = "macos")))]
unsafe fn amx_matmul_prepacked_a_external(
    _a_packed: *const f32,
    _b_row_major: *const f32,
    _c_row_major: *mut f32,
    _m: usize,
    _n: usize,
    _k: usize,
    _b_row_stride: usize,
    _c_row_stride: usize,
) {
    panic!("AMX backend requires feature \"amx-experimental\" on aarch64-apple-macos with the compiled AMX shim");
}
