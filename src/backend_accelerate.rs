use crate::backend::{BackendKind, BiquadBatchBackend, SampleMajorScratch};
use crate::layout::BatchLayout;
use crate::biquad::BiquadCoeffs;
use crate::biquad_block_lift::{build_biquad_block_transform, BiquadBlockTransform};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccelerateImplKind {
    AccelerateSgemm,
    RustFallback,
}

#[derive(Clone, Debug)]
pub struct AccelerateBiquadBackend {
    coeffs: BiquadCoeffs,
    lanes: usize,
    block_len: usize,
    transform: BiquadBlockTransform,
    out_from_state_matrix: Vec<f32>,
    next_input_matrix: Vec<f32>,
    state_z1: Vec<f32>,
    state_z2: Vec<f32>,
    scratch: SampleMajorScratch,
    input_copy: Vec<f32>,
    state_matrix: Vec<f32>,
    next_state_matrix: Vec<f32>,
    implementation: AccelerateImplKind,
}

impl AccelerateBiquadBackend {
    #[inline]
    pub fn new(coeffs: BiquadCoeffs, lanes: usize, block_len: usize) -> Self {
        assert!(lanes > 0);
        assert!(block_len > 0);

        let transform = build_biquad_block_transform(coeffs, block_len);
        let total = lanes.checked_mul(block_len).expect("lanes * block_len overflow");
        Self {
            coeffs,
            lanes,
            block_len,
            out_from_state_matrix: flatten_out_from_state(&transform),
            next_input_matrix: flatten_next_input(&transform),
            transform,
            state_z1: vec![0.0; lanes],
            state_z2: vec![0.0; lanes],
            scratch: SampleMajorScratch::new(lanes, block_len),
            input_copy: vec![0.0; total],
            state_matrix: vec![0.0; 2 * lanes],
            next_state_matrix: vec![0.0; 2 * lanes],
            implementation: detect_accelerate_impl(),
        }
    }

    #[inline(always)]
    pub fn implementation(&self) -> AccelerateImplKind {
        self.implementation
    }

    #[inline(always)]
    pub fn states(&self) -> (&[f32], &[f32]) {
        (&self.state_z1, &self.state_z2)
    }
}

impl BiquadBatchBackend for AccelerateBiquadBackend {
    #[inline(always)]
    fn backend_kind(&self) -> BackendKind {
        BackendKind::Accelerate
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
            self.implementation,
            self.lanes,
            self.block_len,
            &self.transform,
            &self.out_from_state_matrix,
            &self.next_input_matrix,
            &mut self.state_z1,
            &mut self.state_z2,
            &mut self.input_copy,
            &mut self.state_matrix,
            &mut self.next_state_matrix,
            self.scratch.packed_mut(),
        );
        self.scratch.unpack_to_lane_major(blocks);
    }

    #[inline]
    fn process_sample_major_in_place(&mut self, blocks: &mut [f32]) {
        assert_eq!(blocks.len(), self.lanes * self.block_len);
        process_sample_major_core_impl(
            self.implementation,
            self.lanes,
            self.block_len,
            &self.transform,
            &self.out_from_state_matrix,
            &self.next_input_matrix,
            &mut self.state_z1,
            &mut self.state_z2,
            &mut self.input_copy,
            &mut self.state_matrix,
            &mut self.next_state_matrix,
            blocks,
        );
    }
}

#[inline]
fn process_sample_major_core_impl(
    implementation: AccelerateImplKind,
    lanes: usize,
    block_len: usize,
    transform: &BiquadBlockTransform,
    out_from_state_matrix: &[f32],
    next_input_matrix: &[f32],
    state_z1: &mut [f32],
    state_z2: &mut [f32],
    input_copy: &mut [f32],
    state_matrix: &mut [f32],
    next_state_matrix: &mut [f32],
    blocks_sample_major: &mut [f32],
) {
    input_copy.copy_from_slice(blocks_sample_major);

    gemm_row_major(
        implementation,
        &transform.out_kernel,
        input_copy,
        blocks_sample_major,
        block_len,
        lanes,
        block_len,
        0.0,
    );

    fill_state_matrix(state_z1, state_z2, state_matrix);
    gemm_row_major(
        implementation,
        out_from_state_matrix,
        state_matrix,
        blocks_sample_major,
        block_len,
        lanes,
        2,
        1.0,
    );

    fill_state_matrix(state_z1, state_z2, state_matrix);
    gemm_row_major(
        implementation,
        next_input_matrix,
        input_copy,
        next_state_matrix,
        2,
        lanes,
        block_len,
        0.0,
    );

    let a = transform.next_state_from_state;
    for lane in 0..lanes {
        let z1 = state_z1[lane];
        let z2 = state_z2[lane];
        next_state_matrix[lane] += a[0][0].mul_add(z1, a[0][1] * z2);
        next_state_matrix[lanes + lane] += a[1][0].mul_add(z1, a[1][1] * z2);
    }

    state_z1.copy_from_slice(&next_state_matrix[..lanes]);
    state_z2.copy_from_slice(&next_state_matrix[lanes..]);
}

#[inline]
fn flatten_out_from_state(transform: &BiquadBlockTransform) -> Vec<f32> {
    let mut out = Vec::with_capacity(transform.out_from_state.len() * 2);
    for row in &transform.out_from_state {
        out.push(row[0]);
        out.push(row[1]);
    }
    out
}

#[inline]
fn flatten_next_input(transform: &BiquadBlockTransform) -> Vec<f32> {
    let mut out = vec![0.0_f32; transform.next_state_from_input.len() * 2];
    let n = transform.next_state_from_input.len();
    for col in 0..n {
        out[col] = transform.next_state_from_input[col][0];
        out[n + col] = transform.next_state_from_input[col][1];
    }
    out
}

#[inline]
fn fill_state_matrix(state_z1: &[f32], state_z2: &[f32], out: &mut [f32]) {
    assert_eq!(state_z1.len(), state_z2.len());
    let lanes = state_z1.len();
    assert_eq!(out.len(), 2 * lanes);
    out[..lanes].copy_from_slice(state_z1);
    out[lanes..].copy_from_slice(state_z2);
}

#[inline(always)]
fn detect_accelerate_impl() -> AccelerateImplKind {
    #[cfg(all(feature = "accelerate", target_vendor = "apple"))]
    {
        AccelerateImplKind::AccelerateSgemm
    }
    #[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
    {
        AccelerateImplKind::RustFallback
    }
}

#[inline]
fn gemm_row_major(
    implementation: AccelerateImplKind,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    beta: f32,
) {
    assert_eq!(a.len(), m.checked_mul(k).expect("m * k overflow"));
    assert_eq!(b.len(), k.checked_mul(n).expect("k * n overflow"));
    assert_eq!(c.len(), m.checked_mul(n).expect("m * n overflow"));

    match implementation {
        AccelerateImplKind::AccelerateSgemm => accelerate_sgemm_row_major(a, b, c, m, n, k, beta),
        AccelerateImplKind::RustFallback => rust_sgemm_row_major(a, b, c, m, n, k, beta),
    }
}

#[inline]
fn rust_sgemm_row_major(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize, beta: f32) {
    for row in 0..m {
        let a_row = &a[row * k..(row + 1) * k];
        let c_row = &mut c[row * n..(row + 1) * n];
        for col in 0..n {
            let mut acc = 0.0_f32;
            for kk in 0..k {
                acc = a_row[kk].mul_add(b[kk * n + col], acc);
            }
            c_row[col] = beta.mul_add(c_row[col], acc);
        }
    }
}

#[cfg(all(feature = "accelerate", target_vendor = "apple"))]
#[inline]
fn accelerate_sgemm_row_major(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize, beta: f32) {
    const CBLAS_ROW_MAJOR: i32 = 101;
    const CBLAS_NO_TRANS: i32 = 111;

    let m_i32 = i32::try_from(m).expect("m exceeds i32");
    let n_i32 = i32::try_from(n).expect("n exceeds i32");
    let k_i32 = i32::try_from(k).expect("k exceeds i32");

    unsafe extern "C" {
        fn cblas_sgemm(
            order: i32,
            trans_a: i32,
            trans_b: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );
    }

    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            m_i32,
            n_i32,
            k_i32,
            1.0,
            a.as_ptr(),
            k_i32,
            b.as_ptr(),
            n_i32,
            beta,
            c.as_mut_ptr(),
            n_i32,
        );
    }
}

#[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
#[inline]
fn accelerate_sgemm_row_major(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize, beta: f32) {
    rust_sgemm_row_major(a, b, c, m, n, k, beta);
}
