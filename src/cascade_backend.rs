use crate::backend::{SampleMajorScratch, ScalarRecursiveBackend};
use crate::biquad::BiquadCoeffs;
use crate::cascade_block_lift::{build_biquad_cascade_block_transform, BiquadCascadeBlockTransform};
use crate::layout::BatchLayout;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CascadeBackendKind {
    ScalarRecursive,
    Accelerate,
    AmxExperimental,
    Auto,
}

pub trait CascadeBatchBackend {
    fn backend_kind(&self) -> CascadeBackendKind;
    fn lanes(&self) -> usize;
    fn block_len(&self) -> usize;
    fn stages(&self) -> usize;
    fn reset_state(&mut self);
    fn process_lane_major_in_place(&mut self, blocks: &mut [f32]);

    #[inline(always)]
    fn preferred_layout(&self) -> BatchLayout {
        BatchLayout::LaneMajor
    }

    #[inline]
    fn process_sample_major_in_place(&mut self, blocks: &mut [f32]) {
        let total = self.lanes().checked_mul(self.block_len()).expect("lanes * block_len overflow");
        assert_eq!(blocks.len(), total);
        let mut scratch = SampleMajorScratch::new(self.lanes(), self.block_len());
        scratch.packed_mut().copy_from_slice(blocks);
        let packed_copy = scratch.packed().to_vec();
        crate::layout::unpack_sample_major_to_lane_major(&packed_copy, scratch.unpacked_mut(), self.lanes(), self.block_len());
        self.process_lane_major_in_place(scratch.unpacked_mut());
        scratch.repack_from_unpacked();
        blocks.copy_from_slice(scratch.packed());
    }
}

#[derive(Clone, Debug)]
pub struct ScalarRecursiveCascadeBackend {
    lanes: usize,
    block_len: usize,
    coeffs: Vec<BiquadCoeffs>,
    stages_inner: Vec<ScalarRecursiveBackend>,
    scratch: SampleMajorScratch,
}

impl ScalarRecursiveCascadeBackend {
    #[inline]
    pub fn new(coeffs: &[BiquadCoeffs], lanes: usize, block_len: usize) -> Self {
        let stages_inner = coeffs
            .iter()
            .copied()
            .map(|c| ScalarRecursiveBackend::new(c, lanes, block_len))
            .collect();
        Self {
            lanes,
            block_len,
            coeffs: coeffs.to_vec(),
            stages_inner,
            scratch: SampleMajorScratch::new(lanes, block_len),
        }
    }
}

impl CascadeBatchBackend for ScalarRecursiveCascadeBackend {
    #[inline(always)]
    fn backend_kind(&self) -> CascadeBackendKind {
        CascadeBackendKind::ScalarRecursive
    }

    #[inline(always)]
    fn lanes(&self) -> usize { self.lanes }

    #[inline(always)]
    fn block_len(&self) -> usize { self.block_len }

    #[inline(always)]
    fn stages(&self) -> usize { self.coeffs.len() }

    #[inline]
    fn reset_state(&mut self) {
        for stage in &mut self.stages_inner {
            crate::backend::BiquadBatchBackend::reset_state(stage);
        }
    }

    #[inline]
    fn process_lane_major_in_place(&mut self, blocks: &mut [f32]) {
        for stage in &mut self.stages_inner {
            crate::backend::BiquadBatchBackend::process_lane_major_in_place(stage, blocks);
        }
    }

    #[inline]
    fn process_sample_major_in_place(&mut self, blocks: &mut [f32]) {
        assert_eq!(blocks.len(), self.lanes * self.block_len);
        self.scratch.packed_mut().copy_from_slice(blocks);
        let packed_copy = self.scratch.packed().to_vec();
        let lanes = self.lanes;
        let block_len = self.block_len;
        crate::layout::unpack_sample_major_to_lane_major(&packed_copy, self.scratch.unpacked_mut(), lanes, block_len);
        let unpacked = self.scratch.unpacked_mut();
        let stages_inner = &mut self.stages_inner;
        for stage in stages_inner {
            crate::backend::BiquadBatchBackend::process_lane_major_in_place(stage, unpacked);
        }
        self.scratch.repack_from_unpacked();
        blocks.copy_from_slice(self.scratch.packed());
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FusedAccelerateImplKind {
    AccelerateSgemm,
    RustFallback,
}

#[derive(Clone, Debug)]
pub struct AccelerateFusedCascadeBackend {
    lanes: usize,
    block_len: usize,
    transform: BiquadCascadeBlockTransform,
    state_rows: Vec<f32>,
    scratch: SampleMajorScratch,
    gemm_input: Vec<f32>,
    gemm_output: Vec<f32>,
    implementation: FusedAccelerateImplKind,
}

impl AccelerateFusedCascadeBackend {
    #[inline]
    pub fn new(coeffs: &[BiquadCoeffs], lanes: usize, block_len: usize) -> Self {
        assert!(lanes > 0);
        assert!(block_len > 0);
        let transform = build_biquad_cascade_block_transform(coeffs, block_len);
        let rows = block_len.checked_add(transform.state_dim).expect("rows overflow");
        let buffer_len = rows.checked_mul(lanes).expect("rows * lanes overflow");
        Self {
            lanes,
            block_len,
            state_rows: vec![0.0; transform.state_dim * lanes],
            scratch: SampleMajorScratch::new(lanes, block_len),
            gemm_input: vec![0.0; buffer_len],
            gemm_output: vec![0.0; buffer_len],
            transform,
            implementation: detect_accelerate_impl(),
        }
    }

    #[inline(always)]
    pub fn implementation(&self) -> FusedAccelerateImplKind { self.implementation }
}

impl CascadeBatchBackend for AccelerateFusedCascadeBackend {
    #[inline(always)]
    fn backend_kind(&self) -> CascadeBackendKind { CascadeBackendKind::Accelerate }

    #[inline(always)]
    fn lanes(&self) -> usize { self.lanes }

    #[inline(always)]
    fn block_len(&self) -> usize { self.block_len }

    #[inline(always)]
    fn stages(&self) -> usize { self.transform.stages }

    #[inline(always)]
    fn preferred_layout(&self) -> BatchLayout { BatchLayout::SampleMajor }

    #[inline]
    fn reset_state(&mut self) {
        self.state_rows.fill(0.0);
    }

    #[inline]
    fn process_lane_major_in_place(&mut self, blocks: &mut [f32]) {
        self.scratch.pack_from_lane_major(blocks);
        let implementation = self.implementation;
        let block_len = self.block_len;
        let lanes = self.lanes;
        let transform = &self.transform;
        let state_rows = &mut self.state_rows;
        let gemm_input = &mut self.gemm_input;
        let gemm_output = &mut self.gemm_output;
        let packed = self.scratch.packed_mut();
        process_fused_cascade_sample_major_accelerate(
            implementation,
            block_len,
            lanes,
            transform,
            state_rows,
            gemm_input,
            gemm_output,
            packed,
        );
        self.scratch.unpack_to_lane_major(blocks);
    }

    #[inline]
    fn process_sample_major_in_place(&mut self, blocks: &mut [f32]) {
        let implementation = self.implementation;
        let block_len = self.block_len;
        let lanes = self.lanes;
        let transform = &self.transform;
        let state_rows = &mut self.state_rows;
        let gemm_input = &mut self.gemm_input;
        let gemm_output = &mut self.gemm_output;
        process_fused_cascade_sample_major_accelerate(
            implementation,
            block_len,
            lanes,
            transform,
            state_rows,
            gemm_input,
            gemm_output,
            blocks,
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FusedAmxImplKind {
    Matfp2x2DoubleBufferedK2CascadeAugmented,
}

#[derive(Clone, Debug)]
pub struct AmxFusedCascadeBackend {
    lanes: usize,
    block_len: usize,
    transform: BiquadCascadeBlockTransform,
    packed_augmented_kernel: Vec<f32>,
    state_rows: Vec<f32>,
    scratch: SampleMajorScratch,
    gemm_input: Vec<f32>,
    gemm_output: Vec<f32>,
    implementation: FusedAmxImplKind,
}

impl AmxFusedCascadeBackend {
    #[inline]
    pub fn new_external_shim(coeffs: &[BiquadCoeffs], lanes: usize, block_len: usize) -> Self {
        assert!(lanes > 0);
        assert!(block_len > 0);
        let transform = build_biquad_cascade_block_transform(coeffs, block_len);
        let rows = block_len.checked_add(transform.state_dim).expect("rows overflow");
        let buffer_len = rows.checked_mul(lanes).expect("rows * lanes overflow");
        Self {
            lanes,
            block_len,
            packed_augmented_kernel: pack_row_major_a_for_matfp(&transform.augmented_kernel, rows, rows),
            state_rows: vec![0.0; transform.state_dim * lanes],
            scratch: SampleMajorScratch::new(lanes, block_len),
            gemm_input: vec![0.0; buffer_len],
            gemm_output: vec![0.0; buffer_len],
            transform,
            implementation: FusedAmxImplKind::Matfp2x2DoubleBufferedK2CascadeAugmented,
        }
    }

    #[inline(always)]
    pub fn implementation(&self) -> FusedAmxImplKind { self.implementation }
}

impl CascadeBatchBackend for AmxFusedCascadeBackend {
    #[inline(always)]
    fn backend_kind(&self) -> CascadeBackendKind { CascadeBackendKind::AmxExperimental }

    #[inline(always)]
    fn lanes(&self) -> usize { self.lanes }

    #[inline(always)]
    fn block_len(&self) -> usize { self.block_len }

    #[inline(always)]
    fn stages(&self) -> usize { self.transform.stages }

    #[inline(always)]
    fn preferred_layout(&self) -> BatchLayout { BatchLayout::SampleMajor }

    #[inline]
    fn reset_state(&mut self) {
        self.state_rows.fill(0.0);
    }

    #[inline]
    fn process_lane_major_in_place(&mut self, blocks: &mut [f32]) {
        self.scratch.pack_from_lane_major(blocks);
        let block_len = self.block_len;
        let lanes = self.lanes;
        let transform = &self.transform;
        let packed_augmented_kernel = &self.packed_augmented_kernel;
        let state_rows = &mut self.state_rows;
        let gemm_input = &mut self.gemm_input;
        let gemm_output = &mut self.gemm_output;
        let packed = self.scratch.packed_mut();
        process_fused_cascade_sample_major_amx(
            block_len,
            lanes,
            transform,
            packed_augmented_kernel,
            state_rows,
            gemm_input,
            gemm_output,
            packed,
        );
        self.scratch.unpack_to_lane_major(blocks);
    }

    #[inline]
    fn process_sample_major_in_place(&mut self, blocks: &mut [f32]) {
        let block_len = self.block_len;
        let lanes = self.lanes;
        let transform = &self.transform;
        let packed_augmented_kernel = &self.packed_augmented_kernel;
        let state_rows = &mut self.state_rows;
        let gemm_input = &mut self.gemm_input;
        let gemm_output = &mut self.gemm_output;
        process_fused_cascade_sample_major_amx(
            block_len,
            lanes,
            transform,
            packed_augmented_kernel,
            state_rows,
            gemm_input,
            gemm_output,
            blocks,
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutoFusedCascadeChoice {
    ScalarRecursive,
    Accelerate,
    AmxExperimental,
}

#[derive(Clone, Debug)]
pub enum AutoFusedCascadeBackend {
    ScalarRecursive(ScalarRecursiveCascadeBackend),
    Accelerate(AccelerateFusedCascadeBackend),
    AmxExperimental(AmxFusedCascadeBackend),
}

impl AutoFusedCascadeBackend {
    #[inline]
    pub fn new(coeffs: &[BiquadCoeffs], lanes: usize, block_len: usize) -> Self {
        Self::from_choice(Self::choose(coeffs.len(), lanes, block_len), coeffs, lanes, block_len)
    }

    #[inline]
    pub fn from_choice(choice: AutoFusedCascadeChoice, coeffs: &[BiquadCoeffs], lanes: usize, block_len: usize) -> Self {
        match choice {
            AutoFusedCascadeChoice::ScalarRecursive => Self::ScalarRecursive(ScalarRecursiveCascadeBackend::new(coeffs, lanes, block_len)),
            AutoFusedCascadeChoice::Accelerate => Self::Accelerate(AccelerateFusedCascadeBackend::new(coeffs, lanes, block_len)),
            AutoFusedCascadeChoice::AmxExperimental => Self::AmxExperimental(AmxFusedCascadeBackend::new_external_shim(coeffs, lanes, block_len)),
        }
    }

    #[inline]
    pub fn choose(stages: usize, lanes: usize, block_len: usize) -> AutoFusedCascadeChoice {
        let work = stages.saturating_mul(lanes).saturating_mul(block_len);

        #[cfg(all(feature = "accelerate", target_vendor = "apple"))]
        {
            if stages >= 1 && lanes >= 64 && block_len >= 64 && work >= 4096 {
                return AutoFusedCascadeChoice::Accelerate;
            }
        }

        #[cfg(all(feature = "amx-experimental", target_arch = "aarch64", target_vendor = "apple", target_os = "macos"))]
        {
            if stages >= 16 && lanes >= 128 && block_len >= 128 && work >= 262_144 {
                return AutoFusedCascadeChoice::AmxExperimental;
            }
        }

        AutoFusedCascadeChoice::ScalarRecursive
    }

    #[inline(always)]
    pub fn selected_choice(&self) -> AutoFusedCascadeChoice {
        match self {
            Self::ScalarRecursive(_) => AutoFusedCascadeChoice::ScalarRecursive,
            Self::Accelerate(_) => AutoFusedCascadeChoice::Accelerate,
            Self::AmxExperimental(_) => AutoFusedCascadeChoice::AmxExperimental,
        }
    }
}

impl CascadeBatchBackend for AutoFusedCascadeBackend {
    #[inline(always)]
    fn backend_kind(&self) -> CascadeBackendKind { CascadeBackendKind::Auto }

    #[inline(always)]
    fn lanes(&self) -> usize {
        match self {
            Self::ScalarRecursive(v) => v.lanes(),
            Self::Accelerate(v) => v.lanes(),
            Self::AmxExperimental(v) => v.lanes(),
        }
    }

    #[inline(always)]
    fn block_len(&self) -> usize {
        match self {
            Self::ScalarRecursive(v) => v.block_len(),
            Self::Accelerate(v) => v.block_len(),
            Self::AmxExperimental(v) => v.block_len(),
        }
    }

    #[inline(always)]
    fn stages(&self) -> usize {
        match self {
            Self::ScalarRecursive(v) => v.stages(),
            Self::Accelerate(v) => v.stages(),
            Self::AmxExperimental(v) => v.stages(),
        }
    }

    #[inline(always)]
    fn preferred_layout(&self) -> BatchLayout {
        match self {
            Self::ScalarRecursive(v) => v.preferred_layout(),
            Self::Accelerate(v) => v.preferred_layout(),
            Self::AmxExperimental(v) => v.preferred_layout(),
        }
    }

    #[inline(always)]
    fn reset_state(&mut self) {
        match self {
            Self::ScalarRecursive(v) => v.reset_state(),
            Self::Accelerate(v) => v.reset_state(),
            Self::AmxExperimental(v) => v.reset_state(),
        }
    }

    #[inline(always)]
    fn process_lane_major_in_place(&mut self, blocks: &mut [f32]) {
        match self {
            Self::ScalarRecursive(v) => v.process_lane_major_in_place(blocks),
            Self::Accelerate(v) => v.process_lane_major_in_place(blocks),
            Self::AmxExperimental(v) => v.process_lane_major_in_place(blocks),
        }
    }

    #[inline(always)]
    fn process_sample_major_in_place(&mut self, blocks: &mut [f32]) {
        match self {
            Self::ScalarRecursive(v) => v.process_sample_major_in_place(blocks),
            Self::Accelerate(v) => v.process_sample_major_in_place(blocks),
            Self::AmxExperimental(v) => v.process_sample_major_in_place(blocks),
        }
    }
}

#[inline]
fn process_fused_cascade_sample_major_accelerate(
    implementation: FusedAccelerateImplKind,
    block_len: usize,
    lanes: usize,
    transform: &BiquadCascadeBlockTransform,
    state_rows: &mut [f32],
    gemm_input: &mut [f32],
    gemm_output: &mut [f32],
    blocks_sample_major: &mut [f32],
) {
    let rows = block_len + transform.state_dim;
    let needed = rows.checked_mul(lanes).expect("rows * lanes overflow");
    assert_eq!(gemm_input.len(), needed);
    assert_eq!(gemm_output.len(), needed);
    assert_eq!(blocks_sample_major.len(), block_len * lanes);
    assert_eq!(state_rows.len(), transform.state_dim * lanes);

    gemm_input[..block_len * lanes].copy_from_slice(blocks_sample_major);
    for row in 0..transform.state_dim {
        let dst = &mut gemm_input[(block_len + row) * lanes..(block_len + row + 1) * lanes];
        dst.copy_from_slice(&state_rows[row * lanes..(row + 1) * lanes]);
    }

    gemm_row_major(
        implementation,
        &transform.augmented_kernel,
        gemm_input,
        gemm_output,
        rows,
        lanes,
        rows,
        0.0,
    );

    blocks_sample_major.copy_from_slice(&gemm_output[..block_len * lanes]);
    for row in 0..transform.state_dim {
        state_rows[row * lanes..(row + 1) * lanes].copy_from_slice(&gemm_output[(block_len + row) * lanes..(block_len + row + 1) * lanes]);
    }
}

#[inline]
fn process_fused_cascade_sample_major_amx(
    block_len: usize,
    lanes: usize,
    transform: &BiquadCascadeBlockTransform,
    packed_augmented_kernel: &[f32],
    state_rows: &mut [f32],
    gemm_input: &mut [f32],
    gemm_output: &mut [f32],
    blocks_sample_major: &mut [f32],
) {
    let rows = block_len + transform.state_dim;
    let needed = rows.checked_mul(lanes).expect("rows * lanes overflow");
    assert_eq!(gemm_input.len(), needed);
    assert_eq!(gemm_output.len(), needed);
    assert_eq!(blocks_sample_major.len(), block_len * lanes);
    assert_eq!(state_rows.len(), transform.state_dim * lanes);

    gemm_input[..block_len * lanes].copy_from_slice(blocks_sample_major);
    for row in 0..transform.state_dim {
        let dst = &mut gemm_input[(block_len + row) * lanes..(block_len + row + 1) * lanes];
        dst.copy_from_slice(&state_rows[row * lanes..(row + 1) * lanes]);
    }

    unsafe {
        amx_matmul_prepacked_a_external(
            packed_augmented_kernel.as_ptr(),
            gemm_input.as_ptr(),
            gemm_output.as_mut_ptr(),
            rows,
            lanes,
            rows,
            lanes,
            lanes,
        );
    }

    blocks_sample_major.copy_from_slice(&gemm_output[..block_len * lanes]);
    for row in 0..transform.state_dim {
        state_rows[row * lanes..(row + 1) * lanes].copy_from_slice(&gemm_output[(block_len + row) * lanes..(block_len + row + 1) * lanes]);
    }
}

#[inline(always)]
fn detect_accelerate_impl() -> FusedAccelerateImplKind {
    #[cfg(all(feature = "accelerate", target_vendor = "apple"))]
    {
        FusedAccelerateImplKind::AccelerateSgemm
    }
    #[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
    {
        FusedAccelerateImplKind::RustFallback
    }
}

#[inline]
fn gemm_row_major(
    implementation: FusedAccelerateImplKind,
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
        FusedAccelerateImplKind::AccelerateSgemm => accelerate_sgemm_row_major(a, b, c, m, n, k, beta),
        FusedAccelerateImplKind::RustFallback => fallback_sgemm_row_major(a, b, c, m, n, k, beta),
    }
}

#[inline]
fn fallback_sgemm_row_major(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize, beta: f32) {
    if beta == 0.0 {
        c.fill(0.0);
    } else if beta != 1.0 {
        for v in c.iter_mut() {
            *v *= beta;
        }
    }
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            let b_row = &b[p * n..(p + 1) * n];
            let c_row = &mut c[i * n..(i + 1) * n];
            for j in 0..n {
                c_row[j] = av.mul_add(b_row[j], c_row[j]);
            }
        }
    }
}

#[cfg(all(feature = "accelerate", target_vendor = "apple"))]
#[inline]
fn accelerate_sgemm_row_major(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize, beta: f32) {
    #[allow(non_camel_case_types)]
    type c_int = i32;

    unsafe extern "C" {
        fn cblas_sgemm(
            order: c_int,
            trans_a: c_int,
            trans_b: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: f32,
            a: *const f32,
            lda: c_int,
            b: *const f32,
            ldb: c_int,
            beta: f32,
            c: *mut f32,
            ldc: c_int,
        );
    }

    const CBLAS_ROW_MAJOR: c_int = 101;
    const CBLAS_NO_TRANS: c_int = 111;

    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            m as c_int,
            n as c_int,
            k as c_int,
            1.0,
            a.as_ptr(),
            k as c_int,
            b.as_ptr(),
            n as c_int,
            beta,
            c.as_mut_ptr(),
            n as c_int,
        );
    }
}

#[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
#[inline]
fn accelerate_sgemm_row_major(_a: &[f32], _b: &[f32], _c: &mut [f32], _m: usize, _n: usize, _k: usize, _beta: f32) {
    unreachable!("accelerate_sgemm_row_major called without Accelerate support");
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
