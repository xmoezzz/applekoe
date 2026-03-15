use crate::batched_biquad::{BiquadBlockLiftBatch, BiquadDf2TBatch};
use crate::biquad::BiquadCoeffs;
use crate::layout::{
    pack_lane_major_to_sample_major, transpose_in_place_scratch, unpack_sample_major_to_lane_major,
    BatchLayout,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    ScalarRecursive,
    ScalarBlockLift,
    Accelerate,
    AmxExperimental,
    Auto,
}

pub trait BiquadBatchBackend {
    fn backend_kind(&self) -> BackendKind;
    fn lanes(&self) -> usize;
    fn block_len(&self) -> usize;
    fn coeffs(&self) -> BiquadCoeffs;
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
        let mut scratch = vec![0.0_f32; total];
        transpose_in_place_scratch(
            blocks,
            &mut scratch,
            self.lanes(),
            self.block_len(),
            BatchLayout::SampleMajor,
            BatchLayout::LaneMajor,
        );
        self.process_lane_major_in_place(blocks);
        transpose_in_place_scratch(
            blocks,
            &mut scratch,
            self.lanes(),
            self.block_len(),
            BatchLayout::LaneMajor,
            BatchLayout::SampleMajor,
        );
    }
}

#[derive(Clone, Debug)]
pub struct ScalarRecursiveBackend {
    inner: BiquadDf2TBatch,
    block_len: usize,
}

impl ScalarRecursiveBackend {
    #[inline]
    pub fn new(coeffs: BiquadCoeffs, lanes: usize, block_len: usize) -> Self {
        Self {
            inner: BiquadDf2TBatch::new(coeffs, lanes),
            block_len,
        }
    }

    #[inline(always)]
    pub fn inner(&self) -> &BiquadDf2TBatch {
        &self.inner
    }
}

impl BiquadBatchBackend for ScalarRecursiveBackend {
    #[inline(always)]
    fn backend_kind(&self) -> BackendKind {
        BackendKind::ScalarRecursive
    }

    #[inline(always)]
    fn lanes(&self) -> usize {
        self.inner.lanes()
    }

    #[inline(always)]
    fn block_len(&self) -> usize {
        self.block_len
    }

    #[inline(always)]
    fn coeffs(&self) -> BiquadCoeffs {
        self.inner.coeffs()
    }

    #[inline(always)]
    fn reset_state(&mut self) {
        self.inner.reset_state();
    }

    #[inline(always)]
    fn process_lane_major_in_place(&mut self, blocks: &mut [f32]) {
        self.inner.process_blocks_in_place_flat(blocks, self.block_len);
    }
}

#[derive(Clone, Debug)]
pub struct ScalarBlockLiftBackend {
    inner: BiquadBlockLiftBatch,
}

impl ScalarBlockLiftBackend {
    #[inline]
    pub fn new(coeffs: BiquadCoeffs, lanes: usize, block_len: usize) -> Self {
        Self {
            inner: BiquadBlockLiftBatch::new(coeffs, lanes, block_len),
        }
    }

    #[inline(always)]
    pub fn inner(&self) -> &BiquadBlockLiftBatch {
        &self.inner
    }
}

impl BiquadBatchBackend for ScalarBlockLiftBackend {
    #[inline(always)]
    fn backend_kind(&self) -> BackendKind {
        BackendKind::ScalarBlockLift
    }

    #[inline(always)]
    fn lanes(&self) -> usize {
        self.inner.lanes()
    }

    #[inline(always)]
    fn block_len(&self) -> usize {
        self.inner.block_len()
    }

    #[inline(always)]
    fn coeffs(&self) -> BiquadCoeffs {
        self.inner.coeffs()
    }

    #[inline(always)]
    fn reset_state(&mut self) {
        self.inner.reset_state();
    }

    #[inline(always)]
    fn process_lane_major_in_place(&mut self, blocks: &mut [f32]) {
        self.inner.process_blocks_in_place_flat(blocks);
    }
}

#[derive(Clone, Debug)]
pub struct SampleMajorScratch {
    lanes: usize,
    block_len: usize,
    packed: Vec<f32>,
    unpacked: Vec<f32>,
}

impl SampleMajorScratch {
    #[inline]
    pub fn new(lanes: usize, block_len: usize) -> Self {
        let total = lanes.checked_mul(block_len).expect("lanes * block_len overflow");
        Self {
            lanes,
            block_len,
            packed: vec![0.0; total],
            unpacked: vec![0.0; total],
        }
    }

    #[inline(always)]
    pub fn lanes(&self) -> usize {
        self.lanes
    }

    #[inline(always)]
    pub fn block_len(&self) -> usize {
        self.block_len
    }

    #[inline]
    pub fn pack_from_lane_major(&mut self, input: &[f32]) -> &mut [f32] {
        pack_lane_major_to_sample_major(input, &mut self.packed, self.lanes, self.block_len);
        &mut self.packed
    }

    #[inline]
    pub fn pack_from_unpacked_lane_major(&mut self) -> &mut [f32] {
        pack_lane_major_to_sample_major(&self.unpacked, &mut self.packed, self.lanes, self.block_len);
        &mut self.packed
    }

    #[inline]
    pub fn unpack_to_lane_major(&mut self, output: &mut [f32]) {
        unpack_sample_major_to_lane_major(&self.packed, output, self.lanes, self.block_len);
    }

    #[inline]
    pub fn packed_mut(&mut self) -> &mut [f32] {
        &mut self.packed
    }

    #[inline]
    pub fn packed(&self) -> &[f32] {
        &self.packed
    }

    #[inline]
    pub fn repack_from_unpacked(&mut self) {
        pack_lane_major_to_sample_major(&self.unpacked, &mut self.packed, self.lanes, self.block_len);
    }

    #[inline]
    pub fn unpacked_mut(&mut self) -> &mut [f32] {
        &mut self.unpacked
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutoBackendChoice {
    ScalarRecursive,
    ScalarBlockLift,
    Accelerate,
    AmxExperimental,
}

#[derive(Clone, Debug)]
pub enum AutoBiquadBackend {
    ScalarRecursive(ScalarRecursiveBackend),
    ScalarBlockLift(ScalarBlockLiftBackend),
    Accelerate(crate::backend_accelerate::AccelerateBiquadBackend),
    AmxExperimental(crate::backend_amx::AmxBiquadBackend),
}

impl AutoBiquadBackend {
    #[inline]
    pub fn new(coeffs: BiquadCoeffs, lanes: usize, block_len: usize) -> Self {
        Self::from_choice(Self::choose(lanes, block_len), coeffs, lanes, block_len)
    }

    #[inline]
    pub fn from_choice(choice: AutoBackendChoice, coeffs: BiquadCoeffs, lanes: usize, block_len: usize) -> Self {
        match choice {
            AutoBackendChoice::ScalarRecursive => Self::ScalarRecursive(ScalarRecursiveBackend::new(coeffs, lanes, block_len)),
            AutoBackendChoice::ScalarBlockLift => Self::ScalarBlockLift(ScalarBlockLiftBackend::new(coeffs, lanes, block_len)),
            AutoBackendChoice::Accelerate => {
                Self::Accelerate(crate::backend_accelerate::AccelerateBiquadBackend::new(coeffs, lanes, block_len))
            }
            AutoBackendChoice::AmxExperimental => {
                Self::AmxExperimental(crate::backend_amx::AmxBiquadBackend::new_external_shim(coeffs, lanes, block_len))
            }
        }
    }

    #[inline]
    pub fn choose(lanes: usize, block_len: usize) -> AutoBackendChoice {
        let work = lanes.saturating_mul(block_len);

        #[cfg(all(feature = "accelerate", target_vendor = "apple"))]
        {
            if lanes >= 64 && block_len >= 64 && work >= 4096 {
                return AutoBackendChoice::Accelerate;
            }
        }

        #[cfg(all(feature = "amx-experimental", target_arch = "aarch64", target_vendor = "apple", target_os = "macos"))]
        {
            if lanes >= 128 && block_len >= 256 && work >= 32_768 {
                return AutoBackendChoice::AmxExperimental;
            }
        }

        AutoBackendChoice::ScalarRecursive
    }

    #[inline(always)]
    pub fn selected_choice(&self) -> AutoBackendChoice {
        match self {
            Self::ScalarRecursive(_) => AutoBackendChoice::ScalarRecursive,
            Self::ScalarBlockLift(_) => AutoBackendChoice::ScalarBlockLift,
            Self::Accelerate(_) => AutoBackendChoice::Accelerate,
            Self::AmxExperimental(_) => AutoBackendChoice::AmxExperimental,
        }
    }
}

impl BiquadBatchBackend for AutoBiquadBackend {
    #[inline(always)]
    fn backend_kind(&self) -> BackendKind {
        BackendKind::Auto
    }

    #[inline(always)]
    fn lanes(&self) -> usize {
        match self {
            Self::ScalarRecursive(v) => v.lanes(),
            Self::ScalarBlockLift(v) => v.lanes(),
            Self::Accelerate(v) => v.lanes(),
            Self::AmxExperimental(v) => v.lanes(),
        }
    }

    #[inline(always)]
    fn block_len(&self) -> usize {
        match self {
            Self::ScalarRecursive(v) => v.block_len(),
            Self::ScalarBlockLift(v) => v.block_len(),
            Self::Accelerate(v) => v.block_len(),
            Self::AmxExperimental(v) => v.block_len(),
        }
    }

    #[inline(always)]
    fn coeffs(&self) -> BiquadCoeffs {
        match self {
            Self::ScalarRecursive(v) => v.coeffs(),
            Self::ScalarBlockLift(v) => v.coeffs(),
            Self::Accelerate(v) => v.coeffs(),
            Self::AmxExperimental(v) => v.coeffs(),
        }
    }

    #[inline(always)]
    fn reset_state(&mut self) {
        match self {
            Self::ScalarRecursive(v) => v.reset_state(),
            Self::ScalarBlockLift(v) => v.reset_state(),
            Self::Accelerate(v) => v.reset_state(),
            Self::AmxExperimental(v) => v.reset_state(),
        }
    }

    #[inline(always)]
    fn preferred_layout(&self) -> BatchLayout {
        match self {
            Self::ScalarRecursive(v) => v.preferred_layout(),
            Self::ScalarBlockLift(v) => v.preferred_layout(),
            Self::Accelerate(v) => v.preferred_layout(),
            Self::AmxExperimental(v) => v.preferred_layout(),
        }
    }

    #[inline(always)]
    fn process_lane_major_in_place(&mut self, blocks: &mut [f32]) {
        match self {
            Self::ScalarRecursive(v) => v.process_lane_major_in_place(blocks),
            Self::ScalarBlockLift(v) => v.process_lane_major_in_place(blocks),
            Self::Accelerate(v) => v.process_lane_major_in_place(blocks),
            Self::AmxExperimental(v) => v.process_lane_major_in_place(blocks),
        }
    }

    #[inline(always)]
    fn process_sample_major_in_place(&mut self, blocks: &mut [f32]) {
        match self {
            Self::ScalarRecursive(v) => v.process_sample_major_in_place(blocks),
            Self::ScalarBlockLift(v) => v.process_sample_major_in_place(blocks),
            Self::Accelerate(v) => v.process_sample_major_in_place(blocks),
            Self::AmxExperimental(v) => v.process_sample_major_in_place(blocks),
        }
    }
}
