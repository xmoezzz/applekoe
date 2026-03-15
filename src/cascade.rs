use crate::biquad::{BiquadCoeffs, BiquadDf2T};
use crate::AudioKernel;

#[derive(Clone, Debug)]
pub struct BiquadCascade<const N: usize> {
    stages: [BiquadDf2T; N],
}

impl<const N: usize> BiquadCascade<N> {
    #[inline]
    pub fn from_coeffs(coeffs: [BiquadCoeffs; N]) -> Self {
        Self {
            stages: core::array::from_fn(|i| BiquadDf2T::new(coeffs[i])),
        }
    }

    #[inline(always)]
    pub fn stage(&self, index: usize) -> &BiquadDf2T {
        &self.stages[index]
    }

    #[inline(always)]
    pub fn stage_mut(&mut self, index: usize) -> &mut BiquadDf2T {
        &mut self.stages[index]
    }

    #[inline]
    pub fn process_block_to(&mut self, input: &[f32], output: &mut [f32], scratch: &mut [f32]) {
        assert_eq!(input.len(), output.len());
        assert_eq!(input.len(), scratch.len());

        if N == 0 {
            output.copy_from_slice(input);
            return;
        }

        self.stages[0].process_block_to(input, scratch);
        for stage_idx in 1..N {
            if stage_idx == N - 1 {
                self.stages[stage_idx].process_block_to(scratch, output);
            } else {
                self.stages[stage_idx].process_block_in_place(scratch);
            }
        }

        if N == 1 {
            output.copy_from_slice(scratch);
        }
    }
}

impl<const N: usize> AudioKernel for BiquadCascade<N> {
    #[inline]
    fn reset(&mut self) {
        for stage in &mut self.stages {
            stage.reset();
        }
    }

    #[inline]
    fn process_block_in_place(&mut self, block: &mut [f32]) {
        for stage in &mut self.stages {
            stage.process_block_in_place(block);
        }
    }
}
