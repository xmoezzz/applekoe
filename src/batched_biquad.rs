use crate::biquad::{BiquadCoeffs, BiquadDf2T};
use crate::biquad_block_lift::{build_biquad_block_transform, BiquadBlockTransform};

#[derive(Clone, Debug)]
pub struct BiquadDf2TBatch {
    coeffs: BiquadCoeffs,
    lanes: usize,
    z1: Vec<f32>,
    z2: Vec<f32>,
}

impl BiquadDf2TBatch {
    #[inline]
    pub fn new(coeffs: BiquadCoeffs, lanes: usize) -> Self {
        assert!(lanes > 0);
        Self {
            coeffs,
            lanes,
            z1: vec![0.0; lanes],
            z2: vec![0.0; lanes],
        }
    }

    #[inline(always)]
    pub const fn coeffs(&self) -> BiquadCoeffs {
        self.coeffs
    }

    #[inline(always)]
    pub fn lanes(&self) -> usize {
        self.lanes
    }

    #[inline(always)]
    pub fn states(&self) -> (&[f32], &[f32]) {
        (&self.z1, &self.z2)
    }

    #[inline]
    pub fn set_coeffs(&mut self, coeffs: BiquadCoeffs) {
        self.coeffs = coeffs;
    }

    #[inline]
    pub fn reset_state(&mut self) {
        self.z1.fill(0.0);
        self.z2.fill(0.0);
    }

    #[inline]
    pub fn process_blocks_in_place_flat(&mut self, blocks: &mut [f32], block_len: usize) {
        assert!(block_len > 0);
        assert_eq!(blocks.len(), self.lanes * block_len);

        let c = self.coeffs;
        for lane in 0..self.lanes {
            let lane_base = lane * block_len;
            let block = &mut blocks[lane_base..lane_base + block_len];
            let mut z1 = self.z1[lane];
            let mut z2 = self.z2[lane];

            for x in block {
                let input = *x;
                let y = c.b0.mul_add(input, z1);
                let next_z1 = c.b1.mul_add(input, z2 - c.a1 * y);
                let next_z2 = c.b2.mul_add(input, -c.a2 * y);
                *x = y;
                z1 = next_z1;
                z2 = next_z2;
            }

            self.z1[lane] = z1;
            self.z2[lane] = z2;
        }
    }
}

#[derive(Clone, Debug)]
pub struct BiquadBlockLiftBatch {
    coeffs: BiquadCoeffs,
    block_len: usize,
    lanes: usize,
    transform: BiquadBlockTransform,
    z1: Vec<f32>,
    z2: Vec<f32>,
    scratch: Vec<f32>,
}

impl BiquadBlockLiftBatch {
    #[inline]
    pub fn new(coeffs: BiquadCoeffs, lanes: usize, block_len: usize) -> Self {
        assert!(lanes > 0);
        assert!(block_len > 0);
        Self {
            coeffs,
            block_len,
            lanes,
            transform: build_biquad_block_transform(coeffs, block_len),
            z1: vec![0.0; lanes],
            z2: vec![0.0; lanes],
            scratch: vec![0.0; lanes * block_len],
        }
    }

    #[inline(always)]
    pub const fn coeffs(&self) -> BiquadCoeffs {
        self.coeffs
    }

    #[inline(always)]
    pub fn lanes(&self) -> usize {
        self.lanes
    }

    #[inline(always)]
    pub fn block_len(&self) -> usize {
        self.block_len
    }

    #[inline(always)]
    pub fn transform(&self) -> &BiquadBlockTransform {
        &self.transform
    }

    #[inline(always)]
    pub fn states(&self) -> (&[f32], &[f32]) {
        (&self.z1, &self.z2)
    }

    #[inline]
    pub fn set_coeffs(&mut self, coeffs: BiquadCoeffs) {
        self.coeffs = coeffs;
        self.transform = build_biquad_block_transform(coeffs, self.block_len);
    }

    #[inline]
    pub fn reset_state(&mut self) {
        self.z1.fill(0.0);
        self.z2.fill(0.0);
    }

    #[inline]
    pub fn process_blocks_in_place_flat(&mut self, blocks: &mut [f32]) {
        assert_eq!(blocks.len(), self.lanes * self.block_len);

        let n = self.block_len;
        let lanes = self.lanes;
        self.scratch.copy_from_slice(blocks);

        for lane in 0..lanes {
            let lane_base = lane * n;
            let s0 = [self.z1[lane], self.z2[lane]];

            for row in 0..n {
                let row_base = row * n;
                let state_vec = self.transform.out_from_state[row];
                let mut acc = state_vec[0].mul_add(s0[0], state_vec[1] * s0[1]);
                for col in 0..=row {
                    acc = self.transform.out_kernel[row_base + col].mul_add(self.scratch[lane_base + col], acc);
                }
                blocks[lane_base + row] = acc;
            }
        }

        let next_a = self.transform.next_state_from_state;
        for lane in 0..lanes {
            let lane_base = lane * n;
            let s0_0 = self.z1[lane];
            let s0_1 = self.z2[lane];
            let mut next_0 = next_a[0][0].mul_add(s0_0, next_a[0][1] * s0_1);
            let mut next_1 = next_a[1][0].mul_add(s0_0, next_a[1][1] * s0_1);
            for col in 0..n {
                let input = self.scratch[lane_base + col];
                next_0 = self.transform.next_state_from_input[col][0].mul_add(input, next_0);
                next_1 = self.transform.next_state_from_input[col][1].mul_add(input, next_1);
            }
            self.z1[lane] = next_0;
            self.z2[lane] = next_1;
        }
    }
}

#[allow(dead_code)]
fn _check_batch_against_scalar(
    coeffs: BiquadCoeffs,
    lanes: usize,
    block_len: usize,
    input: &[f32],
) -> Vec<f32> {
    let mut out = input.to_vec();
    for lane in 0..lanes {
        let lane_base = lane * block_len;
        let mut biquad = BiquadDf2T::new(coeffs);
        biquad.process_block_in_place_inner(&mut out[lane_base..lane_base + block_len]);
    }
    out
}
