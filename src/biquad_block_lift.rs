use crate::biquad::{BiquadCoeffs, BiquadDf2T};
use crate::AudioKernel;

type Mat2 = [[f32; 2]; 2];
type Vec2 = [f32; 2];

#[derive(Clone, Debug)]
pub struct BiquadBlockTransform {
    pub out_kernel: Vec<f32>,
    pub out_from_state: Vec<Vec2>,
    pub next_state_from_state: Mat2,
    pub next_state_from_input: Vec<Vec2>,
}

#[derive(Clone, Debug)]
pub struct BiquadBlockLift {
    coeffs: BiquadCoeffs,
    block_len: usize,
    transform: BiquadBlockTransform,
    state: Vec2,
    scratch: Vec<f32>,
}

impl BiquadBlockLift {
    #[inline]
    pub fn new(coeffs: BiquadCoeffs, block_len: usize) -> Self {
        assert!(block_len > 0);
        Self {
            coeffs,
            block_len,
            transform: build_biquad_block_transform(coeffs, block_len),
            state: [0.0, 0.0],
            scratch: vec![0.0; block_len],
        }
    }

    #[inline(always)]
    pub const fn coeffs(&self) -> BiquadCoeffs {
        self.coeffs
    }

    #[inline(always)]
    pub fn block_len(&self) -> usize {
        self.block_len
    }

    #[inline(always)]
    pub const fn state(&self) -> Vec2 {
        self.state
    }

    #[inline(always)]
    pub fn transform(&self) -> &BiquadBlockTransform {
        &self.transform
    }

    #[inline(always)]
    pub fn reset_state(&mut self) {
        self.state = [0.0, 0.0];
    }

    #[inline(always)]
    pub fn set_state(&mut self, z1: f32, z2: f32) {
        self.state = [z1, z2];
    }

    #[inline]
    pub fn set_coeffs(&mut self, coeffs: BiquadCoeffs) {
        self.coeffs = coeffs;
        self.transform = build_biquad_block_transform(coeffs, self.block_len);
    }

    #[inline]
    pub fn process_block_to(&mut self, input: &[f32], output: &mut [f32]) {
        assert_eq!(input.len(), self.block_len);
        assert_eq!(output.len(), self.block_len);

        let n = self.block_len;
        let s0 = self.state;

        for row in 0..n {
            let state_term = dot2(self.transform.out_from_state[row], s0);
            let row_base = row * n;
            let mut acc = state_term;
            for col in 0..=row {
                acc = self.transform.out_kernel[row_base + col].mul_add(input[col], acc);
            }
            output[row] = acc;
        }

        let mut next_state = mat2_vec_mul(self.transform.next_state_from_state, s0);
        for col in 0..n {
            next_state[0] = self.transform.next_state_from_input[col][0].mul_add(input[col], next_state[0]);
            next_state[1] = self.transform.next_state_from_input[col][1].mul_add(input[col], next_state[1]);
        }
        self.state = next_state;
    }

    #[inline]
    pub fn process_block_in_place_inner(&mut self, block: &mut [f32]) {
        assert_eq!(block.len(), self.block_len);

        let n = self.block_len;
        self.scratch.copy_from_slice(block);

        let input = &self.scratch;
        let s0 = self.state;

        for row in 0..n {
            let state_term = dot2(self.transform.out_from_state[row], s0);
            let row_base = row * n;
            let mut acc = state_term;
            for col in 0..=row {
                acc = self.transform.out_kernel[row_base + col].mul_add(input[col], acc);
            }
            block[row] = acc;
        }

        let mut next_state = mat2_vec_mul(self.transform.next_state_from_state, s0);
        for col in 0..n {
            next_state[0] = self.transform.next_state_from_input[col][0].mul_add(input[col], next_state[0]);
            next_state[1] = self.transform.next_state_from_input[col][1].mul_add(input[col], next_state[1]);
        }
        self.state = next_state;
    }
}

impl AudioKernel for BiquadBlockLift {
    #[inline(always)]
    fn reset(&mut self) {
        self.reset_state();
    }

    #[inline(always)]
    fn process_block_in_place(&mut self, block: &mut [f32]) {
        self.process_block_in_place_inner(block);
    }
}

#[inline]
pub fn build_biquad_block_transform(coeffs: BiquadCoeffs, block_len: usize) -> BiquadBlockTransform {
    assert!(block_len > 0);

    let (a, b, c, d) = df2t_state_space(coeffs);
    let powers = build_powers(a, block_len);

    let mut out_kernel = vec![0.0_f32; block_len * block_len];
    let mut out_from_state = vec![[0.0_f32; 2]; block_len];

    for row in 0..block_len {
        out_from_state[row] = row_vec_mul_mat2(c, powers[row]);

        for col in 0..=row {
            let value = if col == row {
                d
            } else {
                let gain = row_vec_mul_mat2(c, powers[row - 1 - col]);
                dot2(gain, b)
            };
            out_kernel[row * block_len + col] = value;
        }
    }

    let next_state_from_state = powers[block_len];
    let mut next_state_from_input = vec![[0.0_f32; 2]; block_len];
    for col in 0..block_len {
        next_state_from_input[col] = mat2_vec_mul(powers[block_len - 1 - col], b);
    }

    BiquadBlockTransform {
        out_kernel,
        out_from_state,
        next_state_from_state,
        next_state_from_input,
    }
}

#[inline]
pub fn df2t_state_space(coeffs: BiquadCoeffs) -> (Mat2, Vec2, Vec2, f32) {
    let a = [
        [-coeffs.a1, 1.0],
        [-coeffs.a2, 0.0],
    ];
    let b = [
        coeffs.b1 - coeffs.a1 * coeffs.b0,
        coeffs.b2 - coeffs.a2 * coeffs.b0,
    ];
    let c = [1.0, 0.0];
    let d = coeffs.b0;
    (a, b, c, d)
}

#[inline]
fn build_powers(a: Mat2, max_power: usize) -> Vec<Mat2> {
    let mut powers = Vec::with_capacity(max_power + 1);
    powers.push(identity2());
    for idx in 0..max_power {
        let next = mat2_mul(a, powers[idx]);
        powers.push(next);
    }
    powers
}

#[inline(always)]
fn identity2() -> Mat2 {
    [[1.0, 0.0], [0.0, 1.0]]
}

#[inline(always)]
fn dot2(a: Vec2, b: Vec2) -> f32 {
    a[0].mul_add(b[0], a[1] * b[1])
}

#[inline(always)]
fn row_vec_mul_mat2(v: Vec2, m: Mat2) -> Vec2 {
    [
        v[0].mul_add(m[0][0], v[1] * m[1][0]),
        v[0].mul_add(m[0][1], v[1] * m[1][1]),
    ]
}

#[inline(always)]
fn mat2_vec_mul(m: Mat2, v: Vec2) -> Vec2 {
    [
        m[0][0].mul_add(v[0], m[0][1] * v[1]),
        m[1][0].mul_add(v[0], m[1][1] * v[1]),
    ]
}

#[inline(always)]
fn mat2_mul(a: Mat2, b: Mat2) -> Mat2 {
    [
        [
            a[0][0].mul_add(b[0][0], a[0][1] * b[1][0]),
            a[0][0].mul_add(b[0][1], a[0][1] * b[1][1]),
        ],
        [
            a[1][0].mul_add(b[0][0], a[1][1] * b[1][0]),
            a[1][0].mul_add(b[0][1], a[1][1] * b[1][1]),
        ],
    ]
}

#[allow(dead_code)]
fn _check_against_recursive(coeffs: BiquadCoeffs, block_len: usize, input: &[f32], z1: f32, z2: f32) -> (Vec<f32>, (f32, f32)) {
    let mut reference = BiquadDf2T::new(coeffs);
    reference.set_state(z1, z2);
    let mut out = input[..block_len].to_vec();
    reference.process_block_in_place_inner(&mut out);
    (out, reference.state())
}
