use crate::AudioKernel;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct OnePoleParams {
    pub b0: f32,
    pub pole: f32,
}

impl OnePoleParams {
    #[inline(always)]
    pub const fn new(b0: f32, pole: f32) -> Self {
        Self { b0, pole }
    }

    #[inline(always)]
    pub fn lowpass(sample_rate: f32, cutoff_hz: f32) -> Self {
        let pole = (-core::f32::consts::TAU * cutoff_hz / sample_rate).exp();
        let b0 = 1.0 - pole;
        Self { b0, pole }
    }
}

#[derive(Clone, Debug, Default)]
pub struct OnePole {
    params: OnePoleParams,
    y_prev: f32,
}

impl OnePole {
    #[inline(always)]
    pub const fn new(params: OnePoleParams) -> Self {
        Self {
            params,
            y_prev: 0.0,
        }
    }

    #[inline(always)]
    pub const fn params(&self) -> OnePoleParams {
        self.params
    }

    #[inline(always)]
    pub const fn state(&self) -> f32 {
        self.y_prev
    }

    #[inline(always)]
    pub fn set_params(&mut self, params: OnePoleParams) {
        self.params = params;
    }

    #[inline(always)]
    pub fn reset_state(&mut self) {
        self.y_prev = 0.0;
    }

    #[inline(always)]
    pub fn set_state(&mut self, y_prev: f32) {
        self.y_prev = y_prev;
    }

    #[inline(always)]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let y = self.params.b0.mul_add(x, self.params.pole * self.y_prev);
        self.y_prev = y;
        y
    }

    #[inline]
    pub fn process_block_to(&mut self, input: &[f32], output: &mut [f32]) {
        assert_eq!(input.len(), output.len());

        let b0 = self.params.b0;
        let pole = self.params.pole;
        let mut y_prev = self.y_prev;

        for (x, y_out) in input.iter().copied().zip(output.iter_mut()) {
            let y = b0.mul_add(x, pole * y_prev);
            *y_out = y;
            y_prev = y;
        }

        self.y_prev = y_prev;
    }

    #[inline]
    pub fn process_block_in_place_inner(&mut self, block: &mut [f32]) {
        let b0 = self.params.b0;
        let pole = self.params.pole;
        let mut y_prev = self.y_prev;

        for x in block {
            let y = b0.mul_add(*x, pole * y_prev);
            *x = y;
            y_prev = y;
        }

        self.y_prev = y_prev;
    }
}

impl AudioKernel for OnePole {
    #[inline(always)]
    fn reset(&mut self) {
        self.reset_state();
    }

    #[inline(always)]
    fn process_block_in_place(&mut self, block: &mut [f32]) {
        self.process_block_in_place_inner(block);
    }
}

#[derive(Clone, Debug)]
pub struct OnePoleBlockLift {
    params: OnePoleParams,
    block_len: usize,
    kernel: Vec<f32>,
    state_gain: Vec<f32>,
    y_prev: f32,
    scratch: Vec<f32>,
}

impl OnePoleBlockLift {
    #[inline]
    pub fn new(params: OnePoleParams, block_len: usize) -> Self {
        assert!(block_len > 0);
        let (kernel, state_gain) = build_one_pole_block_transform(params, block_len);
        Self {
            params,
            block_len,
            kernel,
            state_gain,
            y_prev: 0.0,
            scratch: vec![0.0; block_len],
        }
    }

    #[inline(always)]
    pub const fn params(&self) -> OnePoleParams {
        self.params
    }

    #[inline(always)]
    pub fn block_len(&self) -> usize {
        self.block_len
    }

    #[inline(always)]
    pub const fn state(&self) -> f32 {
        self.y_prev
    }

    #[inline(always)]
    pub fn kernel(&self) -> &[f32] {
        &self.kernel
    }

    #[inline(always)]
    pub fn state_gain(&self) -> &[f32] {
        &self.state_gain
    }

    #[inline(always)]
    pub fn reset_state(&mut self) {
        self.y_prev = 0.0;
    }

    #[inline(always)]
    pub fn set_state(&mut self, y_prev: f32) {
        self.y_prev = y_prev;
    }

    #[inline]
    pub fn set_params(&mut self, params: OnePoleParams) {
        self.params = params;
        let (kernel, state_gain) = build_one_pole_block_transform(params, self.block_len);
        self.kernel = kernel;
        self.state_gain = state_gain;
    }

    #[inline]
    pub fn process_block_to(&mut self, input: &[f32], output: &mut [f32]) {
        assert_eq!(input.len(), self.block_len);
        assert_eq!(output.len(), self.block_len);

        let n = self.block_len;
        let kernel = &self.kernel;
        let state_gain = &self.state_gain;
        let y_prev = self.y_prev;

        for row in 0..n {
            let row_base = row * n;
            let mut acc = state_gain[row] * y_prev;
            for col in 0..=row {
                acc = kernel[row_base + col].mul_add(input[col], acc);
            }
            output[row] = acc;
        }

        self.y_prev = output[n - 1];
    }

    #[inline]
    pub fn process_block_in_place_inner(&mut self, block: &mut [f32]) {
        assert_eq!(block.len(), self.block_len);

        let n = self.block_len;
        self.scratch.copy_from_slice(block);

        let input = &self.scratch;
        let kernel = &self.kernel;
        let state_gain = &self.state_gain;
        let y_prev = self.y_prev;

        for row in 0..n {
            let row_base = row * n;
            let mut acc = state_gain[row] * y_prev;
            for col in 0..=row {
                acc = kernel[row_base + col].mul_add(input[col], acc);
            }
            block[row] = acc;
        }

        self.y_prev = block[n - 1];
    }
}

impl AudioKernel for OnePoleBlockLift {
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
pub fn build_one_pole_block_transform(
    params: OnePoleParams,
    block_len: usize,
) -> (Vec<f32>, Vec<f32>) {
    assert!(block_len > 0);

    let mut kernel = vec![0.0_f32; block_len * block_len];
    let mut state_gain = vec![0.0_f32; block_len];

    for row in 0..block_len {
        state_gain[row] = params.pole.powi((row + 1) as i32);
        for col in 0..=row {
            kernel[row * block_len + col] = params.b0 * params.pole.powi((row - col) as i32);
        }
    }

    (kernel, state_gain)
}
