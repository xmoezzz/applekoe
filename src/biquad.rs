use crate::AudioKernel;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BiquadCoeffs {
    pub b0: f32,
    pub b1: f32,
    pub b2: f32,
    pub a1: f32,
    pub a2: f32,
}

impl BiquadCoeffs {
    #[inline(always)]
    pub const fn new(b0: f32, b1: f32, b2: f32, a1: f32, a2: f32) -> Self {
        Self { b0, b1, b2, a1, a2 }
    }

    #[inline(always)]
    pub fn from_transfer_function(
        b0: f32,
        b1: f32,
        b2: f32,
        a0: f32,
        a1: f32,
        a2: f32,
    ) -> Self {
        debug_assert!(a0 != 0.0);
        let inv_a0 = 1.0 / a0;
        Self {
            b0: b0 * inv_a0,
            b1: b1 * inv_a0,
            b2: b2 * inv_a0,
            a1: a1 * inv_a0,
            a2: a2 * inv_a0,
        }
    }

    #[inline(always)]
    pub fn one_pole_lowpass(sample_rate: f32, cutoff_hz: f32) -> Self {
        let x = (-core::f32::consts::TAU * cutoff_hz / sample_rate).exp();
        let b0 = 1.0 - x;
        Self::new(b0, 0.0, 0.0, -x, 0.0)
    }
}

#[repr(C)]
#[derive(Clone, Debug, Default)]
pub struct BiquadDf2T {
    coeffs: BiquadCoeffs,
    z1: f32,
    z2: f32,
}

impl BiquadDf2T {
    #[inline(always)]
    pub const fn new(coeffs: BiquadCoeffs) -> Self {
        Self {
            coeffs,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline(always)]
    pub const fn coeffs(&self) -> BiquadCoeffs {
        self.coeffs
    }

    #[inline(always)]
    pub const fn state(&self) -> (f32, f32) {
        (self.z1, self.z2)
    }

    #[inline(always)]
    pub fn set_coeffs(&mut self, coeffs: BiquadCoeffs) {
        self.coeffs = coeffs;
    }

    #[inline(always)]
    pub fn reset_state(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    #[inline(always)]
    pub fn set_state(&mut self, z1: f32, z2: f32) {
        self.z1 = z1;
        self.z2 = z2;
    }

    #[inline(always)]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let c = self.coeffs;
        let y = c.b0.mul_add(x, self.z1);
        let new_z1 = c.b1.mul_add(x, self.z2 - c.a1 * y);
        let new_z2 = c.b2.mul_add(x, -c.a2 * y);
        self.z1 = new_z1;
        self.z2 = new_z2;
        y
    }

    #[inline]
    pub fn process_block_to(&mut self, input: &[f32], output: &mut [f32]) {
        assert_eq!(input.len(), output.len());

        let c = self.coeffs;
        let mut z1 = self.z1;
        let mut z2 = self.z2;

        for (x, y_out) in input.iter().copied().zip(output.iter_mut()) {
            let y = c.b0.mul_add(x, z1);
            let next_z1 = c.b1.mul_add(x, z2 - c.a1 * y);
            let next_z2 = c.b2.mul_add(x, -c.a2 * y);
            *y_out = y;
            z1 = next_z1;
            z2 = next_z2;
        }

        self.z1 = z1;
        self.z2 = z2;
    }

    #[inline]
    pub fn process_block_in_place_inner(&mut self, block: &mut [f32]) {
        let c = self.coeffs;
        let mut z1 = self.z1;
        let mut z2 = self.z2;

        for x in block {
            let input = *x;
            let y = c.b0.mul_add(input, z1);
            let next_z1 = c.b1.mul_add(input, z2 - c.a1 * y);
            let next_z2 = c.b2.mul_add(input, -c.a2 * y);
            *x = y;
            z1 = next_z1;
            z2 = next_z2;
        }

        self.z1 = z1;
        self.z2 = z2;
    }

    #[inline]
    pub fn process_stereo_interleaved_in_place(
        left: &mut Self,
        right: &mut Self,
        interleaved: &mut [f32],
    ) {
        assert_eq!(interleaved.len() % 2, 0);

        let cl = left.coeffs;
        let cr = right.coeffs;
        let mut lz1 = left.z1;
        let mut lz2 = left.z2;
        let mut rz1 = right.z1;
        let mut rz2 = right.z2;

        for frame in interleaved.chunks_exact_mut(2) {
            let xl = frame[0];
            let yl = cl.b0.mul_add(xl, lz1);
            let next_lz1 = cl.b1.mul_add(xl, lz2 - cl.a1 * yl);
            let next_lz2 = cl.b2.mul_add(xl, -cl.a2 * yl);

            let xr = frame[1];
            let yr = cr.b0.mul_add(xr, rz1);
            let next_rz1 = cr.b1.mul_add(xr, rz2 - cr.a1 * yr);
            let next_rz2 = cr.b2.mul_add(xr, -cr.a2 * yr);

            frame[0] = yl;
            frame[1] = yr;
            lz1 = next_lz1;
            lz2 = next_lz2;
            rz1 = next_rz1;
            rz2 = next_rz2;
        }

        left.z1 = lz1;
        left.z2 = lz2;
        right.z1 = rz1;
        right.z2 = rz2;
    }
}

impl AudioKernel for BiquadDf2T {
    #[inline(always)]
    fn reset(&mut self) {
        self.reset_state();
    }

    #[inline(always)]
    fn process_block_in_place(&mut self, block: &mut [f32]) {
        self.process_block_in_place_inner(block);
    }
}
