#[derive(Clone, Copy, Debug, Default)]
pub struct LinearSmoother {
    current: f32,
    target: f32,
    step: f32,
    remaining: u32,
}

impl LinearSmoother {
    #[inline(always)]
    pub const fn new(initial: f32) -> Self {
        Self {
            current: initial,
            target: initial,
            step: 0.0,
            remaining: 0,
        }
    }

    #[inline(always)]
    pub const fn current(&self) -> f32 {
        self.current
    }

    #[inline(always)]
    pub const fn target(&self) -> f32 {
        self.target
    }

    #[inline(always)]
    pub const fn remaining(&self) -> u32 {
        self.remaining
    }

    #[inline(always)]
    pub fn set_immediate(&mut self, value: f32) {
        self.current = value;
        self.target = value;
        self.step = 0.0;
        self.remaining = 0;
    }

    #[inline(always)]
    pub fn set_target(&mut self, target: f32, samples: u32) {
        self.target = target;
        if samples == 0 {
            self.set_immediate(target);
            return;
        }

        self.remaining = samples;
        self.step = (target - self.current) / samples as f32;
    }

    #[inline(always)]
    pub fn next_value(&mut self) -> f32 {
        if self.remaining == 0 {
            return self.current;
        }

        self.current += self.step;
        self.remaining -= 1;
        if self.remaining == 0 {
            self.current = self.target;
            self.step = 0.0;
        }
        self.current
    }

    #[inline]
    pub fn fill_block(&mut self, out: &mut [f32]) {
        if self.remaining == 0 {
            out.fill(self.current);
            return;
        }

        for x in out {
            *x = self.next_value();
        }
    }

    #[inline]
    pub fn apply_gain_in_place(&mut self, block: &mut [f32]) {
        if self.remaining == 0 {
            let gain = self.current;
            for x in block {
                *x *= gain;
            }
            return;
        }

        for x in block {
            *x *= self.next_value();
        }
    }
}
