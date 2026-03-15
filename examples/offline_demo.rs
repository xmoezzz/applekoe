use applekoe::biquad::{BiquadCoeffs, BiquadDf2T};
use applekoe::smoother::LinearSmoother;
use applekoe::AudioKernel;

fn main() {
    let sample_rate = 48_000.0;
    let cutoff_hz = 1_500.0;
    let mut filter = BiquadDf2T::new(BiquadCoeffs::one_pole_lowpass(sample_rate, cutoff_hz));
    let mut gain = LinearSmoother::new(0.0);
    gain.set_target(1.0, 256);

    let freq_hz = 440.0;
    let mut block = vec![0.0f32; 256];
    for (i, x) in block.iter_mut().enumerate() {
        let t = i as f32 / sample_rate;
        *x = (core::f32::consts::TAU * freq_hz * t).sin();
    }

    gain.apply_gain_in_place(&mut block);
    filter.process_block_in_place(&mut block);

    for (i, sample) in block.iter().take(12).enumerate() {
        println!("{i:02}: {sample:.6}");
    }
}
