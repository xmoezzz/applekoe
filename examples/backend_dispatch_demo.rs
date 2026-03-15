use applekoe::backend::{BiquadBatchBackend, ScalarBlockLiftBackend, ScalarRecursiveBackend};
use applekoe::backend_accelerate::AccelerateBiquadBackend;
use applekoe::biquad::BiquadCoeffs;

fn run_backend(mut backend: Box<dyn BiquadBatchBackend>, input: &[f32]) {
    let mut block = input.to_vec();
    backend.process_lane_major_in_place(&mut block);
    println!(
        "backend={:?} lanes={} block_len={} first4={:?}",
        backend.backend_kind(),
        backend.lanes(),
        backend.block_len(),
        &block[..block.len().min(4)]
    );
}

fn main() {
    let coeffs = BiquadCoeffs::new(0.35, -0.08, 0.04, -1.2, 0.36);
    let lanes = 4;
    let block_len = 8;
    let input: Vec<f32> = (0..(lanes * block_len))
        .map(|i| ((i as f32) * 0.137).sin() * 0.75)
        .collect();

    run_backend(Box::new(ScalarRecursiveBackend::new(coeffs, lanes, block_len)), &input);
    run_backend(Box::new(ScalarBlockLiftBackend::new(coeffs, lanes, block_len)), &input);
    run_backend(Box::new(AccelerateBiquadBackend::new(coeffs, lanes, block_len)), &input);
}
