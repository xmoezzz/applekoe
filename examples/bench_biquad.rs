use std::time::Instant;

use applekoe::batched_biquad::{BiquadBlockLiftBatch, BiquadDf2TBatch};
use applekoe::biquad::{BiquadCoeffs, BiquadDf2T};

fn fill_signal(buf: &mut [f32]) {
    let mut s = 0x1234_5678_u32;
    for x in buf {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        let u = ((s >> 8) as f32) * (1.0 / ((1u32 << 24) as f32));
        *x = u * 2.0 - 1.0;
    }
}

fn run_scalar_single(coeffs: BiquadCoeffs, block_len: usize, iterations: usize) -> u128 {
    let mut kernel = BiquadDf2T::new(coeffs);
    let mut buf = vec![0.0_f32; block_len];
    fill_signal(&mut buf);
    let start = Instant::now();
    for _ in 0..iterations {
        kernel.process_block_in_place_inner(&mut buf);
    }
    start.elapsed().as_nanos()
}

fn run_batch_recursive(coeffs: BiquadCoeffs, lanes: usize, block_len: usize, iterations: usize) -> u128 {
    let mut kernel = BiquadDf2TBatch::new(coeffs, lanes);
    let mut buf = vec![0.0_f32; lanes * block_len];
    fill_signal(&mut buf);
    let start = Instant::now();
    for _ in 0..iterations {
        kernel.process_blocks_in_place_flat(&mut buf, block_len);
    }
    start.elapsed().as_nanos()
}

fn run_batch_lift(coeffs: BiquadCoeffs, lanes: usize, block_len: usize, iterations: usize) -> u128 {
    let mut kernel = BiquadBlockLiftBatch::new(coeffs, lanes, block_len);
    let mut buf = vec![0.0_f32; lanes * block_len];
    fill_signal(&mut buf);
    let start = Instant::now();
    for _ in 0..iterations {
        kernel.process_blocks_in_place_flat(&mut buf);
    }
    start.elapsed().as_nanos()
}

fn main() {
    let coeffs = BiquadCoeffs::new(0.35, -0.08, 0.04, -1.2, 0.36);
    let iterations = 20_000;

    for &block_len in &[64_usize, 128, 256] {
        let scalar = run_scalar_single(coeffs, block_len, iterations);
        println!("scalar_single block_len={block_len} ns_total={scalar}");

        for &lanes in &[4_usize, 8, 16, 32] {
            let batch_recursive = run_batch_recursive(coeffs, lanes, block_len, iterations);
            let batch_lift = run_batch_lift(coeffs, lanes, block_len, iterations);
            println!(
                "batch block_len={block_len} lanes={lanes} recursive_ns_total={batch_recursive} lift_ns_total={batch_lift}"
            );
        }
    }
}
