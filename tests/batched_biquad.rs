use applekoe::batched_biquad::{BiquadBlockLiftBatch, BiquadDf2TBatch};
use applekoe::biquad::{BiquadCoeffs, BiquadDf2T};

fn approx_eq_slice(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len());
    for (idx, (lhs, rhs)) in a.iter().zip(b.iter()).enumerate() {
        let diff = (lhs - rhs).abs();
        assert!(
            diff <= tol,
            "index {idx}: lhs={lhs} rhs={rhs} diff={diff} tol={tol}"
        );
    }
}

#[test]
fn batched_recursive_matches_scalar_lanes() {
    let coeffs = BiquadCoeffs::new(0.35, -0.08, 0.04, -1.2, 0.36);
    let lanes = 4;
    let block_len = 8;

    let mut batch = BiquadDf2TBatch::new(coeffs, lanes);
    let mut input: Vec<f32> = (0..(lanes * block_len))
        .map(|i| ((i as f32) * 0.173).sin() * 0.75 + ((i as f32) * 0.091).cos() * 0.2)
        .collect();
    let mut expected = input.clone();

    for lane in 0..lanes {
        let lane_base = lane * block_len;
        let mut scalar = BiquadDf2T::new(coeffs);
        scalar.process_block_in_place_inner(&mut expected[lane_base..lane_base + block_len]);
    }

    batch.process_blocks_in_place_flat(&mut input, block_len);
    approx_eq_slice(&input, &expected, 1.0e-6);
}

#[test]
fn batched_block_lift_matches_batched_recursive_across_multiple_blocks() {
    let coeffs = BiquadCoeffs::new(0.28, 0.11, -0.07, -0.9, 0.22);
    let lanes = 3;
    let block_len = 8;
    let blocks = 4;

    let mut recursive = BiquadDf2TBatch::new(coeffs, lanes);
    let mut lifted = BiquadBlockLiftBatch::new(coeffs, lanes, block_len);

    let source: Vec<f32> = (0..(lanes * block_len * blocks))
        .map(|i| ((i as f32) * 0.231).sin() * 0.65 + ((i as f32) * 0.047).cos() * 0.15)
        .collect();

    for block_idx in 0..blocks {
        let start = block_idx * lanes * block_len;
        let end = start + lanes * block_len;
        let mut a = source[start..end].to_vec();
        let mut b = a.clone();
        recursive.process_blocks_in_place_flat(&mut a, block_len);
        lifted.process_blocks_in_place_flat(&mut b);
        approx_eq_slice(&a, &b, 2.0e-5);
    }

    let (rz1, rz2) = recursive.states();
    let (lz1, lz2) = lifted.states();
    approx_eq_slice(rz1, lz1, 2.0e-5);
    approx_eq_slice(rz2, lz2, 2.0e-5);
}
