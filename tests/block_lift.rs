use applekoe::biquad::{BiquadCoeffs, BiquadDf2T};
use applekoe::biquad_block_lift::{build_biquad_block_transform, BiquadBlockLift};
use applekoe::block_lift::{build_one_pole_block_transform, OnePole, OnePoleBlockLift, OnePoleParams};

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
fn one_pole_block_transform_matches_closed_form() {
    let params = OnePoleParams::new(0.25, 0.5);
    let (kernel, state_gain) = build_one_pole_block_transform(params, 4);

    let expected_kernel = vec![
        0.25, 0.0, 0.0, 0.0,
        0.125, 0.25, 0.0, 0.0,
        0.0625, 0.125, 0.25, 0.0,
        0.03125, 0.0625, 0.125, 0.25,
    ];
    let expected_state_gain = vec![0.5, 0.25, 0.125, 0.0625];

    approx_eq_slice(&kernel, &expected_kernel, 1.0e-7);
    approx_eq_slice(&state_gain, &expected_state_gain, 1.0e-7);
}

#[test]
fn one_pole_block_lift_matches_recursive_for_multiple_blocks() {
    let params = OnePoleParams::new(0.17, 0.83);
    let mut recursive = OnePole::new(params);
    let mut lifted = OnePoleBlockLift::new(params, 8);

    let source: Vec<f32> = (0..32)
        .map(|i| ((i as f32) * 0.137).sin() * 0.75 + ((i as f32) * 0.071).cos() * 0.25)
        .collect();

    for chunk in source.chunks_exact(8) {
        let mut a = chunk.to_vec();
        let mut b = chunk.to_vec();
        recursive.process_block_in_place_inner(&mut a);
        lifted.process_block_in_place_inner(&mut b);
        approx_eq_slice(&a, &b, 1.0e-5);
    }

    assert!((recursive.state() - lifted.state()).abs() <= 1.0e-5);
}

#[test]
fn one_pole_block_lift_respects_initial_state() {
    let params = OnePoleParams::new(0.2, 0.9);
    let mut recursive = OnePole::new(params);
    let mut lifted = OnePoleBlockLift::new(params, 4);

    recursive.set_state(0.75);
    lifted.set_state(0.75);

    let mut a = vec![1.0, -0.5, 0.25, 0.0];
    let mut b = a.clone();
    recursive.process_block_in_place_inner(&mut a);
    lifted.process_block_in_place_inner(&mut b);

    approx_eq_slice(&a, &b, 1.0e-6);
}

#[test]
fn biquad_block_lift_matches_recursive_for_multiple_blocks() {
    let coeffs = BiquadCoeffs::new(0.35, -0.08, 0.04, -1.2, 0.36);
    let mut recursive = BiquadDf2T::new(coeffs);
    let mut lifted = BiquadBlockLift::new(coeffs, 8);

    let source: Vec<f32> = (0..32)
        .map(|i| ((i as f32) * 0.231).sin() * 0.65 + ((i as f32) * 0.047).cos() * 0.15)
        .collect();

    for chunk in source.chunks_exact(8) {
        let mut a = chunk.to_vec();
        let mut b = chunk.to_vec();
        recursive.process_block_in_place_inner(&mut a);
        lifted.process_block_in_place_inner(&mut b);
        approx_eq_slice(&a, &b, 2.0e-5);
    }

    let (rz1, rz2) = recursive.state();
    let [lz1, lz2] = lifted.state();
    assert!((rz1 - lz1).abs() <= 2.0e-5, "z1 recursive={rz1} lifted={lz1}");
    assert!((rz2 - lz2).abs() <= 2.0e-5, "z2 recursive={rz2} lifted={lz2}");
}

#[test]
fn biquad_block_lift_respects_initial_state() {
    let coeffs = BiquadCoeffs::new(0.28, 0.11, -0.07, -0.9, 0.22);
    let mut recursive = BiquadDf2T::new(coeffs);
    let mut lifted = BiquadBlockLift::new(coeffs, 4);

    recursive.set_state(0.6, -0.35);
    lifted.set_state(0.6, -0.35);

    let mut a = vec![0.75, -0.25, 0.1, 0.5];
    let mut b = a.clone();
    recursive.process_block_in_place_inner(&mut a);
    lifted.process_block_in_place_inner(&mut b);

    approx_eq_slice(&a, &b, 1.0e-5);

    let (rz1, rz2) = recursive.state();
    let [lz1, lz2] = lifted.state();
    assert!((rz1 - lz1).abs() <= 1.0e-5);
    assert!((rz2 - lz2).abs() <= 1.0e-5);
}

#[test]
fn biquad_block_transform_has_expected_shapes() {
    let coeffs = BiquadCoeffs::new(0.5, 0.25, 0.125, -0.5, 0.125);
    let transform = build_biquad_block_transform(coeffs, 6);
    assert_eq!(transform.out_kernel.len(), 36);
    assert_eq!(transform.out_from_state.len(), 6);
    assert_eq!(transform.next_state_from_input.len(), 6);
}
