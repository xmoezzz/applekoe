use applekoe::biquad::BiquadCoeffs;
use applekoe::cascade_backend::{AccelerateFusedCascadeBackend, CascadeBatchBackend, ScalarRecursiveCascadeBackend};
use applekoe::cascade_block_lift::build_biquad_cascade_block_transform;
use applekoe::layout::pack_lane_major_to_sample_major;

fn coeffs() -> Vec<BiquadCoeffs> {
    vec![
        BiquadCoeffs::new(0.18, 0.05, 0.02, -0.30, 0.08),
        BiquadCoeffs::new(0.14, -0.03, 0.015, -0.22, 0.06),
        BiquadCoeffs::new(0.16, 0.04, 0.01, -0.28, 0.07),
    ]
}

#[test]
fn cascade_transform_has_expected_shape() {
    let t = build_biquad_cascade_block_transform(&coeffs(), 16);
    assert_eq!(t.block_len, 16);
    assert_eq!(t.stages, 3);
    assert_eq!(t.state_dim, 6);
    assert_eq!(t.out_kernel.len(), 16 * 16);
    assert_eq!(t.out_from_state.len(), 16 * 6);
    assert_eq!(t.next_state_from_input.len(), 6 * 16);
    assert_eq!(t.next_state_from_state.len(), 6 * 6);
    assert_eq!(t.augmented_kernel.len(), 22 * 22);
}

#[test]
fn fused_cascade_backend_matches_scalar_recursive() {
    let coeffs = coeffs();
    let lanes = 4usize;
    let block_len = 16usize;

    let mut scalar = ScalarRecursiveCascadeBackend::new(&coeffs, lanes, block_len);
    let mut fused = AccelerateFusedCascadeBackend::new(&coeffs, lanes, block_len);

    let mut input_lane_major = vec![0.0_f32; lanes * block_len];
    for (i, x) in input_lane_major.iter_mut().enumerate() {
        *x = ((i as f32) * 0.03125).sin() * 0.25;
    }

    let mut expected = input_lane_major.clone();
    scalar.process_lane_major_in_place(&mut expected);

    let mut got_sample_major = vec![0.0_f32; lanes * block_len];
    pack_lane_major_to_sample_major(&input_lane_major, &mut got_sample_major, lanes, block_len);
    fused.process_sample_major_in_place(&mut got_sample_major);

    let mut got_lane_major = vec![0.0_f32; lanes * block_len];
    applekoe::layout::unpack_sample_major_to_lane_major(&got_sample_major, &mut got_lane_major, lanes, block_len);

    for (a, b) in expected.iter().zip(got_lane_major.iter()) {
        assert!((a - b).abs() < 1e-4, "expected {a}, got {b}");
    }
}
