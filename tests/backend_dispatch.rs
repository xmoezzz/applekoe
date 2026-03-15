use applekoe::backend::{
    AutoBackendChoice, AutoBiquadBackend, BiquadBatchBackend, ScalarBlockLiftBackend,
    ScalarRecursiveBackend,
};
use applekoe::backend_accelerate::{AccelerateBiquadBackend, AccelerateImplKind};
use applekoe::biquad::BiquadCoeffs;
use applekoe::layout::{pack_lane_major_to_sample_major, unpack_sample_major_to_lane_major, BatchLayout};

fn approx_eq_slice(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len());
    for (idx, (lhs, rhs)) in a.iter().zip(b.iter()).enumerate() {
        let diff = (lhs - rhs).abs();
        assert!(diff <= tol, "index {idx}: lhs={lhs} rhs={rhs} diff={diff} tol={tol}");
    }
}

#[test]
fn recursive_and_block_lift_backends_match() {
    let coeffs = BiquadCoeffs::new(0.28, 0.11, -0.07, -0.9, 0.22);
    let lanes = 4;
    let block_len = 8;
    let input: Vec<f32> = (0..(lanes * block_len))
        .map(|i| ((i as f32) * 0.231).sin() * 0.65 + ((i as f32) * 0.047).cos() * 0.15)
        .collect();

    let mut a = input.clone();
    let mut b = input.clone();
    let mut recursive = ScalarRecursiveBackend::new(coeffs, lanes, block_len);
    let mut lifted = ScalarBlockLiftBackend::new(coeffs, lanes, block_len);
    recursive.process_lane_major_in_place(&mut a);
    lifted.process_lane_major_in_place(&mut b);
    approx_eq_slice(&a, &b, 2.0e-5);
}

#[test]
fn accelerate_backend_matches_recursive_reference() {
    let coeffs = BiquadCoeffs::new(0.35, -0.08, 0.04, -1.2, 0.36);
    let lanes = 7;
    let block_len = 8;
    let input: Vec<f32> = (0..(lanes * block_len))
        .map(|i| ((i as f32) * 0.171).sin() * 0.7)
        .collect();

    let mut a = input.clone();
    let mut b = input.clone();
    let mut recursive = ScalarRecursiveBackend::new(coeffs, lanes, block_len);
    let mut accelerate = AccelerateBiquadBackend::new(coeffs, lanes, block_len);
    recursive.process_lane_major_in_place(&mut a);
    accelerate.process_lane_major_in_place(&mut b);
    approx_eq_slice(&a, &b, 2.0e-5);
}

#[test]
fn accelerate_backend_sample_major_matches_lane_major() {
    let coeffs = BiquadCoeffs::new(0.31, -0.04, 0.015, -1.05, 0.27);
    let lanes = 6;
    let block_len = 9;
    let lane_major: Vec<f32> = (0..(lanes * block_len))
        .map(|i| ((i as f32) * 0.131).sin() * 0.4 + ((i as f32) * 0.091).cos() * 0.2)
        .collect();
    let mut sample_major = vec![0.0_f32; lane_major.len()];
    pack_lane_major_to_sample_major(&lane_major, &mut sample_major, lanes, block_len);

    let mut lane_path = lane_major.clone();
    let mut sample_path = sample_major.clone();
    let mut a = AccelerateBiquadBackend::new(coeffs, lanes, block_len);
    let mut b = AccelerateBiquadBackend::new(coeffs, lanes, block_len);
    a.process_lane_major_in_place(&mut lane_path);
    b.process_sample_major_in_place(&mut sample_path);

    let mut sample_back_to_lane = vec![0.0_f32; lane_path.len()];
    unpack_sample_major_to_lane_major(&sample_path, &mut sample_back_to_lane, lanes, block_len);
    approx_eq_slice(&lane_path, &sample_back_to_lane, 2.0e-5);
    assert_eq!(a.preferred_layout(), BatchLayout::SampleMajor);
}

#[test]
fn accelerate_backend_reports_valid_impl_kind() {
    let backend = AccelerateBiquadBackend::new(BiquadCoeffs::new(1.0, 0.0, 0.0, 0.0, 0.0), 4, 16);
    match backend.implementation() {
        AccelerateImplKind::AccelerateSgemm | AccelerateImplKind::RustFallback => {}
    }
}

#[test]
fn auto_backend_choice_uses_conservative_thresholds() {
    assert_eq!(AutoBiquadBackend::choose(2, 32), AutoBackendChoice::ScalarRecursive);
    assert_eq!(AutoBiquadBackend::choose(8, 256), AutoBackendChoice::ScalarRecursive);
    assert_eq!(AutoBiquadBackend::choose(31, 64), AutoBackendChoice::ScalarRecursive);

    #[cfg(all(feature = "accelerate", target_vendor = "apple"))]
    assert_eq!(AutoBiquadBackend::choose(64, 64), AutoBackendChoice::Accelerate);
}

#[test]
fn auto_backend_constructs_and_processes() {
    let coeffs = BiquadCoeffs::new(0.33, -0.03, 0.01, -1.1, 0.29);
    let lanes = 4;
    let block_len = 16;
    let mut input: Vec<f32> = (0..(lanes * block_len))
        .map(|i| ((i as f32) * 0.053).sin())
        .collect();
    let mut backend = AutoBiquadBackend::new(coeffs, lanes, block_len);
    backend.process_lane_major_in_place(&mut input);
    assert_eq!(backend.backend_kind(), applekoe::backend::BackendKind::Auto);
    assert_eq!(backend.lanes(), lanes);
    assert_eq!(backend.block_len(), block_len);
}
