use applekoe::biquad::{BiquadCoeffs, BiquadDf2T};
use applekoe::cascade::BiquadCascade;
use applekoe::smoother::LinearSmoother;
use applekoe::AudioKernel;

#[test]
fn one_pole_matches_reference_recursion() {
    let coeffs = BiquadCoeffs::new(0.25, 0.0, 0.0, -0.75, 0.0);
    let mut filter = BiquadDf2T::new(coeffs);
    let mut block = [1.0f32; 16];
    filter.process_block_in_place(&mut block);

    let mut ref_y = [0.0f32; 16];
    let mut prev = 0.0f32;
    for y in &mut ref_y {
        let next = 0.25 + 0.75 * prev;
        *y = next;
        prev = next;
    }

    for (lhs, rhs) in block.into_iter().zip(ref_y) {
        assert!((lhs - rhs).abs() < 1.0e-6, "lhs={lhs}, rhs={rhs}");
    }
}

#[test]
fn cascade_processes_multiple_stages() {
    let coeffs = [
        BiquadCoeffs::new(0.5, 0.0, 0.0, -0.5, 0.0),
        BiquadCoeffs::new(0.5, 0.0, 0.0, -0.5, 0.0),
    ];
    let mut cascade = BiquadCascade::<2>::from_coeffs(coeffs);
    let mut block = [1.0f32; 8];
    cascade.process_block_in_place(&mut block);
    assert!(block[0] > 0.0);
    assert!(block[7] <= 1.0);
}

#[test]
fn smoother_reaches_target_exactly() {
    let mut smoother = LinearSmoother::new(0.0);
    smoother.set_target(1.0, 4);
    let values = [
        smoother.next_value(),
        smoother.next_value(),
        smoother.next_value(),
        smoother.next_value(),
    ];
    assert_eq!(values, [0.25, 0.5, 0.75, 1.0]);
    assert_eq!(smoother.current(), 1.0);
    assert_eq!(smoother.remaining(), 0);
}
