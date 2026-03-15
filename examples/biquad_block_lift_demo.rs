use applekoe::biquad::{BiquadCoeffs, BiquadDf2T};
use applekoe::biquad_block_lift::BiquadBlockLift;

fn main() {
    let coeffs = BiquadCoeffs::new(0.35, -0.08, 0.04, -1.2, 0.36);
    let mut recursive = BiquadDf2T::new(coeffs);
    let mut lifted = BiquadBlockLift::new(coeffs, 8);

    let input: Vec<f32> = (0..8)
        .map(|i| ((i as f32) * 0.23).sin() * 0.8)
        .collect();

    let mut ref_block = input.clone();
    let mut lift_block = input.clone();

    recursive.process_block_in_place_inner(&mut ref_block);
    lifted.process_block_in_place_inner(&mut lift_block);

    println!("input     = {:?}", input);
    println!("recursive = {:?}", ref_block);
    println!("lifted    = {:?}", lift_block);
    println!("state ref = {:?}", recursive.state());
    println!("state lift= {:?}", lifted.state());
}
