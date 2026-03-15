use applekoe::block_lift::{OnePole, OnePoleBlockLift, OnePoleParams};

fn main() {
    let params = OnePoleParams::lowpass(48_000.0, 1_200.0);
    let mut recursive = OnePole::new(params);
    let mut lifted = OnePoleBlockLift::new(params, 8);

    let input = [1.0_f32, 0.5, 0.0, -0.25, -0.5, 0.25, 0.125, 0.0];
    let mut recursive_out = input;
    let mut lifted_out = input;

    recursive.process_block_in_place_inner(&mut recursive_out);
    lifted.process_block_in_place_inner(&mut lifted_out);

    println!("input:         {:?}", input);
    println!("recursive_out: {:?}", recursive_out);
    println!("lifted_out:    {:?}", lifted_out);
}
