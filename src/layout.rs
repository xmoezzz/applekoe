#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchLayout {
    LaneMajor,
    SampleMajor,
}

#[inline]
pub fn lane_major_len(lanes: usize, block_len: usize) -> usize {
    lanes.checked_mul(block_len).expect("lanes * block_len overflow")
}

#[inline]
pub fn pack_lane_major_to_sample_major(input: &[f32], output: &mut [f32], lanes: usize, block_len: usize) {
    let total = lane_major_len(lanes, block_len);
    assert_eq!(input.len(), total);
    assert_eq!(output.len(), total);

    for lane in 0..lanes {
        let lane_base = lane * block_len;
        for sample_idx in 0..block_len {
            output[sample_idx * lanes + lane] = input[lane_base + sample_idx];
        }
    }
}

#[inline]
pub fn unpack_sample_major_to_lane_major(input: &[f32], output: &mut [f32], lanes: usize, block_len: usize) {
    let total = lane_major_len(lanes, block_len);
    assert_eq!(input.len(), total);
    assert_eq!(output.len(), total);

    for sample_idx in 0..block_len {
        let sample_base = sample_idx * lanes;
        for lane in 0..lanes {
            output[lane * block_len + sample_idx] = input[sample_base + lane];
        }
    }
}

#[inline]
pub fn transpose_in_place_scratch(
    input_output: &mut [f32],
    scratch: &mut [f32],
    lanes: usize,
    block_len: usize,
    from: BatchLayout,
    to: BatchLayout,
) {
    if from == to {
        return;
    }

    let total = lane_major_len(lanes, block_len);
    assert_eq!(input_output.len(), total);
    assert_eq!(scratch.len(), total);

    match (from, to) {
        (BatchLayout::LaneMajor, BatchLayout::SampleMajor) => {
            pack_lane_major_to_sample_major(input_output, scratch, lanes, block_len);
        }
        (BatchLayout::SampleMajor, BatchLayout::LaneMajor) => {
            unpack_sample_major_to_lane_major(input_output, scratch, lanes, block_len);
        }
        _ => unreachable!(),
    }

    input_output.copy_from_slice(scratch);
}
