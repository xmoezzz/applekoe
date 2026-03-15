use applekoe::layout::{
    pack_lane_major_to_sample_major,
    transpose_in_place_scratch,
    unpack_sample_major_to_lane_major,
    BatchLayout,
};

#[test]
fn pack_and_unpack_round_trip() {
    let lanes = 3;
    let block_len = 4;
    let input = vec![
        0.0, 1.0, 2.0, 3.0,
        10.0, 11.0, 12.0, 13.0,
        20.0, 21.0, 22.0, 23.0,
    ];
    let mut packed = vec![0.0; input.len()];
    let mut round_trip = vec![0.0; input.len()];

    pack_lane_major_to_sample_major(&input, &mut packed, lanes, block_len);
    assert_eq!(packed, vec![
        0.0, 10.0, 20.0,
        1.0, 11.0, 21.0,
        2.0, 12.0, 22.0,
        3.0, 13.0, 23.0,
    ]);

    unpack_sample_major_to_lane_major(&packed, &mut round_trip, lanes, block_len);
    assert_eq!(round_trip, input);
}

#[test]
fn transpose_in_place_scratch_round_trip() {
    let lanes = 2;
    let block_len = 5;
    let mut data = vec![
        0.0, 1.0, 2.0, 3.0, 4.0,
        10.0, 11.0, 12.0, 13.0, 14.0,
    ];
    let original = data.clone();
    let mut scratch = vec![0.0; data.len()];

    transpose_in_place_scratch(
        &mut data,
        &mut scratch,
        lanes,
        block_len,
        BatchLayout::LaneMajor,
        BatchLayout::SampleMajor,
    );
    assert_eq!(data, vec![0.0, 10.0, 1.0, 11.0, 2.0, 12.0, 3.0, 13.0, 4.0, 14.0]);

    transpose_in_place_scratch(
        &mut data,
        &mut scratch,
        lanes,
        block_len,
        BatchLayout::SampleMajor,
        BatchLayout::LaneMajor,
    );
    assert_eq!(data, original);
}
