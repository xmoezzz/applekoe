use applekoe::backend::{BiquadBatchBackend, ScalarRecursiveBackend};
use applekoe::backend_amx::AmxBiquadBackend;
use applekoe::biquad::BiquadCoeffs;

fn fill_signal(buf: &mut [f32]) {
    let mut s = 0x89ab_cdef_u32;
    for x in buf {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        let u = ((s >> 8) as f32) * (1.0 / ((1u32 << 24) as f32));
        *x = u * 2.0 - 1.0;
    }
}

#[cfg(all(feature = "amx-experimental", target_arch = "aarch64", target_vendor = "apple", target_os = "macos"))]
#[test]
fn amx_backend_matfp_matches_scalar_recursive() {
    let coeffs = BiquadCoeffs::new(0.35, -0.08, 0.04, -1.2, 0.36);
    let lanes = 31;
    let block_len = 64;
    let mut ref_backend = ScalarRecursiveBackend::new(coeffs, lanes, block_len);
    let mut amx_backend = AmxBiquadBackend::new_external_shim(coeffs, lanes, block_len);

    let mut ref_buf = vec![0.0_f32; lanes * block_len];
    let mut amx_buf = vec![0.0_f32; lanes * block_len];
    fill_signal(&mut ref_buf);
    amx_buf.copy_from_slice(&ref_buf);

    for _ in 0..8 {
        ref_backend.process_lane_major_in_place(&mut ref_buf);
        amx_backend.process_lane_major_in_place(&mut amx_buf);
    }

    for (idx, (lhs, rhs)) in ref_buf.iter().zip(amx_buf.iter()).enumerate() {
        let diff = (lhs - rhs).abs();
        assert!(diff <= 1.0e-5, "idx={idx} lhs={lhs} rhs={rhs} diff={diff}");
    }
}
