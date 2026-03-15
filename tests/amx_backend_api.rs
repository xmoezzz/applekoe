use applekoe::backend::{BackendKind, BiquadBatchBackend};
use applekoe::backend_amx::{AmxBiquadBackend, AmxImplKind};
use applekoe::biquad::BiquadCoeffs;
use applekoe::layout::BatchLayout;

#[test]
fn amx_backend_reports_matfp_configuration() {
    let coeffs = BiquadCoeffs::new(0.5, 0.25, 0.125, -0.4, 0.1);
    let backend = AmxBiquadBackend::new_external_shim(coeffs, 31, 64);
    assert_eq!(backend.backend_kind(), BackendKind::AmxExperimental);
    assert_eq!(backend.implementation(), AmxImplKind::Matfp2x2DoubleBufferedK2AugmentedState);
    assert_eq!(backend.lanes(), 31);
    assert_eq!(backend.block_len(), 64);
    assert_eq!(backend.preferred_layout(), BatchLayout::SampleMajor);
    assert!(backend.packed_kernel_len() >= (64 + 2) * (64 + 2));
}
