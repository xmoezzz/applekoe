#![cfg(feature = "ffi")]

use applekoe::ffi::{
    apple_dsp_batch_biquad_block_len, apple_dsp_batch_biquad_free,
    apple_dsp_batch_biquad_new, apple_dsp_batch_biquad_preferred_layout,
    apple_dsp_batch_biquad_process_in_place, apple_dsp_batch_biquad_required_len,
    apple_dsp_batch_biquad_selected_backend, apple_dsp_batch_biquad_set_coeffs,
    AppleDspBackendRequest, AppleDspBackendSelected, AppleDspBatchLayout, AppleDspBiquadCoeffs,
};

#[test]
fn ffi_auto_batch_processes_and_reports_shape() {
    let coeffs = AppleDspBiquadCoeffs {
        b0: 1.0,
        b1: 0.0,
        b2: 0.0,
        a1: 0.0,
        a2: 0.0,
    };
    let ptr = apple_dsp_batch_biquad_new(AppleDspBackendRequest::Auto, coeffs, 4, 8);
    assert!(!ptr.is_null());

    let required = unsafe { apple_dsp_batch_biquad_required_len(ptr) };
    assert_eq!(required, 32);
    assert_eq!(unsafe { apple_dsp_batch_biquad_block_len(ptr) }, 8);

    let selected = unsafe { apple_dsp_batch_biquad_selected_backend(ptr) };
    assert!(matches!(
        selected,
        AppleDspBackendSelected::ScalarRecursive
            | AppleDspBackendSelected::ScalarBlockLift
            | AppleDspBackendSelected::Accelerate
            | AppleDspBackendSelected::AmxExperimental
    ));

    let layout = unsafe { apple_dsp_batch_biquad_preferred_layout(ptr) };
    let mut data = vec![0.25_f32; required];
    let ok = unsafe { apple_dsp_batch_biquad_process_in_place(ptr, data.as_mut_ptr(), data.len(), layout) };
    assert!(ok);

    let ok_set = unsafe { apple_dsp_batch_biquad_set_coeffs(ptr, coeffs) };
    assert!(ok_set);

    unsafe { apple_dsp_batch_biquad_free(ptr) };
}

#[test]
fn ffi_explicit_accelerate_respects_support_gate() {
    let coeffs = AppleDspBiquadCoeffs {
        b0: 1.0,
        b1: 0.0,
        b2: 0.0,
        a1: 0.0,
        a2: 0.0,
    };
    let ptr = apple_dsp_batch_biquad_new(AppleDspBackendRequest::Accelerate, coeffs, 16, 64);
    #[cfg(all(feature = "accelerate", target_vendor = "apple"))]
    assert!(!ptr.is_null());
    #[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
    assert!(ptr.is_null());
    if !ptr.is_null() {
        let mut data = vec![0.0_f32; 16 * 64];
        let ok = unsafe {
            apple_dsp_batch_biquad_process_in_place(
                ptr,
                data.as_mut_ptr(),
                data.len(),
                AppleDspBatchLayout::SampleMajor,
            )
        };
        assert!(ok);
        unsafe { apple_dsp_batch_biquad_free(ptr) };
    }
}
