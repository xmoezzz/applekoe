use crate::backend::{AutoBackendChoice, AutoBiquadBackend, BiquadBatchBackend};
use crate::biquad::{BiquadCoeffs, BiquadDf2T};
use crate::layout::BatchLayout;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AppleDspBiquadCoeffs {
    pub b0: f32,
    pub b1: f32,
    pub b2: f32,
    pub a1: f32,
    pub a2: f32,
}

impl From<AppleDspBiquadCoeffs> for BiquadCoeffs {
    #[inline(always)]
    fn from(value: AppleDspBiquadCoeffs) -> Self {
        Self::new(value.b0, value.b1, value.b2, value.a1, value.a2)
    }
}

impl From<BiquadCoeffs> for AppleDspBiquadCoeffs {
    #[inline(always)]
    fn from(value: BiquadCoeffs) -> Self {
        Self {
            b0: value.b0,
            b1: value.b1,
            b2: value.b2,
            a1: value.a1,
            a2: value.a2,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AppleDspBackendRequest {
    Auto = 0,
    ScalarRecursive = 1,
    ScalarBlockLift = 2,
    Accelerate = 3,
    AmxExperimental = 4,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AppleDspBackendSelected {
    ScalarRecursive = 1,
    ScalarBlockLift = 2,
    Accelerate = 3,
    AmxExperimental = 4,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AppleDspBatchLayout {
    LaneMajor = 0,
    SampleMajor = 1,
}

#[repr(C)]
pub struct AppleDspBatchBiquad {
    requested: AppleDspBackendRequest,
    coeffs: BiquadCoeffs,
    lanes: usize,
    block_len: usize,
    inner: AutoBiquadBackend,
}

impl AppleDspBatchBiquad {
    #[inline]
    fn new(requested: AppleDspBackendRequest, coeffs: BiquadCoeffs, lanes: usize, block_len: usize) -> Option<Self> {
        if lanes == 0 || block_len == 0 {
            return None;
        }
        if !backend_request_supported(requested) {
            return None;
        }
        let inner = build_backend(requested, coeffs, lanes, block_len)?;
        Some(Self {
            requested,
            coeffs,
            lanes,
            block_len,
            inner,
        })
    }

    #[inline]
    fn rebuild(&mut self, coeffs: BiquadCoeffs) -> bool {
        let Some(inner) = build_backend(self.requested, coeffs, self.lanes, self.block_len) else {
            return false;
        };
        self.coeffs = coeffs;
        self.inner = inner;
        true
    }
}

#[inline]
fn build_backend(
    request: AppleDspBackendRequest,
    coeffs: BiquadCoeffs,
    lanes: usize,
    block_len: usize,
) -> Option<AutoBiquadBackend> {
    let backend = match request {
        AppleDspBackendRequest::Auto => AutoBiquadBackend::new(coeffs, lanes, block_len),
        AppleDspBackendRequest::ScalarRecursive => AutoBiquadBackend::from_choice(
            AutoBackendChoice::ScalarRecursive,
            coeffs,
            lanes,
            block_len,
        ),
        AppleDspBackendRequest::ScalarBlockLift => AutoBiquadBackend::from_choice(
            AutoBackendChoice::ScalarBlockLift,
            coeffs,
            lanes,
            block_len,
        ),
        AppleDspBackendRequest::Accelerate => {
            if !backend_request_supported(request) {
                return None;
            }
            AutoBiquadBackend::from_choice(AutoBackendChoice::Accelerate, coeffs, lanes, block_len)
        }
        AppleDspBackendRequest::AmxExperimental => {
            if !backend_request_supported(request) {
                return None;
            }
            AutoBiquadBackend::from_choice(AutoBackendChoice::AmxExperimental, coeffs, lanes, block_len)
        }
    };
    Some(backend)
}

#[inline(always)]
fn backend_request_supported(request: AppleDspBackendRequest) -> bool {
    match request {
        AppleDspBackendRequest::Auto
        | AppleDspBackendRequest::ScalarRecursive
        | AppleDspBackendRequest::ScalarBlockLift => true,
        AppleDspBackendRequest::Accelerate => cfg!(all(feature = "accelerate", target_vendor = "apple")),
        AppleDspBackendRequest::AmxExperimental => cfg!(all(
            feature = "amx-experimental",
            target_arch = "aarch64",
            target_vendor = "apple",
            target_os = "macos"
        )),
    }
}

#[inline(always)]
fn selected_backend(inner: &AutoBiquadBackend) -> AppleDspBackendSelected {
    match inner.selected_choice() {
        AutoBackendChoice::ScalarRecursive => AppleDspBackendSelected::ScalarRecursive,
        AutoBackendChoice::ScalarBlockLift => AppleDspBackendSelected::ScalarBlockLift,
        AutoBackendChoice::Accelerate => AppleDspBackendSelected::Accelerate,
        AutoBackendChoice::AmxExperimental => AppleDspBackendSelected::AmxExperimental,
    }
}

#[inline(always)]
fn layout_to_ffi(layout: BatchLayout) -> AppleDspBatchLayout {
    match layout {
        BatchLayout::LaneMajor => AppleDspBatchLayout::LaneMajor,
        BatchLayout::SampleMajor => AppleDspBatchLayout::SampleMajor,
    }
}

#[no_mangle]
pub extern "C" fn apple_dsp_biquad_new(coeffs: AppleDspBiquadCoeffs) -> *mut BiquadDf2T {
    Box::into_raw(Box::new(BiquadDf2T::new(coeffs.into())))
}

#[no_mangle]
pub unsafe extern "C" fn apple_dsp_biquad_free(ptr: *mut BiquadDf2T) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn apple_dsp_biquad_reset(ptr: *mut BiquadDf2T) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        (*ptr).reset_state();
    }
}

#[no_mangle]
pub unsafe extern "C" fn apple_dsp_biquad_set_coeffs(
    ptr: *mut BiquadDf2T,
    coeffs: AppleDspBiquadCoeffs,
) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        (*ptr).set_coeffs(coeffs.into());
    }
}

#[no_mangle]
pub unsafe extern "C" fn apple_dsp_biquad_process_in_place(
    ptr: *mut BiquadDf2T,
    data: *mut f32,
    len: usize,
) {
    if ptr.is_null() || data.is_null() || len == 0 {
        return;
    }

    let slice = unsafe { core::slice::from_raw_parts_mut(data, len) };
    unsafe {
        (*ptr).process_block_in_place_inner(slice);
    }
}

#[no_mangle]
pub extern "C" fn apple_dsp_batch_biquad_new(
    requested: AppleDspBackendRequest,
    coeffs: AppleDspBiquadCoeffs,
    lanes: usize,
    block_len: usize,
) -> *mut AppleDspBatchBiquad {
    let Some(instance) = AppleDspBatchBiquad::new(requested, coeffs.into(), lanes, block_len) else {
        return core::ptr::null_mut();
    };
    Box::into_raw(Box::new(instance))
}

#[no_mangle]
pub unsafe extern "C" fn apple_dsp_batch_biquad_free(ptr: *mut AppleDspBatchBiquad) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        drop(Box::from_raw(ptr));
    }
}

#[no_mangle]
pub unsafe extern "C" fn apple_dsp_batch_biquad_reset(ptr: *mut AppleDspBatchBiquad) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        (*ptr).inner.reset_state();
    }
}

#[no_mangle]
pub unsafe extern "C" fn apple_dsp_batch_biquad_set_coeffs(
    ptr: *mut AppleDspBatchBiquad,
    coeffs: AppleDspBiquadCoeffs,
) -> bool {
    if ptr.is_null() {
        return false;
    }
    unsafe { (*ptr).rebuild(coeffs.into()) }
}

#[no_mangle]
pub unsafe extern "C" fn apple_dsp_batch_biquad_requested_backend(
    ptr: *const AppleDspBatchBiquad,
) -> AppleDspBackendRequest {
    if ptr.is_null() {
        return AppleDspBackendRequest::Auto;
    }
    unsafe { (*ptr).requested }
}

#[no_mangle]
pub unsafe extern "C" fn apple_dsp_batch_biquad_selected_backend(
    ptr: *const AppleDspBatchBiquad,
) -> AppleDspBackendSelected {
    if ptr.is_null() {
        return AppleDspBackendSelected::ScalarRecursive;
    }
    unsafe { selected_backend(&(*ptr).inner) }
}

#[no_mangle]
pub unsafe extern "C" fn apple_dsp_batch_biquad_preferred_layout(
    ptr: *const AppleDspBatchBiquad,
) -> AppleDspBatchLayout {
    if ptr.is_null() {
        return AppleDspBatchLayout::LaneMajor;
    }
    unsafe { layout_to_ffi((*ptr).inner.preferred_layout()) }
}

#[no_mangle]
pub unsafe extern "C" fn apple_dsp_batch_biquad_lanes(ptr: *const AppleDspBatchBiquad) -> usize {
    if ptr.is_null() {
        return 0;
    }
    unsafe { (*ptr).lanes }
}

#[no_mangle]
pub unsafe extern "C" fn apple_dsp_batch_biquad_block_len(ptr: *const AppleDspBatchBiquad) -> usize {
    if ptr.is_null() {
        return 0;
    }
    unsafe { (*ptr).block_len }
}

#[no_mangle]
pub unsafe extern "C" fn apple_dsp_batch_biquad_required_len(ptr: *const AppleDspBatchBiquad) -> usize {
    if ptr.is_null() {
        return 0;
    }
    unsafe { (*ptr).lanes.saturating_mul((*ptr).block_len) }
}

#[no_mangle]
pub unsafe extern "C" fn apple_dsp_batch_biquad_coeffs(
    ptr: *const AppleDspBatchBiquad,
) -> AppleDspBiquadCoeffs {
    if ptr.is_null() {
        return AppleDspBiquadCoeffs::default();
    }
    unsafe { (*ptr).coeffs.into() }
}

#[no_mangle]
pub extern "C" fn apple_dsp_backend_request_supported(
    request: AppleDspBackendRequest,
) -> bool {
    backend_request_supported(request)
}

#[no_mangle]
pub unsafe extern "C" fn apple_dsp_batch_biquad_process_lane_major_in_place(
    ptr: *mut AppleDspBatchBiquad,
    data: *mut f32,
    len: usize,
) -> bool {
    unsafe { process_batch(ptr, data, len, AppleDspBatchLayout::LaneMajor) }
}

#[no_mangle]
pub unsafe extern "C" fn apple_dsp_batch_biquad_process_sample_major_in_place(
    ptr: *mut AppleDspBatchBiquad,
    data: *mut f32,
    len: usize,
) -> bool {
    unsafe { process_batch(ptr, data, len, AppleDspBatchLayout::SampleMajor) }
}

#[no_mangle]
pub unsafe extern "C" fn apple_dsp_batch_biquad_process_in_place(
    ptr: *mut AppleDspBatchBiquad,
    data: *mut f32,
    len: usize,
    layout: AppleDspBatchLayout,
) -> bool {
    unsafe { process_batch(ptr, data, len, layout) }
}

#[inline]
unsafe fn process_batch(
    ptr: *mut AppleDspBatchBiquad,
    data: *mut f32,
    len: usize,
    layout: AppleDspBatchLayout,
) -> bool {
    if ptr.is_null() || data.is_null() {
        return false;
    }
    let expected = unsafe { (*ptr).lanes.checked_mul((*ptr).block_len) };
    let Some(expected) = expected else {
        return false;
    };
    if len != expected {
        return false;
    }
    let slice = unsafe { core::slice::from_raw_parts_mut(data, len) };
    match layout {
        AppleDspBatchLayout::LaneMajor => unsafe { (*ptr).inner.process_lane_major_in_place(slice) },
        AppleDspBatchLayout::SampleMajor => unsafe { (*ptr).inner.process_sample_major_in_place(slice) },
    }
    true
}


use std::collections::HashMap;
use crate::cascade_backend::AutoFusedCascadeChoice;
use crate::cascade_block_lift::{build_biquad_cascade_block_transform, BiquadCascadeBlockTransform};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ApplekoeBiquadCoeffs {
    pub b0: f32,
    pub b1: f32,
    pub b2: f32,
    pub a1: f32,
    pub a2: f32,
}

impl From<ApplekoeBiquadCoeffs> for BiquadCoeffs {
    #[inline(always)]
    fn from(value: ApplekoeBiquadCoeffs) -> Self {
        Self::new(value.b0, value.b1, value.b2, value.a1, value.a2)
    }
}

impl From<BiquadCoeffs> for ApplekoeBiquadCoeffs {
    #[inline(always)]
    fn from(value: BiquadCoeffs) -> Self {
        Self { b0: value.b0, b1: value.b1, b2: value.b2, a1: value.a1, a2: value.a2 }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApplekoeBackendRequest {
    Auto = 0,
    ScalarRecursive = 1,
    Accelerate = 2,
    AmxExperimental = 3,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApplekoeBackendSelected {
    ScalarRecursive = 1,
    Accelerate = 2,
    AmxExperimental = 3,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ApplekoeBatchLayout {
    LaneMajor = 0,
    SampleMajor = 1,
}

struct ApplekoeCascadeKernelCacheEntry {
    transform: BiquadCascadeBlockTransform,
    packed_augmented_kernel: Option<Vec<f32>>,
    gemm_input: Vec<f32>,
    gemm_output: Vec<f32>,
}

#[repr(C)]
pub struct ApplekoeCascade {
    requested: ApplekoeBackendRequest,
    selected: ApplekoeBackendSelected,
    coeffs: Vec<BiquadCoeffs>,
    lanes: usize,
    max_frames: usize,
    state_rows: Vec<f32>,
    sample_major_scratch: Vec<f32>,
    lane_major_scratch: Vec<f32>,
    cache: HashMap<usize, ApplekoeCascadeKernelCacheEntry>,
}

impl ApplekoeCascade {
    #[inline]
    fn new(
        requested: ApplekoeBackendRequest,
        coeffs: &[BiquadCoeffs],
        lanes: usize,
        max_frames: usize,
    ) -> Option<Self> {
        if coeffs.is_empty() || lanes == 0 || max_frames == 0 {
            return None;
        }
        if !applekoe_backend_request_supported(requested) {
            return None;
        }
        let selected = select_applekoe_backend(requested, coeffs.len(), lanes, max_frames)?;
        let state_dim = coeffs.len().checked_mul(2)?;
        let total = lanes.checked_mul(max_frames)?;
        Some(Self {
            requested,
            selected,
            coeffs: coeffs.to_vec(),
            lanes,
            max_frames,
            state_rows: vec![0.0; state_dim.checked_mul(lanes)?],
            sample_major_scratch: vec![0.0; total],
            lane_major_scratch: vec![0.0; total],
            cache: HashMap::new(),
        })
    }

    #[inline]
    fn reset_state(&mut self) {
        self.state_rows.fill(0.0);
    }

    #[inline]
    fn set_coeffs(&mut self, coeffs: &[BiquadCoeffs]) -> bool {
        if coeffs.len() != self.coeffs.len() {
            return false;
        }
        self.coeffs.clear();
        self.coeffs.extend_from_slice(coeffs);
        self.selected = match select_applekoe_backend(self.requested, self.coeffs.len(), self.lanes, self.max_frames) {
            Some(v) => v,
            None => return false,
        };
        self.reset_state();
        self.cache.clear();
        true
    }

}

#[inline(always)]
fn applekoe_backend_request_supported(request: ApplekoeBackendRequest) -> bool {
    match request {
        ApplekoeBackendRequest::Auto | ApplekoeBackendRequest::ScalarRecursive => true,
        ApplekoeBackendRequest::Accelerate => cfg!(all(feature = "accelerate", target_vendor = "apple")),
        ApplekoeBackendRequest::AmxExperimental => cfg!(all(
            feature = "amx-experimental",
            target_arch = "aarch64",
            target_vendor = "apple",
            target_os = "macos"
        )),
    }
}

#[inline]
fn select_applekoe_backend(
    request: ApplekoeBackendRequest,
    stages: usize,
    lanes: usize,
    max_frames: usize,
) -> Option<ApplekoeBackendSelected> {
    let selected = match request {
        ApplekoeBackendRequest::Auto => match crate::cascade_backend::AutoFusedCascadeBackend::choose(stages, lanes, max_frames) {
            AutoFusedCascadeChoice::ScalarRecursive => ApplekoeBackendSelected::ScalarRecursive,
            AutoFusedCascadeChoice::Accelerate => ApplekoeBackendSelected::Accelerate,
            AutoFusedCascadeChoice::AmxExperimental => ApplekoeBackendSelected::AmxExperimental,
        },
        ApplekoeBackendRequest::ScalarRecursive => ApplekoeBackendSelected::ScalarRecursive,
        ApplekoeBackendRequest::Accelerate => {
            if !applekoe_backend_request_supported(request) {
                return None;
            }
            ApplekoeBackendSelected::Accelerate
        }
        ApplekoeBackendRequest::AmxExperimental => {
            if !applekoe_backend_request_supported(request) {
                return None;
            }
            ApplekoeBackendSelected::AmxExperimental
        }
    };
    Some(selected)
}

#[inline(always)]
fn applekoe_preferred_layout(_selected: ApplekoeBackendSelected) -> ApplekoeBatchLayout {
    ApplekoeBatchLayout::SampleMajor
}

#[no_mangle]
pub extern "C" fn applekoe_cascade_new(
    requested: ApplekoeBackendRequest,
    coeffs: *const ApplekoeBiquadCoeffs,
    stages: usize,
    lanes: usize,
    max_frames: usize,
) -> *mut ApplekoeCascade {
    if coeffs.is_null() || stages == 0 {
        return core::ptr::null_mut();
    }
    let coeffs = unsafe { core::slice::from_raw_parts(coeffs, stages) };
    let coeffs_vec: Vec<BiquadCoeffs> = coeffs.iter().copied().map(Into::into).collect();
    let Some(handle) = ApplekoeCascade::new(requested, &coeffs_vec, lanes, max_frames) else {
        return core::ptr::null_mut();
    };
    Box::into_raw(Box::new(handle))
}

#[no_mangle]
pub unsafe extern "C" fn applekoe_cascade_free(handle: *mut ApplekoeCascade) {
    if handle.is_null() { return; }
    unsafe { drop(Box::from_raw(handle)); }
}

#[no_mangle]
pub unsafe extern "C" fn applekoe_cascade_reset(handle: *mut ApplekoeCascade) {
    if handle.is_null() { return; }
    unsafe { (*handle).reset_state(); }
}

#[no_mangle]
pub unsafe extern "C" fn applekoe_cascade_set_coeffs(
    handle: *mut ApplekoeCascade,
    coeffs: *const ApplekoeBiquadCoeffs,
    stages: usize,
) -> bool {
    if handle.is_null() || coeffs.is_null() || stages == 0 { return false; }
    let coeffs = unsafe { core::slice::from_raw_parts(coeffs, stages) };
    let coeffs_vec: Vec<BiquadCoeffs> = coeffs.iter().copied().map(Into::into).collect();
    unsafe { (*handle).set_coeffs(&coeffs_vec) }
}

#[no_mangle]
pub unsafe extern "C" fn applekoe_cascade_selected_backend(
    handle: *const ApplekoeCascade,
) -> ApplekoeBackendSelected {
    if handle.is_null() { return ApplekoeBackendSelected::ScalarRecursive; }
    unsafe { (*handle).selected }
}

#[no_mangle]
pub unsafe extern "C" fn applekoe_cascade_preferred_layout(
    handle: *const ApplekoeCascade,
) -> ApplekoeBatchLayout {
    if handle.is_null() { return ApplekoeBatchLayout::SampleMajor; }
    unsafe { applekoe_preferred_layout((*handle).selected) }
}

#[no_mangle]
pub unsafe extern "C" fn applekoe_cascade_lanes(handle: *const ApplekoeCascade) -> usize {
    if handle.is_null() { return 0; }
    unsafe { (*handle).lanes }
}

#[no_mangle]
pub unsafe extern "C" fn applekoe_cascade_max_frames(handle: *const ApplekoeCascade) -> usize {
    if handle.is_null() { return 0; }
    unsafe { (*handle).max_frames }
}

#[no_mangle]
pub unsafe extern "C" fn applekoe_cascade_stage_count(handle: *const ApplekoeCascade) -> usize {
    if handle.is_null() { return 0; }
    unsafe { (*handle).coeffs.len() }
}

#[no_mangle]
pub unsafe extern "C" fn applekoe_cascade_process_sample_major_in_place(
    handle: *mut ApplekoeCascade,
    data: *mut f32,
    frames: usize,
) {
    if handle.is_null() || data.is_null() || frames == 0 { return; }
    let handle = unsafe { &mut *handle };
    if frames > handle.max_frames { return; }
    let total = match frames.checked_mul(handle.lanes) {
        Some(v) => v,
        None => return,
    };
    let data = unsafe { core::slice::from_raw_parts_mut(data, total) };
    let selected = handle.selected;
    let lanes = handle.lanes;
    let coeffs = &handle.coeffs;
    let state_rows = &mut handle.state_rows;
    let cache = &mut handle.cache;
    process_applekoe_sample_major_parts(selected, coeffs, lanes, state_rows, cache, data, frames);
}

#[no_mangle]
pub unsafe extern "C" fn applekoe_cascade_process_lane_major_in_place(
    handle: *mut ApplekoeCascade,
    data: *mut f32,
    frames: usize,
) {
    if handle.is_null() || data.is_null() || frames == 0 { return; }
    let handle = unsafe { &mut *handle };
    if frames > handle.max_frames { return; }
    let total = match frames.checked_mul(handle.lanes) {
        Some(v) => v,
        None => return,
    };
    let data = unsafe { core::slice::from_raw_parts_mut(data, total) };
    let ApplekoeCascade {
        selected,
        coeffs,
        lanes,
        state_rows,
        sample_major_scratch,
        lane_major_scratch,
        cache,
        ..
    } = handle;
    crate::layout::pack_lane_major_to_sample_major(data, &mut sample_major_scratch[..total], *lanes, frames);
    process_applekoe_sample_major_parts(
        *selected,
        coeffs,
        *lanes,
        state_rows,
        cache,
        &mut sample_major_scratch[..total],
        frames,
    );
    crate::layout::unpack_sample_major_to_lane_major(
        &sample_major_scratch[..total],
        &mut lane_major_scratch[..total],
        *lanes,
        frames,
    );
    data.copy_from_slice(&lane_major_scratch[..total]);
}

#[inline]
fn process_applekoe_sample_major_parts(
    selected: ApplekoeBackendSelected,
    coeffs: &[BiquadCoeffs],
    lanes: usize,
    state_rows: &mut [f32],
    cache: &mut HashMap<usize, ApplekoeCascadeKernelCacheEntry>,
    data: &mut [f32],
    frames: usize,
) {
    match selected {
        ApplekoeBackendSelected::ScalarRecursive => {
            scalar_recursive_cascade_sample_major_in_place(coeffs, lanes, frames, state_rows, data);
        }
        ApplekoeBackendSelected::Accelerate => {
            let entry = get_or_build_applekoe_cache_entry(cache, coeffs, ApplekoeBackendSelected::Accelerate, lanes, frames);
            fused_cascade_sample_major_accelerate(
                &entry.transform,
                lanes,
                state_rows,
                &mut entry.gemm_input,
                &mut entry.gemm_output,
                data,
            );
        }
        ApplekoeBackendSelected::AmxExperimental => {
            let entry = get_or_build_applekoe_cache_entry(cache, coeffs, ApplekoeBackendSelected::AmxExperimental, lanes, frames);
            let packed = entry.packed_augmented_kernel.as_ref().expect("missing packed augmented kernel");
            fused_cascade_sample_major_amx(
                &entry.transform,
                lanes,
                packed,
                state_rows,
                &mut entry.gemm_input,
                &mut entry.gemm_output,
                data,
            );
        }
    }
}

#[inline]
fn get_or_build_applekoe_cache_entry<'a>(
    cache: &'a mut HashMap<usize, ApplekoeCascadeKernelCacheEntry>,
    coeffs: &[BiquadCoeffs],
    selected: ApplekoeBackendSelected,
    lanes: usize,
    frames: usize,
) -> &'a mut ApplekoeCascadeKernelCacheEntry {
    cache.entry(frames).or_insert_with(|| {
        let transform = build_biquad_cascade_block_transform(coeffs, frames);
        let rows = frames + transform.state_dim;
        let packed = match selected {
            ApplekoeBackendSelected::AmxExperimental => Some(pack_row_major_a_for_matfp(&transform.augmented_kernel, rows, rows)),
            _ => None,
        };
        ApplekoeCascadeKernelCacheEntry {
            transform,
            packed_augmented_kernel: packed,
            gemm_input: vec![0.0; rows * lanes],
            gemm_output: vec![0.0; rows * lanes],
        }
    })
}

#[inline]
fn scalar_recursive_cascade_sample_major_in_place(
    coeffs: &[BiquadCoeffs],
    lanes: usize,
    frames: usize,
    state_rows: &mut [f32],
    data: &mut [f32],
) {
    assert_eq!(state_rows.len(), coeffs.len() * 2 * lanes);
    assert_eq!(data.len(), frames * lanes);
    for frame in 0..frames {
        let frame_base = frame * lanes;
        for lane in 0..lanes {
            let mut x = data[frame_base + lane];
            for (stage_idx, coeff) in coeffs.iter().enumerate() {
                let z1_idx = (stage_idx * 2) * lanes + lane;
                let z2_idx = (stage_idx * 2 + 1) * lanes + lane;
                let z1 = state_rows[z1_idx];
                let z2 = state_rows[z2_idx];
                let y = coeff.b0.mul_add(x, z1);
                let next_z1 = coeff.b1.mul_add(x, z2 - coeff.a1 * y);
                let next_z2 = coeff.b2.mul_add(x, -coeff.a2 * y);
                state_rows[z1_idx] = next_z1;
                state_rows[z2_idx] = next_z2;
                x = y;
            }
            data[frame_base + lane] = x;
        }
    }
}

#[inline]
fn fused_cascade_sample_major_accelerate(
    transform: &BiquadCascadeBlockTransform,
    lanes: usize,
    state_rows: &mut [f32],
    gemm_input: &mut [f32],
    gemm_output: &mut [f32],
    data: &mut [f32],
) {
    let frames = transform.block_len;
    let rows = frames + transform.state_dim;
    let needed = rows * lanes;
    assert_eq!(data.len(), frames * lanes);
    assert_eq!(gemm_input.len(), needed);
    assert_eq!(gemm_output.len(), needed);
    assert_eq!(state_rows.len(), transform.state_dim * lanes);
    gemm_input[..frames * lanes].copy_from_slice(data);
    for row in 0..transform.state_dim {
        let dst = &mut gemm_input[(frames + row) * lanes..(frames + row + 1) * lanes];
        dst.copy_from_slice(&state_rows[row * lanes..(row + 1) * lanes]);
    }
    gemm_row_major_applekoe(&transform.augmented_kernel, gemm_input, gemm_output, rows, lanes, rows);
    data.copy_from_slice(&gemm_output[..frames * lanes]);
    for row in 0..transform.state_dim {
        state_rows[row * lanes..(row + 1) * lanes]
            .copy_from_slice(&gemm_output[(frames + row) * lanes..(frames + row + 1) * lanes]);
    }
}

#[inline]
fn fused_cascade_sample_major_amx(
    transform: &BiquadCascadeBlockTransform,
    lanes: usize,
    packed_augmented_kernel: &[f32],
    state_rows: &mut [f32],
    gemm_input: &mut [f32],
    gemm_output: &mut [f32],
    data: &mut [f32],
) {
    let frames = transform.block_len;
    let rows = frames + transform.state_dim;
    let needed = rows * lanes;
    assert_eq!(data.len(), frames * lanes);
    assert_eq!(gemm_input.len(), needed);
    assert_eq!(gemm_output.len(), needed);
    assert_eq!(state_rows.len(), transform.state_dim * lanes);
    gemm_input[..frames * lanes].copy_from_slice(data);
    for row in 0..transform.state_dim {
        let dst = &mut gemm_input[(frames + row) * lanes..(frames + row + 1) * lanes];
        dst.copy_from_slice(&state_rows[row * lanes..(row + 1) * lanes]);
    }
    unsafe {
        applekoe_amx_matmul_prepacked_a_external(
            packed_augmented_kernel.as_ptr(),
            gemm_input.as_ptr(),
            gemm_output.as_mut_ptr(),
            rows,
            lanes,
            rows,
            lanes,
            lanes,
        );
    }
    data.copy_from_slice(&gemm_output[..frames * lanes]);
    for row in 0..transform.state_dim {
        state_rows[row * lanes..(row + 1) * lanes]
            .copy_from_slice(&gemm_output[(frames + row) * lanes..(frames + row + 1) * lanes]);
    }
}

#[inline]
fn gemm_row_major_applekoe(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), k * n);
    assert_eq!(c.len(), m * n);
    #[cfg(all(feature = "accelerate", target_vendor = "apple"))]
    {
        accelerate_sgemm_row_major_applekoe(a, b, c, m, n, k);
    }
    #[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
    {
        fallback_sgemm_row_major_applekoe(a, b, c, m, n, k);
    }
}

#[inline]
fn fallback_sgemm_row_major_applekoe(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    c.fill(0.0);
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            let b_row = &b[p * n..(p + 1) * n];
            let c_row = &mut c[i * n..(i + 1) * n];
            for j in 0..n {
                c_row[j] = av.mul_add(b_row[j], c_row[j]);
            }
        }
    }
}

#[cfg(all(feature = "accelerate", target_vendor = "apple"))]
#[inline]
fn accelerate_sgemm_row_major_applekoe(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    #[allow(non_camel_case_types)]
    type c_int = i32;

    unsafe extern "C" {
        fn cblas_sgemm(
            order: c_int,
            trans_a: c_int,
            trans_b: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: f32,
            a: *const f32,
            lda: c_int,
            b: *const f32,
            ldb: c_int,
            beta: f32,
            c: *mut f32,
            ldc: c_int,
        );
    }
    const CBLAS_ROW_MAJOR: c_int = 101;
    const CBLAS_NO_TRANS: c_int = 111;
    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            m as c_int,
            n as c_int,
            k as c_int,
            1.0,
            a.as_ptr(),
            k as c_int,
            b.as_ptr(),
            n as c_int,
            0.0,
            c.as_mut_ptr(),
            n as c_int,
        );
    }
}

#[inline]
fn pack_row_major_a_for_matfp(a: &[f32], m: usize, k: usize) -> Vec<f32> {
    assert_eq!(a.len(), m.checked_mul(k).expect("m * k overflow"));
    let m_tiles = m.div_ceil(16);
    let mut out = vec![0.0_f32; m_tiles.checked_mul(k).and_then(|v| v.checked_mul(16)).expect("packed size overflow")];
    for mt in 0..m_tiles {
        for kk in 0..k {
            let dst_base = (mt * k + kk) * 16;
            for i in 0..16 {
                let row = mt * 16 + i;
                if row < m {
                    out[dst_base + i] = a[row * k + kk];
                }
            }
        }
    }
    out
}

#[cfg(all(feature = "amx-experimental", target_arch = "aarch64", target_vendor = "apple", target_os = "macos"))]
unsafe fn applekoe_amx_matmul_prepacked_a_external(
    a_packed: *const f32,
    b_row_major: *const f32,
    c_row_major: *mut f32,
    m: usize,
    n: usize,
    k: usize,
    b_row_stride: usize,
    c_row_stride: usize,
) {
    unsafe extern "C" {
        fn applekoe_amx_f32_gemm_prepacked_a(
            a_packed: *const f32,
            b_row_major: *const f32,
            c_row_major: *mut f32,
            m: usize,
            n: usize,
            k: usize,
            b_row_stride: usize,
            c_row_stride: usize,
        );
    }
    unsafe {
        applekoe_amx_f32_gemm_prepacked_a(a_packed, b_row_major, c_row_major, m, n, k, b_row_stride, c_row_stride);
    }
}

#[cfg(not(all(feature = "amx-experimental", target_arch = "aarch64", target_vendor = "apple", target_os = "macos")))]
unsafe fn applekoe_amx_matmul_prepacked_a_external(
    _a_packed: *const f32,
    _b_row_major: *const f32,
    _c_row_major: *mut f32,
    _m: usize,
    _n: usize,
    _k: usize,
    _b_row_stride: usize,
    _c_row_stride: usize,
) {
    panic!("AMX backend requires feature \"amx-experimental\" on aarch64-apple-macos with the compiled AMX shim");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_unsupported_backends_report_false() {
        let accelerate = backend_request_supported(AppleDspBackendRequest::Accelerate);
        let amx = backend_request_supported(AppleDspBackendRequest::AmxExperimental);
        #[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
        assert!(!accelerate);
        #[cfg(not(all(
            feature = "amx-experimental",
            target_arch = "aarch64",
            target_vendor = "apple",
            target_os = "macos"
        )))]
        assert!(!amx);
    }

    #[test]
    fn batch_instance_rebuild_preserves_request() {
        let coeffs = BiquadCoeffs::new(0.5, 0.1, 0.2, -0.3, 0.05);
        let mut inst = AppleDspBatchBiquad::new(AppleDspBackendRequest::Auto, coeffs, 8, 64).unwrap();
        assert_eq!(inst.requested, AppleDspBackendRequest::Auto);
        assert!(inst.rebuild(BiquadCoeffs::new(1.0, 0.0, 0.0, 0.0, 0.0)));
        assert_eq!(inst.requested, AppleDspBackendRequest::Auto);
    }

    #[test]
    fn batch_process_len_mismatch_is_rejected() {
        let coeffs = AppleDspBiquadCoeffs {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
        };
        let ptr = apple_dsp_batch_biquad_new(AppleDspBackendRequest::ScalarRecursive, coeffs, 2, 8);
        assert!(!ptr.is_null());
        let mut data = [0.0_f32; 15];
        let ok = unsafe {
            apple_dsp_batch_biquad_process_lane_major_in_place(ptr, data.as_mut_ptr(), data.len())
        };
        assert!(!ok);
        unsafe { apple_dsp_batch_biquad_free(ptr) };
    }

    #[test]
    fn sample_major_layout_is_reported_for_auto_when_large_enough() {
        let inst = AppleDspBatchBiquad::new(
            AppleDspBackendRequest::Auto,
            BiquadCoeffs::new(1.0, 0.0, 0.0, 0.0, 0.0),
            32,
            64,
        )
        .unwrap();
        let layout = layout_to_ffi(inst.inner.preferred_layout());
        let selected = selected_backend(&inst.inner);
        match selected {
            AppleDspBackendSelected::Accelerate | AppleDspBackendSelected::AmxExperimental => {
                assert_eq!(layout, AppleDspBatchLayout::SampleMajor)
            }
            _ => {}
        }
    }
}
