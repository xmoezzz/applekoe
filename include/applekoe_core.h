#ifndef APPLEKOE_CORE_H
#define APPLEKOE_CORE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum ApplekoeBackendRequest {
    APPLEKOE_BACKEND_AUTO = 0,
    APPLEKOE_BACKEND_SCALAR_RECURSIVE = 1,
    APPLEKOE_BACKEND_ACCELERATE = 2,
    APPLEKOE_BACKEND_AMX_EXPERIMENTAL = 3,
} ApplekoeBackendRequest;

typedef enum ApplekoeBackendSelected {
    APPLEKOE_SELECTED_UNKNOWN = 0,
    APPLEKOE_SELECTED_SCALAR_RECURSIVE = 1,
    APPLEKOE_SELECTED_ACCELERATE = 2,
    APPLEKOE_SELECTED_AMX_EXPERIMENTAL = 3,
} ApplekoeBackendSelected;

typedef enum ApplekoeLayout {
    APPLEKOE_LAYOUT_LANE_MAJOR = 0,
    APPLEKOE_LAYOUT_SAMPLE_MAJOR = 1,
} ApplekoeLayout;

typedef struct ApplekoeCascadeHandle ApplekoeCascadeHandle;

// Coefficients are packed per stage as: [b0, b1, b2, a1, a2] repeated stage_count times.
ApplekoeCascadeHandle *applekoe_cascade_new(
    uint32_t lanes,
    uint32_t max_frames,
    uint32_t stage_count,
    const float *coeffs,
    ApplekoeBackendRequest requested_backend);

void applekoe_cascade_free(ApplekoeCascadeHandle *handle);
void applekoe_cascade_reset(ApplekoeCascadeHandle *handle);
bool applekoe_cascade_set_coeffs(
    ApplekoeCascadeHandle *handle,
    uint32_t stage_count,
    const float *coeffs);

ApplekoeBackendSelected applekoe_cascade_selected_backend(const ApplekoeCascadeHandle *handle);
ApplekoeLayout applekoe_cascade_preferred_layout(const ApplekoeCascadeHandle *handle);
uint32_t applekoe_cascade_lanes(const ApplekoeCascadeHandle *handle);
uint32_t applekoe_cascade_max_frames(const ApplekoeCascadeHandle *handle);
uint32_t applekoe_cascade_stage_count(const ApplekoeCascadeHandle *handle);

// Process in place. frames must satisfy 0 < frames <= max_frames.
// sample-major means buffer layout [frame][lane].
bool applekoe_cascade_process_sample_major_in_place(
    ApplekoeCascadeHandle *handle,
    float *buffer,
    uint32_t frames);

// lane-major means buffer layout [lane][frame].
bool applekoe_cascade_process_lane_major_in_place(
    ApplekoeCascadeHandle *handle,
    float *buffer,
    uint32_t frames);

#ifdef __cplusplus
}
#endif

#endif
