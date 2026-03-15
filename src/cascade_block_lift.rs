use crate::biquad::BiquadCoeffs;
use crate::biquad_block_lift::{build_biquad_block_transform, BiquadBlockTransform};

#[derive(Clone, Debug)]
pub struct BiquadCascadeBlockTransform {
    pub block_len: usize,
    pub stages: usize,
    pub state_dim: usize,
    pub out_kernel: Vec<f32>,            // B x B
    pub out_from_state: Vec<f32>,        // B x S
    pub next_state_from_input: Vec<f32>, // S x B
    pub next_state_from_state: Vec<f32>, // S x S
    pub augmented_kernel: Vec<f32>,      // (B+S) x (B+S)
}

#[inline]
pub fn build_biquad_cascade_block_transform(
    coeffs: &[BiquadCoeffs],
    block_len: usize,
) -> BiquadCascadeBlockTransform {
    assert!(block_len > 0);
    let stages = coeffs.len();
    let state_dim = stages.checked_mul(2).expect("stages * 2 overflow");

    let mut k_total = identity(block_len);
    let mut g_total = Vec::<f32>::new();
    let mut h_total = Vec::<f32>::new();
    let mut a_total = Vec::<f32>::new();
    let mut cur_state_dim = 0usize;

    for &coeff in coeffs {
        let stage = build_biquad_block_transform(coeff, block_len);
        let k_stage = stage.out_kernel.clone();
        let g_stage = flatten_stage_out_from_state(&stage, block_len); // B x 2
        let h_stage = flatten_stage_next_state_from_input(&stage, block_len); // 2 x B
        let a_stage = flatten_stage_next_state_from_state(&stage); // 2 x 2

        let k_new = matmul_row_major(&k_stage, &k_total, block_len, block_len, block_len);
        let g_left = if cur_state_dim > 0 {
            matmul_row_major(&k_stage, &g_total, block_len, cur_state_dim, block_len)
        } else {
            Vec::new()
        };
        let g_new = hcat(&g_left, cur_state_dim, &g_stage, 2, block_len);

        let h_bottom = matmul_row_major(&h_stage, &k_total, 2, block_len, block_len);
        let h_new = vcat(&h_total, cur_state_dim, &h_bottom, 2, block_len);

        let lower_left = if cur_state_dim > 0 {
            matmul_row_major(&h_stage, &g_total, 2, cur_state_dim, block_len)
        } else {
            Vec::new()
        };
        let a_new = block_diag_with_lower_left(
            &a_total,
            cur_state_dim,
            &lower_left,
            &a_stage,
        );

        k_total = k_new;
        g_total = g_new;
        h_total = h_new;
        a_total = a_new;
        cur_state_dim += 2;
    }

    let augmented_kernel = build_augmented_kernel(
        block_len,
        state_dim,
        &k_total,
        &g_total,
        &h_total,
        &a_total,
    );

    BiquadCascadeBlockTransform {
        block_len,
        stages,
        state_dim,
        out_kernel: k_total,
        out_from_state: g_total,
        next_state_from_input: h_total,
        next_state_from_state: a_total,
        augmented_kernel,
    }
}

#[inline]
fn flatten_stage_out_from_state(stage: &BiquadBlockTransform, block_len: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; block_len * 2];
    for row in 0..block_len {
        out[row * 2] = stage.out_from_state[row][0];
        out[row * 2 + 1] = stage.out_from_state[row][1];
    }
    out
}

#[inline]
fn flatten_stage_next_state_from_input(stage: &BiquadBlockTransform, block_len: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; 2 * block_len];
    for col in 0..block_len {
        out[col] = stage.next_state_from_input[col][0];
        out[block_len + col] = stage.next_state_from_input[col][1];
    }
    out
}

#[inline]
fn flatten_stage_next_state_from_state(stage: &BiquadBlockTransform) -> Vec<f32> {
    let a = stage.next_state_from_state;
    vec![a[0][0], a[0][1], a[1][0], a[1][1]]
}

#[inline]
fn identity(n: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; n * n];
    for i in 0..n {
        out[i * n + i] = 1.0;
    }
    out
}

#[inline]
fn matmul_row_major(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    assert_eq!(a.len(), m.checked_mul(k).expect("m * k overflow"));
    assert_eq!(b.len(), k.checked_mul(n).expect("k * n overflow"));
    let mut out = vec![0.0_f32; m.checked_mul(n).expect("m * n overflow")];
    for i in 0..m {
        for p in 0..k {
            let av = a[i * k + p];
            let b_row = &b[p * n..(p + 1) * n];
            let out_row = &mut out[i * n..(i + 1) * n];
            for j in 0..n {
                out_row[j] = av.mul_add(b_row[j], out_row[j]);
            }
        }
    }
    out
}

#[inline]
fn hcat(left: &[f32], left_cols: usize, right: &[f32], right_cols: usize, rows: usize) -> Vec<f32> {
    assert_eq!(left.len(), rows.checked_mul(left_cols).expect("rows * left_cols overflow"));
    assert_eq!(right.len(), rows.checked_mul(right_cols).expect("rows * right_cols overflow"));
    let total_cols = left_cols.checked_add(right_cols).expect("left_cols + right_cols overflow");
    let mut out = vec![0.0_f32; rows.checked_mul(total_cols).expect("rows * total_cols overflow")];
    for row in 0..rows {
        if left_cols > 0 {
            out[row * total_cols..row * total_cols + left_cols]
                .copy_from_slice(&left[row * left_cols..(row + 1) * left_cols]);
        }
        if right_cols > 0 {
            out[row * total_cols + left_cols..(row + 1) * total_cols]
                .copy_from_slice(&right[row * right_cols..(row + 1) * right_cols]);
        }
    }
    out
}

#[inline]
fn vcat(top: &[f32], top_rows: usize, bottom: &[f32], bottom_rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(top.len(), top_rows.checked_mul(cols).expect("top_rows * cols overflow"));
    assert_eq!(bottom.len(), bottom_rows.checked_mul(cols).expect("bottom_rows * cols overflow"));
    let total_rows = top_rows.checked_add(bottom_rows).expect("top_rows + bottom_rows overflow");
    let mut out = vec![0.0_f32; total_rows.checked_mul(cols).expect("total_rows * cols overflow")];
    if !top.is_empty() {
        out[..top.len()].copy_from_slice(top);
    }
    if !bottom.is_empty() {
        out[top.len()..].copy_from_slice(bottom);
    }
    out
}

#[inline]
fn block_diag_with_lower_left(
    top_left: &[f32],
    top_dim: usize,
    lower_left: &[f32],
    bottom_right: &[f32],
) -> Vec<f32> {
    assert_eq!(top_left.len(), top_dim.checked_mul(top_dim).expect("top_dim^2 overflow"));
    assert_eq!(lower_left.len(), 2 * top_dim);
    assert_eq!(bottom_right.len(), 4);
    let dim = top_dim + 2;
    let mut out = vec![0.0_f32; dim * dim];
    for row in 0..top_dim {
        let dst = &mut out[row * dim..row * dim + top_dim];
        let src = &top_left[row * top_dim..(row + 1) * top_dim];
        dst.copy_from_slice(src);
    }
    if top_dim > 0 {
        out[top_dim * dim..top_dim * dim + top_dim].copy_from_slice(&lower_left[..top_dim]);
        out[(top_dim + 1) * dim..(top_dim + 1) * dim + top_dim].copy_from_slice(&lower_left[top_dim..]);
    }
    out[top_dim * dim + top_dim] = bottom_right[0];
    out[top_dim * dim + top_dim + 1] = bottom_right[1];
    out[(top_dim + 1) * dim + top_dim] = bottom_right[2];
    out[(top_dim + 1) * dim + top_dim + 1] = bottom_right[3];
    out
}

#[inline]
fn build_augmented_kernel(
    block_len: usize,
    state_dim: usize,
    out_kernel: &[f32],
    out_from_state: &[f32],
    next_state_from_input: &[f32],
    next_state_from_state: &[f32],
) -> Vec<f32> {
    let rows = block_len.checked_add(state_dim).expect("block_len + state_dim overflow");
    let mut out = vec![0.0_f32; rows.checked_mul(rows).expect("rows^2 overflow")];
    for row in 0..block_len {
        out[row * rows..row * rows + block_len]
            .copy_from_slice(&out_kernel[row * block_len..(row + 1) * block_len]);
        if state_dim > 0 {
            out[row * rows + block_len..(row + 1) * rows]
                .copy_from_slice(&out_from_state[row * state_dim..(row + 1) * state_dim]);
        }
    }
    for row in 0..state_dim {
        out[(block_len + row) * rows..(block_len + row) * rows + block_len]
            .copy_from_slice(&next_state_from_input[row * block_len..(row + 1) * block_len]);
        out[(block_len + row) * rows + block_len..(block_len + row + 1) * rows]
            .copy_from_slice(&next_state_from_state[row * state_dim..(row + 1) * state_dim]);
    }
    out
}
