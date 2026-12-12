//! Zero-dependency WebAssembly inference runtime for TalPolicyNet.
//!
//! Architecture:
//!   - Input:  (19, 8, 8) canonical side-to-move float32 planes
//!   - Stem:   Conv2d(19 -> 64, 3x3, pad=1, folded BN) + ReLU
//!   - Trunk:  6 x ResBlock(64), Squeeze-and-Excitation (64 -> 16 -> 128) on blocks 1, 3, 5
//!   - Policy: Bilinear square-to-square attention head (head_dim=48) -> (4096,) logits

use std::alloc::{alloc as std_alloc, Layout};

const IN_PLANES: usize = 19;
const CH: usize = 64;
const NUM_BLOCKS: usize = 6;
const SE_HIDDEN: usize = 16;
const HEAD_DIM: usize = 48;
const SPATIAL: usize = 64;

const STEM_W_LEN: usize = CH * IN_PLANES * 9;
const BLK_C_W_LEN: usize = CH * CH * 9;
const SE1_W_LEN: usize = SE_HIDDEN * CH;
const SE2_W_LEN: usize = (CH * 2) * SE_HIDDEN;
const PROJ_W_LEN: usize = HEAD_DIM * CH;

pub const EXPECTED_WEIGHTS: usize =
    STEM_W_LEN + CH
    + NUM_BLOCKS * (2 * (BLK_C_W_LEN + CH))
    + 3 * (SE1_W_LEN + SE_HIDDEN + SE2_W_LEN + CH * 2)
    + PROJ_W_LEN + PROJ_W_LEN + CH + 1 + CH + 1 + 4096;

static mut WEIGHTS: Vec<f32> = Vec::new();
static mut INPUT_BUF: [f32; IN_PLANES * SPATIAL] = [0.0; IN_PLANES * SPATIAL];
static mut OUTPUT_BUF: [f32; 4096] = [0.0; 4096];

// Static scratch buffers so infer() performs zero heap allocations
static mut BUF_H: [f32; CH * SPATIAL] = [0.0; CH * SPATIAL];
static mut BUF_Y1: [f32; CH * SPATIAL] = [0.0; CH * SPATIAL];
static mut BUF_Y2: [f32; CH * SPATIAL] = [0.0; CH * SPATIAL];
static mut BUF_COL: [f32; CH * 9 * SPATIAL] = [0.0; CH * 9 * SPATIAL];
static mut BUF_Q: [f32; SPATIAL * HEAD_DIM] = [0.0; SPATIAL * HEAD_DIM];
static mut BUF_K: [f32; SPATIAL * HEAD_DIM] = [0.0; SPATIAL * HEAD_DIM];

#[inline(always)]
fn relu(x: f32) -> f32 {
    if x > 0.0 { x } else { 0.0 }
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    let xc = x.clamp(-30.0, 30.0);
    1.0 / (1.0 + (-xc).exp())
}

/// Padded 3x3 convolution via im2col + tight inner-loop GEMM on 8x8 spatial maps.
fn conv3x3(
    x: &[f32],
    c_in: usize,
    w: &[f32],
    b: &[f32],
    c_out: usize,
    out: &mut [f32],
    col: &mut [f32],
    apply_relu: bool,
) {
    // 1. Build im2col matrix of shape (c_in * 9, 64)
    let mut row_idx = 0usize;
    for ic in 0..c_in {
        let base = ic * 64;
        for ky in 0..3isize {
            for kx in 0..3isize {
                let col_row = &mut col[row_idx * 64..(row_idx + 1) * 64];
                for y in 0..8isize {
                    let iy = y + ky - 1;
                    let dst_y = (y as usize) * 8;
                    if iy < 0 || iy >= 8 {
                        for x_pos in 0..8 {
                            col_row[dst_y + x_pos] = 0.0;
                        }
                    } else {
                        let src_y = base + (iy as usize) * 8;
                        for x_pos in 0..8isize {
                            let ix = x_pos + kx - 1;
                            col_row[dst_y + (x_pos as usize)] = if ix < 0 || ix >= 8 {
                                0.0
                            } else {
                                x[src_y + (ix as usize)]
                            };
                        }
                    }
                }
                row_idx += 1;
            }
        }
    }

    // 2. GEMM: out[oc, 0..64] = bias[oc] + sum_k w[oc, k] * col[k, 0..64]
    let k_dim = c_in * 9;
    for oc in 0..c_out {
        let out_row = &mut out[oc * 64..(oc + 1) * 64];
        let bias = b[oc];
        for s in 0..64 {
            out_row[s] = bias;
        }
        let w_row = &w[oc * k_dim..(oc + 1) * k_dim];
        for k in 0..k_dim {
            let wk = w_row[k];
            if wk == 0.0 {
                continue;
            }
            let c_row = &col[k * 64..(k + 1) * 64];
            for s in 0..64 {
                out_row[s] += wk * c_row[s];
            }
        }
        if apply_relu {
            for s in 0..64 {
                out_row[s] = relu(out_row[s]);
            }
        }
    }
}

#[no_mangle]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    let layout = Layout::from_size_align(len.max(1), 8).unwrap();
    unsafe { std_alloc(layout) }
}

#[no_mangle]
pub extern "C" fn expected_weights_len() -> usize {
    EXPECTED_WEIGHTS
}

#[no_mangle]
pub extern "C" fn init_weights(ptr: *const f32, num_floats: usize) -> i32 {
    if num_floats != EXPECTED_WEIGHTS || ptr.is_null() {
        return -1;
    }
    unsafe {
        let slice = std::slice::from_raw_parts(ptr, num_floats);
        WEIGHTS.clear();
        WEIGHTS.extend_from_slice(slice);
    }
    0
}

#[no_mangle]
pub extern "C" fn get_input_ptr() -> *mut f32 {
    unsafe { std::ptr::addr_of_mut!(INPUT_BUF) as *mut f32 }
}

#[no_mangle]
pub extern "C" fn get_output_ptr() -> *const f32 {
    unsafe { std::ptr::addr_of!(OUTPUT_BUF) as *const f32 }
}

#[no_mangle]
pub extern "C" fn infer() -> i32 {
    unsafe {
        if WEIGHTS.len() != EXPECTED_WEIGHTS {
            return -1;
        }
        let w = WEIGHTS.as_slice();
        let mut off = 0usize;

        macro_rules! take {
            ($n:expr) => {{
                let s = &w[off..off + $n];
                off += $n;
                s
            }};
        }

        let input = &*std::ptr::addr_of!(INPUT_BUF);
        let h = &mut *std::ptr::addr_of_mut!(BUF_H);
        let y1 = &mut *std::ptr::addr_of_mut!(BUF_Y1);
        let y2 = &mut *std::ptr::addr_of_mut!(BUF_Y2);
        let col = &mut *std::ptr::addr_of_mut!(BUF_COL);

        // Stem
        let stem_w = take!(STEM_W_LEN);
        let stem_b = take!(CH);
        conv3x3(input, IN_PLANES, stem_w, stem_b, CH, h, col, true);

        // 6 Residual blocks (SE on blocks 1, 3, 5)
        for blk in 0..NUM_BLOCKS {
            let c1_w = take!(BLK_C_W_LEN);
            let c1_b = take!(CH);
            let c2_w = take!(BLK_C_W_LEN);
            let c2_b = take!(CH);

            conv3x3(h, CH, c1_w, c1_b, CH, y1, col, true);
            conv3x3(y1, CH, c2_w, c2_b, CH, y2, col, false);

            if blk % 2 == 1 {
                let se1_w = take!(SE1_W_LEN);
                let se1_b = take!(SE_HIDDEN);
                let se2_w = take!(SE2_W_LEN);
                let se2_b = take!(CH * 2);

                let mut pooled = [0.0f32; CH];
                for c in 0..CH {
                    let row = &y2[c * 64..(c + 1) * 64];
                    let mut sum = 0.0f32;
                    for s in 0..64 {
                        sum += row[s];
                    }
                    pooled[c] = sum * (1.0 / 64.0);
                }

                let mut hid = [0.0f32; SE_HIDDEN];
                for j in 0..SE_HIDDEN {
                    let mut acc = se1_b[j];
                    let r = &se1_w[j * CH..(j + 1) * CH];
                    for c in 0..CH {
                        acc += r[c] * pooled[c];
                    }
                    hid[j] = relu(acc);
                }

                for c in 0..CH {
                    let mut sc = se2_b[c];
                    let mut bi = se2_b[CH + c];
                    let r_sc = &se2_w[c * SE_HIDDEN..(c + 1) * SE_HIDDEN];
                    let r_bi = &se2_w[(CH + c) * SE_HIDDEN..(CH + c + 1) * SE_HIDDEN];
                    for j in 0..SE_HIDDEN {
                        sc += r_sc[j] * hid[j];
                        bi += r_bi[j] * hid[j];
                    }
                    let g = sigmoid(sc);
                    let row = &mut y2[c * 64..(c + 1) * 64];
                    for s in 0..64 {
                        row[s] = row[s] * g + bi;
                    }
                }
            }

            for i in 0..(CH * 64) {
                h[i] = relu(h[i] + y2[i]);
            }
        }

        // Bilinear From-To Policy Head
        let from_proj_w = take!(PROJ_W_LEN); // (48, 64)
        let to_proj_w = take!(PROJ_W_LEN);   // (48, 64)
        let from_bias_w = take!(CH);         // (64,)
        let from_bias_b = take!(1)[0];
        let to_bias_w = take!(CH);           // (64,)
        let to_bias_b = take!(1)[0];
        let geo_bias = take!(4096);          // (64, 64)

        let q = &mut *std::ptr::addr_of_mut!(BUF_Q);
        let k = &mut *std::ptr::addr_of_mut!(BUF_K);
        let mut fb = [0.0f32; SPATIAL];
        let mut tb = [0.0f32; SPATIAL];

        for sq in 0..SPATIAL {
            // Compute q[sq, d], k[sq, d], fb[sq], tb[sq]
            let mut f_acc = from_bias_b;
            let mut t_acc = to_bias_b;
            for c in 0..CH {
                let hc = h[c * 64 + sq];
                f_acc += from_bias_w[c] * hc;
                t_acc += to_bias_w[c] * hc;
            }
            fb[sq] = f_acc;
            tb[sq] = t_acc;

            for d in 0..HEAD_DIM {
                let mut qa = 0.0f32;
                let mut ka = 0.0f32;
                let fw = &from_proj_w[d * CH..(d + 1) * CH];
                let tw = &to_proj_w[d * CH..(d + 1) * CH];
                for c in 0..CH {
                    let hc = h[c * 64 + sq];
                    qa += fw[c] * hc;
                    ka += tw[c] * hc;
                }
                q[sq * HEAD_DIM + d] = qa;
                k[sq * HEAD_DIM + d] = ka;
            }
        }

        let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        let out = &mut *std::ptr::addr_of_mut!(OUTPUT_BUF);
        for f_sq in 0..SPATIAL {
            let q_row = &q[f_sq * HEAD_DIM..(f_sq + 1) * HEAD_DIM];
            let f_b = fb[f_sq];
            let out_base = f_sq * 64;
            for t_sq in 0..SPATIAL {
                let k_row = &k[t_sq * HEAD_DIM..(t_sq + 1) * HEAD_DIM];
                let mut dot = 0.0f32;
                for d in 0..HEAD_DIM {
                    dot += q_row[d] * k_row[d];
                }
                let idx = out_base + t_sq;
                out[idx] = dot * scale + f_b + tb[t_sq] + geo_bias[idx];
            }
        }

        debug_assert_eq!(off, EXPECTED_WEIGHTS);
    }
    0
}
