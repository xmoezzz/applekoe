use std::env;
use std::hint::black_box;
use std::time::Instant;

use applekoe::backend::{
    AutoBiquadBackend, BiquadBatchBackend, ScalarBlockLiftBackend, ScalarRecursiveBackend,
};
use applekoe::backend_accelerate::AccelerateBiquadBackend;
use applekoe::backend_amx::AmxBiquadBackend;
use applekoe::biquad::BiquadCoeffs;
use applekoe::layout::{pack_lane_major_to_sample_major, unpack_sample_major_to_lane_major, BatchLayout};

#[derive(Clone, Copy, Debug)]
struct Config {
    warmup_iters: usize,
    measure_iters: usize,
    rounds: usize,
    verify_iters: usize,
}

#[derive(Clone, Copy, Debug)]
enum LayoutMode {
    LaneMajor,
    Native,
}

#[derive(Clone, Debug)]
struct BenchResult {
    backend: &'static str,
    impl_name: String,
    layout: &'static str,
    block_len: usize,
    lanes: usize,
    warmup_iters: usize,
    measure_iters: usize,
    rounds: usize,
    best_ns_total: u128,
    median_ns_total: u128,
    best_ns_per_block: f64,
    best_ns_per_sample: f64,
    best_msamples_per_s: f64,
    checksum: u64,
    max_abs_diff: f32,
}

fn fill_signal(buf: &mut [f32], seed: u32) {
    let mut s = seed;
    for x in buf {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        let u = ((s >> 8) as f32) * (1.0 / ((1u32 << 24) as f32));
        *x = u * 2.0 - 1.0;
    }
}

fn checksum_bits(buf: &[f32]) -> u64 {
    let mut acc = 0xcbf2_9ce4_8422_2325_u64;
    for &x in buf {
        acc ^= x.to_bits() as u64;
        acc = acc.wrapping_mul(0x100_0000_01b3);
    }
    acc
}

fn make_lane_major_input(lanes: usize, block_len: usize) -> Vec<f32> {
    let mut buf = vec![0.0_f32; lanes * block_len];
    fill_signal(&mut buf, 0x1234_5678);
    buf
}

fn run_backend_once<B: BiquadBatchBackend>(
    backend: &mut B,
    layout_mode: LayoutMode,
    buf: &mut [f32],
    lanes: usize,
    block_len: usize,
) {
    match layout_mode {
        LayoutMode::LaneMajor => backend.process_lane_major_in_place(buf),
        LayoutMode::Native => match backend.preferred_layout() {
            BatchLayout::LaneMajor => backend.process_lane_major_in_place(buf),
            BatchLayout::SampleMajor => backend.process_sample_major_in_place(buf),
        },
    }

    black_box(checksum_bits(buf));
    black_box((lanes, block_len));
}

fn make_input_for_layout(layout_mode: LayoutMode, preferred_layout: BatchLayout, lanes: usize, block_len: usize) -> Vec<f32> {
    let lane_major = make_lane_major_input(lanes, block_len);
    match layout_mode {
        LayoutMode::LaneMajor => lane_major,
        LayoutMode::Native => match preferred_layout {
            BatchLayout::LaneMajor => lane_major,
            BatchLayout::SampleMajor => {
                let mut sample_major = vec![0.0_f32; lanes * block_len];
                pack_lane_major_to_sample_major(&lane_major, &mut sample_major, lanes, block_len);
                sample_major
            }
        },
    }
}

fn lane_major_output_from_layout_buf(
    layout_mode: LayoutMode,
    preferred_layout: BatchLayout,
    buf: &[f32],
    lanes: usize,
    block_len: usize,
) -> Vec<f32> {
    match layout_mode {
        LayoutMode::LaneMajor => buf.to_vec(),
        LayoutMode::Native => match preferred_layout {
            BatchLayout::LaneMajor => buf.to_vec(),
            BatchLayout::SampleMajor => {
                let mut lane_major = vec![0.0_f32; lanes * block_len];
                unpack_sample_major_to_lane_major(buf, &mut lane_major, lanes, block_len);
                lane_major
            }
        },
    }
}

fn verify_backend<B, F>(
    factory: F,
    layout_mode: LayoutMode,
    lanes: usize,
    block_len: usize,
    verify_iters: usize,
) -> f32
where
    B: BiquadBatchBackend,
    F: Fn() -> B,
{
    let mut reference = ScalarRecursiveBackend::new(BiquadCoeffs::new(0.35, -0.08, 0.04, -1.2, 0.36), lanes, block_len);
    let mut ref_buf = make_lane_major_input(lanes, block_len);
    for _ in 0..verify_iters {
        reference.process_lane_major_in_place(&mut ref_buf);
    }

    let mut backend = factory();
    let preferred_layout = backend.preferred_layout();
    let mut buf = make_input_for_layout(layout_mode, preferred_layout, lanes, block_len);
    for _ in 0..verify_iters {
        run_backend_once(&mut backend, layout_mode, &mut buf, lanes, block_len);
    }
    let got = lane_major_output_from_layout_buf(layout_mode, preferred_layout, &buf, lanes, block_len);

    let mut max_abs_diff = 0.0_f32;
    for (a, b) in ref_buf.iter().zip(got.iter()) {
        max_abs_diff = max_abs_diff.max((a - b).abs());
    }
    max_abs_diff
}

fn bench_backend<B, F>(
    backend_name: &'static str,
    impl_name: String,
    factory: F,
    layout_mode: LayoutMode,
    lanes: usize,
    block_len: usize,
    cfg: Config,
) -> BenchResult
where
    B: BiquadBatchBackend,
    F: Fn() -> B,
{
    let max_abs_diff = verify_backend::<B, _>(&factory, layout_mode, lanes, block_len, cfg.verify_iters);

    let preferred_layout = factory().preferred_layout();
    let mut times = Vec::with_capacity(cfg.rounds);
    let mut final_checksum = 0_u64;

    for round_idx in 0..cfg.rounds {
        let mut backend = factory();
        let mut buf = make_input_for_layout(layout_mode, preferred_layout, lanes, block_len);

        for _ in 0..cfg.warmup_iters {
            run_backend_once(&mut backend, layout_mode, &mut buf, lanes, block_len);
        }

        let start = Instant::now();
        for _ in 0..cfg.measure_iters {
            run_backend_once(&mut backend, layout_mode, &mut buf, lanes, block_len);
        }
        let elapsed = start.elapsed().as_nanos();
        times.push(elapsed);

        if round_idx + 1 == cfg.rounds {
            final_checksum = checksum_bits(&buf);
        }
    }

    times.sort_unstable();
    let best_ns_total = times[0];
    let median_ns_total = times[times.len() / 2];
    let total_samples = (lanes * block_len * cfg.measure_iters) as f64;
    let best_ns_total_f = best_ns_total as f64;
    let best_ns_per_block = best_ns_total_f / cfg.measure_iters as f64;
    let best_ns_per_sample = best_ns_total_f / total_samples;
    let best_msamples_per_s = total_samples / (best_ns_total_f * 1e-9) / 1e6;

    BenchResult {
        backend: backend_name,
        impl_name,
        layout: match layout_mode {
            LayoutMode::LaneMajor => "lane-major",
            LayoutMode::Native => "native",
        },
        block_len,
        lanes,
        warmup_iters: cfg.warmup_iters,
        measure_iters: cfg.measure_iters,
        rounds: cfg.rounds,
        best_ns_total,
        median_ns_total,
        best_ns_per_block,
        best_ns_per_sample,
        best_msamples_per_s,
        checksum: final_checksum,
        max_abs_diff,
    }
}

fn parse_usize_arg(args: &[String], name: &str, default_value: usize) -> usize {
    let flag = format!("--{name}");
    let mut idx = 0;
    while idx + 1 < args.len() {
        if args[idx] == flag {
            return args[idx + 1].parse::<usize>().unwrap_or_else(|_| panic!("invalid value for {flag}"));
        }
        idx += 1;
    }
    default_value
}

fn print_usage() {
    eprintln!("Usage: cargo run --release --example bench_backends -- [--warmup N] [--iters N] [--rounds N] [--verify-iters N]");
}

fn print_csv_header() {
    println!(
        "backend,impl,layout,block_len,lanes,warmup_iters,measure_iters,rounds,best_ns_total,median_ns_total,best_ns_per_block,best_ns_per_sample,best_msamples_per_s,checksum,max_abs_diff"
    );
}

fn print_csv_row(row: &BenchResult) {
    println!(
        "{},{},{},{},{},{},{},{},{},{},{:.3},{:.6},{:.3},{},{}",
        row.backend,
        row.impl_name,
        row.layout,
        row.block_len,
        row.lanes,
        row.warmup_iters,
        row.measure_iters,
        row.rounds,
        row.best_ns_total,
        row.median_ns_total,
        row.best_ns_per_block,
        row.best_ns_per_sample,
        row.best_msamples_per_s,
        row.checksum,
        row.max_abs_diff,
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.iter().any(|arg| arg == "-h" || arg == "--help") {
        print_usage();
        return;
    }

    let cfg = Config {
        warmup_iters: parse_usize_arg(&args, "warmup", 500),
        measure_iters: parse_usize_arg(&args, "iters", 10_000),
        rounds: parse_usize_arg(&args, "rounds", 7),
        verify_iters: parse_usize_arg(&args, "verify-iters", 8),
    };

    let coeffs = BiquadCoeffs::new(0.35, -0.08, 0.04, -1.2, 0.36);
    let block_sizes = [64_usize, 128, 256];
    let lane_cases = [3_usize, 8, 16, 17, 31, 32, 64];

    print_csv_header();

    for &block_len in &block_sizes {
        for &lanes in &lane_cases {
            let recursive_native = bench_backend::<ScalarRecursiveBackend, _>(
                "scalar_recursive",
                "Df2TScalar".to_string(),
                || ScalarRecursiveBackend::new(coeffs, lanes, block_len),
                LayoutMode::Native,
                lanes,
                block_len,
                cfg,
            );
            print_csv_row(&recursive_native);

            let block_lift_native = bench_backend::<ScalarBlockLiftBackend, _>(
                "scalar_block_lift",
                "BlockLiftScalar".to_string(),
                || ScalarBlockLiftBackend::new(coeffs, lanes, block_len),
                LayoutMode::Native,
                lanes,
                block_len,
                cfg,
            );
            print_csv_row(&block_lift_native);

            let accelerate_impl = format!("{:?}", AccelerateBiquadBackend::new(coeffs, lanes, block_len).implementation());
            let accelerate_lane = bench_backend::<AccelerateBiquadBackend, _>(
                "accelerate",
                accelerate_impl.clone(),
                || AccelerateBiquadBackend::new(coeffs, lanes, block_len),
                LayoutMode::LaneMajor,
                lanes,
                block_len,
                cfg,
            );
            print_csv_row(&accelerate_lane);

            let accelerate_native = bench_backend::<AccelerateBiquadBackend, _>(
                "accelerate",
                accelerate_impl,
                || AccelerateBiquadBackend::new(coeffs, lanes, block_len),
                LayoutMode::Native,
                lanes,
                block_len,
                cfg,
            );
            print_csv_row(&accelerate_native);

            let auto_impl = format!("{:?}", AutoBiquadBackend::new(coeffs, lanes, block_len).selected_choice());
            let auto_native = bench_backend::<AutoBiquadBackend, _>(
                "auto",
                auto_impl,
                || AutoBiquadBackend::new(coeffs, lanes, block_len),
                LayoutMode::Native,
                lanes,
                block_len,
                cfg,
            );
            print_csv_row(&auto_native);

            #[cfg(all(feature = "amx-experimental", target_arch = "aarch64", target_vendor = "apple", target_os = "macos"))]
            {
                let amx_impl = format!("{:?}", AmxBiquadBackend::new_external_shim(coeffs, lanes, block_len).implementation());
                let amx_lane = bench_backend::<AmxBiquadBackend, _>(
                    "amx",
                    amx_impl.clone(),
                    || AmxBiquadBackend::new_external_shim(coeffs, lanes, block_len),
                    LayoutMode::LaneMajor,
                    lanes,
                    block_len,
                    cfg,
                );
                print_csv_row(&amx_lane);

                let amx_native = bench_backend::<AmxBiquadBackend, _>(
                    "amx",
                    amx_impl,
                    || AmxBiquadBackend::new_external_shim(coeffs, lanes, block_len),
                    LayoutMode::Native,
                    lanes,
                    block_len,
                    cfg,
                );
                print_csv_row(&amx_native);
            }
        }
    }
}
