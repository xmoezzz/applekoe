use std::env;
use std::hint::black_box;
use std::time::Instant;

use applekoe::biquad::BiquadCoeffs;
use applekoe::cascade_backend::{
    AccelerateFusedCascadeBackend, AmxFusedCascadeBackend, AutoFusedCascadeBackend,
    CascadeBatchBackend, ScalarRecursiveCascadeBackend,
};
use applekoe::layout::{pack_lane_major_to_sample_major, unpack_sample_major_to_lane_major, BatchLayout};

#[derive(Clone, Copy, Debug)]
struct Config {
    warmup_blocks: usize,
    stream_blocks: usize,
    rounds: usize,
    verify_blocks: usize,
}

#[derive(Clone, Copy, Debug)]
enum LayoutMode {
    Native,
}

#[derive(Clone, Debug)]
struct BenchResult {
    backend: &'static str,
    impl_name: String,
    layout: &'static str,
    block_len: usize,
    lanes: usize,
    stages: usize,
    warmup_blocks: usize,
    stream_blocks: usize,
    rounds: usize,
    best_ns_total: u128,
    median_ns_total: u128,
    best_ns_per_block: f64,
    best_ns_per_output_sample: f64,
    best_ns_per_stage_sample: f64,
    best_output_msamples_per_s: f64,
    best_stage_msamples_per_s: f64,
    checksum: u64,
    max_abs_diff: f32,
}

fn fill_signal(buf: &mut [f32], seed: u32) {
    let mut s = seed;
    for x in buf {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        let u = ((s >> 8) as f32) * (1.0 / ((1u32 << 24) as f32));
        *x = (u * 2.0 - 1.0) * 0.25;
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

fn stage_coeff_bank() -> [BiquadCoeffs; 4] {
    [
        BiquadCoeffs::new(0.18, 0.05, 0.02, -0.30, 0.08),
        BiquadCoeffs::new(0.14, -0.03, 0.015, -0.22, 0.06),
        BiquadCoeffs::new(0.16, 0.04, 0.01, -0.28, 0.07),
        BiquadCoeffs::new(0.12, 0.02, 0.005, -0.18, 0.05),
    ]
}

fn stage_coeffs(stages: usize) -> Vec<BiquadCoeffs> {
    let bank = stage_coeff_bank();
    (0..stages).map(|i| bank[i % bank.len()]).collect()
}

fn make_lane_major_stream(lanes: usize, block_len: usize, stream_blocks: usize) -> Vec<f32> {
    let total = lanes
        .checked_mul(block_len)
        .and_then(|v| v.checked_mul(stream_blocks))
        .expect("stream size overflow");
    let mut buf = vec![0.0_f32; total];
    fill_signal(&mut buf, 0x1357_2468);
    buf
}

fn make_stream_for_layout(
    preferred_layout: BatchLayout,
    lanes: usize,
    block_len: usize,
    stream_blocks: usize,
) -> Vec<f32> {
    let lane_major = make_lane_major_stream(lanes, block_len, stream_blocks);
    match preferred_layout {
        BatchLayout::LaneMajor => lane_major,
        BatchLayout::SampleMajor => {
            let block_total = lanes * block_len;
            let mut stream = vec![0.0_f32; lane_major.len()];
            for block_idx in 0..stream_blocks {
                let src = &lane_major[block_idx * block_total..(block_idx + 1) * block_total];
                let dst = &mut stream[block_idx * block_total..(block_idx + 1) * block_total];
                pack_lane_major_to_sample_major(src, dst, lanes, block_len);
            }
            stream
        }
    }
}

fn stream_to_lane_major(
    preferred_layout: BatchLayout,
    stream: &[f32],
    lanes: usize,
    block_len: usize,
    stream_blocks: usize,
) -> Vec<f32> {
    match preferred_layout {
        BatchLayout::LaneMajor => stream.to_vec(),
        BatchLayout::SampleMajor => {
            let block_total = lanes * block_len;
            let mut out = vec![0.0_f32; stream.len()];
            for block_idx in 0..stream_blocks {
                let src = &stream[block_idx * block_total..(block_idx + 1) * block_total];
                let dst = &mut out[block_idx * block_total..(block_idx + 1) * block_total];
                unpack_sample_major_to_lane_major(src, dst, lanes, block_len);
            }
            out
        }
    }
}

fn process_stream<B: CascadeBatchBackend>(backend: &mut B, stream: &mut [f32], lanes: usize, block_len: usize) {
    let block_total = lanes * block_len;
    assert_eq!(stream.len() % block_total, 0);
    for block in stream.chunks_exact_mut(block_total) {
        match backend.preferred_layout() {
            BatchLayout::LaneMajor => backend.process_lane_major_in_place(block),
            BatchLayout::SampleMajor => backend.process_sample_major_in_place(block),
        }
    }
}

fn verify_backend<B, F>(factory: &F, lanes: usize, block_len: usize, stages: usize, verify_blocks: usize) -> f32
where
    B: CascadeBatchBackend,
    F: Fn() -> B,
{
    let coeffs = stage_coeffs(stages);
    let mut reference = ScalarRecursiveCascadeBackend::new(&coeffs, lanes, block_len);
    let mut ref_stream = make_lane_major_stream(lanes, block_len, verify_blocks);
    process_stream(&mut reference, &mut ref_stream, lanes, block_len);

    let mut backend = factory();
    let preferred_layout = backend.preferred_layout();
    let mut got_stream = make_stream_for_layout(preferred_layout, lanes, block_len, verify_blocks);
    process_stream(&mut backend, &mut got_stream, lanes, block_len);
    let got_lane_major = stream_to_lane_major(preferred_layout, &got_stream, lanes, block_len, verify_blocks);

    let mut max_abs_diff = 0.0_f32;
    for (a, b) in ref_stream.iter().zip(got_lane_major.iter()) {
        max_abs_diff = max_abs_diff.max((a - b).abs());
    }
    max_abs_diff
}

fn bench_backend<B, F>(
    backend_name: &'static str,
    impl_name: String,
    factory: F,
    lanes: usize,
    block_len: usize,
    stages: usize,
    cfg: Config,
) -> BenchResult
where
    B: CascadeBatchBackend,
    F: Fn() -> B,
{
    let max_abs_diff = verify_backend::<B, _>(&factory, lanes, block_len, stages, cfg.verify_blocks);
    let preferred_layout = factory().preferred_layout();

    let mut times = Vec::with_capacity(cfg.rounds);
    let mut final_checksum = 0_u64;

    for round_idx in 0..cfg.rounds {
        let mut warm_backend = factory();
        let mut warm_stream = make_stream_for_layout(preferred_layout, lanes, block_len, cfg.warmup_blocks);
        process_stream(&mut warm_backend, &mut warm_stream, lanes, block_len);
        black_box(checksum_bits(&stream_to_lane_major(
            preferred_layout,
            &warm_stream,
            lanes,
            block_len,
            cfg.warmup_blocks,
        )));

        let mut backend = factory();
        let mut stream = make_stream_for_layout(preferred_layout, lanes, block_len, cfg.stream_blocks);
        let start = Instant::now();
        process_stream(&mut backend, &mut stream, lanes, block_len);
        let elapsed = start.elapsed().as_nanos();
        times.push(elapsed);

        if round_idx + 1 == cfg.rounds {
            let lane_major = stream_to_lane_major(preferred_layout, &stream, lanes, block_len, cfg.stream_blocks);
            final_checksum = checksum_bits(&lane_major);
        }
    }

    times.sort_unstable();
    let best_ns_total = times[0];
    let median_ns_total = times[times.len() / 2];
    let output_samples = (cfg.stream_blocks * lanes * block_len) as f64;
    let stage_samples = output_samples * stages as f64;
    let best_ns_total_f = best_ns_total as f64;

    BenchResult {
        backend: backend_name,
        impl_name,
        layout: match LayoutMode::Native {
            LayoutMode::Native => "native",
        },
        block_len,
        lanes,
        stages,
        warmup_blocks: cfg.warmup_blocks,
        stream_blocks: cfg.stream_blocks,
        rounds: cfg.rounds,
        best_ns_total,
        median_ns_total,
        best_ns_per_block: best_ns_total_f / cfg.stream_blocks as f64,
        best_ns_per_output_sample: best_ns_total_f / output_samples,
        best_ns_per_stage_sample: best_ns_total_f / stage_samples,
        best_output_msamples_per_s: output_samples / (best_ns_total_f * 1e-9) / 1e6,
        best_stage_msamples_per_s: stage_samples / (best_ns_total_f * 1e-9) / 1e6,
        checksum: final_checksum,
        max_abs_diff,
    }
}

fn parse_usize_arg(args: &[String], name: &str, default_value: usize) -> usize {
    let flag = format!("--{name}");
    let mut idx = 0;
    while idx + 1 < args.len() {
        if args[idx] == flag {
            return args[idx + 1]
                .parse::<usize>()
                .unwrap_or_else(|_| panic!("invalid value for {flag}"));
        }
        idx += 1;
    }
    default_value
}

fn parse_usize_list_arg(args: &[String], name: &str, default_values: &[usize]) -> Vec<usize> {
    let flag = format!("--{name}");
    let mut idx = 0;
    while idx + 1 < args.len() {
        if args[idx] == flag {
            return args[idx + 1]
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|s| s.parse::<usize>().unwrap_or_else(|_| panic!("invalid value in {flag}: {s}")))
                .collect();
        }
        idx += 1;
    }
    default_values.to_vec()
}

fn print_usage() {
    eprintln!(
        "Usage: cargo run --release --example bench_cascade_backends -- \\
         [--warmup-blocks N] [--stream-blocks N] [--rounds N] [--verify-blocks N] \\
         [--blocks 64,128,256] [--lanes 64,128] [--stages 1,4,8,16]"
    );
}

fn print_csv_header() {
    println!(
        "backend,impl,layout,block_len,lanes,stages,warmup_blocks,stream_blocks,rounds,best_ns_total,median_ns_total,best_ns_per_block,best_ns_per_output_sample,best_ns_per_stage_sample,best_output_msamples_per_s,best_stage_msamples_per_s,checksum,max_abs_diff"
    );
}

fn print_csv_row(row: &BenchResult) {
    println!(
        "{},{},{},{},{},{},{},{},{},{},{},{:.3},{:.6},{:.6},{:.3},{:.3},{},{}",
        row.backend,
        row.impl_name,
        row.layout,
        row.block_len,
        row.lanes,
        row.stages,
        row.warmup_blocks,
        row.stream_blocks,
        row.rounds,
        row.best_ns_total,
        row.median_ns_total,
        row.best_ns_per_block,
        row.best_ns_per_output_sample,
        row.best_ns_per_stage_sample,
        row.best_output_msamples_per_s,
        row.best_stage_msamples_per_s,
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
        warmup_blocks: parse_usize_arg(&args, "warmup-blocks", 64),
        stream_blocks: parse_usize_arg(&args, "stream-blocks", 512),
        rounds: parse_usize_arg(&args, "rounds", 5),
        verify_blocks: parse_usize_arg(&args, "verify-blocks", 8),
    };

    let block_sizes = parse_usize_list_arg(&args, "blocks", &[64, 128, 256]);
    let lane_cases = parse_usize_list_arg(&args, "lanes", &[64, 128]);
    let stage_cases = parse_usize_list_arg(&args, "stages", &[1, 4, 8, 16]);

    print_csv_header();

    for &block_len in &block_sizes {
        for &lanes in &lane_cases {
            for &stages in &stage_cases {
                let coeffs = stage_coeffs(stages);

                let recursive = bench_backend::<ScalarRecursiveCascadeBackend, _>(
                    "scalar_recursive",
                    "Df2TScalarCascade".to_string(),
                    || ScalarRecursiveCascadeBackend::new(&coeffs, lanes, block_len),
                    lanes,
                    block_len,
                    stages,
                    cfg,
                );
                print_csv_row(&recursive);

                let accelerate_impl = format!(
                    "{:?}",
                    AccelerateFusedCascadeBackend::new(&coeffs, lanes, block_len).implementation()
                );
                let accelerate = bench_backend::<AccelerateFusedCascadeBackend, _>(
                    "accelerate",
                    accelerate_impl,
                    || AccelerateFusedCascadeBackend::new(&coeffs, lanes, block_len),
                    lanes,
                    block_len,
                    stages,
                    cfg,
                );
                print_csv_row(&accelerate);

                let auto_impl = format!(
                    "{:?}",
                    AutoFusedCascadeBackend::new(&coeffs, lanes, block_len).selected_choice()
                );
                let auto = bench_backend::<AutoFusedCascadeBackend, _>(
                    "auto",
                    auto_impl,
                    || AutoFusedCascadeBackend::new(&coeffs, lanes, block_len),
                    lanes,
                    block_len,
                    stages,
                    cfg,
                );
                print_csv_row(&auto);

                #[cfg(all(feature = "amx-experimental", target_arch = "aarch64", target_vendor = "apple", target_os = "macos"))]
                {
                    let amx_impl = format!(
                        "{:?}",
                        AmxFusedCascadeBackend::new_external_shim(&coeffs, lanes, block_len).implementation()
                    );
                    let amx = bench_backend::<AmxFusedCascadeBackend, _>(
                        "amx",
                        amx_impl,
                        || AmxFusedCascadeBackend::new_external_shim(&coeffs, lanes, block_len),
                        lanes,
                        block_len,
                        stages,
                        cfg,
                    );
                    print_csv_row(&amx);
                }
            }
        }
    }
}
