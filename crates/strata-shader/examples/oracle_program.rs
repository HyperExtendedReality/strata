//! Runs a saved title compute shader's SSA translation on the CPU oracle and
//! says whether every lane finished within the step limit.
//!
//! `cargo run -p strata-shader --example oracle_program -- <shader.bin> [steps]`

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("a shader file");
    let steps: usize = args
        .next()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2_000_000);
    let bytes = std::fs::read(&path).expect("read the shader");
    for p in strata_shader::coverage::extract_programs(&path, &bytes) {
        let decoded = strata_shader::rdna2::decode_program(&p.words).expect("decode");
        let wave = strata_shader::wave::analyze_wave_liveness(&decoded);
        let wg = p.workgroup_size.unwrap_or([8, 8, 1]);
        let m = match strata_shader::ssa::build_ssa(&decoded, &wave, wg) {
            Ok(m) => m,
            Err(e) => {
                println!("{}: SSA failed: {e:?}", p.source);
                continue;
            }
        };
        println!("{}: {} blocks", p.source, m.blocks.len());
        let mut oracle = strata_shader::interp::CpuShaderOracle::new();
        let cfg = strata_shader::interp::OracleConfig {
            lanes: 4,
            ..Default::default()
        };
        let _ = oracle.run_cfg(&m, &cfg, steps);
        println!("step limit hit: {}", oracle.step_limit_hit);
    }
}
