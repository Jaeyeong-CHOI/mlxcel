# GGUF conversion preview: validation

This is a design prototype, not a proposed merge as-is. The parent commit is the exact code tested (tree `b46624cba773d485fcadfc298d14465d63725e80`). This folder adds review material only. The snapshot predates current main; it needs a rebase and fresh integration tests.

- [CLI and format limits](../../docs/cli.md#mlxcel-convert) · [converter](../../src/lib/mlxcel-gguf/src/convert.rs) · [conversion tests](../../src/lib/mlxcel-gguf/src/convert_tests.rs) · [runtime integration tests](../../tests/gguf_convert.rs)
- Linux aarch64: [247 library tests passed](unit.txt), no skips or failures. Crate formatting and Clippy passed. This is not a workspace-wide or GPU result.
- [Seven additional checks passed](audit.txt) in a separate run with [these tests](audit.rs) appended. They cover metadata, tokenization, and output-directory races.
- [Test driver](validate_external.rs): on a Mistral sample, matching tokenizer preflight and full conversion succeeded; a mismatched tokenizer was rejected. Preflight alone does not convert tensors. The sparse byte-vocabulary regression also rejected the divergent tokenizer without leaving output. No model weights are included.

## Reproduce in a fresh checkout of this preview branch

Run from the repository root with the Rust toolchain and build dependencies installed. The original run used cached dependencies with Cargo offline.

```sh
cargo test --locked -p mlxcel-gguf --lib
cargo fmt -p mlxcel-gguf -- --check
cargo clippy --locked -p mlxcel-gguf --all-targets -- -D warnings
```

Optional: run the extra checks in a disposable checkout (this appends test code, so run once):

```sh
cat preview/validation/audit.rs >> src/lib/mlxcel-gguf/src/convert_tests.rs
cargo test --locked -p mlxcel-gguf --lib audit_
```

The runtime integration suite is separate. On a configured CUDA host, run
`cargo test --locked --release --features cuda --test gguf_convert -- --test-threads=1`.
It uses generated fixtures. Its results are not counted above.
