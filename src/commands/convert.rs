// Copyright 2025-2026 Lablup Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//! `mlxcel convert`: turn a GGUF file into an MLX checkpoint directory.
//!
//! The conversion itself is [`mlxcel_gguf::convert`]; this module is the
//! argument surface, the progress bar and the report. Nothing here touches MLX,
//! so the command runs on a host without a supported GPU.

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Args;
use indicatif::{ProgressBar, ProgressStyle};
use mlxcel::downloader::should_show_progress;
use mlxcel_gguf::{ConvertOptions, ConvertReport};

/// Arguments for `mlxcel convert`.
#[derive(Args, Debug)]
pub(crate) struct ConvertArgs {
    /// GGUF file to convert. The parts of a split file have to be joined first.
    #[arg(short, long, value_name = "FILE")]
    pub(crate) model: PathBuf,

    /// Checkpoint directory to create. It must not exist yet.
    #[arg(short, long, value_name = "DIR")]
    pub(crate) output: PathBuf,

    /// Copy the tokenizer files from this directory, a local copy of the
    /// original model, instead of rebuilding them from the GGUF. Needed when
    /// the GGUF names a pre-tokenizer that mlxcel does not know.
    #[arg(long, value_name = "DIR")]
    pub(crate) tokenizer: Option<PathBuf>,
}

pub(crate) fn run_convert(args: ConvertArgs) -> Result<()> {
    let options = ConvertOptions {
        input: args.model,
        output: args.output,
        tokenizer: args.tokenizer,
    };
    println!("Converting {}", options.input.display());
    let bar = if should_show_progress() {
        let style = ProgressStyle::with_template(
            "[{bar:40.cyan/blue}] {bytes}/{total_bytes} ({bytes_per_sec}, ETA {eta})",
        )?;
        ProgressBar::new(0).with_style(style.progress_chars("=>-"))
    } else {
        ProgressBar::hidden()
    };
    let result = mlxcel_gguf::convert(&options, |done, total| {
        bar.set_length(total);
        bar.set_position(done);
    });
    bar.finish_and_clear();
    let report = result.with_context(|| format!("cannot convert {}", options.input.display()))?;

    println!("{}", summary(&report));
    for warning in &report.warnings {
        eprintln!("warning: {warning}");
    }
    println!(
        "Checkpoint written to {dir}. Use it with:\n  mlxcel run {dir}",
        dir = options.output.display()
    );
    Ok(())
}

fn summary(report: &ConvertReport) -> String {
    let types: Vec<String> = report
        .tensor_types
        .iter()
        .map(|(kind, count)| format!("{count} {kind}"))
        .collect();
    format!(
        "{} model, {} layers, {:.2} GB of weights from {} tensors",
        report.architecture,
        report.layers,
        report.output_bytes as f64 / 1e9,
        types.join(", "),
    )
}
