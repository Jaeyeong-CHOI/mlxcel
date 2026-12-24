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

//! The conversion itself: plan everything, then write one tensor at a time.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use safetensors::Dtype;
use serde_json::{Map, Value, json};

use crate::blocks::{GROUP_SIZE, GgmlType, Storage, to_affine, to_f16};
use crate::error::{GgufError, Result, malformed, printable, unsupported};
use crate::model::{Model, Target, deinterleave_rows};
use crate::reader::{GgufFile, TensorInfo};
use crate::tokenizer::{GivenTokens, HINT, Vocab, generation_config};
use crate::writer::{Plane, SafeTensorsWriter, StagedDir};

/// Files taken from a `--tokenizer` directory. Only the first has to be there.
const TOKENIZER_FILES: [&str; 10] = [
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "chat_template.json",
    "generation_config.json",
];

/// What to convert, and where to.
#[derive(Debug, Clone)]
pub struct ConvertOptions {
    pub input: PathBuf,
    /// Created by the conversion. Must not exist.
    pub output: PathBuf,
    /// Copy the tokenizer files of this directory instead of rebuilding them
    /// from the GGUF metadata. A chat template or a `tokenizer_config.json`
    /// that it lacks still comes from the GGUF.
    pub tokenizer: Option<PathBuf>,
}

/// What a conversion did.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvertReport {
    pub architecture: &'static str,
    pub layers: u64,
    /// Tensors per ggml type in the input.
    pub tensor_types: BTreeMap<GgmlType, usize>,
    /// Bytes of tensor data in the output.
    pub output_bytes: u64,
    /// Things the user has to know to trust the result.
    pub warnings: Vec<String>,
}

/// One GGUF tensor and the planes it becomes.
struct Job<'a> {
    source: &'a TensorInfo,
    target: Target,
    storage: Storage,
}

impl Job<'_> {
    fn name(&self, plane: &str) -> String {
        format!("{}.{plane}", self.target.module)
    }

    fn planes(&self) -> Vec<Plane> {
        let shape: Vec<usize> = self.target.shape.iter().map(|&d| d as usize).collect();
        match self.storage {
            Storage::Dense => vec![Plane {
                name: self.name(self.target.plane),
                dtype: Dtype::F16,
                shape,
            }],
            Storage::Affine { bits } => {
                let (rows, width) = (shape[0], shape[1]);
                let groups = width / GROUP_SIZE as usize;
                let plane = |plane, dtype, columns| Plane {
                    name: self.name(plane),
                    dtype,
                    shape: vec![rows, columns],
                };
                vec![
                    plane("weight", Dtype::U32, width * bits as usize / 32),
                    plane("scales", Dtype::F16, groups),
                    plane("biases", Dtype::F16, groups),
                ]
            }
        }
    }

    fn run(&self, gguf: &GgufFile, out: &mut SafeTensorsWriter) -> Result<()> {
        let mut raw = gguf.read(self.source)?;
        if let Some(heads) = self.target.interleaved_heads {
            raw = deinterleave_rows(&raw, self.target.shape[0] as usize, heads as usize);
        }
        let kind = self.source.kind;
        let converted = match self.storage {
            Storage::Dense => to_f16(kind, &raw).map(|data| {
                let name = self.name(self.target.plane);
                vec![(name, data)]
            }),
            Storage::Affine { .. } => to_affine(kind, &raw).map(|affine| {
                vec![
                    (self.name("weight"), affine.weight),
                    (self.name("scales"), affine.scales),
                    (self.name("biases"), affine.biases),
                ]
            }),
        };
        let planes = converted.or_else(|bad| {
            malformed(format!(
                "tensor '{}' holds {}, which float16 cannot store",
                self.source.name, bad.0
            ))
        })?;
        for (name, data) in planes {
            out.write(&name, &data)?;
        }
        Ok(())
    }
}

/// Convert a GGUF file into an MLX checkpoint directory.
///
/// `progress` is called after every tensor with the bytes of tensor data
/// converted so far and the total.
///
/// # Errors
///
/// When the file is malformed or holds something the converter does not handle,
/// or the output cannot be written. The output directory only appears when the
/// whole conversion succeeded.
pub fn convert(
    options: &ConvertOptions,
    mut progress: impl FnMut(u64, u64),
) -> Result<ConvertReport> {
    let gguf = GgufFile::open(&options.input)?;
    let model = Model::read(&gguf)?;
    let jobs = plan(&gguf, &model)?;

    let vocab = Vocab::read(&gguf, model.vocab)?;
    let ids = vocab.as_ref().map(Vocab::ids).transpose()?;
    let ids = ids.unwrap_or_default();
    let mut files = match (&options.tokenizer, &vocab) {
        (Some(dir), vocab) => {
            let mut files = copied_tokenizer(dir)?;
            let given = given_tokens(&files)?;
            match vocab {
                Some(vocab) => vocab.check_same(&given)?,
                None => check_rows(&given, model.vocab)?,
            }
            // The rest of the model's own files may have been left behind.
            if let (Some(vocab), None) = (vocab, find(&files, "tokenizer_config.json")) {
                files.push(("tokenizer_config.json", to_text(&vocab.config(&ids)?)));
            }
            if let Some(template) = gguf.str("tokenizer.chat_template")?
                && !has_chat_template(&files)
            {
                files.retain(|(name, _)| *name != "chat_template.jinja");
                files.push(("chat_template.jinja", template.into()));
            }
            files
        }
        (None, Some(vocab)) => {
            let files = vocab.files(&ids)?;
            vec![
                ("tokenizer.json", to_text(&files.tokenizer)),
                ("tokenizer_config.json", to_text(&files.config)),
            ]
        }
        (None, None) => return unsupported(format!("the file has no vocabulary; {HINT}")),
    };

    let mut config = model.config();
    if let Some(quantization) = quantization_config(&jobs) {
        config["quantization"] = quantization.clone();
        config["quantization_config"] = quantization;
    }
    if let Some(config) = config.as_object_mut() {
        ids.write_to(config);
    }

    files.push(("config.json", to_text(&config)));
    if find(&files, "generation_config.json").is_none() {
        let config = generation_config(&gguf, &ids)?;
        files.push(("generation_config.json", to_text(&config)));
    }

    let planes: Vec<Plane> = jobs.iter().flat_map(Job::planes).collect();
    let mut tensor_types = BTreeMap::new();
    for tensor in gguf.tensors() {
        *tensor_types.entry(tensor.kind).or_insert(0) += 1;
    }
    let report = ConvertReport {
        architecture: model.arch.name(),
        layers: model.layers,
        output_bytes: planes.iter().map(|p| p.bytes() as u64).sum(),
        warnings: warnings(
            options,
            &gguf,
            &model,
            vocab.as_ref(),
            &tensor_types,
            &files,
        )?,
        tensor_types,
    };

    let out = StagedDir::create(&options.output)?;
    let mut weights = SafeTensorsWriter::create(out.path().join("model.safetensors"), planes)?;
    let total = jobs.iter().map(|job| job.source.bytes()).sum();
    let mut done = 0;
    for job in &jobs {
        job.run(&gguf, &mut weights)?;
        done += job.source.bytes();
        progress(done, total);
    }
    weights.finish()?;
    for (name, contents) in files {
        let path = out.path().join(name);
        fs::write(&path, contents)
            .map_err(|e| GgufError::io(format!("writing {}", path.display()), e))?;
    }
    out.commit()?;
    Ok(report)
}

/// Pair every tensor with its place in the checkpoint.
fn plan<'a>(gguf: &'a GgufFile, model: &Model) -> Result<Vec<Job<'a>>> {
    let unsupported_types: BTreeSet<GgmlType> = gguf
        .tensors()
        .iter()
        .map(|t| t.kind)
        .filter(|kind| kind.storage().is_none())
        .collect();
    if !unsupported_types.is_empty() {
        let names: Vec<String> = unsupported_types.iter().map(GgmlType::to_string).collect();
        return unsupported(format!(
            "the file uses {}, which MLX has no matching format for; choose a Q4_0, Q4_K, Q5_K, \
             Q6_K, Q8_0 or unquantized file of the same model",
            names.join(" and ")
        ));
    }
    let targets = model.map_tensors(gguf)?;
    let mut jobs = Vec::with_capacity(targets.len());
    for (source, target) in gguf.tensors().iter().zip(targets) {
        let (Some(target), Some(storage)) = (target, source.kind.storage()) else {
            continue;
        };
        if storage != Storage::Dense && target.shape.len() != 2 {
            return malformed(format!(
                "tensor '{}' is a vector, but has the quantized type {}",
                source.name, source.kind
            ));
        }
        jobs.push(Job {
            source,
            target,
            storage,
        });
    }
    Ok(jobs)
}

/// The mlx-lm `quantization` block: the most common bit width, and an entry for
/// every module that differs from it.
fn quantization_config(jobs: &[Job]) -> Option<Value> {
    let bits: BTreeMap<&str, u32> = jobs
        .iter()
        .filter_map(|job| match job.storage {
            Storage::Affine { bits } => Some((job.target.module.as_str(), bits)),
            Storage::Dense => None,
        })
        .collect();
    let mut counts: BTreeMap<u32, usize> = BTreeMap::new();
    for &bits in bits.values() {
        *counts.entry(bits).or_default() += 1;
    }
    let (&default, _) = counts.iter().max_by_key(|&(_, count)| count)?;
    let mut block = json!({"group_size": GROUP_SIZE, "bits": default});
    for (module, bits) in bits {
        if bits != default {
            block[module] = json!({"group_size": GROUP_SIZE, "bits": bits});
        }
    }
    Some(block)
}

/// The tokenizer files of `dir`, `tokenizer.json` first.
///
/// A damaged JSON file is refused here, because the runtime goes on without it:
/// the model then runs, but without its chat template or its stop tokens.
fn copied_tokenizer(dir: &Path) -> Result<Vec<(&'static str, Vec<u8>)>> {
    let mut files = Vec::new();
    for name in TOKENIZER_FILES {
        let path = dir.join(name);
        let contents = match fs::read(&path) {
            Ok(contents) => contents,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(GgufError::io(format!("reading {}", path.display()), e)),
        };
        if name.ends_with(".json")
            && let Err(e) = serde_json::from_slice::<Map<String, Value>>(&contents)
        {
            return unsupported(format!("the given {name} is not valid: {e}"));
        }
        files.push((name, contents));
    }
    match files.first() {
        Some(("tokenizer.json", _)) => Ok(files),
        _ => unsupported(format!("{} holds no tokenizer.json", dir.display())),
    }
}

/// The tokens of the given `tokenizer.json`, and the added tokens that only the
/// `tokenizer_config.json` next to it declares.
fn given_tokens(files: &[(&str, Vec<u8>)]) -> Result<GivenTokens> {
    let tokenizer = parsed(files, "tokenizer.json");
    let mut given: GivenTokens = match &tokenizer["model"]["vocab"] {
        Value::Object(vocab) => vocab
            .iter()
            .filter_map(|(token, id)| Some((id.as_u64()?, (token.clone(), false))))
            .collect(),
        // A unigram model lists `[piece, score]` in the order of the ids.
        Value::Array(vocab) => (0..)
            .zip(vocab)
            .filter_map(|(id, entry)| Some((id, (entry[0].as_str()?.to_owned(), false))))
            .collect(),
        _ => return unsupported("the given tokenizer.json has no vocabulary"),
    };
    for token in tokenizer["added_tokens"].as_array().into_iter().flatten() {
        if let (Some(id), Some(text)) = (token["id"].as_u64(), token["content"].as_str()) {
            given.insert(id, (text.to_owned(), true));
        }
    }
    let config = parsed(files, "tokenizer_config.json");
    let declared = config["added_tokens_decoder"].as_object();
    for (id, token) in declared.into_iter().flatten() {
        if let (Ok(id), Some(text)) = (id.parse(), token["content"].as_str()) {
            given.entry(id).or_insert_with(|| (text.to_owned(), true));
        }
    }
    Ok(given)
}

/// Refuse a tokenizer with ids that the embedding matrix has no row for. All
/// that can be checked when the GGUF has no vocabulary.
fn check_rows(given: &GivenTokens, rows: u64) -> Result<()> {
    match given.last_key_value() {
        Some((&id, (token, _))) if id >= rows => unsupported(format!(
            "the given tokenizer does not match the GGUF: token {id} is '{token}' in it, but the \
             embedding matrix has {rows} rows"
        )),
        _ => Ok(()),
    }
}

/// Whether the copied files bring a chat template along that the runtime can
/// use. Newer models keep it in a file of its own, which is easily left behind,
/// and some configs hold a list of named templates, which the runtime ignores.
fn has_chat_template(files: &[(&str, Vec<u8>)]) -> bool {
    let in_json = |name| {
        let template = &parsed(files, name)["chat_template"];
        template.as_str().is_some_and(|t| !t.is_empty())
    };
    let file = find(files, "chat_template.jinja").unwrap_or_default();
    in_json("tokenizer_config.json")
        || in_json("chat_template.json")
        || str::from_utf8(file).is_ok_and(|t| !t.trim().is_empty())
}

/// Whether one of the files says which token ends the text.
fn names_eos(files: &[(&str, Vec<u8>)]) -> bool {
    [
        ("config.json", "eos_token_id"),
        ("generation_config.json", "eos_token_id"),
        ("tokenizer_config.json", "eos_token"),
    ]
    .into_iter()
    .any(|(name, key)| !parsed(files, name)[key].is_null())
}

/// The contents of the file `name`.
fn find<'a>(files: &'a [(&str, Vec<u8>)], name: &str) -> Option<&'a [u8]> {
    let (_, contents) = files.iter().find(|(other, _)| *other == name)?;
    Some(contents)
}

/// The JSON file `name`, or null when there is none.
fn parsed(files: &[(&str, Vec<u8>)], name: &str) -> Value {
    let contents = find(files, name).unwrap_or(b"null");
    serde_json::from_slice(contents).unwrap_or_default()
}

fn warnings(
    options: &ConvertOptions,
    gguf: &GgufFile,
    model: &Model,
    vocab: Option<&Vocab>,
    tensor_types: &BTreeMap<GgmlType, usize>,
    files: &[(&str, Vec<u8>)],
) -> Result<Vec<String>> {
    let mut warnings = Vec::new();
    let unknown = model.unknown_keys(gguf);
    if !unknown.is_empty() {
        warnings.push(format!(
            "the converter does not know these metadata keys: {}. If one of them changes the \
             computation, the converted model is wrong",
            unknown.join(", ")
        ));
    }
    for (kind, count) in tensor_types {
        if kind.is_requantized() {
            warnings.push(format!(
                "{count} {kind} tensor(s) were quantized again at 8 bits, because MLX cannot \
                 store {kind} as it is"
            ));
        }
    }
    match vocab {
        None => warnings.push(
            "the file has no vocabulary, so nothing shows whether the given tokenizer is the \
             model's own"
                .into(),
        ),
        Some(vocab) if options.tokenizer.is_none() => {
            let unknown = vocab.unknown_settings();
            if !unknown.is_empty() {
                warnings.push(format!(
                    "the converter does not know these tokenizer settings: {}. If one of them \
                     changes how text is split, {HINT}",
                    unknown.join(", ")
                ));
            }
            if vocab.assumes_space_rule()? {
                warnings.push(format!(
                    "the file does not say where a space goes in front of the text. The converted \
                     tokenizer puts one at the start and after every special token, as llama.cpp \
                     does, which is wrong for some models, such as Mistral 7B v0.3 and \
                     CodeQwen1.5. To be sure, {HINT}"
                ));
            }
            if let Some(names) = gguf.strings("tokenizer.chat_templates")? {
                warnings.push(format!(
                    "only the default chat template was kept; the file also has: {}",
                    names.join(", ")
                ));
            }
        }
        // The given files are the model's own and need none of this.
        Some(_) => {}
    }
    if !names_eos(files) {
        warnings.push(
            "nothing names the token that ends a text, so an answer may only stop at its length \
             limit"
                .into(),
        );
    }
    Ok(warnings.into_iter().map(printable).collect())
}

fn to_text(value: &Value) -> Vec<u8> {
    // A `Value` has string keys only, so serializing it cannot fail.
    let mut text = serde_json::to_vec_pretty(value).expect("a JSON value serializes");
    text.push(b'\n');
    text
}

#[cfg(test)]
#[path = "convert_tests.rs"]
mod tests;
