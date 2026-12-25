// The audit tests state what a conversion has to guarantee, one cause each.
// Their messages quote what came out instead.

/// The complete `tokenizer.json` of [`tiny_model`], which the tokenizers crate
/// can load, unlike [`own_tokenizer`].
fn complete_tokenizer() -> Value {
    Run::new(&tiny_model("llama")).json("tokenizer.json")
}

/// The ids that this `tokenizer.json` gives `text`.
fn encode(tokenizer: &[u8], text: &str) -> Vec<u32> {
    let tokenizer = tokenizers::Tokenizer::from_bytes(tokenizer).unwrap();
    let encoding = tokenizer.encode(text, false).unwrap();
    encoding.get_ids().to_vec()
}

/// `eos_token_id` of the JSON file `name`, which is one id, a list or absent.
fn eos_ids(run: &Run, name: &str) -> Vec<u64> {
    match &run.json(name)["eos_token_id"] {
        Value::Array(ids) => ids.iter().filter_map(Value::as_u64).collect(),
        id => id.as_u64().into_iter().collect(),
    }
}

/// `field` of the `config.json` that was written (null when it lacks the
/// field), or `None` when the file was refused.
fn accepted_with(run: Run, field: &str) -> Option<Value> {
    if run.result.is_err() {
        run.refusal();
        return None;
    }
    Some(run.json("config.json")[field].clone())
}

/// The control. Nothing is wrong here, so everything the other audit tests look
/// at has to come out right.
#[test]
fn audit_control_a_sound_model_with_its_own_tokenizer_is_accepted() {
    let dir = tempfile::tempdir().unwrap();
    let tokenizer = to_text(&complete_tokenizer());
    fs::write(dir.path().join("tokenizer.json"), &tokenizer).unwrap();
    let run = Run::with_tokenizer(&tiny_model("llama"), Some(dir.path().to_path_buf()));
    let warnings = &run.result.as_ref().unwrap().warnings;
    assert!(warnings.is_empty(), "{warnings:?}");

    let config = run.json("config.json");
    assert_eq!(config["rms_norm_eps"], 1e-5);
    assert_eq!(config["rope_theta"], 10000.0);
    assert_eq!(config["sliding_window"], Value::Null);
    for name in ["config.json", "generation_config.json"] {
        assert_eq!(eos_ids(&run, name), [6], "{name}");
    }
    assert_eq!(run.file("tokenizer.json"), tokenizer);
    assert_eq!(encode(&tokenizer, "ab"), [3]);
}

/// The id is a number of its own in the metadata. It does not take the
/// vocabulary to know it.
#[test]
fn audit_a_declared_eos_survives_a_missing_vocabulary() {
    let dir = tempfile::tempdir().unwrap();
    // Not one of the names in `END_OF_GENERATION`, so only the number can tell.
    let mut tokens = TOKENS.map(str::to_owned).to_vec();
    tokens[6] = "<|stop|>".into();
    let b = tiny_model("llama").set("tokenizer.ggml.tokens", Meta::Strs(tokens));
    let tokenizer = Run::new(&b).file("tokenizer.json");
    assert_eq!(encode(&tokenizer, "<|stop|>"), [6]);
    fs::write(dir.path().join("tokenizer.json"), tokenizer).unwrap();
    let b = b
        .unset("tokenizer.ggml.tokens")
        .set("tokenizer.ggml.eos_token_id", Meta::U32(6));
    let run = Run::with_tokenizer(&b, Some(dir.path().to_path_buf()));
    let warnings = &run.result.as_ref().unwrap().warnings;
    let config = eos_ids(&run, "config.json");
    let generation = eos_ids(&run, "generation_config.json");
    assert!(
        config.contains(&6) || generation.contains(&6),
        "the GGUF declares EOS 6, but config.json has {config:?} and generation_config.json has \
         {generation:?}; warnings: {warnings:?}"
    );
}

/// Equal vocabularies do not make equal tokenizers: without the merge, the same
/// text becomes other ids than the model was trained on.
#[test]
fn audit_a_tokenizer_that_lacks_a_merge_of_the_gguf_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let original = complete_tokenizer();
    let mut unmerged = original.clone();
    unmerged["model"]["merges"] = json!([]);
    let expected = encode(&to_text(&original), "ab");
    let given = encode(&to_text(&unmerged), "ab");
    assert_eq!(expected, [3]);
    assert_eq!(given, [0, 1]);

    fs::write(dir.path().join("tokenizer.json"), to_text(&unmerged)).unwrap();
    let run = Run::with_tokenizer(&tiny_model("llama"), Some(dir.path().to_path_buf()));
    let accepted = run
        .result
        .is_ok()
        .then(|| encode(&run.file("tokenizer.json"), "ab"));
    assert_eq!(
        accepted, None,
        "a tokenizer that encodes 'ab' as {given:?} was taken for that of the GGUF, which encodes \
         it as {expected:?}"
    );
}

/// A sliding window changes which tokens attention sees, so a warning is not
/// enough. This only looks at `config.json`: whether the runtime applies the
/// field to a model of this type is not visible from here.
#[test]
fn audit_a_sliding_window_is_kept_or_refused() {
    let b = tiny_model("llama").set("llama.attention.sliding_window", Meta::U32(1024));
    let run = Run::new(&b);
    let warnings = run
        .result
        .as_ref()
        .map(|report| report.warnings.clone())
        .unwrap_or_default();
    let accepted = accepted_with(run, "sliding_window");
    assert!(
        accepted.as_ref().is_none_or(|window| *window == 1024),
        "the GGUF has a sliding window of 1024, but the file was accepted with {accepted:?} in \
         config.json; warnings: {warnings:?}"
    );
}

#[test]
fn audit_a_negative_rms_epsilon_is_refused() {
    let b = tiny_model("llama").set("llama.attention.layer_norm_rms_epsilon", Meta::F32(-1.0));
    let accepted = accepted_with(Run::new(&b), "rms_norm_eps");
    assert_eq!(accepted, None, "accepted with this rms_norm_eps");
}

#[test]
fn audit_a_rope_base_of_zero_is_refused() {
    let b = tiny_model("llama").set("llama.rope.freq_base", Meta::F32(0.0));
    let accepted = accepted_with(Run::new(&b), "rope_theta");
    assert_eq!(accepted, None, "accepted with this rope_theta");
}

/// An empty directory is refused when it is there from the start, because it
/// can be a mount point. One that appears during the conversion is no different.
#[cfg(unix)]
#[test]
fn audit_an_empty_directory_that_appears_meanwhile_is_not_replaced() {
    use std::os::unix::fs::MetadataExt;

    let root = tempfile::tempdir().unwrap();
    let input = root.path().join("in.gguf");
    fs::write(&input, tiny_model("llama").bytes()).unwrap();
    let output = root.path().join("out");
    let options = ConvertOptions {
        input,
        output: output.clone(),
        tokenizer: None,
    };
    // Tells the directory made here from another one of the same name.
    let inode = || fs::metadata(&output).ok().map(|m| m.ino());
    let mut created = None;
    let result = convert(&options, |_, _| {
        if created.is_none() {
            fs::create_dir(&output).unwrap();
            created = inode();
        }
    });
    assert!(created.is_some(), "the callback made the directory");

    let refused = result.is_err();
    let kept = inode() == created;
    let mut entries: Vec<_> = fs::read_dir(&output)
        .into_iter()
        .flatten()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    entries.sort();
    assert!(
        refused && kept && entries.is_empty(),
        "refused: {refused}, the empty directory is still the same one: {kept}, it now holds \
         {entries:?}"
    );
}
