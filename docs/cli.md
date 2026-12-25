# Running models from the command line

How `mlxcel run`, `mlxcel generate` and `mlxcel inspect` resolve models, generate text and estimate memory, and how `mlxcel convert` turns a GGUF file into a checkpoint they accept. For a first run, see the [README quick start](../README.md#run-a-model). Use `mlxcel <command> --help` for every flag.

## Which command to use

| Command | Use it for |
|---|---|
| `mlxcel run` | Interactive chat, or one reply with `-p` that matches the server's output |
| `mlxcel generate` | One-shot generation directly on the engine, without the server request path |
| `mlxcel inspect` | A read-only memory estimate before loading a model |
| `mlxcel convert` | Turning a GGUF file into an MLX checkpoint |

## Model names

`run` takes the model as its first argument. `generate`, `serve` and `inspect` take it through `-m`. All of them accept:

- a local checkpoint directory;
- a Hugging Face `owner/name` repository ID;
- a bare name, which resolves under `mlx-community`. Set `MLXCEL_DEFAULT_ORG` to use another organization.

`mlxcel run` without a model uses `mlx-community/gemma-4-e2b-it-4bit`.

## Output length and reasoning

Without `-n` (`--max-tokens`), generation continues until EOS or the effective context limit.

`run` and `generate` hide the reasoning of thinking-capable checkpoints. Pass `--show-reasoning` to display it without the raw marker tokens. See [CLI reasoning display](supported-models.md#cli-reasoning-display---show-reasoning).

## `mlxcel run`

`run` is a client of the server engine. It starts the `mlxcel-server` model worker in-process (one slot, no HTTP listener) and sends each turn through the `/v1/chat/completions` request path, so `mlxcel run -p` and the server give the same output for the same request.

### Chat commands

| Input | Effect |
|---|---|
| `/clear` | Start a new conversation |
| `/image <path>` | Attach an image to the next message |
| Ctrl-C | Stop the current reply; press it again to quit |

The whole conversation is sent again every turn. `/image` and `--image` therefore refuse an image that would take the conversation over the server's per-request image cap (16 by default). Use `/clear` to start over.

### Sampling

Sampling flags map to the server options of the same name, such as `--temp`, `--top-k`, `--repeat-last-n`, `--frequency-penalty`, `--dry-sequence-breaker` and `--stop`. With none given, sampling is greedy unless the checkpoint's `generation_config.json` sets a sampler.

## `mlxcel generate`

`generate` is the raw-completion client of the same batch-native engine (`mlxcel_core::engine::DirectEngine`). The rendered prompt goes straight to prefill and decode, with the same sampler, finish step and lookahead pipeline as the server's single-sequence row. `MLXCEL_FORCE_SYNC` turns the pipeline off.

## `mlxcel convert`

`convert` turns a GGUF file into an MLX checkpoint directory, which every other command takes as its model:

```bash
mlxcel convert -m Qwen3-0.6B-Q5_K_M.gguf -o models/qwen3-0.6b
mlxcel run models/qwen3-0.6b
```

The GGUF is all it needs. The configuration, the tokenizer and the chat template are rebuilt from its metadata. The output directory must not exist yet, and it only appears once the conversion has succeeded. If you interrupt the command, delete the `.<name>.partial-<pid>` directory it leaves next to the output.

Where MLX has a format with the same group size, the quantized values are carried over instead of being quantized again:

| GGUF tensors | In the checkpoint |
|---|---|
| Q4_0, Q4_1, Q4_K | 4-bit affine, same codes |
| Q5_0, Q5_1, Q5_K | 5-bit affine, same codes |
| Q8_0 | 8-bit affine, same codes |
| IQ4_NL, IQ4_XS | 8-bit affine, the integers that the codes stand for |
| Q6_K | Decoded and quantized again at 8 bits, which the command reports |
| F16, BF16, F32 | float16 |

In a Q4_K, Q5_K or IQ4_XS tensor, the scale of a group (and its minimum, for the first two) is the product of a shared float16 and a 6-bit number. MLX stores the product itself, rounded to float16, which moves it by at most 0.05% for finite products in range. Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 and IQ4_NL weights are exactly the same.

A `Q4_K_M` or `Q5_K_M` file mixes these types, and `config.json` records the bit width of every module that differs from the rest. MLX stores a 16-bit scale and a 16-bit bias for every 32 weights, so the checkpoint is larger than the GGUF: by about 5% for a `Q8_0` file and 10 to 20% for `Q4_K_M` and `Q5_K_M`. A `Q6_K` file grows by about 35%, to the size that `Q8_0` gives, so start from the `Q8_0` file when there is one. IQ4 tensors double in size, because their values are unevenly spaced and need 8 bits to stay the same. Some files, such as the `UD-Q4_K_XL` ones, hold a few of them; for a file made of nothing else, a 4-bit MLX build of the model is the better choice.

What the command does not handle, it refuses with a reason:

- **Architectures.** Dense text models with the `llama`, `qwen2` or `qwen3` architecture, which covers Llama, Mistral, Qwen2, Qwen2.5 and Qwen3 and models derived from them. Mixture-of-experts, vision and embedding models are refused, and so are YaRN RoPE scaling and attention over a sliding window that is shorter than the context.
- **Tensor types.** Q2_K, Q3_K, IQ1 to IQ3 and other types with smaller groups or codebooks.
- **Split files.** Join them first with `llama-gguf-split --merge`.
- **Tokenizers.** A GGUF only names the rule that splits text ahead of the merges. `convert` knows the rules of Llama 3, Mistral's Tekken, Qwen2 and Qwen3, DeepSeek-R1-Distill-Qwen and SmolLM, and it rebuilds SentencePiece vocabularies such as Llama 2's. For any other, pass `--tokenizer <dir>` with the original model's `tokenizer.json` and the files next to it. A tokenizer with other tokens or merges than the GGUF is refused. When the GGUF has no vocabulary to compare it with, the command warns that nothing was checked. A chat template that is missing there is taken from the GGUF, and so are the BOS and EOS tokens that it refers to when neither `tokenizer_config.json` nor `special_tokens_map.json` mentions them.

Two details can differ from the original model, because older GGUF files do not record them. SentencePiece vocabularies then get a space in front of the text at the start and after every special token, as in llama.cpp. That is right for most models, but Mistral 7B v0.3 only adds one at the start and CodeQwen1.5 adds none. The command warns when a file is likely to be affected, and `--tokenizer` keeps the original rule. The sampling defaults of `generation_config.json` are only there when the GGUF stores them.

Not every command follows all of these defaults. `run`, `generate`, `serve` and `mlxcel-server` use the temperature, top-k and top-p of the file, but only `serve` and `mlxcel-server` use its min-p, and none of them uses its repetition penalty. When a converted model asks for one that is left out, `convert` prints the flags to pass: `--min-p`, and `--repetition-penalty` for `run` and `generate` or `--repeat-penalty` for `serve` and `mlxcel-server`.

## Speculative decoding

| Command | Flag | Drafts with |
|---|---|---|
| `run` | `--draft-model` | A drafter served through the server's DFlash and MTP paths; add `--draft-kind dflash` or `mtp` when the drafter does not declare its kind |
| `generate` | `--draft-model` | An MTP drafter, a DFlash drafter on a target with an offline round loop, or an ordinary smaller checkpoint that shares the target's tokenizer (`--draft-kind full-model`, auto-detected) |
| `generate` | `--prompt-lookup` | Earlier text in the context; needs no drafter and works with any model |

`mlxcel-server` also serves the smaller-checkpoint pairing. See [Speculative-decoding acceptance](speculative-acceptance.md) for the acceptance rules and routing.

To split the GLM-4.7-Flash MTP block out of a raw checkpoint into a standalone 4-bit drafter and pair it with a `glm4_moe_lite` target:

```bash
mlxcel split-mtp -m models/glm-4.7-flash-bf16 -o models/glm-4.7-flash-mtp-4bit --q-bits 4
mlxcel generate -m models/glm-4.7-flash-4bit --draft-model models/glm-4.7-flash-mtp-4bit -p "Hello"
```

## Runtime modifiers

`mlxcel generate` also supports load-time and decode-time modifiers shared with the server:

- `--surgery <file.yaml>` (or `MLXCEL_SURGERY`): apply YAML-defined weight edits at load time. See [Runtime model surgery](model-surgery.md).
- `--adapter <dir>`: fuse a LoRA adapter at load time. See [LoRA adapters](lora.md).
- `--lang-bias <entries>` / `--lang-bias-config <file.yaml>`: suppress or promote language token sets during sampling. See [Language bias](lang-bias.md).

## Memory estimates

```bash
# Estimate without loading the model.
mlxcel inspect -m gemma-4-E2B-it-qat-4bit --max-tokens 32768

# The same estimate as JSON, in bytes.
mlxcel inspect --json -m gemma-4-E2B-it-qat-4bit --max-tokens 32768

# Stop before generation if the model and KV cache are not expected to fit.
mlxcel generate -m gemma-4-E2B-it-qat-4bit -p "Hello" -n 32768 --estimate-memory
```

`inspect --json` prints one JSON object with:

- sizes in bytes: `weights_bytes`, `kv_bytes_total`, `activation_bytes`, `backend_inflight_bytes` (ROCm builds only, otherwise 0), `headroom_bytes`, `budget_bytes` and `total_bytes`;
- the verdict, `fits`;
- the input flags;
- per-token FP16 and INT8 KV rates, when the model config exposes KV geometry. TurboQuant per-token sizes are `null` because the estimator does not model them yet.
