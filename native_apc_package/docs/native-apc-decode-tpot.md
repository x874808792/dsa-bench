# Native APC Decode TPOT benchmark (GLM-5.3, no KV offload)

This is an additive runner. It reuses the existing `scripts/benchmark.py` request and prompt-generation functions but does not change the original DSA+KVAF benchmark's default behavior.

## Test protocol

For each configured per-DP batch size `B`:

1. Generate `B` deterministic synthetic prompts of exactly 131,072 Token IDs. Within a DP rank, each request has a distinct leading token signature. The same variant is rebuilt deterministically for warm-up and measurement.
2. Concurrently send one warm-up request per prompt. Each warm-up asks for exactly one output token, which is enough to run Prompt Prefill and populate reusable Prefix KV Cache blocks.
3. Wait for every warm-up request to finish.
4. Concurrently send the same `B` prompts again, asking for 512 output tokens. Request IDs differ, but Prompt Token IDs are identical to the warm-up.
5. Require each measured request to report `usage.prompt_tokens_details.cached_tokens` and to satisfy `cached_tokens >= prompt_tokens - max_uncached_tokens` (default: 131,072 - 512 = 130,560).
6. After every measured request has emitted at least eight output tokens, calculate client-SSE TPOT samples only in the common window where all requests remain active.

The runner repeats a full concurrent warm-up wave before every batch-size level. It intentionally does not use the DSA-specific Prefix Cache capability probe or KVAF Catalog capacity validation.

## Files

Copy these into the existing repository:

- `scripts/benchmark_native_apc.py`
- `tests/test_benchmark_native_apc.py`

Keep the original `scripts/benchmark.py` beside the new script. The runner imports it as a module, so no edit to the original file is needed.

## Configuration

Merge `.env.native-apc.example` into the repository-root `.env` that `scripts/benchmark.py` reads. Do not blindly overwrite an existing `.env` used for other experiments.

Important values:

| Setting | Example | Meaning |
|---|---:|---|
| `SERVED_MODEL_NAME` | `glm-5.3` | Must match `/v1/models` exactly |
| `DATA_PARALLEL_SIZE` | `1` | Use 1 for exactly five total concurrent requests; otherwise `B` is per DP rank |
| `MAX_MODEL_LEN` | `132096` | Must match the server context limit |
| `MAX_NUM_BATCHED_TOKENS` | `4096` | Must match the serving configuration; also sets prompt chunk alignment |
| `MAX_NUM_SEQS` | `5` | Must be at least the largest tested batch |
| `MTP_NUM_SPECULATIVE_TOKENS` | `3` | Must reflect the target serving setup; it participates in prompt-length calculation |
| `A5_BENCH_OUTPUT_TOKENS` | `512` | Measurement output length |
| `A5_BENCH_REPEAT_PROMPT_PER_CARD` | `false` | Required: distinct prompt content within each DP rank |
| `A5_BENCH_PROMPT_VARIANT_STRIDE` | `5` | Must be at least the largest batch size |
| `A5_BENCH_PROMPTS_JSONL` | empty | Must remain unset; current JSONL mode intentionally reuses one prompt |
| `A5_BENCH_NATIVE_APC_DECODE_WARMUP_TOKENS` | `8` | Tokens each measured request must emit before TPOT timing starts |
| `A5_BENCH_NATIVE_APC_MAX_UNCACHED_TOKENS` | `512` | Allowed uncached prompt-token tolerance |
| `A5_BENCH_NATIVE_APC_EXPECTED_PROMPT_TOKENS` | `131072` | Fail if prompt calculation does not produce exactly 128 Ki tokens; set to 0 to disable this assertion |

With the example settings, the existing formula gives:

`floor((132096 - 512 - 3) / 4096) * 4096 = 131072` prompt tokens.

For only batch size 5, set `A5_BENCH_CAPACITY_PER_CARD_LEVELS=5`. To sweep 1, 2, 4, 5, use `A5_BENCH_CAPACITY_PER_CARD_LEVELS=1,2,4,5` and `MAX_NUM_SEQS=5`.

## Server preconditions

The server configuration is separate from the benchmark client's `.env`:

- Enable vLLM's native Prefix Caching (`--enable-prefix-caching` or the equivalent supported by the installed RC2 build).
- Do **not** configure KVAF, a KV-transfer connector, local/remote KV offload, or another offload path. This benchmark does not detect or disable server-side offload by itself.
- Enable prompt-token cache details if the installed build requires a flag such as `--enable-prompt-tokens-details`. Confirm the exact option with the installed `vllm serve --help`; the test deliberately fails closed if the response does not contain `usage.prompt_tokens_details.cached_tokens`.
- Keep the actual serving values for context length, max sequences, chunked-prefill budget, MTP, model revision, TP/DP, and graph settings aligned with the benchmark configuration.
- Run without unrelated traffic. Otherwise the scheduler may mix unrelated prefill/decode work into the same device steps.

Before a long run, verify that `curl http://127.0.0.1:8000/v1/models` reports the expected model and make one small streaming completion to confirm `cached_tokens` appears in usage. The actual test will also fail if cache telemetry is absent or the second wave does not hit the required amount.

## Run

From the repository root:

```bash
# First, run the unit tests.
python3 -m unittest discover -s tests -p 'test_benchmark_native_apc.py' -v

# Batch 5 only (requires .env A5_BENCH_CAPACITY_PER_CARD_LEVELS=5).
python3 scripts/benchmark_native_apc.py

# Or override the levels without editing .env.
python3 scripts/benchmark_native_apc.py --batch-sizes 1,2,4,5
```

Optional CLI overrides:

```bash
python3 scripts/benchmark_native_apc.py \
  --batch-sizes 5 \
  --decode-warmup-tokens 8 \
  --max-uncached-tokens 512 \
  --expected-prompt-tokens 131072
```

The output includes per-request `cached_tokens`, TPOT p50/p99, common measurement-window duration, and sample count. JSON is written under `scripts/result/native-apc-<timestamp>/summary.json`. A cache miss, missing cache telemetry, wrong prompt length, incomplete output, or empty common Decode window makes the level fail; do not interpret it as a valid TPOT result.

## Interpretation limits

The reported value is **client-SSE steady-state TPOT**. It begins only after every measured request has emitted at least eight tokens, which avoids the initial tail-recompute/first-token transition from the TPOT window. It does not prove that each worker Step was `DecodeOnly`: HTTP timing cannot establish device scheduler state, and SSE arrival may be buffered. If the requirement is strict per-step Decode TPOT, capture worker-side scheduler/forward telemetry or an NPU trace on the target vLLM-Ascend RC2 build.
