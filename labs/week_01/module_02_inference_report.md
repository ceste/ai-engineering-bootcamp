# Local inference benchmark for support ticket triage

19 December 2026 · Week 1, Module 2

**Decision.** Start development with `qwen3:4b-instruct`, thinking disabled, temperature 0 and a 4,096-token context. Retain `qwen3:8b` as a quality benchmark. Revisit the choice after measuring routing and escalation errors on held-out tickets.

## Environment and method

Linux Mint 22.2, Python 3.12.3, Ollama 0.18.2, NVIDIA RTX 5060 Laptop GPU (8 GB), driver 580.178.04. Model IDs below are local digest prefixes. All three models used Q4_K_M weights.

| Tag | ID | Role |
|---|---|---|
| qwen3:4b-instruct | 0edcdef34593 | Development baseline |
| qwen3:4b | 359d7dd4bcda | Thinking-only 4B variant |
| qwen3:8b | 500a1f067a9f | Same weights tested with thinking on and off |

## Streaming performance

Script 10 requested an explanation of classification in about 80 words. Each model ran once after unloading and 20 times warm, sequentially, using the same prompt, temperature 0, seed 42, thinking off, 4,096 context and 160 output tokens maximum. The 4B model ran first. TTFT approximates time to the first nonempty streamed text chunk. Rates are means of per-request generation rates from Ollama. P95 uses nearest rank.

| Measurement | 4B Instruct | 8B |
|---|---:|---:|
| Cold load duration | 1.620 s | 1.382 s |
| Cold TTFT | 1.696 s | 1.482 s |
| Cold total latency | 4.217 s | 5.918 s |
| Cold prompt tokens/s | 1,410.31 | 780.60 |
| Cold generation tokens/s | 32.49 | 15.64 |
| Warm mean TTFT and first answer | 87 ms | 139 ms |
| Warm mean total latency | 2.888 s | 4.081 s |
| Warm median | 2.892 s | 4.016 s |
| Warm P95 | 2.986 s | 4.409 s |
| Warm range | 2.760–2.997 s | 3.925–4.463 s |
| Warm generated tokens per request | 81 | 58 |
| Warm generation tokens/s | 29.18 | 14.81 |
| Warm successful requests | 20/20 | 20/20 |
| Warm truncations | 0 | 0 |

4B generated 1.97 times as many tokens per second and completed 29.2% sooner on average despite generating 23 more tokens per request. Answer quality and word count were not scored. The 8B mean latency rose from 3.978 s in runs 1–5 to 4.339 s in runs 16–20 with constant output length. The cause is unknown.

## Classification diagnostics

Script 08 used one ambiguous ticket and four sampling configurations. With a 16-token limit, the 4B Thinking variant produced zero valid labels in 40 attempts. A separate diagnostic confirmed a length stop at 16 tokens. Instruct returned technical in all 40 attempts. No approved label was available for this ticket.

Script 09 used three simple labeled tickets, a 1,024-token cap and preloaded models. All 12 predictions matched the labels with no truncation.

| Configuration | Mean generated tokens | Mean latency |
|---|---:|---:|
| 4B Instruct | 2.0 | 0.138 s |
| 4B Thinking | 556.3 | 19.262 s |
| 8B thinking off | 2.0 | 0.182 s |
| 8B thinking on | 145.3 | 9.642 s |

Thinking increased 8B latency roughly 53-fold on these examples. The 4B comparison also changed model weights. Three tickets cannot establish general accuracy.

## GPU memory

Incremental GPU memory was measured after preloading, relative to an unloaded baseline for each run. The 4B measurements apply to the Thinking variant only.

| Context | 4B Thinking | 8B |
|---:|---:|---:|
| 4,096 | 3,168 MiB | 5,482 MiB |
| 8,192 | 3,776 MiB | 6,062 MiB |
| 16,384 | 4,952 MiB | 6,386 MiB |

At 16,384 tokens Ollama reported 16% CPU and 84% GPU for 8B. All other measured placements were fully on GPU.

## Reproduction and limitations

From the repository root with Ollama running and the listed models installed, verify IDs with `ollama list`. Run the scripts sequentially with no competing inference jobs.

```bash
uv sync --locked
uv run --locked python labs/week_01/09_thinking_comparison.py
uv run --locked python labs/week_01/10_inference_benchmark.py
```

The table uses the recorded terminal summaries. Identical prompts may benefit from caching. A single cold trial and 20 warm trials per model give preliminary estimates. Repeat with varied tickets, alternate model order, capture GPU temperature and clocks, and save per-request metrics before setting service targets.
