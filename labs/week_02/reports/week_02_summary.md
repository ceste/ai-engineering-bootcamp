# Week 2 — Transformer Architecture
## AI Engineering & LLM Evaluation Bootcamp
**Completed:** 24 December 2026  
**Status:** Core implementation labs completed; evidence and limitations consolidated.

### Executive summary

Week 2 covered tokenization, embeddings, attention, Transformer blocks, language modeling, and architectural implications for evaluation. The practical work progressed from a miniature BPE tokenizer to a trainable, decoder-only language model with 296 parameters. The model learned three artificial training sequences and generated tokens autoregressively after its checkpoint was reloaded.

Key findings:
- Tokenization efficiency and coverage vary by language and tokenizer, independently of downstream model quality.
- Attention mixes token representations; different heads can produce different attention distributions.
- Residual connections, normalization, and FFNs transform representations inside a Transformer block.
- Training reduced average cross-entropy from 1.5509 to 0.1646, close to the theoretical lower bound imposed by ambiguous targets in this corpus.
- The model predicted different continuations for the same final token depending on its context. Successful reproduction of training examples does not establish generalization.
- These experiments motivate independent tokenizer, context sensitivity, ambiguity, generalization, and calibration evaluations for Sahabat-AI.

## 1. Deliverables and reproduction

The user's local repository is `/home/cst/repo/ai-engineering-bootcamp`. The following paths and results were reported by the user during the labs. The repository itself was not independently inspected or modified for this report.

| Deliverable | Repository-relative path | Status |
|---|---|---|
| Miniature BPE tokenizer | `labs/week_02/01a_bpe_tokenizer.py` | Executed |
| Multilingual tokenizer comparison | `labs/week_02/01b_tokenizer_comparison.py` | Executed |
| Tokenizer comparison data | `labs/week_02/reports/tokenizer_comparison.csv` | Reported output |
| NumPy self-attention | `labs/week_02/02_numpy_attention.py` | Executed, assertions passed |
| PyTorch multi-head attention | `labs/week_02/03_multihead_attention.py` | Executed, assertions passed |
| Miniature GPT architecture | `labs/week_02/lab04_tiny_gpt.py` | Executed, assertions passed |
| Training experiment | `labs/week_02/lab05a_train.py` | Executed, tracked update verified |
| Trained checkpoint | `labs/week_02/checkpoints/tiny_gpt.pt` | Save and reload reported |
| Autoregressive generation | `labs/week_02/lab05b_generate.py` | Executed |
| Week 2 consolidated report | `labs/week_02/reports/week_02_summary.md` | Suggested destination for this document |

Run existing scripts from the repository root using `uv run python labs/week_02/<script_name>.py`. Dependencies used: NumPy, PyTorch, and Transformers. The tokenizer comparison requires tokenizer assets, not model weights. The miniature Transformer was trained on CPU.

## 2. Tokenization comparison report

### 2.1 BPE implementation

Starting corpus: **low × 5, lower × 2, newest × 6, widest × 3**. The initial vocabulary comprised ten unique characters and an unknown-token marker.

BPE counted occurrences of ordered adjacent symbol pairs, weighted by word frequency. The first iteration selected `(e, s)` (frequency nine, tied with `(s, t)`); the chosen deterministic tie-breaking rule resolved the tie. The next merge formed `est`. Merges subsequently produced `lo`, `low`, and other units. After ten iterations, the unseen word `lowest` could be encoded as `low` + `est`.

After adding `lowest: 6` and allowing 100 iterations, the process stopped at 13 merges because no adjacent pairs remained in this small training corpus. It did not need to execute all 100 iterations. This illustrates why requested vocabulary size or merge count does not guarantee that further useful merges exist.

### 2.2 Multilingual experiment

Five equivalent sentences in English, Indonesian, and Mandarin were evaluated without special tokens. The aggregate results are below. Relative token count uses each tokenizer's English token count as its baseline.

| Tokenizer | Language | Tokens | Characters | Tokens/character | Relative token count | Unknown tokens |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-4B | English | 35 | 172 | 0.2035 | 1.00× | 0 |
| Qwen3-4B | Indonesian | 64 | 178 | 0.3596 | 1.83× | 0 |
| Qwen3-4B | Mandarin | 29 | 48 | 0.6042 | 0.83× | 0 |
| BERT multilingual cased | English | 40 | 172 | 0.2326 | 1.00× | 0 |
| BERT multilingual cased | Indonesian | 50 | 178 | 0.2809 | 1.25× | 0 |
| BERT multilingual cased | Mandarin | 48 | 48 | 1.0000 | 1.20× | 0 |
| BERT English uncased | English | 35 | 172 | 0.2035 | 1.00× | 0 |
| BERT English uncased | Indonesian | 70 | 178 | 0.3933 | 2.00× | 0 |
| BERT English uncased | Mandarin | 48 | 48 | 1.0000 | 1.37× | 30 |

Findings for this sample:
- Qwen used 83% more tokens for the Indonesian translations than the English originals.
- Multilingual BERT used 21.9% fewer Indonesian tokens than Qwen (50 vs. 64).
- Qwen used 39.6% fewer Mandarin tokens than multilingual BERT (29 vs. 48).
- English BERT emitted 30 unknown tokens among 48 Mandarin output tokens (62.5%). Fewer tokens are not evidence of better tokenization when information has been lost.
- No tokenizer won on all languages or metrics. The study compares tokenizer behavior, not BERT and Qwen's downstream language-model capabilities.

**Good-tokenizer criteria:** coverage/unknown rate; encode-decode fidelity relative to intended normalization; token count for matched content; efficiency disparity across languages; robustness to spelling, technical text, and code switching. Report vocabulary size and model-specific normalization separately. Validate downstream task quality independently.

**Limitations:** Only five sentence groups were tested. Token counts are sample-dependent. Character counts are not directly comparable proxies for linguistic information across writing systems. Round-trip fidelity, broader coverage, and statistical uncertainty were not measured. No general claim about tokenizer ranking or model intelligence is justified.

## 3. Architecture explanation and attention experiments

A decoder-only language model maps tokens to embeddings, adds positional information (in this implementation), runs causal Transformer blocks, projects final representations to vocabulary logits, and selects a next token.

`tokens → token IDs → token + position embeddings → [LayerNorm → causal attention → residual → LayerNorm → FFN → residual] → final LayerNorm → LM head → logits`

### 3.1 Single-head self-attention

For the artificial sequence `river bank`, the input was a 2×2 identity-like embedding matrix. Manually assigned Q/K/V projections produced:

| Stage | river query row | bank query row |
|---|---|---|
| Raw scores, QKᵀ | [1, 0] | [2, 0] |
| Scaled scores | [0.7071, 0] | [1.4142, 0] |
| After causal mask | [0.7071, −∞] | [1.4142, 0] |
| Attention weights | [1, 0] | [0.8044, 0.1956] |
| Weighted Value output | [0.8000, 0.2000] | [0.6827, 0.3173] |

The general mechanism is `softmax(mask(QKᵀ / sqrt(d_k))) V`. The mask is applied before softmax; future-token weights become zero. Weight rows sum to one, but the output vectors are not probability distributions.

### 3.2 Multi-head attention

The next lab increased the model dimension to 4, with two heads of dimension 2. Each head operates over both tokens, using different projected dimensions rather than different subsets of tokens.

| Head | Attention distribution for bank (river, bank) | Head output for bank |
|---|---|---|
| 1 | [0.8044, 0.1956] | [0.6827, 0.3173] |
| 2 | [0.1956, 0.8044] | [0.1978, 0.8022] |

Concatenating the two output vectors yields [0.6827, 0.3173, 0.1978, 0.8022]. The output projection W_O was initially an identity matrix for clarity; real attention uses learned projections. Both NumPy and PyTorch assertion checks passed.

The demonstrated attention patterns reflect manually chosen matrices, not learned semantic concepts. Attention weights describe information routing at a particular layer/head and do not establish causal importance for the final response.

### 3.3 Miniature GPT

| Configuration | Value |
|---|---:|
| Vocabulary | 6 tokens |
| Model dimension | 4 |
| Attention heads | 2 |
| Head dimension | 2 |
| FFN hidden dimension | 16 |
| Transformer blocks | 1 |
| Maximum sequence length | 8 |
| Trainable parameters | 296 |

Parameter count: token embeddings 24; learned positional embeddings 32; Q/K/V/O projections 64; FFN 128; three LayerNorms 24; LM head 24. The sum is 296. No linear biases or dropout were used. The LM head is not tied to the token embeddings.

The model uses pre-normalization, LayerNorm and GELU. This is a pedagogical GPT-style architecture, not an exact implementation of a production LLM (no RoPE, RMSNorm, grouped-query attention or KV cache in this code).

Example trace for the second token, `bank`, in the untrained model:

| Stage | Vector (rounded) |
|---|---|
| Combined token + position embedding | [1.9907, −0.5474, −1.1322, −1.9600] |
| First LayerNorm | [1.6287, −0.0916, −0.4880, −1.0491] |
| Attention output after W_O | [−0.0509, −0.1100, 0.2469, −0.3021] |
| First residual output | [1.9398, −0.6574, −0.8854, −2.2620] |
| Second LayerNorm | [1.5843, −0.1259, −0.2760, −1.1824] |
| FFN output | [−0.2527, −0.2872, −0.3602, −0.1030] |
| Second residual output | [1.6871, −0.9446, −1.2456, −2.3650] |
| Final LayerNorm | [1.6184, −0.1532, −0.3558, −1.1094] |

A residual adds a learned update to the original representation. The FFN runs independently on each token and uses a nonlinear activation between its 4→16 and 16→4 projections. Normalization changes the distribution of vector components, not the token ID. The LM head then yields one logit per vocabulary token for every input position.

## 4. Training and inference experiments

### 4.1 Training setup

Artificial corpus:
- `river bank water <eos>`
- `bank money flows <eos>`
- `river water flows <eos>`

Each sequence produced three shifted input/target positions: nine next-token predictions per full-batch update. The model was initialized with seed 42. Training used the SGD optimizer at learning rate 0.1 for 300 full-batch updates, with mean cross-entropy loss.

Initial mean loss: 1.5509. One tracked LM-head weight was verified using the gradient descent update:

`0.31039995 − 0.1 × (−0.18029305) = 0.32842925`.

The actual updated weight was 0.3284292519, consistent with the expected result within floating-point precision. Backpropagation calculates gradients; the optimizer uses those gradients to update parameters.

| Step | Mean training loss before update |
|---:|---:|
| 1 | 1.5509 |
| 50 | 0.4057 |
| 100 | 0.2355 |
| 150 | 0.1887 |
| 200 | 0.1745 |
| 250 | 0.1682 |
| 300 | 0.1647 |
| Final (after update) | 0.164615 |

Loss decreased approximately 89.4%; training perplexity (exp of mean loss) decreased from approximately 4.72 to 1.18. Perplexity is tokenizer-dependent and must be interpreted with a consistent tokenizer and dataset.

**Why loss does not reach zero:** identical initial input `river` has two equally represented targets (bank and water). Causal masking prevents the first token from using later tokens to distinguish the two training examples. Its optimal target distribution is 50/50. Assuming the other seven targets could be predicted perfectly, the theoretical lower bound on mean loss is 2 × ln(2) / 9 ≈ 0.1540. The final observed loss of 0.1646 is close to this bound.

### 4.2 Autoregressive inference

The checkpoint was reloaded and inference used greedy decoding (argmax), appending one token per forward pass, stopping at EOS or the context limit. No weights were updated.

| Prompt | Generated continuation | Probability of each selected token | Interpretation |
|---|---|---|---|
| river bank | water <eos> | 97.55%, 99.43% | Seen training continuation |
| bank | money flows <eos> | 97.88%, 99.29%, 99.68% | Seen training continuation |
| river | water flows <eos> | 50.36%, 99.24%, 99.53% | Greedy selection of one valid branch |
| water bank | water <eos> | 54.41%, 99.60% | Exploratory unseen combination, no gold reference |

Before training, the water probability after `river bank` was 22.38%; afterward it was 97.55%. In the trained model, `bank` alone led to money with 97.88% probability. The unseen `water bank` prompt assigned 54.41% to water and 36.28% to money. These demonstrate context-dependent probabilities but do not establish semantic understanding or correctness on unseen data.

The inference implementation recomputes the full context at every generation step; it has no KV caching. Output probabilities printed as 0.0000 can be small positive values rounded to four decimals.

## 5. Week 2 theory recap and architectural implications

| Module | Main takeaways |
|---|---|
| Tokenization | Ordered adjacent BPE merges; word/character/subword trade-offs; WordPiece and SentencePiece concepts; vocabulary, special tokens, IDs, multilingual token efficiency |
| Embeddings | Lookup instead of explicit one-hot multiplication; learned vectors; dimensionality; additive positional embeddings; cosine similarity is directional and does not prove factual equivalence |
| Attention | Shared Q/K/V projection weights across token positions; per-head projections; scaled dot products, softmax, masks; GQA shares KV across groups; KV caching and prefill/decode cost distinctions |
| Transformer blocks | FFN nonlinear transformation, residual updates, LayerNorm/RMSNorm, RoPE, decoder-only vs encoder-only vs encoder-decoder designs |
| Language modeling | Shifted targets, output projection, cross-entropy, backpropagation, optimization, token-by-token generation, greedy/sampling behavior |
| Evaluation implications | Supported context length is not reliable usable context; position effects, tokenization bias, model size vs task performance, attention visualization limitations; match evaluation to deployment use cases |

For dense full attention, doubling context length roughly quadruples attention score computation during prefill and doubles the score computation for one newly decoded token using a KV cache. These are attention-component scaling relationships, not guarantees of total runtime. KV cache memory depends on the number of layers, KV heads, head dimensions, token count, precision and batch size. The laboratory did not benchmark these complexity relationships or production models.

## 6. Transfer to the Sahabat-AI LLM evaluation framework

These are candidate evaluation components to discuss and design in the dedicated framework thread, not completed evaluation subsystems.

| Component | Proposed measurement | Design consideration |
|---|---|---|
| Tokenizer evaluation | Unknown rate; round-trip fidelity; tokens per matched content; Indonesian/English disparity | Diverse Indonesian languages/registers, code-switching, numeric and technical text; report tokenizer version, normalization and corpus composition |
| Context sensitivity | Correctness under controlled context changes | Hold question and relevant content constant where appropriate; distinguish contextual grounding from memorized answers |
| Long-context robustness | Accuracy by context length and evidence position | Use matched items and controlled distraction; report per-position results, worst-case and aggregate performance |
| Counterfactual factual/numeric grounding | Exact numerical correctness, units, and source alignment when evidence changes | Test paired examples, e.g. a refund amount changes while question wording stays fixed; semantic similarity alone is insufficient |
| Generalization | Performance on held-out, independently designed task examples | Avoid train/test contamination; separate exploratory prompts from scored benchmarks |
| Answer ambiguity | Acceptable-answer sets or rubric-based grading | Do not count an alternative valid answer as a failure; document acceptable variations and adjudication |
| Calibration | Relationship between confidence and correctness on a representative labeled set | High next-token probability is not equivalent to factual reliability; choose suitable confidence measures for sequence-level tasks |
| Production decoding | Greedy vs deployed sampling configuration, reliability across repeated runs | Fix/configure decoding settings, seeds where supported, prompt and model versions; report variance |
| Efficiency | Input/output tokens, time-to-first-token, decode throughput, memory, cost | Control hardware, context, batch size and inference settings; do not infer latency directly from token count alone |

This report records the evidence that motivates these components. The framework itself should specify test datasets, metrics, scoring contracts, thresholds, reproducibility, human review, and governance in a later design phase.

## 7. Completion and limitations

**Completed:** all six core practical objectives: implement tokenization; manual NumPy attention; multi-head PyTorch attention; build miniature GPT; train on a small corpus; generate text token by token. The delivered report consolidates the tokenizer comparison, architecture explanation, training and inference experiments, and evaluation takeaways.

**Not established:** generalization or real-world language competence; robust multilingual rankings; production inference performance; causal interpretability; calibrated confidence; tokenizer round-trip fidelity. No held-out quantitative evaluation or large-corpus benchmark was run. Optional mask-removal and output-projection ablations were suggested, but their execution was not confirmed.

**Evidence source:** terminal outputs supplied by the learner and numerical walkthroughs in the Week 2 conversation. Values are rounded unless stated otherwise. This report is a consolidation, not a new execution, repository audit, or external literature review.
