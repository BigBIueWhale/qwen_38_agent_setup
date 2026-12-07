# Qwen4-35B-A3B versus the Qwen3.8-27B deployment: what it solves, what it does not

Status: current as of 2026-12-07. The bottom lines are in §7. What is still
awaited, and what each answer would change, is in §8.

Date of investigation: 2026-12-07. Every claim below cites the file or source it
was read from. "Derived" means computed from shapes/config by arithmetic, not
measured on a GPU. No GPU was available to this investigation; nothing here was
run on an RTX 5090.

## Where this stands

Planning assumptions used throughout:

- an NVFP4 (4-bit) KV cache;
- one RTX 5090 per server;
- where two 5090s are discussed for this deployment, two *separate* servers
  joined by 1 GbE, each holding a full copy of the weights.

### What we know (read from checkpoints and code)

- **Qwen4-35B-A3B** is released (2026-12-03).
  - 1,048,576-token context natively.
  - 10 sparse-attention layers with 2 KV heads each. At 6,080 bytes per token
    in NVFP4, the whole 1M window is 5.94 GiB by tensor shapes, or 8 GiB by
    vLLM's figure (§2).
- **Qwen's own FP8 checkpoint does not fit one 5090** (36.96 GiB on the GPU).
  Community expert-only 4-bit checkpoints do, at about 23 GiB (§3).
- **TurboQuant cannot run on Qwen4's attention in vLLM**, and is not needed
  (§2.4).
- **Two separate servers can serve one agent together by splitting the
  model's layers between them** (pipeline parallelism). vLLM supports this for
  Qwen4 in code (`5c1eb11cb3`), and it sends only 16 KB per token between the
  servers. Splitting one conversation's history *by tokens* is refused, and so
  is shipping cache between servers (§3.5).
- **Qwen4-27B is not released.** transformers already contains a dense `qwen4`
  model type whose docs load `Qwen/Qwen4-27B`, with no n-gram table and
  "Checkpoint not public" (§4.1).
- **The tool-call XML format is unchanged.** This repository's parser fixes are
  still needed, and none are upstream (§5).

### What we understand (derived, or measured by others)

- **Qwen4-35B-A3B on one 5090, NVFP4 cache, vision on at full size: about
  0.63–0.8M tokens.**
  - Vision stays on, at this repository's 16.7 MP image limit.
  - Nearest measurement: 633,600, with one 16.7 MP image allowed and 16
    sequences.
  - Running one user instead of 16 sequences frees about 0.9 GiB, which gives
    the upper end, about 0.8M.
  - The effect of this repository's 15-image limit is not measured.
  - **One 5090 does not reach the native 1M with vision on at full size.**
    - Only text-only (992k) or images capped at 4.2 MP (860k) come close.
  - Other caches, with vision on: FP8 about 0.27–0.36M, BF16 about 0.13–0.18M
    (both derived from the measured text-only figures, §3.4).
  - Today's Qwen3.8 deployment: 262,144 with TurboQuant K8V4, vision on. That
    cache is not full precision either.
- **Qwen4-27B on one 5090, NVFP4 cache** (estimate):
  - **about 350k tokens** (range about 255k–420k) if it keeps Qwen3.8-27B's 4
    KV heads per attention layer;
  - **about 700k** (range about 500k–820k) if it has 2 KV heads like the 35B
    (§4.2).
- **Two separate servers, two ways** (§3.5):
  - **As two independent copies**, each with all the weights: two pools of
    about 0.63–0.8M tokens (vision on), about 1.3–1.6M in total. Each pool is
    shared by the agents on its server, and no agent exceeds its server's pool.
  - **As one engine with the layers split between them** (pipeline
    parallelism): each server holds half the weights and the cache of its 5
    attention layers. That gives the **full 1,048,576 per agent with vision on
    at full size**, even with a BF16 cache.
    - In NVFP4 the shared pool is about 5–6M tokens, for many agents.
    - Supported in vLLM's code, not yet reported by anyone on 5090s; prefill
      sends about 16 GiB per million tokens across 1 GbE (about 2.5 min).
- **The 4-bit training claim is likely, not proven.**
  - vLLM and SGLang say Qwen4-35B-A3B was trained for a 4-bit cache, and both
    act on it in code.
  - Qwen has never said so.
  - If the claim is true, NVFP4 is the model's native precision, not a
    compromise (§2.2).

### What we are waiting for

In short:

- Qwen4-27B and its config, especially the KV-head count;
- Qwen's word on the 4-bit cache, or the §2.2 test run on the 5090;
- long-context benchmarks for the 35B;
- vLLM's RTX 5090 path to mature;
- an official 4-bit checkpoint;
- context parallelism for Qwen4's attention, which the two-server idea needs.

§8 lists each item with what would settle it and what it would change here.

## Sources actually read

| Source | Revision / date | What was read |
|---|---|---|
| `Qwen/Qwen4-35B-A3B` (HF) | `849378c8db0d4537b7c6731738147378729d8920`, created 2026-12-03T02:45Z, last modified 2026-12-04T04:11Z | `README.md`, `README-tokenizer.md`, `config.json`, `generation_config.json`, processor configs, `encoding_qwen4.py`, `tokenization_qwen4.py`, `qwen4_detector.py`, `tokenizer-compat/chat_template.jinja`, `tiktoken.model`, the safetensors index and **all 33 safetensors headers** (exact tensor shapes and dtypes) |
| `Qwen/Qwen4-35B-A3B-FP8` (HF) | `4d35041fcd017a5608bd83bb65388757919d029c` | same files; `quantization_config`; all 33 safetensors headers |
| `vllm-project/vllm` `main` | `a43016526df7be761f82ed02cb6a0cfaf0d52264` (2026-12-06) | `vllm/models/qwen4_exp/**`, `vllm/renderers/qwen4.py`, `vllm/parser/qwen4.py`, `vllm/tool_parsers/qwen4_engine_tool_parser.py`, `vllm/v1/hisparse/**`, `vllm/config/{attention,engram,kv_transfer,vllm}.py`, `docs/features/engram.md`, `recipes/models/Qwen/Qwen4-35B-A3B.yaml`, commit history of all of these |
| This repository | `master` at `061834cb861c2786554fc937573176737c3b9e8a` | `README.md`, every file in `docs/`, `config.json`, `chat_template.jinja`, `config/runtime-v1.sh`, the patch list, the requirements transcript |
| `huggingface/transformers` `main` | `fbdb715` (2026-12-05) | `models/qwen4`, `models/qwen4_moe`, `models/qwen4_exp`, `docs/source/en/model_doc/qwen4*.md`, `cache_utils.py` QSA cache |
| `ggml-org/llama.cpp` `master` | `56354d9` | `src/models/qwen4exp.cpp`, `conversion/qwen4exp.py`, hybrid indexer memory, KV-type checks |
| `sgl-project/sglang` | `main` `cbf69f1`; day-0 PR #55182 head | `models/qwen4_exp.py`, `mem_cache/qsa_kv_pool.py`, the FP4 KV and Qwen4 parser PRs |
| vLLM launch post | `vllm-project.github.io/_posts/2026-12-04-qwen4-35b-a3b.md` | full text |
| TechPrototyper card | `huggingface.co/TechPrototyper/Qwen4-35B-A3B-NVFP4-W4A16-vllm` | full text: build, measurements, run command |
| SGLang FP4 reference | `main` `cbf69f1`: `python/sglang/kernels/ops/quantization/fp4_fake_quant.py`, `…/attention/dsv4/fp4_rope_fake_quant.py` | the exact 4-bit rounding SGLang applies to Qwen4's K/V (§2.2) |
| vLLM commit authorship | `937ab3837e` (#71659), `4f086f584` (#72087), `67664d0bfc` (#71737) | authors and co-authors of the Qwen4 code and recipe (§2.2) |
| `Qwen/Qwen4-35B-A3B` discussions | Hugging Face API, all 115 threads | titles; threads #59 and #81 in full (§2.2) |
| Reached through search or a research sub-agent (second-hand, marked where used) | 2026-12-07 | vLLM PRs/issues #72026, #72074, #72161, #72239, #72244, #72288; `aeternums/qwen4-35b-dual-rtx5090`; `B0dre/qwen4-35b-a3b-single-5090`; ModelOpt PR #2663; llm-compressor PR #3621; the Qwen3.8-Flash-Next tech report; TurboQuant (arXiv 2504.19874, vLLM PR #38479); on the 4-bit training claim: the agihunt.info headline (body unreachable), inference.rs issue #1149, the `primitive-ai/Qwen4-35B-A3B-NVFP4` card, NVIDIA's NeMo-RL quantization-aware RL guide |

## 1. What Qwen4-35B-A3B actually is (from the checkpoint, not the press)

The card and `config.json` agree; the safetensors headers make the parameter
split exact.

| Property | Qwen3.8-27B (this repo) | Qwen4-35B-A3B |
|---|---|---|
| Kind | dense, 27B | MoE, 256 experts, 8 routed + 1 shared, expert width 512 |
| Hidden size / layers | 5120 / 64 | 2048 / 40 |
| Layer pattern | 16 x (3 Gated DeltaNet + 1 full attention) | 10 x (3 Gated DeltaNet + 1 **Qwen Sparse Attention (QSA)**) |
| Attention heads | 24 Q / 4 KV, head 256 | 16 Q / **2 KV**, head 256 |
| Attention reads per query | every previous token | an indexer picks **2,048 tokens** (512 groups of 4) per query, plus the open group |
| Indexer | none | MQA: 4 query heads, 1 key head, dim 128; one compressed key per 4 tokens |
| Residual | ordinary | 4-branch hyper-connections, rank-256 mixers |
| Extra memory | none | 20.48B-parameter n-gram embedding: 128 shards of 1,250,028 x 128 = 160,003,584 rows of width 128 (bigram and trigram x 8 hash heads, about 10M rows each; 16 looked-up rows concatenate to 2048), injected at layer index 1, looked up, never multiplied |
| MTP | yes (repo disables it) | 1 layer, own QSA layer and own 256-expert MoE |
| Native context | 262,144 (1M only by static YaRN) | **1,048,576 natively**, `rope_type: default`, no YaRN |
| Vision tower | 27 layers, 1152 wide | identical geometry (27 layers, 1152 wide), output 2048 |
| Image processor limits | `longest_edge` 16,777,216 | identical `longest_edge` 16,777,216 / `shortest_edge` 65,536 |
| Vocabulary | 248,320 (padded) | the same BPE (`tokenization_qwen4.py`: "Qwen3.8 BPE") |
| RMSNorm | offset `(1 + w)` | **still offset `(1 + w)`** (`GemmaRMSNorm` for hc, q/k, indexer norms in vLLM) |

Exact parameter and byte split, summed from all 33 safetensors headers of each
repository (derived by `scripts`-style header reads, no weights downloaded):

| Component | Parameters | BF16 repo | FP8 repo |
|---|---:|---:|---:|
| Routed experts (40 layers) | 32.212B | 64.425 GB | 32.220 GB (FP8, 128x128 blocks) |
| N-gram table | 20.481B | 40.961 GB | 20.480 GB (FP8) |
| Gated DeltaNet | 1.012B | 2.023 GB | 2.023 GB (BF16) |
| `lm_head` / `embed_tokens` | 0.509B each | 1.017 GB each | BF16 |
| Vision tower | 0.447B | 0.893 GB | BF16 |
| Hyper-connections | 0.343B | 0.686 GB | BF16 |
| QSA attention + indexer | 0.286B | 0.571 GB | BF16 |
| Shared experts + routers | 0.147B | 0.294 GB | BF16 |
| MTP layer | 0.859B | 1.718 GB | 0.913 GB |
| **Total** | **56.823B** | **113.647 GB** | **60.157 GB** |

The official FP8 checkpoint quantizes only the routed experts and the n-gram
table; attention, Gated DeltaNet, shared experts, routers, hyper-connections,
embeddings and vision stay BF16 (`quantization_config.modules_to_not_convert`).
GPU-resident bytes for it are 60.157 − 20.480 = **39.68 GB**, which is the
recipe's "39.7 GB" (`recipes/models/Qwen/Qwen4-35B-A3B.yaml`).

Provenance note: `tiktoken.model` differs byte-for-byte between the two Qwen
repositories (SHA-256 `0962a705…7315` in BF16, `8dde380a…3cdd` in FP8), but the
decoded vocabularies are identical (248,044 entries, same ranks). The BF16
copy simply has CRLF line endings — exactly 248,044 extra bytes. Harmless to the
model, but any manifest that pins tokenizer hashes (as this repo does) must pin
the copy actually mounted.

## 2. The 1M context and the KV cache

The million tokens are native: `max_position_embeddings` 1,048,576, plain RoPE
with theta 10,000,000, and no YaRN. Qwen3.8-27B reached 1M only through static
YaRN, which this repository rejected (README, "KV cache, context length, and
VRAM"). Each QSA query reads at most 2,048 selected tokens, plus up to 3 tokens
of its own unfinished group of 4. Up to 2,051 visible tokens the selection
covers everything, so attention is exactly dense. Above that, the main attention
read per query stops growing with context. Only the indexer scan still grows,
and it is cheap: 4 heads over one 128-dim key per 4 tokens.

There is no forced sink window and no forced local window. The query's own
completed group is read only if the indexer scores it into the top 512. This
holds in transformers (`select_compression_indices`), llama.cpp
(`build_qsa_sel`) and SGLang alike.

On quality evidence: the architecture's tech report (Qwen3.8-Flash-Next, the
same QSA design) gives RULER 93.00 for QSA against 90.08 for full attention at
512K–1M, and MRCR 8-needle 26.44 against 20.71 at 1M. For the 35B itself, Qwen
publishes no long-context benchmark. Third parties report only single needles:
3/3 at 836k on a 5090 (TechPrototyper), 939k with a q4_0 cache on a W7800, and
multi-needle at 1,048,576 on Strix Halo (Hugging Face discussions #56 and #68;
the last reports "mixed task success" on harder tasks). Native 1M context is
real in the architecture. That *this checkpoint* reasons well at 1M is not yet
shown by any benchmark.

### 2.1 What the cache holds per token (from vLLM's allocations)

vLLM stores, for every QSA layer and every token, the full post-RoPE K and V of
both KV heads — sparse attention reduces what each query *reads*, not what is
*kept* — plus one compressed indexer key per 4 tokens
(`vllm/models/qwen4_exp/common/qsa_indexer.py`, `QSACompressedKeyCache`,
`tokens_per_state=compress_ratio`). The raw-key ring is a fixed per-request
handful of rows (`QSARawKeyCache`, power of two ≥ 4 + speculative tokens).

| Main K/V format | Bytes per head per token | Main K/V, 10 layers x 2 heads | Indexer (FP8, no scales) | Per token |
|---|---:|---:|---:|---:|
| BF16 | 512 | 20,480 | 320 (BF16 index: 640) | 20,800 (21,120) |
| FP8 e4m3 | 256 | 10,240 | 320 | 10,560 |
| NVFP4 (E2M1 + one E4M3 scale per 16) | 144 (`nvfp4_kv_cache_full_dim`: 128 + 16) | 5,760 | 320 | **6,080** |

Totals (GiB = 2^30 bytes), main K/V plus FP8 indexer:

| Context | Qwen4 NVFP4 | Qwen4 FP8 | Qwen4 BF16 (BF16 index) | Qwen3.8 TurboQuant K8V4 (this repo) | Qwen3.8 BF16 |
|---:|---:|---:|---:|---:|---:|
| 262,144 | 1.484 | 2.578 | 5.156 | **6.0625** | 16.000 |
| 1,048,576 | **5.938** | 10.313 | 20.625 | 23.125 | 64.000 |

So the whole native million-token window in Qwen4's own cache format costs
slightly *less* than this repo's 262,144-token TurboQuant cache does today.
vLLM's own launch post gives "8 GiB of NVFP4 cache per 1M-token context"
(`vllm-project.github.io/_posts/2026-12-04-qwen4-35b-a3b.md`) without a
breakdown. The tensor shapes give 5.94 GiB for the main model and 6.53 GiB with
the MTP draft layer (+608 B/token, +0.59 GiB at 1M); what makes up the rest of
vLLM's 8 GiB is not stated. Treat 5.94 GiB as the floor and 8 GiB as vLLM's own
planning figure. Measured capacity also falls short of per-token arithmetic: the
SM 12.0 NVFP4 PR (#72087) is reported to give 1.32x the KV tokens of FP8, not the
1.74x that 6,080 versus 10,560 B/token implies (second-hand, through search; the
PR page itself was not reachable from this session).

Gated DeltaNet state is constant per sequence: 30 layers x 32 heads x 128 x 128
x fp32 = 60 MiB of recurrent state, plus 2.8 MiB of fp32 convolution state, so
62.8 MiB per sequence. llama.cpp allocates exactly this
(`llama-hparams.cpp`), and SGLang's recipes halve the recurrent part with
`--mamba-ssm-dtype bfloat16`.

### 2.2 Was it trained for a 4-bit cache? Review of the evidence

The claim matters more than any other in this report. If it is true, a 4-bit
cache is this model's native precision, and the 1M window costs 6–8 GiB. If it
is false, a 4-bit cache is a post-training compromise like TurboQuant, only
cruder.

**Verdict: likely, not proven.** Two inference teams with launch-day access say
it and act on it in code, one of them in a way that only makes sense if it is
true. Qwen itself has never said it in public. And the exact rounding both
engines use is a stock recipe that already ships in both codebases for other
models, so it may be an assumption rather than Qwen's specification.

#### What Qwen says: nothing

- Neither model card mentions QAT, FP4, NVFP4 or the KV cache's precision.
  Neither does `config.json`, `generation_config.json` or the tokenizer README
  (all searched).
- The architecture's tech report (Qwen3.8-Flash-Next) does not mention it
  either.
- The checkpoints carry no KV scale tensors: no `k_scale`, `v_scale` or
  `kv_scale` among 1,466 BF16 and 64,361 FP8 tensor names. That is neutral. The
  quantizer below computes its scales on the fly and needs none.
- None of the 115 discussions on the Hugging Face repository asks Qwen about it.
- A news piece is headlined "Is Qwen4-35B-A3B QAT-trained for 4-bit KV cache?
  vLLM docs say yes, Alibaba is silent" (agihunt.info; its host was unreachable
  from this session, so only the headline was read).

#### What vLLM says and does

- **Says**, in two places:
  - recipe: "trained with quantization-aware training for a native NVFP4 KV
    cache";
  - launch post: "Qwen4 is trained for an NVFP4 KV cache", crediting the Qwen
    team with "working with us on day-0 support".
- **Who wrote it.** The code came in commit `937ab3837e` ("[Model] Add Qwen4
  MoE", #71659), authored by vLLM and AMD contributors. No co-author has an
  Alibaba address. By contrast, the Qwen3.8-Flash-Next support was written from
  an `@alibaba-inc.com` address. Publicly, the words are vLLM's.
- **Does: a per-checkpoint gate.** The 4-bit QSA cache is refused for every
  architecture except `Qwen4MoeForConditionalGeneration`. That includes
  Qwen3.8-Flash-Next, which has the same attention design. A gate on the
  checkpoint, not the architecture, suggests vLLM was told something about
  *this model's* training.
- **Does: a dedicated quantizer.** For other models vLLM's generic NVFP4 cache
  uses a per-tensor global scale and an error-minimising "4-over-6" scale search
  (#45187). For Qwen4 it wrote a separate, plainer quantizer, `_store_qat_row`:
  - one E4M3 scale per 16 values, equal to amax/6 clamped to [2⁻⁹, 448];
  - round-to-nearest-even onto the E2M1 grid;
  - no global scale.

  Choosing a less accurate but specific rounding is what one does to reproduce a
  training recipe.
- **Does: reads the 4-bit cache in prefill too.** The forward path stores K/V
  in 4 bits and then attends over the stored cache, in prefill and decode alike
  (`nvidia/qsa.py`, `forward`). So prompt log-likelihoods measured on vLLM
  reflect the 4-bit cache. The test below relies on that.

#### What SGLang says and does (a second team, launch-day PRs, not yet merged)

- **Says**: PR #55684, "Qwen4 is trained with FP4 KV". It makes its
  `fp4_e4m3_block16` cache the default on Blackwell.
- **Does, the strongest single piece of evidence**: in PR #55182, when Qwen4 is
  served with a BF16 cache, SGLang still rounds K and V through FP4 before
  attention (`qwen4_exp.py`, `kv_fp4_quant`, lines 2119–2122 and 2242–2244 on
  the PR head). It does this only for Qwen4 model types.
  - Deliberately adding 4-bit rounding noise to a full-precision path only makes
    sense if the model is known, or measured, to expect it.
- **But the rounding is borrowed.** SGLang's round-trip calls
  `fake_quant_compressed_kv`, whose module says "Pure-torch FP4 fake
  quantization for DeepSeek-V4.1". It computes exactly vLLM's rule: amax/6 to
  E4M3, clamp [2⁻⁹, 448], round-half-even E2M1.
  - The same constants appear in vLLM's DeepSeek-V4.1 and MiniMax-M3 code. So
    the two engines' agreement does not prove a shared Qwen specification.
  - Both may have applied the recipe the industry already uses for 4-bit
    caches. Qwen may well have trained with that same recipe; nothing public
    says so.

#### Measurements: consistent with the claim, and unable to decide it

- TechPrototyper:
  - GSM8K 294 with the 4-bit cache against 295 with FP8, the same weights;
  - needle 3/3 at 836k with the 4-bit cache.
- A model that was *not* trained for 4-bit could also pass these short or
  single-fact tests.
- No public perplexity or KL comparison of BF16, FP8 and 4-bit caches exists for
  this model. inference.rs issue #1149 lists one as "to find out".
- NVIDIA's NeMo-RL guide reports that 4-bit K/V has degraded training quality in
  its experiments. A 4-bit cache is not free for models that were not trained
  for it, which is why the question matters.

#### The reference implementation does not do it

transformers, merged with Qwen staff copied on the PR, keeps K/V in BF16 with no
FP4 round-trip. So does llama.cpp. That is weak evidence against: reference code
often leaves training-only fake-quantization out.

#### What would settle it: a one-afternoon test on the 5090

A model trained against one specific 4-bit rounding should tolerate *that*
rounding better than a *different* 4-bit rounding with equal or smaller error. A
model that is merely robust should degrade in proportion to the error, whatever
the rounding. That is the fingerprint.

1. Fix an evaluation set: a few hundred natural-text and code documents of
   8k–32k tokens, plus a handful above 128k, where the attention layers matter
   most.
2. Score every document's tokens with vLLM prompt log-probabilities. Use the
   same weights and the same pinned vLLM commit in five configurations:
   - **A** `--kv-cache-dtype bfloat16`;
   - **B** `fp8`;
   - **C** `nvfp4`, the claimed trained rounding;
   - **D** BF16 plus a fake round-trip through a *different* 4-bit rounding
     with error at most C's: MXFP4-style per-32 power-of-two scales, or C's
     grid with the 4-over-6 scale search;
   - **E** BF16 plus a fake round-trip through C's exact rounding, as SGLang
     does.

   D and E need a few lines added to vLLM's BF16 store path.
3. Measure each rounding's mean squared error on the same K/V activations, to
   confirm D's error is no larger than C's.
4. Compare mean log-likelihood per token against A, with paired bootstrap
   confidence intervals.

How to read the result:

- **Trained for it:** C ≈ E ≈ A, and possibly slightly better than A, while D
  is clearly worse than C despite its equal or smaller error.
- **Merely robust:** C and D degrade by amounts that track their errors.
- **Either way, the run answers the practical question:** what the 4-bit cache
  costs this model, in numbers, on this repository's own hardware.

#### What it means here

- If the claim holds, the 4-bit cache is the right choice on vLLM, not a
  compromise. vLLM's BF16 path does *not* round, so it is the configuration
  that departs from training. BF16 is more precise, but not what the attention
  was trained against.
- If the claim fails, 4-bit is a cruder post-training cache than this
  repository's K8V4. In that case only FP8, about 440k on one card, or BF16,
  about 220k, would clearly be at least as faithful as today's cache.
- Until the test is run, plan as if it is true, but do not treat it as proved.

### 2.3 Support on the RTX 5090 (SM 12.0)

NVFP4 KV for QSA on SM 11x–12x landed in vLLM `main` on **2026-12-06**
(`4f086f584`, "[Qwen4Exp] Support the NVFP4 KV cache for QSA on SM11x-12x",
#72087), one day before this investigation. It is a Triton kernel
(`ops/qsa_nvfp4_triton.py`, `cvt.rn.f16x2.e2m1x2` decode) selected when the
device capability is ≥ 11.0; the capability gate is
`cap < (8, 9) or cap.major > 12` → refused. The recipe still lists only
datacenter Blackwell, Hopper, RTX PRO 6000 (also SM 12.0, verified 2026-12-06,
`0193fcf33`) and GB10; a GeForce 5090 is not a listed configuration.

### 2.4 TurboQuant on Qwen4: not legitimate, not available, not needed

- **Not available.** The QSA backend accepts exactly `auto`, `bfloat16`, `fp8`,
  `fp8_e4m3`, `nvfp4` and raises `NotImplementedError` for anything else
  (`Qwen4ExpQSABackend.supported_kv_cache_dtypes`, `Qwen4ExpQSAImpl.__init__`,
  `Qwen4ExpQSAAttention.__init__`); a checkpoint `kv_cache_scheme` is refused too
  ("Qwen4Exp QSA does not support KV quantization"). TurboQuant's attention
  backend (`vllm/v1/attention/backends/turboquant_attn.py`) is a dense
  full-attention backend; it has no indexer, no top-k block selection and no
  QSA cache layout, so it cannot serve these layers.
- **Not legitimate, if the training claim holds.** TurboQuant is a
  post-training cache quantizer. vLLM and SGLang say Qwen4's attention was
  trained against NVFP4-rounded K/V; Qwen has not confirmed it (§2.2). If it
  was, replacing that rounding with a different quantizer replaces the trained
  arithmetic with an untrained one — exactly the class of substitution this
  repository refuses everywhere else. If it was not, TurboQuant is still
  unavailable here, and NVFP4 and FP8 remain the only small formats.
  The indexer's selection uses its own compressed-key cache, so a TurboQuant main
  cache would not even be the thing deciding *which* tokens are read.
- **Not needed.** TurboQuant K8V4's 388 bytes per head per token is 2.7x the
  NVFP4 cache's 144. Applied to Qwen4 it would cost 8,080 B/token (7.89 GiB at
  1M) versus 6,080 (5.94 GiB): bigger *and* off-distribution. The reason this
  repository adopted TurboQuant — that a BF16 cache could not hold a useful
  context next to the weights — disappears: the full BF16 cache for the whole
  1M window is 20.6 GiB, and NVFP4 is 5.9 GiB.

### 2.5 Full-precision KV without VRAM: HiSparse

vLLM has a second way to hold a long QSA context: HiSparse
(`vllm/v1/hisparse/**`, `qsa_hisparse.py`, `HiSparseConfig`: "HiSparse DSA and
QSA KV offloading"). The complete K/V lives in a pinned host pool
(`HiSparseConnector` with `host_pool_gib`) and the GPU holds a per-request hot
buffer of one top-k per decode query plus LRU slack; decode rows are mirrored to
host during the forward. It works with BF16 and FP8 QSA caches only — "QSA NVFP4
does not support HiSparse" — and not with pipeline parallelism or full CUDA
graphs. It is the one way a BF16 cache for the full 1M window (20.6 GiB) could
be served next to the weights on a single 32 GB card, at the cost of host RAM and
PCIe traffic for missed rows. No SM 12.0 measurement of it exists in the tree.

## 3. Could one RTX 5090 run it? Two?

### 3.1 The arithmetic for one card (derived)

All figures in GiB. The card total is this repository's own `nvidia-smi` reading
(32,607 MiB, README). Weight sizes are summed from the safetensors headers in §1.
"NVFP4 experts" means 32.212B routed-expert parameters at 0.5625 bytes each
(E2M1 plus one E4M3 scale per 16), with everything else left in BF16 as shipped.

| Item | GiB |
|---|---:|
| RTX 5090 total | 31.84 |
| Official FP8 checkpoint, GPU-resident part | **36.96**: does not fit even with no cache |
| Official BF16 checkpoint, GPU-resident part | 67.69 |
| NVFP4 experts, rest BF16, no MTP layer | **22.93** |
| the same with the BF16 MTP layer loaded | 24.53 |
| Left after 22.93 GiB of weights | 8.91 |
| Full 1M cache, NVFP4: shape floor / vLLM's figure | 5.94 / 8 |
| Full 1M cache, FP8 | 10.31 (does not fit) |
| Gated DeltaNet state, per sequence | 0.06 |

The derived 22.93 and 24.53 GiB match what the two community NVFP4-expert
checkpoints report on the GPU: TechPrototyper, 23.1 GiB, run without MTP; and
RadixArk through vLLM, 24.81 GiB, with MTP.

So one 5090 can hold the full million-token window only under these conditions:

- the routed experts are at 4 bits, which today means a community checkpoint
  (Qwen ships BF16 and FP8 only);
- the cache is NVFP4;
- MTP is off, or the context shrinks to pay for it;
- the 20.48 GB n-gram table stays off the GPU.

No other combination fits.

### 3.2 What has actually been measured on one 5090 (community, not reproduced here)

| Source | Weights | Cache | Context | Speed, one stream |
|---|---|---|---|---|
| TechPrototyper card ([HF](https://huggingface.co/TechPrototyper/Qwen4-35B-A3B-NVFP4-W4A16-vllm)), read directly | NVFP4 W4A16 experts, MSE-chosen scales | NVFP4, no MTP, text only, 8 seqs | 992k (max 1,024,320) | 181 tok/s |
| same | same | NVFP4, no MTP, images (4.2 MP cap) + video, 16 seqs | 860k (max 865,920) | 178 tok/s |
| same | same | as above, image size uncapped (16.7 MP) | max 633,600 | – |
| same | same | NVFP4, MTP n=1, text only | 592k | 225 tok/s |
| same | same | FP8, text only | 440k | 182 tok/s |
| vLLM PR [#72244](https://github.com/vllm-project/vllm/pull/72244), open (second-hand) | RadixArk NVFP4 W4A4 experts | NVFP4, FP8 indexer, MTP 3 | 498,304 | 244 tok/s (1k in / 1k out) |
| [B0dre](https://github.com/B0dre/qwen4-35b-a3b-single-5090) (own engine, GGUF, second-hand) | GGUF | int8 | 512K (1M passes a needle, ~7 min to first token) | 452–478 tok/s |

Quality checks on the TechPrototyper build, which are the only ones read
first-hand:

- needle-in-a-haystack 3/3 at 836k tokens;
- GSM8K 294/300, the same items the official FP8 checkpoint solves;
- tool calls 14/14 on their own 7-scenario suite.

The card is candid that these small suites "detect gross regressions; they
cannot prove equivalence" and that no perplexity or KL was measured. For the
RadixArk W4A4 build, vLLM issue #72288 reports a KL divergence of 0.0721 against
BF16 (second-hand), cut by about 40% when the experts run weight-only.

### 3.3 What that means for this repository's profile on one card

- **Weights.** The single-card path requires a community 4-bit expert
  checkpoint, or one this repository builds itself.
  - Both community builds quantize *only* routed experts and leave every norm as
    shipped. The offset-norm hazard therefore does not arise in them: the
    pre-quant scale folding that ModelOpt PR #2663 fixes concerns AWQ-style
    exports into `(1 + w)` norms.
  - A repository-owned export would still have to prove that, as it did for
    Qwen3.8.
  - TechPrototyper's build is deterministic from Qwen's revisions and uses no
    calibration data. It takes only ModelOpt's packing class. Of the community
    builds, it is the closest to this repository's provenance rules.
- **Images.** This repository admits 15 images of up to 4096 x 4096 (16.7 MP).
  - With one 16.7 MP image allowed, vLLM's startup reservation already cuts the
    5090's context to 633,600 tokens (TechPrototyper; 37%).
  - The effect of 15 such images on that reservation was not measured.
  - Running one sequence instead of 16 returns 15 x 62.8 MiB = 0.92 GiB, about
    160k NVFP4 tokens. Expect roughly 0.63–0.8M tokens with this repository's
    image limits on one card. That range is an estimate, not a measurement.
- **Host memory.**
  - The FP8 n-gram table is 20.48 GB. By default vLLM keeps it in pinned host
    RAM; `--engram-config '{"disk_offload":true}'` streams it from disk instead
    (TechPrototyper runs it this way).
  - PR #72244's run used 43 GiB of host RAM.
  - Issue #72161 reports about 18 GiB of extra pinned host RAM at 1M with the
    default `max-num-seqs` (second-hand).
  - The lookup depends only on token IDs, so moving the table off the GPU
    changes speed, not results.
- **MTP versus context.** MTP n=1 gives +24% single-stream speed for −40% context
  (TechPrototyper). On one card you choose one or the other. This repository runs
  Qwen3.8 without MTP today.
- **Software.**
  - The NVFP4 QSA cache on SM 12.0 reached vLLM `main` on 2026-12-06 (§2.3).
  - The recipe's `vllm/vllm-openai:qwen4` image is a moving tag of unstated
    source commit. TechPrototyper ran the NVFP4 cache on a 5090 with it.
  - Under this repository's rule of pinning a commit, the pin must contain
    `4f086f584`. It must not rely on that tag.
  - The FlashInfer 0.7.6.post1 wheels reportedly lack the needed kernels (#72026).
  - The b12x MoE backend reportedly crashes with MTP (#72239).
  - Both of those reports are second-hand.
- **Startup behaviour.** TechPrototyper warns not to set
  `--gpu-memory-utilization`, because that image's "extensible KV cache already
  takes all memory". This repository's own KV accounting (`--kv-cache-users 1`,
  profiled bound) would have to be re-derived from scratch for the hybrid
  GDN + QSA + n-gram layout.

### 3.4 Cache format versus context on one 5090

The model that exists, Qwen4-35B-A3B, on one card with about 23 GiB of 4-bit
expert weights:

| Cache format | Context on one 5090 | Source |
|---|---:|---|
| Cache format | **Vision on, 16.7 MP images (this repository's profile)** | Text only | Images capped at 4.2 MP | Source |
|---|---:|---:|---:|---|
| BF16 (full precision) | about 0.13–0.18M | about 220k | – | derived: half the FP8 figure (21,120 versus 10,560 B/token), less the vision reservation |
| FP8 | about 0.27–0.36M | 440k | – | text only measured (TechPrototyper); vision-on derived |
| NVFP4 (the format vLLM and SGLang say it was trained for; Qwen has not confirmed, §2.2) | **about 0.63–0.8M** | 992k | 860k | measured (TechPrototyper): 633,600 with one 16.7 MP image allowed and 16 sequences; the upper end assumes one user |
| *Today: Qwen3.8-27B, TurboQuant K8V4 (8-bit keys, 4-bit values)* | *262,144* | – | – | *this repository, vision on* |

How the vision-on figures follow from TechPrototyper's measurements:

- Allowing one 16.7 MP image cuts the NVFP4 pool from about 5.8 GiB (text only,
  8 sequences) to about 3.6 GiB (16 sequences).
- About 0.5 GiB of that is the extra sequences' Gated DeltaNet state. The rest,
  about 1.7 GiB, is vLLM's startup reservation for encoding the largest allowed
  image.
- That fixed reservation is subtracted from the FP8 and BF16 pools the same way.
- A single user returns about 0.9 GiB of per-sequence state, which gives the
  upper end of each range.
- With 15 images allowed, the reservation is not measured. vLLM profiles the
  largest single item, so it should not multiply by 15, but this has not been
  checked (§8, item 10).

**With vision on at full size, one 5090 does not reach the native 1,048,576
tokens in any cache format.** The full window with vision on needs a second
5090: either split by layers across two separate servers (pipeline
parallelism, §3.5 (c)) or in the same machine (§3.6). This repository's cache
today is not full precision either: it is K8V4.

### 3.5 Two RTX 5090s in two separate servers, over 1 GbE

The setup: two computers, each with one 5090, joined by 1 GbE. There are three
ways to use both cards. Only the third gives one agent more than one card's
worth of context.

#### (a) Two independent copies: each server holds all the weights

This is the setup as first proposed. Each server runs its own engine with a
complete copy of the weights.

- The two servers do **not** pool their caches. Each agent's cache lives in one
  server's GPU memory.
- With vision on at full size, each server holds about 0.63–0.8M tokens in NVFP4
  (§3.4).

**Many agents.** Each server's NVFP4 pool holds about 0.63–0.8M tokens *in
total* with vision on, and every agent placed on that server draws from it. So
one server holds, for example:

- one agent at about 0.7M;
- four agents at about 170k each;
- eight agents at about 80k each.

Each active agent also costs 62.8 MiB of Gated DeltaNet state, about 10.8k
NVFP4 tokens' worth. That is why the total shrinks as agents are added.

Two servers give about 1.3–1.6M tokens in total. No single agent can exceed its
server's pool.

When a server's pool is full, vLLM preempts a request and later recomputes its
prefill. No host-RAM spill exists for the NVFP4 QSA cache: HiSparse is BF16/FP8
only, and the KV connector is refused. At several hundred thousand tokens that
recompute takes minutes.

Agents on the *same* server can share identical prompt prefixes through prefix
caching. Moving an agent between servers means re-sending its history and
recomputing it.

#### (b) Splitting one conversation's history across servers: refused

- vLLM refuses to split one sequence's cache by tokens for this attention type:
  - "Qwen4Exp QSA does not support context parallelism" (`nvidia/qsa.py`,
    lines 772–777);
  - "… does not support decode context parallelism" (line 434).
- Shipping cache between machines through a KV connector (LMCache, NIXL and the
  like) is declared unsupported for QSA: `supports_kv_connector() → False`.
- SGLang `main` does not serve Qwen4. llama.cpp has no multi-machine context
  split for it.

Building it would be feasible in principle: about 10 small network round trips
per token. Nobody has done it.

#### (c) Splitting the model's layers across servers: pipeline parallelism, supported

vLLM's Qwen4 model declares pipeline-parallel support:

- `SupportsPP`, `make_layers` and `PPMissingLayer` in `nvidia/model.py`;
- commit `5c1eb11cb3` (2026-10-27): "Allow pipeline parallelism for Qwen4Exp PLE
  models and their MTP drafter" (#60234);
- the MTP drafter runs as a single stage (`663daccfb9`).

The only Qwen4-related refusal under pipeline parallelism found in the code is
the optional Engram `peer_group_size` sharing (`config/engram.py`).

How it divides the work:

- Server 1 runs the first 20 layers, with the embeddings, the vision tower and
  the n-gram table lookup.
- Server 2 runs the last 20 layers and the output head.
- Each server loads **half the weights**, not a full copy. Both can still keep
  the full checkpoint on disk and switch back to setup (a) at will.
- Each server holds the cache for **its own 5 attention layers**.

**What crosses the network.** Only one hidden state per token per stage
boundary: `hidden_size x hc_count` = 2048 x 4 values in BF16 = **16 KB per
token** (`make_empty_intermediate_tensors`, `nvidia/model.py`).

- **Decode:** a few small messages per generated token. That adds well under a
  millisecond on 1 GbE to a ~5.5 ms token. With one agent the two halves run one
  after the other, so single-stream speed stays near one card's (about 180
  tok/s, less the network hops). With many agents both cards stay busy.
- **Prefill:** 1M tokens x 16 KB = 16 GiB across the link, about 2.5 minutes at
  1 GbE, partly overlapped with compute. A 10 GbE link would make this
  negligible.

**Memory, per server** (derived; 4-bit expert build, about 11.5 GiB of weights
per server; vision reservation about 1.7 GiB, on server 1 only):

| Cache format | Bytes per token per server (5 attention layers) | Per server at 1M | Full 1M with vision on? |
|---|---:|---:|---|
| NVFP4 | 2,880 + 160 = 3,040 | 2.97 GiB | **yes, easily** |
| FP8 | 5,120 + 160 = 5,280 | 5.16 GiB | yes |
| BF16 (full precision) | 10,240 + 320 = 10,560 | 10.31 GiB | yes, about 25 GiB used on server 1 |

With Qwen's own FP8 weights (about 18.5 GiB per server), NVFP4 and FP8 caches
still fit at 1M with vision on: about 24.7 GiB used on the first server in NVFP4.
BF16 would be at the edge. **So pipeline parallelism also lets two separate
servers run Qwen's own FP8 checkpoint, with no community or self-built quant.**

**Many agents under (c).** Server 1, the tighter one, has about 17 GiB left
after weights, vision reservation and working memory. In NVFP4 that is a pool of
about **5–6M tokens** shared by all agents, each up to the native 1,048,576.

- Splitting layers stores no weight twice, and each server keeps only half of
  each token's cache.
- So two servers hold several times what two independent copies (a) hold.

**Unverified.** No one has reported Qwen4 pipeline parallelism across two 5090
servers. Multi-node vLLM needs Ray (or vLLM's multi-node launcher) and NCCL over
plain TCP on 1 GbE; both work but must be set up and tested. The open SM 12.0
bugs in §3.3 apply.

A single machine holding both cards can use tensor parallelism instead (§3.6).
Over 1 GbE tensor parallelism is far too slow: two network all-reduces per layer
per token, and gigabytes per prefill chunk. Pipeline parallelism is the way to
use two separate servers as one.

### 3.6 Two RTX 5090s in one machine (derived, plus second-hand reports)

Under tensor parallelism of 2, each card holds one of the two KV heads, but the
indexer's single key head is replicated on both. The official FP8 checkpoint's
GPU-resident 36.96 GiB splits to about 18.5 GiB per card. That is a little more
in practice, because the vision tower and norms are replicated.

| Cache format | Per card, bytes per token | Per card at 1M | Fits beside ~18.5 GiB of FP8 weights? |
|---|---:|---:|---|
| NVFP4 + FP8 indexer | 3,200 | 3.13 GiB | yes, with room for MTP |
| FP8 + FP8 indexer | 5,440 | 5.31 GiB | yes |
| BF16 + BF16 indexer | 10,880 | 10.63 GiB | arithmetically yes, about 2–3 GiB left per card; unmeasured |

The official BF16 checkpoint (67.69 GiB) does not fit on two cards.

Reports (second-hand, through search):

- vLLM TP2 with the official FP8 weights and the NVFP4 cache runs (#72026).
- An SGLang TP2 recipe with RadixArk weights serves 1M, with the pool capped at
  2,293,760 tokens to avoid OOM.
  - Speed: 373 / 1,194 / 1,875 / 2,695 tok/s at 1 / 4 / 8 / 16 concurrent
    requests.
  - No P2P ([aeternums/qwen4-35b-dual-rtx5090](https://github.com/aeternums/qwen4-35b-dual-rtx5090)).
  - SGLang `main` cannot serve Qwen4 at all yet. This runs from the open day-0
    PRs (#55182, #55674–#55676, #55684) or the `lmsysorg/sglang:qwen4` image.
- Issue #72074: illegal memory access with TP2 on two SM 12.0 cards (5060 Ti).

What the second card buys:

- **Qwen's own FP8 weights** instead of a community 4-bit expert build;
- MTP and the full 1M window together;
- headroom for this repository's 15-image limit;
- a real choice of FP8 or even BF16 cache.

What it costs:

- GeForce cards have no P2P, so every layer's all-reduce crosses host PCIe;
- TP-specific bugs on SM 12.0 are still open;
- the second card itself.

Pipeline parallelism instead of TP removes the per-layer all-reduce, but
HiSparse does not support it.

## 4. The future Qwen4-27B

**Qwen4-27B does not exist as a released model.** Everything in §4.2 is a guess
at a model nobody outside Qwen has seen, made by assuming it looks like
Qwen3.8-27B. Treat it as an order of magnitude, not a plan.

### 4.1 What exists

Qwen has published nothing about a Qwen4-27B. The 35B card says only that "the
Qwen4 open model series is now on its way". `Qwen/Qwen4-27B` answers HTTP 401,
but so does an invented repository name, so that proves nothing. The
"Qwen4-27B" repositories from other accounts are placeholders.

The concrete trace is in transformers. PR
[#51678](https://github.com/huggingface/transformers/pull/51678) was merged on
2026-12-03. It adds a **dense** `qwen4` model type beside `qwen4_moe`. Read at
transformers `fbdb715`, it contains:

- `docs/source/en/model_doc/qwen4.md`: "Qwen4 uses Gated DeltaNet and Qwen
  Sparse Attention with GatedResidual connections and a dense SwiGLU
  feed-forward network". Both usage examples load
  `checkpoint = "Qwen/Qwen4-27B"`.
- `modular_qwen4.py`: `Qwen4Config` carries
  `# config-defaults-check: skip(gated) Checkpoint not public`. It deletes every
  PLE and n-gram attribute (`ple_layer_ids`, `ngram_size`, `heads_per_ngram`,
  `split_ngram_parts`, …), and the decoder layer runs `del self.ple`. **The dense
  model has no n-gram table.**
- The class defaults are not 27B dimensions: hidden 2048, 40 layers, 16 Q / 2 KV
  heads, MLP 12,288, indexer 16 heads x 256. Those make a model of roughly 5B.
  They are inherited placeholders, so the real geometry is unknown.
- vLLM and llama.cpp have no dense Qwen4 architecture yet. vLLM gates its QAT
  NVFP4 cache by the class name `Qwen4MoeForConditionalGeneration`.

So a dense Qwen4 checkpoint exists inside Qwen, and transformers names it
"Qwen4-27B" in its own documentation. Its size, context length, release date and
whether it is trained for an NVFP4 cache are all unknown.

### 4.2 What it would cost, if it keeps Qwen3.8-27B's geometry (derived, speculative)

**The answer under this report's planning assumption, an NVFP4 cache on one
RTX 5090:**

- **about 350k tokens** if Qwen4-27B keeps 4 KV heads per attention layer, like
  Qwen3.8-27B (range about 255k–420k);
- **about 700k tokens** if it has 2 KV heads, like the 35B (range about
  500k–820k).

These figures already include vision on at this repository's limits: they
start from the 6.45 GiB pool this repository measured with fifteen 16.7 MP
images admitted. They compare with:

- 262K today;
- about 0.63–0.8M for Qwen4-35B-A3B on the same card with vision on at full
  size (§3.4).

The released config's `num_key_value_heads` decides which of the two applies.
With 2 KV heads, a Qwen4-27B would roughly match the 35B's vision-on context.
The derivation follows.

**This repository does not run a full-precision cache today.** Its cache is
TurboQuant K8V4: FP8 keys and packed 4-bit values, 24,832 bytes per token. That
is 2.6x smaller than BF16's 65,536. The full-precision BF16 cache for Qwen3.8-27B
would be 16 GiB at 262,144 tokens, and it could never fit beside the weights. So
"full quality" was never the baseline here; K8V4 was.

Assumptions:

- The 27B keeps Qwen3.8-27B's attention: 64 layers, 16 of them attention, 4 KV
  heads of 256.
- It adopts QSA with a 128-dim indexer.
- The weights and non-KV residents on the card are as large as this
  repository's are today, leaving the **6.45 GiB** KV pool this repository
  measured on the 5090 (README: 21.34 GiB of weights, 6.45 GiB pool, 1 GiB
  workspace).

Hyper-connections would add weights. Scaled from the 35B's 0.343B, they come to
about 1.4B parameters, or about 2.6 GiB in BF16. That would push the pool toward
about 4.5 GiB, so the one-card figures are upper bounds.

| Cache format | Bytes per token, main + indexer | One 5090, 6.45 GiB pool | One 5090, ~4.5 GiB pool | Two 5090s in one machine, TP2, ~16 GiB pool per card |
|---|---:|---:|---:|---:|
| BF16 (full precision) | 65,536 + 1,024 = 66,560 | **~104k** | ~73k | **~0.5M** |
| FP8 | 32,768 + 512 = 33,280 | ~208k | ~145k | ~1.0M (just) |
| **NVFP4, 4 KV heads** | 18,432 + 512 = 18,944 | **~366k** | ~255k | **1M**, with room to spare |
| **NVFP4, if 2 KV heads** | 9,216 + 512 = 9,728 | **~712k** | ~497k | 1M |
| Today: Qwen3.8-27B, TurboQuant K8V4 | 24,832 | 262,144 (the native cap; the pool would hold ~279k) | – | – |

With a pool of about 7.45 GiB, if the 1 GiB TurboQuant workspace is freed,
NVFP4 gives about 422k with 4 KV heads and about 822k with 2.

**Two separate servers.** As two independent copies, each with all the
weights, they give two agents with the one-card figure each, not one context of
twice the size (§3.5 (a)).

Split by layers with pipeline parallelism (§3.5 (c)), each server holds 8 of the
16 attention layers:

- 9,472 B/token per server with 4 KV heads, or 4,864 with 2;
- about 11 GiB of weights per server.

The full 1M then fits on each server, about 9.3 GiB or 4.6 GiB, if the 27B is
native to 1M. That assumes vLLM supports pipeline parallelism for the dense
model as it does for the 35B, which is not yet known.

The TP2 column applies only when both cards sit in one machine.

Under TP2 each card holds two of the four KV heads, and the indexer's single key
head is replicated, so per-card bytes are half the main figure plus the full
indexer. Per-card weights are about 11–12 GiB.

What this means:

- **Full-precision BF16 on one card gives about 100k tokens.** That is *less*
  than the 262K this repository serves today. Four KV heads over 16 attention
  layers cost three times the 35B's two heads over 10 layers, so a dense 27B is
  cache-heavy whatever the format.
- **NVFP4 is the only format that beats today on one card**: about 255k–420k
  with 4 KV heads, about 350k at today's pool. It is not 1M.
  - The upper end could reach about 420k if the 1 GiB TurboQuant workspace this
    repository reserves today is freed and the pool grows to about 7.45 GiB.
  - If Qwen instead gives the 27B only 2 KV heads, as the 35B has, the NVFP4
    cache halves to 9,728 B/token, about 710k at 6.45 GiB. The head count
    decides the answer more than anything else, and only the released config
    will show it.
- **Two cards** give about 0.5M in BF16, or the full 1M in FP8 or NVFP4.
- **Which of these is "full quality" depends on training.**
  - If the 27B is trained for an NVFP4 cache, as the 35B is said to be (§2.2), NVFP4 is
    its native format. BF16 is then more precise, but not what it was trained
    on.
  - If it is not, NVFP4 is just another post-training quantizer, like
    TurboQuant, and vLLM would refuse it anyway. Its gate names the 35B's
    architecture class only.
  - This must be read from the checkpoint and vLLM when it ships.
- Other effects:
  - No host n-gram table and no community-quant dependence.
  - Decoding reads all 27B weights per token, about 9x the 35B-A3B's 3B active.

## 5. This repository's problems, one by one

Sources for the Qwen4 column:

- the checkpoint's own `encoding_qwen4.py`, `tokenization_qwen4.py` and
  `qwen4_detector.py`;
- vLLM `main` at `a4301652`: `renderers/qwen4.py`, `parser/qwen4.py`,
  `parser/qwen3.py`, `models/qwen4_exp/nvidia/qsa.py`.

"Solved" means the problem cannot arise in the Qwen4 stack as shipped. It does
not mean this repository's fix is upstream.

| # | Problem this repository solved for Qwen3.8 | Qwen4-35B-A3B | Verdict |
|---|---|---|---|
| 1 | **Context**: native 262,144; 1M only by static YaRN, rejected | Native 1,048,576, no YaRN; flat per-query attention cost (§2) | **Solved by the architecture.** On one 5090 only with community 4-bit experts: about 0.63–0.8M with vision on at full size, close to 1M only text-only (§3). The full 1M with vision on needs a second 5090: layers split across two servers (pipeline parallelism) or both cards in one machine. No published long-context benchmark for this checkpoint. |
| 2 | **KV size and precision**: TurboQuant K8V4 needed to fit 262K beside the weights | NVFP4 cache, 6,080 B/token; 1M in 5.94 GiB. vLLM and SGLang say the model was trained for it; Qwen has not confirmed it (§2.2). | **Size solved.** TurboQuant is neither available nor wanted (§2.4). Quality is as good as the training claim, which the §2.2 test would settle. |
| 3 | **Weight source and offset norms**: 161 offset-RMSNorm tensors restored into the Unsloth NVFP4 export | Norms are still `(1 + w)` everywhere. Official weights are BF16 and FP8, and FP8 does not fit one card. Community expert-only 4-bit builds leave norms untouched. ModelOpt #2663 and llm-compressor #3621 (Qwen4 AWQ) are open. | **Not solved; changed.** One card needs a community or self-built expert quant. The norm hazard applies to any export that folds scales into norms. |
| 4 | **Control-token injection**: request text spelling `<tool_call>`, `</think>` or `<\|im_end\|>` became control tokens. The repository's template-authorship renderer fixed it. | The native encoder tokenizes every data segment with `allow_special=False`, so control tokens come only from scaffolding. vLLM's `Qwen4Renderer` uses it and refuses a Jinja template. `<tool_call>` and `<think>` are now real control tokens. `Qwen4Parser` opens a call only on the control token. | **Solved upstream, at the token-ID level.** Price: the encoder is Python shipped in the checkpoint repository, so it needs `trust_remote_code`, which this repository keeps false (README). |
| 5 | **Tool-call XML**: schema-faithful values (#2/#18), text and whitespace fidelity, vLLM-owned grammar, canonical framing, refusal of repeated parameters, single-call grammar | Unchanged format: `<function=…>` / `<parameter=…>` is "ordinary data without protocol-level anti-injection" (encoder comment). A value containing `\n</parameter>\n` still cannot be framed. Qwen's reference `_parse_parameters` runs `json.loads` on every value, whatever the schema says, so the string `"123"` returns as `123`. The SGLang-style detector falls back to the raw string on a type mismatch. Duplicate keys: last wins. vLLM's `Qwen4Parser` is the Qwen3 parser engine plus the control-token gate, with the generic coercion and whitespace handling. | **Not solved.** Every fix in `docs/model-output-and-audit-fixes.md` on the XML language still applies and is not upstream. |
| 6 | **Tool results**: carried in a user turn inside `<tool_response>`; this repository refuses results that do not correlate | Native `tool` role; the wrapper is gone. Association ids are **not rendered**: results are matched by position. A run of results with a missing or unknown id is passed through in client order, with no error, in both the encoder and vLLM's renderer. | **Format solved, correlation not.** The repository's refusal is still needed. |
| 7 | **Thinking**: xhigh only, `preserve_thinking` forced true, one-way thinking boundary | Efforts `xhigh`, `high`, `low`, `off`, default `high`; `preserve_thinking` defaults to true; conflicting settings raise. The one-way boundary was not verified upstream. | **Mostly native.** xhigh must still be pinned (the default is high). |
| 8 | **Separate final-answer budget** (`final_response_token_budget`) | vLLM has `thinking_token_budget` only | **Not solved.** The patch is still needed. |
| 9 | **Refuse what cannot be honoured** | `Qwen4Renderer` silently drops any chat-template kwarg the encoder's signature lacks. This repository's own `add_vision_id: false` would vanish without an error. The tokenizer itself only logs a warning. | **New gap.** Needs a refusal patch. |
| 10 | **Speed**: 27B dense | 3B active; 178–181 tok/s single stream on one 5090 without MTP, 225–244 with MTP (community, §3) | **Solved in kind.** This repository records no Qwen3.8 tok/s to compare against. |
| 11 | **Host KV tier**: OffloadingConnector, one resident user in pinned `/dev/shm`, whole-agent eviction | QSA declares `supports_kv_connector() → False` (`nvidia/qsa.py:409`). Startup enforcement was not traced. HiSparse is QSA's own host tier, BF16 or FP8 only, not NVFP4. | **Not available as built.** With 1M resident on the GPU, the tier is needed only for multi-agent eviction. |
| 12 | **Vision**: 15 PNGs at 16.7 MP, BF16 tower, raw-image transport | Same tower geometry and processor limits. The 16.7 MP worst-case reservation costs 37% of a one-card context. | **Unchanged.** The repository's admission patches need rebasing. |
| 13 | **MTP**: disabled | 1 trained MTP layer: +24% single-stream speed at n=1 for −40% context (TechPrototyper); 244 tok/s at n=3 with 498K context (PR #72244) | **Optional.** Speed is traded against context. |
| 14 | **Pinned, reproducible stack** | NVFP4 QSA cache on SM 12.0 only on vLLM `main` since 2026-12-06. Recipe image `vllm/vllm-openai:qwen4` is a tag, not a commit. SGLang `main` cannot serve Qwen4. llama.cpp has no NVFP4 cache and does not round K/V. | **Young.** Pin a vLLM commit ≥ `4f086f584`, by digest if an image is used. |

## 6. What a migration would cost

**The vLLM base.** This repository pins vLLM `9df9b0b0` (2026-08-14) and rebuilds
it with 78 ordered patches: 69,636 patch lines touching 309 files. Qwen4 needs
`main` at or after `4f086f584` (2026-12-06). That is **6,969 commits** later.

The patches modify 276 upstream files. Comparing each file's blob at the two
commits:

- **250 have changed upstream**;
- **12 no longer exist** at their path, among them
  `vllm/v1/worker/gpu_model_runner.py`, `vllm/entrypoints/chat_utils.py`,
  `vllm/entrypoints/openai/cli_args.py`,
  `vllm/v1/sample/thinking_budget_state.py` and
  `vllm/v1/kv_offload/cpu/gpu_worker.py`;
- **14 are byte-identical**.

This is a re-port, not a rebase.

**What the patch set becomes.**

| Patch family | Fate on Qwen4 |
|---|---|
| TurboQuant: `turboquant-k8v4-direct-workspace`, `turboquant-fail-closed-guards`, the K8V4 parts of the numerical audits | **Dropped.** QSA never uses it. |
| Control-token authorship: `template-authored-control-tokens`, `request-text-writes-no-control-token`, the Jinja renderer rules | **Replaced** by the native encoder. That encoder should be vendored into the image as reviewed, hash-pinned code, not loaded through `trust_remote_code`. |
| `chat_template.jinja` | **Dropped.** vLLM refuses a Jinja template for Qwen4. The encoder's behaviour (xhigh, `preserve_thinking`, tool role) is set through kwargs, which must be refused when unknown (§5 #9). |
| Qwen XML tool language: `schema-faithful-xml`, `xml-text-fidelity`, `qwen-owned-tool-grammar`, `qwen-canonical-parameter-framing`, `qwen-repeated-parameter-refusal`, `qwen-unique-tool-parameters`, `qwen-single-call-grammar`, `qwen-arguments-read-by-grammar`, `qwen-exact-tool-language`, `phase-aware-parser-terminals`, `qwen-implicit-tool-grammar-boundary` | **Still needed.** They must be re-ported onto `parser/qwen4.py` and the parser engine. |
| Budgets and thinking: `qwen38-separate-final-response-budget`, `one-way-thinking-boundary`, `exact-reasoning-usage` | **Still needed.** Their base file `thinking_budget_state.py` moved to `v1/worker/gpu/sample/thinking_budget.py`. |
| KV accounting and host tier: `kv-capacity-in-declared-users`, `kv-declaration-within-physical-bound`, `kv-physical-free-memory`, `kv-offload-pinning-fail-closed`, `agent-grouped-offload-retention`, `startup-plan-admission-bound`, `grouped-kv-specs-use-layer-geometry` | **Re-derived from scratch.** The pages now mix Gated DeltaNet state, NVFP4 QSA K/V, the indexer cache and an MTP layer. QSA refuses the KV connector, so the host tier must move to HiSparse (BF16/FP8 only) or be dropped. |
| API fidelity: Anthropic, Responses, request errors, sampling, terminal metadata, generation integrity, tool-result correlation | **Still needed.** They are mostly model-independent, but each one lands on code that has moved. |
| Vision admission: `png-source-admission`, `raw-image-token-transport`, `qwen38-vision-runtime` | **Still needed.** The processor limits are identical, but the renderer is new. |
| NVFP4 weight kernels: `nvfp4-native-kernel-required`, `batch-invariance-substitutes-no-nvfp4-kernel` | **Re-audited.** The experts would be W4A4 or W4A16 MoE, a different kernel family from Qwen3.8's dense layers. |

**Weights.** Choose one of three:

1. **The official FP8 checkpoint on two cards.** Qwen's own bytes, no export
   risk. It does not fit one card, but half of it (about 18.5 GiB) fits each
   card when the layers are split across two servers (pipeline parallelism,
   §3.5 (c)), or when both cards sit in one machine (§3.6). Tensor parallelism
   over 1 GbE is far too slow.
2. **A community expert-only 4-bit build on one card.** TechPrototyper's is
   deterministic from Qwen's revisions, uses no calibration data and keeps every
   non-expert tensor byte-identical. This is the path for one 5090 per server.
3. **This repository's own expert-only export.** Also one card per server, with
   this repository's own provenance.

Each needs the provenance treatment the Qwen3.8 checkpoint received. The 20.48 GB
FP8 n-gram table is a new artefact to pin and to place: host RAM or disk.
`tiktoken.model` must be pinned as the copy actually mounted (§1).

**Validation.** Every live proof in the README has to be re-run on the new stack.
That includes:

- the context boundary;
- the fifteen 16.7 MP images;
- the residency figures;
- the agent acceptance with Qwen Code.

Whether Qwen Code 0.21.12 handles the Qwen4 protocol was not checked. Nothing
carries over by argument.

## 7. Bottom lines

1. **Does Qwen4-35B-A3B solve the Qwen3.8 problems? Some of the largest, not
   all.**
   - **Solved:**
     - context, 1M native;
     - KV size and the TurboQuant dependence;
     - control-token injection, through the native ID-level encoder;
     - the tool-result wrapper, through a native `tool` role;
     - speed, with 3B active.
   - **Not solved:**
     - the whole XML tool-call language: same format, same ambiguities, none of
       this repository's fixes upstream;
     - tool-result correlation: ids are not rendered, and unresolved ids are not
       refused;
     - the separate final-answer budget;
     - the offset-norm export hazard;
     - the host KV tier, which QSA declares unsupported.
   - **New problems:**
     - `trust_remote_code` for the encoder;
     - silently dropped chat kwargs;
     - a 20.48 GB n-gram table in host RAM or on disk;
     - a one-day-old SM 12.0 code path;
     - a 6,969-commit re-port of 78 patches.

2. **1M context: real, native and cheap.** The whole window in the NVFP4 cache
   (the format vLLM and SGLang say the model was trained for; §2.2) is 5.94 GiB
   by tensor shapes, 8 GiB by vLLM's own figure. That is less
   than this repository spends on 262K today. The architecture's tech report
   shows QSA beating full attention on RULER at 512K–1M. For *this checkpoint*,
   though, only needle tests exist at ~1M.

3. **One RTX 5090: yes, with conditions.**
   - Requirements:
     - community expert-only 4-bit weights, at about 23 GiB;
     - the NVFP4 cache;
     - no MTP;
     - the n-gram table on host or disk;
     - vLLM from 2026-12-06 on.
   - **With vision on at this repository's 16.7 MP limit: about 0.63–0.8M**
     in NVFP4.
     - Nearest measurement: 633,600.
     - The upper end assumes one user.
     - Not the full 1M.
   - Measured by others without full-size images: 992k text-only at about 181
     tok/s; 860k with images capped at 4.2 MP.
   - The official FP8 checkpoint does not fit on one card at all: 36.96 GiB.
   - By cache format on one card, vision on:
     - BF16 (full precision) about 0.13–0.18M;
     - FP8 about 0.27–0.36M;
     - NVFP4 about 0.63–0.8M.
   - Today's Qwen3.8 deployment is 262K with TurboQuant K8V4, also vision on,
     which is not full precision either (§3.4).

4. **Two RTX 5090s in two separate servers over 1 GbE** (§3.5).
   - **Split by layers (pipeline parallelism): the full 1M per agent with
     vision on at full size.**
     - Each server holds half the weights and the cache of its 5 attention
       layers: 3,040 B/token in NVFP4, 2.97 GiB at 1M.
     - Even a full-precision BF16 cache fits at 1M (about 25 GiB used on the
       first server).
     - In NVFP4 the pool shared by all agents is about 5–6M tokens.
     - Only 16 KB per token crosses the network. Decode stays near one card's
       speed; prefill sends about 16 GiB per million tokens, about 2.5 minutes
       at 1 GbE.
     - vLLM supports this for Qwen4 in code (`5c1eb11cb3`). Nobody has
       reported it on 5090 servers, and multi-node vLLM (Ray, NCCL over TCP)
       must be set up and tested.
   - **As two independent copies**, each with all the weights:
     - two pools of about 0.63–0.8M tokens with vision on, about 1.3–1.6M in
       total;
     - each pool is shared by the agents on its server;
     - no single agent can exceed its server's pool.
   - **Splitting one conversation's history by tokens** is refused in vLLM for
     Qwen4's attention, and so is shipping cache between servers.
   - **Both cards in one machine** (tensor parallelism) also gives the full 1M
     with vision on, with Qwen's own FP8 weights (§3.6). It is not required.

5. **Qwen4-27B: not released, but real inside Qwen.** transformers already
   carries a dense `qwen4` type whose docs load `Qwen/Qwen4-27B`, with no n-gram
   table and "Checkpoint not public". Its true dimensions are unknown.
   - **With an NVFP4 cache on one 5090: about 350k tokens** if it keeps
     Qwen3.8-27B's 4 KV heads per attention layer (range about 255k–420k).
     **About 700k** if it has 2 KV heads like the 35B (range about
     500k–820k). Today's deployment holds 262K. The released config decides
     which case applies.
   - Other caches, with 4 KV heads: about 210k in FP8, and about 100k in BF16,
     which is less than today's 262K. Today's cache is TurboQuant K8V4, not
     full precision.
   - Two separate servers as independent copies give two agents with that
     context each. Split by layers (pipeline parallelism), they would hold 1M
     per agent in NVFP4, if vLLM supports pipeline parallelism for the dense
     model as it does for the 35B. Two cards in one machine give 1M in NVFP4
     or FP8 (§4.2).
   - It would decode at dense-27B speed.
   - Whether it is trained for the NVFP4 cache must be checked when it ships.

6. **TurboQuant on Qwen4.**
   - **Not legitimate, if the 4-bit training claim holds.** vLLM and SGLang say
     the attention was trained against 4-bit K/V; Qwen has said nothing (§2.2).
     A post-training quantizer would then replace the trained format.
   - **Not available:** vLLM's QSA accepts only BF16, FP8 and NVFP4. TurboQuant's
     backend is dense-only.
   - **Not needed:** NVFP4 is 144 B per head per token against K8V4's 388.
   - If the claim holds, the faithful cache on vLLM is NVFP4, and BF16 is the
     one that departs from training, because vLLM does not round K/V the way
     SGLang's PR does.
   - **The 4-bit training claim is likely, not proven.** Two engine teams with
     launch-day access state it and build on it. SGLang even rounds its BF16
     path to 4 bits for Qwen4 alone. But Qwen has never confirmed it, and the
     exact rounding both engines use is a stock recipe from DeepSeek-V4.1.
   - §2.2 gives a one-afternoon test on the 5090 that would settle it. It
     compares the claimed rounding against a different 4-bit rounding of equal
     error.

7. **What I would do.**
   - Keep the Qwen3.8 deployment in service. The Qwen4 path on SM 12.0 is one
     day old, and the re-port is large.
   - First, run the §2.2 test on one 5090. It settles whether the NVFP4 cache
     is this model's native precision, which every plan below assumes.
   - With one 5090 per server, each server runs its own Qwen4-35B-A3B:
     - an expert-only 4-bit weight build (TechPrototyper's, or this
       repository's own);
     - the NVFP4 cache;
     - about 0.63–0.8M of context per server with vision on at this
       repository's 16.7 MP limit, shared by the agents on that server.

     The two servers serve separate agents this way.
   - If an agent needs the **full 1M with vision on**, run the two servers as
     one engine split by layers (pipeline parallelism):
     - Qwen's own FP8 weights, about 18.5 GiB per server, so no community
       quant;
     - the NVFP4 cache;
     - about 2.97 GiB of cache per server at 1M.

     The servers can stay separate on 1 GbE. Each keeps the full checkpoint on
     disk, so they can switch back to running independently.
     - Test it before relying on it: nobody has reported it on 5090 servers.
     - A 10 GbE link would make long prefills much faster.
   - Moving both 5090s into one machine (tensor parallelism) is the
     alternative.
   - Re-port the XML tool-language, budget and API-fidelity patches first.
     Qwen4 does not make those obsolete.
   - Vendor the native encoder instead of enabling `trust_remote_code`.
   - Re-check when Qwen4-27B ships (§8). With an NVFP4 cache it would give
     about 350k or about 700k per server with vision on, against the 35B's
     about 0.63–0.8M.
     - The case for it is dense-model behaviour and no n-gram table.
     - The case against it is context and speed.

## 8. What we are waiting for

Each item names what would settle it and what it would change here. Items are
ordered by how much they move the plan for one RTX 5090 per server with an NVFP4
cache.

| # | Waiting for | What settles it | What it changes here |
|---|---|---|---|
| 1 | **Whether Qwen4-35B-A3B was trained for its 4-bit cache** (§2.2) | A statement from Qwen (model card, tech report, staff), or the §2.2 test on this repository's 5090: claimed 4-bit rounding against a different 4-bit rounding of equal error, scored against BF16 | If confirmed, NVFP4 is the native format and the 0.63–0.8M-per-server plan (vision on) stands as stated. If refuted, NVFP4 is a cruder post-training cache than today's K8V4, and the honest one-card figures with vision on drop to FP8 at about 0.27–0.36M or BF16 at about 0.13–0.18M (§3.4). |
| 2 | **Qwen4-27B's release and config** (§4) | The checkpoint's `config.json`: `num_key_value_heads`, the attention-layer pattern, the indexer dims, `max_position_embeddings`. Also whether vLLM allows its NVFP4 cache, since vLLM's gate names the 35B's architecture class only. | The one-5090 NVFP4 context: about 350k with 4 KV heads, about 700k with 2. Whether NVFP4 is even offered for it. |
| 3 | **Long-context quality of the 35B itself** | Qwen- or third-party RULER, MRCR or LongBench results at 256k–1M for this checkpoint (today: only needle tests) | Whether the ~1M window is usable for agent work, not just addressable. |
| 4 | **vLLM's RTX 5090 path to mature** | NVFP4 QSA on SM 12.0 is one day old (`4f086f584`, 2026-12-06). Watch for a release tag containing it, the recipe listing a GeForce 5090, and fixes for #72239 (b12x MoE with MTP), #72161 (pinned host RAM at 1M), #72026 (FlashInfer wheels) and #72074 (TP2 on SM 12.0, which only matters for two cards in one machine). | A pin that this repository's reproducibility rules can accept. The re-port should start from that pin. |
| 5 | **An official 4-bit checkpoint** | Qwen, NVIDIA or Red Hat publishing an expert-only NVFP4 build (none exists; Qwen ships BF16 and FP8 only) | Removes the dependence on a community or self-built quant for one card per server. |
| 6 | **Safe tooling for a self-built export** | ModelOpt PR #2663 (scale folding into `(1 + w)` norms) and llm-compressor PR #3621 (Qwen4 AWQ) merging | Whether this repository can build its own 4-bit expert export with existing tools rather than hand-written packing. |
| 7 | **Pipeline parallelism across the two servers, proven on this hardware** | A run of vLLM with `--pipeline-parallel-size 2` across the two 5090 servers over 1 GbE: startup, the full 1,048,576 with vision on, decode speed, prefill time, stability (§3.5 (c)). Splitting by tokens (context parallelism) and shipping cache (KV connectors) remain refused in vLLM for Qwen4. | Whether the full 1M per agent with vision on, and a pool of about 5–6M tokens for many agents, is real on two separate servers. If it fails, the fallbacks are two independent pools of about 0.63–0.8M, or both cards in one machine. |
| 8 | **Other engines** | SGLang's day-0 PRs merging (#55182, #55674–#55676, #55684); llama.cpp NVFP4 KV (#33826) and sparse quantized decode (#33682); transformers loading MTP weights (#51805) | Independent implementations to cross-check vLLM's numerics against, especially SGLang's 4-bit round-trip. |
| 9 | **Upstream adoption of this repository's tool-call fixes** | Any of the XML-language, tool-result-correlation, final-budget or refusal fixes in §5 landing upstream (none has) | Shrinks the re-port in §6. Until then all of them carry over. |
| 10 | **Checks this repository can run itself** | (a) whether Qwen Code 0.21.12 handles the Qwen4 protocol; (b) what fifteen 16.7 MP images cost vLLM's startup reservation on one 5090 (one such image costs 37% of the context) | (a) whether the agent client must change; (b) the real one-card context under this repository's image limit, which is estimated at 0.63–0.8M. |
