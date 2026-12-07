# Qwen4-35B-A3B versus the Qwen3.8-27B deployment: what it solves, what it does not

Status: **in progress** — this report is built up section by section while the
investigation runs. Sections marked *(pending)* are not yet written; nothing in a
written section is a placeholder.

Date of investigation: 2026-12-07. Every claim below cites the file or source it
was read from. "Derived" means computed from shapes/config by arithmetic, not
measured on a GPU. No GPU was available to this investigation; nothing here was
run on an RTX 5090.

## Sources actually read

| Source | Revision / date | What was read |
|---|---|---|
| `Qwen/Qwen4-35B-A3B` (HF) | `849378c8db0d4537b7c6731738147378729d8920`, created 2026-12-03T02:45Z, last modified 2026-12-04T04:11Z | `README.md`, `README-tokenizer.md`, `config.json`, `generation_config.json`, processor configs, `encoding_qwen4.py`, `tokenization_qwen4.py`, `qwen4_detector.py`, `tokenizer-compat/chat_template.jinja`, `tiktoken.model`, the safetensors index and **all 33 safetensors headers** (exact tensor shapes and dtypes) |
| `Qwen/Qwen4-35B-A3B-FP8` (HF) | `4d35041fcd017a5608bd83bb65388757919d029c` | same files; `quantization_config`; all 33 safetensors headers |
| `vllm-project/vllm` `main` | `a43016526df7be761f82ed02cb6a0cfaf0d52264` (2026-12-06) | `vllm/models/qwen4_exp/**`, `vllm/renderers/qwen4.py`, `vllm/parser/qwen4.py`, `vllm/tool_parsers/qwen4_engine_tool_parser.py`, `vllm/v1/hisparse/**`, `vllm/config/{attention,engram,kv_transfer,vllm}.py`, `docs/features/engram.md`, `recipes/models/Qwen/Qwen4-35B-A3B.yaml`, commit history of all of these |
| This repository | `master` at `061834cb861c2786554fc937573176737c3b9e8a` | `README.md`, every file in `docs/`, `config.json`, `chat_template.jinja`, `config/runtime-v1.sh`, the patch list, the requirements transcript |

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
| Extra memory | none | 20.48B-parameter n-gram embedding (10,000,000 rows x 2048, injected at layer index 1), looked up, never multiplied |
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

*(pending: 2.1–2.5 are written below; the single/dual 5090 budget is in §3)*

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
slightly *less* than this repo's 262,144-token TurboQuant cache does today. A
speculative MTP draft adds one more QSA layer (+608 B/token in NVFP4, +0.59 GiB
at 1M). Gated DeltaNet state is constant per sequence: 30 layers x (32 heads x
128 x 128 x fp32 = 2 MiB) + conv state ≈ 64 MiB.

### 2.2 The NVFP4 KV cache is the model's trained format (per vLLM)

vLLM's recipe states "The model is trained with quantization-aware training for
a native NVFP4 KV cache (`--kv-cache-dtype nvfp4`), about 3.6x smaller than BF16
K/V". The code matches that wording: the NVFP4 path is called the "QAT NVFP4 KV
cache" and is refused for any architecture other than
`Qwen4MoeForConditionalGeneration`
(`vllm/models/qwen4_exp/nvidia/qsa.py`, "QSA QAT NVFP4 KV cache requires
Qwen4MoeForConditionalGeneration"); the store kernel is `_store_qat_row`
(`ops/qsa_nvfp4.py`): per 16 values, scale = clamp(amax/6, 2^-9, 448) rounded to
E4M3, round-to-nearest-even E2M1 codes, no per-tensor global scale.

Caveat, stated plainly: the Hugging Face card itself never mentions QAT or an
NVFP4 KV cache. The QAT claim is vLLM's (recipe text and code naming), and the
exact training-time quantizer is not public, so "the store kernel equals what
training simulated" is taken on vLLM's word, not proved here.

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
- **Not legitimate.** TurboQuant is a post-training cache quantizer. Qwen4's
  attention was (per §2.2) trained against NVFP4-rounded K/V. Replacing that with
  a different quantizer replaces the trained arithmetic with an untrained one —
  exactly the class of substitution this repository refuses everywhere else.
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

## 3. Could one RTX 5090 run it? Two? *(pending)*

## 4. The future Qwen4-27B *(pending)*

## 5. This repository's problems, one by one *(pending)*

## 6. What a migration would cost *(pending)*

## 7. Bottom lines *(pending)*
