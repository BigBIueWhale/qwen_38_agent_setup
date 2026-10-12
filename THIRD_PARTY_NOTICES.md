# Third-party licensing and scope

The repository-level [`LICENSE`](LICENSE) is The Unlicense
(`SPDX-License-Identifier: Unlicense`). It applies only to original material in
this repository for which the repository author owns the copyright and can make
the public-domain dedication.

It does not relicense third-party material. In particular:

- Qwen3.8 model, tokenizer, processor, configuration, and model-card material
  copied or derived from `Qwen/Qwen3.8-27B` or
  `unsloth/Qwen3.8-27B-NVFP4` retains its upstream license and notices. The
  tracked upstream Qwen material identifies Apache License 2.0; a copy is in
  [`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt).
- The `vllm` Git submodule remains under the licenses and notices in that exact
  upstream source tree. The pinned revision identifies Apache License 2.0.
- Review patches and generated transformations that contain or modify vLLM
  source remain subject to the applicable vLLM license and notices. The
  Unlicense applies only to separable original material where the author owns
  the relevant rights.
- The tracked release-page screenshot is reference evidence and is not offered
  as original Unlicensed artwork.
- Container base images, system packages, Python/Rust/JavaScript dependencies,
  NVIDIA components, and other bundled tools retain their respective upstream
  licenses. Their inclusion or pinning does not change those terms.
- The wheels in [`test-runner/`](test-runner/) are the reviewed-test runner,
  committed exactly as PyPI publishes them, each carrying its license in its
  `.dist-info`: pytest 9.1.0, pluggy 1.5.0, iniconfig 2.0.0 and pytest-timeout
  2.3.1 (MIT), tblib 3.1.0 (BSD-2-Clause) and pytest-asyncio 1.4.0 (Apache
  License 2.0). The Unlicense does not apply to them.
- The review patch
  [`patches/vllm-request-text-writes-no-control-token.patch`](patches/vllm-request-text-writes-no-control-token.patch),
  and the stage data compiled from it, carry DeepSeek's reference conversation
  and expected prompt for its V3.2 chat encoding (`encoding/test_input.json`
  and `encoding/test_output.txt` in `deepseek-ai/DeepSeek-V3.2`, embedded in
  `tests/tokenizers_/test_deepseek_v32.py`) and that encoding's tool prompt,
  under the MIT License, Copyright (c) 2023 DeepSeek; its text is in
  [`LICENSES/MIT-DeepSeek.txt`](LICENSES/MIT-DeepSeek.txt). The Unlicense
  does not apply to them.
- [`test-runner/o200k_base.tiktoken`](test-runner/o200k_base.tiktoken) is
  OpenAI's `o200k_base` vocabulary, committed exactly as OpenAI serves it at
  `https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken`:
  the file OpenAI's `tiktoken` (MIT License, Copyright (c) 2022 OpenAI,
  Shantanu Jain) and `openai_harmony` (Apache License 2.0) download for that
  encoding and verify by its SHA-256. Neither library's repository holds the
  file, and no license accompanies it where it is served. OpenAI publishes the
  same vocabulary -- every one of its 199,998 tokens at the same rank, so that
  the file rebuilt from it is byte-identical to this one -- as the vocabulary
  of gpt-oss-20b's `tokenizer.json`, in `openai/gpt-oss-20b` under the Apache
  License 2.0, whose text as that repository carries it is in
  [`LICENSES/Apache-2.0-gpt-oss-20b.txt`](LICENSES/Apache-2.0-gpt-oss-20b.txt);
  that repository also carries a usage policy (`USAGE_POLICY`). The Unlicense
  does not apply to it.

The checkpoint weights and local Docker image archives are deliberately not
committed to this Git repository. Their local presence does not place them under
The Unlicense.

Nothing in this notice grants trademark rights or changes any upstream license.
