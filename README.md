# TINY9 v0.4

A tiny GPT-style language model written from scratch in C++17 — tokenizer, Transformer,
hand-derived backpropagation, Adam, training loop, checkpoints and text generation, with no
dependencies beyond the standard library. It is the foundation for **CODE9**.

> **Honesty statement.** Every weight starts as random noise and is learned by `tiny9 train` from
> explicitly named local sources. There are no pretrained weights, downloaded models, or scripted
> replies. The v0.4 multilingual files are a tiny evaluation/training starter set, not evidence of
> proficiency in English, C++, Python, JavaScript, HTML/CSS, or C#. Loss and perplexity are reported
> separately, and generated code is never claimed correct without testing it.

## What is inside

| Part | File |
|---|---|
| Tensor, parameter, portable RNG | `include/tiny9/tensor.h` |
| Kernels + backward passes (matmul, linear, LayerNorm, GELU, softmax/cross-entropy, causal multi-head attention) | `src/ops.cpp` |
| Legacy byte-level tokenizer (checkpoint-compatible) | `src/tokenizer.cpp` |
| Standalone byte-level BPE tokenizer with merge persistence | `src/bpe_tokenizer.cpp`, `include/tiny9/bpe_tokenizer.h` |
| GPT model, forward/backward, sampling | `src/model.cpp` |
| AdamW, gradient clipping, warmup + cosine LR | `src/optimizer.cpp` |
| Checkpoint save/load (atomic write, validated load) | `src/checkpoint.cpp` |
| CLI: `train`, `generate`, `info` | `src/main.cpp` |
| C++ BPE vocabulary trainer targeting 8,000 tokens | `src/bpe_main.cpp` (`tiny9_bpe`) |
| Labeled multilingual packer and per-language evaluator | `src/multidata_main.cpp`, `src/multieval_main.cpp` |
| Tests (35, including BPE and sampler coverage) | `tests/` |
| English/C++/Python/JavaScript/HTML-CSS/C# starter sources | `data/multilingual/` |
| Local-only dataset preparation and provenance manifest | `scripts/prepare_dataset.py` |
| Training data (original, CC0) | `data/corpus.txt` |
| Optional CUDA device API, resident kernels, and benchmark | `include/tiny9/cuda_backend.h`, `src/cuda_backend.cu`, `src/cuda_bench.cpp` |

**Architecture (default):** 4 pre-LayerNorm blocks · 4 heads · 128 dims (32 per head) · 256-token
context · MLP width 512 with GELU · learned positional embeddings · output head tied to the token
embedding. With the bundled byte vocabulary of 51 symbols this measures **832,640 parameters**
and approximately **28.2 MB** for parameters, gradients, Adam state, and activations. The requested
300K–500K target is not compatible with all of 4 layers, 128 dimensions, 256 context, and a
1,000-token vocabulary using this standard block; TINY9 reports the measured count instead of
silently shrinking the requested architecture.

## Build on Windows 11

You need a C++17 compiler and CMake 3.16+. Pick **one** toolchain.

### Option A — Visual Studio 2022 / Build Tools (MSVC)

1. Install **Visual Studio 2022 Build Tools** (or Community) with the workload *Desktop development with C++*
   (it includes CMake). Or install CMake separately from <https://cmake.org/download/>.
2. Open **x64 Native Tools Command Prompt for VS 2022** (or any terminal if CMake is on PATH) in the project folder:

```bat
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

The executable is `build\Release\tiny9.exe`.

### Option B — MinGW-w64 via MSYS2

```bash
# in an MSYS2 UCRT64 shell
pacman -S --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
```

The executable is `build/tiny9.exe`.

Optional speed-up: add `-DTINY9_NATIVE_ARCH=ON` to the first `cmake` command to enable AVX2 /
`-march=native` (the binary then only runs on CPUs like the one that built it).
Optional safe CPU parallelism: add `-DTINY9_ENABLE_OPENMP=ON` when CMake can find OpenMP.
Only independent forward matrix rows are parallelized; the serial path remains the reference.
`scripts\build_windows.bat` runs the Option A commands.

## Run

Examples use the MSVC path; for MinGW drop `Release\`. Use PowerShell or cmd.

```bat
:: 1. Train from random initialisation (about 1-2 minutes on a laptop-class i5)
build\Release\tiny9.exe train --data data\multilingual\build\balanced.txt --out tiny9.ckpt --steps 800

:: 2. Generate text from the final or from the best-validation checkpoint
build\Release\tiny9.exe generate --ckpt tiny9.ckpt.best --prompt "The little " --tokens 300 --temp 0.8 --topk 20 --topp 0.95 --repeat 1.1

:: 3. Inspect a checkpoint
build\Release\tiny9.exe info --ckpt tiny9.ckpt

:: Continue training later (optimizer state is restored; keep --steps as the new total)
build\Release\tiny9.exe train --data data\corpus.txt --out tiny9.ckpt --resume tiny9.ckpt --steps 1500
```

`train` accepts `--data FILE[,FILE...]` or `--data-list FILE` and supports mini-batches,
gradient accumulation, AdamW, clipping, warmup/decay, validation, resume, best-checkpoint
selection, and `--patience` (5) early stopping when validation stops improving. Architecture
defaults are `--layers 4 --heads 4 --embd 128 --block 256`.
`generate` supports `--temp`, `--topk`, `--topp` (0.95 nucleus sampling), `--repeat` (1.1),
streaming output, and configurable `--tokens`.

To train a standalone BPE vocabulary in C++:

```bat
build\Release\tiny9_multidata.exe data\multilingual\manifest.tsv data\multilingual\build\balanced.txt
build\Release\tiny9_bpe.exe data\multilingual\build\balanced.txt data\multilingual\build\balanced.t9bpe 8000
build\Release\tiny9_multieval.exe tiny9.ckpt data\multilingual\manifest.tsv
```

## Dataset preparation

`scripts/prepare_dataset.py` only reads explicitly named local UTF-8 files; it never
downloads or scrapes content. It normalizes line endings, removes exact duplicate
documents, writes a merged corpus, and emits a JSON manifest with SHA-256 provenance:

```bash
python scripts/prepare_dataset.py --input data/corpus.txt \
  --output data/prepared.txt --license data/DATA_LICENSE.md
```

The manifest records provenance and corpus size. It is not a benchmark and does not imply
that a tiny corpus produces a capable general-purpose chatbot.

## Multilingual and programming-language support

`data/multilingual/manifest.tsv` labels six separate source groups: English, C++, Python,
JavaScript, HTML/CSS, and C#. The C++ `tiny9_multidata` tool removes duplicate documents,
preserves source bytes, adds explicit language boundary markers, and caps every label at the
same byte quota so one group cannot dominate. Add larger local datasets only with clear license
entries in the manifest.

The BPE trainer defaults to an 8,000-token target. If the corpus has too few distinct frequent
pairs, it falls back to the largest useful vocabulary it can learn and prints the actual count.
The small included starter corpus produced 697 tokens, not 8,000; this is expected and is not
silently presented as a successful 8,000-token vocabulary.

Run `scripts/evaluate_multilingual.py` for per-source byte/line statistics and optional syntax
smoke checks. Run `tiny9_multieval` after training for per-language loss and perplexity. These
measurements are not proficiency claims. Generated code must be tested in its target toolchain;
syntax validity does not establish semantic correctness, security, or quality.

### What the log looks like

```
data: 8804 UTF-8 bytes
model: 4 layers, 4 heads, 128 dims, context 256, vocab 51 -> 832640 parameters (~28.2 MB ...)
untrained loss should be about ln(vocab) = 3.932
step     1/800 | loss 3.9812 | ppl 53.58 | ...
...
  >> validation loss 2.2546 (ppl 9.53)  [new best -> tiny9.ckpt.best]
```

Loss starts at ≈ ln(51) = 3.93 (random guessing) and falls. On a ~9 KB corpus **training loss keeps
falling (below 1.0 by step ~1500) while validation loss bottoms out near 2.25 around step 500-1000 and
then rises** — that is overfitting, and the reason `tiny9.ckpt.best` exists. The cure is more data, not
more steps (see Roadmap).

## Tests

`tiny9_tests` has no external dependencies; `ctest` runs four groups (also runnable directly: `tiny9_tests tensor_`).

* **tensor** – all three matmul variants vs. a naive reference, accumulate flag, stable softmax, LayerNorm statistics and gradients, GELU values and gradient, linear-layer gradients, cross-entropy value/gradient, RNG determinism.
* **attention** – rows are probabilities, causal mask, token 0 copies its own value, zero query gives a uniform average, no leakage from future tokens (op level and full model), heads are independent, **numeric gradient check** for 1/2/4 heads.
* **training** – initial loss ≈ ln(V); **numeric gradient check of every parameter of the whole model** (embeddings, attention, MLP, LayerNorms, biases); gradient accumulation; AdamW behaviour (convergence, bias correction, decay only on weight matrices); clipping and LR schedule; **end-to-end run from random init that learns `abcdabcd…` and greedily generates it**; tokenizer round trip; checkpoint exact round trip, rejection of truncated / foreign / missing files, and bit-exact resume.
* **bpe** – learned merges, UTF-8 lossless round-trip, and exact vocabulary/merge persistence.

## Design notes

* **Backprop is explicit**, not an autograd graph. Each op in `ops.cpp` has a matching `*_backward`
  and is verified against finite differences. Backward functions *accumulate* (`+=`), so a batch is
  processed one sequence at a time with `grad_scale = 1/batch` — memory stays tiny.
* **Tokenizer compatibility:** the original tokenizer is byte-level: id 0 is `<unk>`, ids 1…V−1
  are the distinct bytes of the corpus and are stored in checkpoints. The new `BpeTokenizer`
  learns ordered byte-pair merges, persists its vocabulary and merges, and round-trips arbitrary
  UTF-8 without changing legacy checkpoint IDs. `tiny9_bpe` is the C++ integration point; the
  legacy model checkpoint format remains byte-token compatible for safe v0.2 loading.
* **Checkpoint format** is documented at the top of `include/tiny9/checkpoint.h` (little-endian; x86/ARM).
* **Reproducible:** own RNG (xoshiro256**) → same seed gives the same weights and samples on every compiler.

## Roadmap toward CODE9

1. **More data** (the single biggest win). Add text files with a clear license (public-domain books, your own
   code) — `--data` takes any UTF-8 file; the tokenizer adapts. Keep license notes next to the data.
2. Integrate BPE token IDs and variable-length token strings into a versioned model checkpoint.
3. Dropout and KV-cache for faster generation; OpenMP currently covers safe forward matrix rows.
4. **Optional CUDA backend.** The GTX 1050 (2 GB) is not required. Build with
   `-DTINY9_ENABLE_CUDA=ON` to enable runtime device/VRAM detection, guarded allocations,
   device-resident matmul/GELU/softmax/gradient accumulation, CPU parity checks, and
   `tiny9_cuda_bench`. See `docs/CUDA_BACKEND.md`; the existing CPU model and checkpoints
   remain the compatibility path.

## Licenses

* Code: MIT (`LICENSE`).
* `data/corpus.txt`: written for this project and dedicated to the public domain under CC0 1.0 (`data/DATA_LICENSE.md`).


## CODE9 web application (Claude build brief)

The implementation specification for the mobile-first CODE9 web interface is in
[`CLAUDE_WEB_BUILD_BRIEF.md`](CLAUDE_WEB_BUILD_BRIEF.md). It describes the repository audit,
real C++ inference integration, mobile UI, privacy/security requirements, and test acceptance
criteria. The brief is a development specification, not a claim that a web service already exists.
