# Branch: `dg-preview` — unofficial DiffusionGemma preview (source-only)

**This is not an Ollama release and not affiliated with the Ollama project.**
It is an unofficial, build-from-source-only preview that lets Ollama serve
DiffusionGemma (block-diffusion) GGUFs end-to-end on Apple Silicon today,
while the real work happens upstream. No binaries, no brew tap, no GitHub
Release will be published from this branch.

Context: [ollama/ollama#16664](https://github.com/ollama/ollama/issues/16664)
(DiffusionGemma support request) and
[ggml-org/llama.cpp#24423](https://github.com/ggml-org/llama.cpp/pull/24423)
(the DiffusionGemma model core this preview builds on).

## Sunset commitment

This branch will be **retired the moment upstream ships** — when diffusion
serving merges into ggml-org/llama.cpp (Ollama then inherits the engine via
a routine pin bump) or when Ollama ships official DiffusionGemma support,
whichever comes first. It will be archived with a pointer to the official
path. The Go-side changes here total ~21 lines of scheduling and are offered
to Ollama's maintainers as small PRs whenever they want them.

## Provenance

Base: `ollama/ollama` `main` @ `1abd56b6e68f266154257b49c55aa5aa9fb598c3`.
Four commits on top, plus this README:

| Commit | Author | Role |
|---|---|---|
| `94a91b192bf760` | Audrey Tang | `compat: fix laguna.cpp for llama.cpp b9590 hparams API` — one line; `n_layer` became an accessor past the b9509 pin. Only valid against this branch's pin (breaks against b9509). |
| `c2ecc51c7ffa01` | Audrey Tang | `sched: clamp numParallel to 1 for diffusion-gemma models` — per-request denoiser state lives on the model object; slots cannot run concurrently. |
| `283cf6cffdb2b8` | Audrey Tang | `sched: cap context length for diffusion-gemma models` — VRAM-auto context (262144) made each denoise step take minutes; cap at 8192. |
| `ae327a4f0434b7` | Audrey Tang | `build: pin llama.cpp to audreyt/llama.cpp dg-preview tip` — committed FetchContent override + `docs/dg-preview-build.md`, so strangers can reproduce the build. |
| (tip) | Audrey Tang | this BRANCH-README.md — documentation only |

What the pin pulls in (full provenance table in `BRANCH-README.md` on
[`audreyt/llama.cpp:dg-preview`](https://github.com/audreyt/llama.cpp/blob/dg-preview/BRANCH-README.md)):

- **danielhanchen (Unsloth)** — the DiffusionGemma model core, GGUF
  conventions and denoiser of ggml-org/llama.cpp PR #24423, carried with git
  authorship intact.
- **Audrey Tang** — the `tools/server` block-diffusion serving mode
  (three commits, +530 lines, single divergence point gated on the GGUF key
  `diffusion.canvas_length`; byte-equivalent to the upstream
  `llama-diffusion-cli` oracle at seed 42, verified on M5 Max under both
  device-sampling defaults), plus a staged pytest suite with a fully
  synthetic test model (random weights, toy tokenizer — no Gemma-derived
  data).
- **dhiltgen (Ollama)** — the `llama/compat` hook patches baked into the
  pinned tree are his Ollama compatibility mechanism (MIT licence), replayed
  unmodified so the pinned tree is reproducible from a plain fetch.

## Build

See `docs/dg-preview-build.md`. Short version (macOS / Apple Silicon):

```sh
cmake -S llama/server --preset darwin -B build/llama-server-darwin
cmake --build build/llama-server-darwin --target llama-server llama-quantize -j
cmake --install build/llama-server-darwin --component llama-server --prefix dist
CGO_ENABLED=1 go build -trimpath -o dist/bin/ollama .
OLLAMA_HOST=127.0.0.1:11500 dist/bin/ollama serve
```

End-to-end verified 2026-06-11 on Apple M5 Max (128 GB, Metal): `ollama
create` from a DiffusionGemma Q4_K_M GGUF, `/api/generate`, `/api/chat`
(native template, thinking separated), `ollama run`, multi-block streaming,
and an autoregressive-model regression (existing library blobs load
unchanged through the compat layer).

Scope of that verification, precisely: the end-to-end pass ran with these
exact Go and compat changes, but with the inner llama.cpp tree at an
earlier private development build — the same server-mode and compat
changes on PR #24423's previous head, not the tree this pin fetches.
After the rebase onto the current PR head, the
pinned tree was re-verified at the `llama-server` level (oracle
byte-equivalence at seed 42 under both device-sampling defaults, scaffold
strip, throughput — see `BRANCH-README.md` on the pinned branch) and this
branch's exact pin was rebuilt and symbol-checked; the Ollama-level
end-to-end pass has not been re-run post-rebase.

## Licence and disclosure

MIT, same as Ollama. This README and the build documentation were prepared
with AI assistance; the changes and all public communication are authored
and reviewed by Audrey Tang.
