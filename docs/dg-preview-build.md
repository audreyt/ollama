# Building the `dg-preview` branch (DiffusionGemma, source-only)

This branch is an **unofficial, build-from-source-only preview** of
DiffusionGemma serving through Ollama. No binaries, no releases. See
`BRANCH-README.md` at the repository root for status, provenance and the
sunset commitment.

## How the llama.cpp pin works (the FetchContent mechanism)

Ollama does not vendor llama.cpp; it fetches it at configure time:

1. **`LLAMA_CPP_VERSION`** (repository root) holds the git ref to fetch.
   Upstream Ollama pins a ggml-org release tag (`b9509`). On this branch it
   holds a 40-character commit SHA — the tip of the
   [`audreyt/llama.cpp` `dg-preview` branch](https://github.com/audreyt/llama.cpp/tree/dg-preview),
   which is ggml-org PR #24423 (danielhanchen's DiffusionGemma core) + the
   `tools/server` block-diffusion mode + Ollama's own `llama/compat` hook
   patches already applied.
2. **`llama/server/CMakeLists.txt`** reads that file and passes it to
   `FetchContent_Declare(llama_cpp GIT_REPOSITORY ${LLAMA_CPP_GIT_REPOSITORY}
   GIT_TAG ...)`. The root superbuild (`cmake/local.cmake`) does the same via
   `ExternalProject_Add`. On this branch `LLAMA_CPP_GIT_REPOSITORY` defaults
   to `https://github.com/audreyt/llama.cpp.git` instead of ggml-org — this
   committed default is the entire pin override.
3. **Compat patching is a no-op here, by design.** Normally a `PATCH_COMMAND`
   (`llama/compat/apply-patch.cmake`) applies Ollama's hook patches to the
   freshly fetched tree. The pinned `dg-preview` tree already has them
   committed, and the applier is idempotent: it runs
   `git apply --reverse --check` first, detects "already applied", and skips.
   Builds are therefore reproducible whether or not the patch step runs.
4. **Developer source overrides** still work and bypass fetching entirely:
   - `-DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP=/path/to/llama.cpp` (CMake cache),
     or the `OLLAMA_LLAMA_CPP_SOURCE` environment variable.
   - With a source override, patching is intentionally skipped. If your tree
     is the `dg-preview` checkout (already patched), also pass
     `-DOLLAMA_LLAMA_CPP_SKIP_COMPAT_PATCH=ON` so the compat sources in
     `llama/compat/*.cpp` and `llama/compat/models/*.cpp` are still linked
     into `libllama`/`mtmd`. Without that flag the build will hit undefined
     `llama_ollama_compat::*` symbols.
5. **Shallow-clone caveat:** the fetch uses `GIT_SHALLOW TRUE`, which works
   because the pinned SHA is the `dg-preview` branch *tip*. If you re-pin to
   a non-tip commit, drop `GIT_SHALLOW` or push a tag.

Note: `94a91b19` on this branch fixes `llama/compat/models/laguna.cpp` for
the b9590-generation `llama_hparams::n_layer()` accessor API. That fix is
required against the `dg-preview` pin and **must not** be combined with the
upstream `b9509` pin (it breaks that build) — which is exactly why the pin
override is committed alongside it.

## Build (macOS / Apple Silicon, the tested path)

Requires: CMake ≥ 3.24, Go ≥ 1.22, Xcode command-line tools.

```sh
# 1. llama-server payload (static Metal binary, compat layer linked)
cmake -S llama/server --preset darwin -B build/llama-server-darwin
cmake --build build/llama-server-darwin --target llama-server llama-quantize -j
cmake --install build/llama-server-darwin --component llama-server --prefix dist

# 2. ollama Go binary
CGO_ENABLED=1 go build -trimpath -o dist/bin/ollama .

# 3. run on a side port (leave any installed Ollama alone)
OLLAMA_HOST=127.0.0.1:11500 OLLAMA_MODELS=$HOME/dg-models dist/bin/ollama serve
```

The `darwin` preset produces one static `llama-server` with embedded Metal
shaders; the install layout (`dist/bin/ollama`, `dist/lib/ollama/llama-server`)
mirrors a standard install, so the Go binary finds the payload via
`<exeDir>/../lib/ollama`.

Linux/Windows: the same FetchContent pin applies to the other presets, but
only macOS arm64 (Metal) has been verified end-to-end on this branch.

## Importing a model

`ollama create diffusiongemma -f Modelfile` with `FROM <DiffusionGemma .gguf>`
(PR #24423 GGUF conventions: arch `diffusion-gemma`, key
`diffusion.canvas_length`). Give the Modelfile a Go `TEMPLATE` that mirrors
the embedded jinja turn scaffold and ends at `<|turn>model\n` — bare,
untemplated prompts denoise to an empty canvas. Chat (`/api/chat`,
`ollama run` interactive) uses the GGUF's embedded template natively and
needs no Modelfile template; budget `num_predict >= 1024` so the answer
block lands after the thought block.

## Sharp edges (known, documented)

- Diffusion models run one request at a time (`numParallel` clamped to 1)
  with context capped at 8192; prompts longer than ~7936 tokens are rejected
  unless you raise `-c`/`-ub` at a compute-buffer cost.
- `/api/generate` returns the raw thought-channel scaffold (faithful to the
  upstream CLI); `/api/chat` separates thinking from content.
