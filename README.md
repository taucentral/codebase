# codebase — repository RAG plugin for tau

The codebase plugin gives tau semantic search over a repository: a
vector-aware `tau.Store` (`SQLiteVecStore`), a pluggable embedder
interface with one default implementation
(`OpenAICompatibleEmbedder`, which speaks the OpenAI
`/v1/embeddings` schema — the de facto standard spoken by OpenAI
direct, Ollama, vLLM, LMStudio, llama.cpp's OpenAI-compat server,
OpenRouter), line-window chunking, an external indexer CLI, and
three retrieval surfaces (auto-inject mutator, model-invoked tool,
user-invoked slash command).

The plugin is opt-in: the runtime does not auto-register it and it
does not appear in `BuiltinTools()`.

## Install

```sh
go get github.com/coevin/tau-plugins/codebase
```

## Configure

The plugin reads `.tau/codebase.toml` (TOML subset; unknown fields
are rejected). All fields are optional; documented defaults apply
when the file is absent.

```toml
# .tau/codebase.toml
retrieve_limit     = 5
openai_api_key     = "sk-..."     # or env: OPENAI_API_KEY
openai_model       = "text-embedding-3-small"
# openai_base_url = "http://localhost:11434/v1"  # Ollama / llama.cpp / etc.
# include_extensions = [".go", ".md"]
# exclude_dirs       = ["vendor", "build"]
chunk_max_lines           = 150
chunk_overlap             = 30
chunk_one_chunk_max_lines = 200
```

## Index

Run the external CLI on demand or via a git hook:

```sh
go run ./cmd/tau-codebase-index --root .
```

### Git hook (post-commit)

Add the following to `.git/hooks/post-commit` (make it executable):

```sh
#!/bin/sh
# Re-index changed files after each commit. Runs in the background
# so the commit prompt returns immediately.
nohup tau-codebase-index --root "$(git rev-parse --show-toplevel)" \
    >/tmp/tau-codebase-index.log 2>&1 &
```

The indexer is incremental via mtime: unchanged files are skipped and
deleted files have their chunks removed. The index lags by one commit
in the git-hook path — run `/codebase reindex` in the agent for a
manual refresh.

## Register

```go
import (
    "github.com/coevin/tau-plugins/codebase"
    "github.com/coevin/tau/pkg/tau"
)

func main() {
    cfg, err := codebase.LoadConfig(".", "")
    if err != nil { log.Fatal(err) }

    plugin, err := codebase.New(cfg)
    if err != nil { log.Fatal(err) }

    reg := tau.NewRegistry()
    for _, c := range plugin.Commands() { reg.Register(c) }

    sess, err := tau.CreateAgentSession(ctx, tau.Options{
        Cwd:          ".",
        Model:        "...",
        LLMClient:    /* ... */,
        Tools:        append(tau.BuiltinTools(), plugin.Tools()...),
        Middleware:   anySlice(plugin.Mutators()),
        SlashCommands: reg,
        // Store is constructed by the plugin when nil. Pass an explicit
        // store if you want to share it with other plugins.
    })
    _ = sess
}

// anySlice converts []tau.RequestMutator to []any for Options.Middleware.
func anySlice(ms []tau.RequestMutator) []any {
    out := make([]any, len(ms))
    for i, m := range ms { out[i] = m }
    return out
}
```

The model needs a system-prompt instruction to know about
`codebase_search`:

> You have a `codebase_search` tool that returns semantically
> relevant code chunks. Use it before `grep` or `read` when the user
> asks conceptual questions like "where is X handled?".

## Surfaces

1. **`codebaseRetrieveMutator`** — auto-inject. Embeds the latest user
   message; queries top-K chunks; prepends a single `TextContent`
   block to `req.System`. Non-aborting.
2. **`codebase_search` tool** — model-invoked. Returns formatted
   chunks. JSON schema: `{query: string, top_k?: int}`.
3. **`/codebase <query>|reindex|status`** — user-invoked.

## Backend

- **Driver:** `modernc.org/sqlite` (pure-Go, CGO-free per CLAUDE.md).
- **Vector table:** `modernc.org/sqlite/vec` blank-import sub-package
  registers the `vec0` virtual table module and the `vec_f32`,
  `vec_distance_L2`, `vec_distance_cosine`, `vec_version` SQL
  functions via package `init()`. No `LOAD EXTENSION` call.
- **Schema:** `vec_chunks` virtual table for KNN, joined to a
  `chunks` metadata table for text and tags.
- **Compatibility:** the `github.com/viant/sqlite-vec` and
  `github.com/asg017/sqlite-vec-go-bindings` packages are NOT used —
  neither exposes the canonical `vec0` semantics against modernc.

## Local / offline embeddings

The plugin ships one default embedder (`OpenAICompatibleEmbedder`)
that speaks the OpenAI `/v1/embeddings` schema — the de facto
standard many endpoints mirror. For local / offline embeddings,
point `openai_base_url` at a sidecar you already manage:

- **Ollama** — `openai_base_url = "http://localhost:11434/v1"`
- **llama.cpp OpenAI-compat server** — `openai_base_url = "http://localhost:8080/v1"`
- **vLLM** — `openai_base_url = "http://localhost:8000/v1"`
- **LMStudio** — `openai_base_url = "http://localhost:1234/v1"`

No in-process local embedder ships in v1 — every realistic pure-Go
ONNX option needs CGO (violates the project's no-CGO rule). The
`Embedder` interface lets users wire a bespoke in-process impl
without plugin changes.
