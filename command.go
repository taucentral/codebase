// command.go — /codebase slash command with three modes.

package codebase

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/taucentral/tau/pkg/tau"
)

// Compile-time assertion: *codebaseCommand satisfies tau.Command.
var _ tau.Command = (*codebaseCommand)(nil)

// codebaseCommand is the user-invoked slash command. It dispatches
// three modes plus an empty-args description fallback.
type codebaseCommand struct {
	cfg Config
}

func (c *codebaseCommand) Name() string { return "/codebase" }

func (c *codebaseCommand) ShortHelp() string {
	return "Search the indexed codebase: /codebase <query> | reindex | status"
}

// Execute dispatches:
//
//	/codebase              → print description
//	/codebase reindex      → call Index, report stats
//	/codebase status       → print store size, embedder dim, last mtime
//	/codebase <query>      → semantic search, print formatted results
func (c *codebaseCommand) Execute(ctx context.Context, args string, session tau.CommandSession) (string, error) {
	mode := strings.TrimSpace(args)
	if mode == "" {
		return c.shortDescription(), nil
	}
	switch mode {
	case "reindex":
		return c.runReindex(ctx)
	case "status":
		return c.runStatus(ctx)
	default:
		return c.runQuery(ctx, mode)
	}
}

func (c *codebaseCommand) shortDescription() string {
	return strings.Join([]string{
		"codebase plugin — semantic code search.",
		"",
		"Usage:",
		"  /codebase <query>   Semantic search the indexed codebase.",
		"  /codebase reindex   Walk the repo and (re)build the index.",
		"  /codebase status    Show index size, embedder dim, last mtime.",
		"",
		"Configure via .tau/codebase.toml. Requires OPENAI_API_KEY",
		"(or set openai_base_url for a compat endpoint like Ollama",
		"/ vLLM / llama.cpp server).",
	}, "\n")
}

func (c *codebaseCommand) runReindex(ctx context.Context) (string, error) {
	stats, err := Index(ctx, c.cfg)
	if err != nil {
		return "", err
	}
	return stats.String(), nil
}

func (c *codebaseCommand) runStatus(ctx context.Context) (string, error) {
	emb, embErr := selectEmbedder(c.cfg)
	dim := -1
	embLabel := "no embedder configured"
	if embErr == nil {
		dim = emb.Dim()
		embLabel = embedderKind(emb)
	}

	store := c.cfg.Store
	if store == nil {
		// best-effort: construct an ephemeral store to read meta.
		if dim <= 0 {
			dim = 1536 // OpenAI default; the status display corrects below
		}
		s, err := NewSQLiteVecStore(c.cfg.DBPath, dim)
		if err != nil {
			return "", fmt.Errorf("codebase status: open store: %w", err)
		}
		defer s.Close()
		store = s
	}

	chunks := 0
	if vs, ok := store.(*SQLiteVecStore); ok {
		if n, err := vs.CountChunks(ctx); err == nil {
			chunks = n
		}
	}

	lastMtime := "never"
	if vs, ok := store.(*SQLiteVecStore); ok {
		if v, _ := vs.GetMeta(ctx, metaKeyLastIndexedMtime); v != "" {
			if unix := parseInt64(v); unix > 0 {
				lastMtime = time.Unix(unix, 0).UTC().Format(time.RFC3339)
			}
		}
	}

	var sb strings.Builder
	sb.WriteString("codebase status:\n")
	sb.WriteString(fmt.Sprintf("  store path:    %s\n", c.cfg.DBPath))
	sb.WriteString(fmt.Sprintf("  embedder:      %s (dim %d)\n", embLabel, dim))
	sb.WriteString(fmt.Sprintf("  chunks:        %d\n", chunks))
	sb.WriteString(fmt.Sprintf("  last indexed:  %s\n", lastMtime))
	sb.WriteString(fmt.Sprintf("  root:          %s\n", c.cfg.Root))
	return strings.TrimRight(sb.String(), "\n"), nil
}

func (c *codebaseCommand) runQuery(ctx context.Context, query string) (string, error) {
	emb, err := selectEmbedder(c.cfg)
	if err != nil {
		return "", err
	}
	vec, err := emb.Embed(ctx, query)
	if err != nil {
		return "", fmt.Errorf("codebase: embed query: %w", err)
	}
	store := c.cfg.Store
	if store == nil {
		s, err := NewSQLiteVecStore(c.cfg.DBPath, emb.Dim())
		if err != nil {
			return "", err
		}
		defer s.Close()
		store = s
	}
	limit := c.cfg.ToolTopKDefault
	if limit <= 0 {
		limit = 5
	}
	entries, err := store.Query(ctx, tau.Query{
		EmbeddingQuery: vec,
		Limit:          limit,
	})
	if err != nil {
		if errors.Is(err, tau.ErrUnsupportedQuery) {
			return "codebase: store does not support embedding queries; run /codebase reindex first", nil
		}
		return "", err
	}
	if len(entries) == 0 {
		return "codebase: no matching chunks (index may be empty; run /codebase reindex)", nil
	}
	return formatSearchResults(entries), nil
}

func parseInt64(s string) int64 {
	var n int64
	for _, c := range s {
		if c < '0' || c > '9' {
			return 0
		}
		n = n*10 + int64(c-'0')
	}
	return n
}

// embedderKind returns a short label for the configured embedder,
// used by /codebase status. The type-switch covers the shipped default
// impl cleanly; bespoke Embedders fall through to "custom".
func embedderKind(emb Embedder) string {
	if emb == nil {
		return "none"
	}
	switch emb.(type) {
	case *OpenAICompatibleEmbedder:
		return "openai-compatible"
	default:
		return "custom"
	}
}
