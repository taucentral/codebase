// tool_search.go — codebase_search: model-invoked HeadlessTool.

package codebase

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/taucentral/tau/pkg/tau"

	"github.com/invopop/jsonschema"
)

// Compile-time assertion: codebaseSearchTool satisfies tau.HeadlessTool.
var _ tau.HeadlessTool = codebaseSearchTool{}

// codebaseSearchTool is the model-invoked explicit-search surface.
// It embeds NoRender to satisfy the full Tool interface without
// rendering code.
type codebaseSearchTool struct {
	tau.NoRender
	store       tau.Store
	embedder    Embedder
	defaultTopK int
	maxTopK     int
}

// searchArgs is the JSON schema for the tool's input.
type searchArgs struct {
	Query string `json:"query" jsonschema:"description=The search query. Required."`
	TopK  int    `json:"top_k,omitempty" jsonschema:"description=Maximum chunks to return. Defaults to 5, capped at 20.,minimum=1"`
}

func (t codebaseSearchTool) Name() string { return "codebase_search" }

func (t codebaseSearchTool) Description() string {
	return "Semantic search over the indexed codebase. Returns the most " +
		"relevant code chunks for the query. Use this when you need to " +
		"find code by concept (e.g. 'where is authentication handled?'). " +
		"The codebase must be indexed first via /codebase reindex."
}

func (t codebaseSearchTool) Parameters() jsonschema.Schema {
	r := new(jsonschema.Reflector)
	r.DoNotReference = true
	s := r.Reflect(&searchArgs{})
	if s == nil {
		return jsonschema.Schema{Type: "object"}
	}
	s.Version = ""
	s.ID = ""
	s.Definitions = nil
	return *s
}

func (t codebaseSearchTool) Execute(ctx context.Context, call tau.ToolCall) (tau.ToolResult, error) {
	var args searchArgs
	if err := json.Unmarshal(call.Args, &args); err != nil {
		return tau.NewErrorResult(fmt.Sprintf(
			"codebase_search: invalid arguments: %v (expected {\"query\": string, \"top_k\": int})",
			err)), nil
	}
	if strings.TrimSpace(args.Query) == "" {
		return tau.NewErrorResult("codebase_search: 'query' is required"), nil
	}
	topK := args.TopK
	if topK <= 0 {
		topK = t.defaultTopK
	}
	if topK <= 0 {
		topK = 5
	}
	if t.maxTopK > 0 && topK > t.maxTopK {
		topK = t.maxTopK
	}
	if topK > 20 {
		topK = 20
	}

	if t.embedder == nil {
		return tau.NewErrorResult("codebase_search: no embedder configured"), nil
	}
	vec, err := t.embedder.Embed(ctx, args.Query)
	if err != nil {
		return tau.NewErrorResult(fmt.Sprintf("codebase_search: embed failed: %v", err)), nil
	}

	if t.store == nil {
		return tau.NewErrorResult("codebase_search: no store configured"), nil
	}
	entries, err := t.store.Query(ctx, tau.Query{
		EmbeddingQuery: vec,
		Limit:          topK,
	})
	if err != nil {
		if errors.Is(err, tau.ErrUnsupportedQuery) {
			return tau.NewErrorResult(
				"codebase_search: store does not support embedding queries; index the repo first"), nil
		}
		return tau.NewErrorResult(fmt.Sprintf("codebase_search: query failed: %v", err)), nil
	}
	if len(entries) == 0 {
		return tau.NewTextResult("codebase_search: no matching chunks (index may be empty)"), nil
	}
	return tau.NewTextResult(formatSearchResults(entries)), nil
}

// formatSearchResults renders entries as numbered chunks.
func formatSearchResults(entries []tau.Entry) string {
	var sb strings.Builder
	for i, e := range entries {
		sb.WriteString(fmt.Sprintf("[%d] %s\n", i+1, e.Source))
		sb.WriteString(e.Text)
		sb.WriteString("\n\n")
	}
	return strings.TrimRight(sb.String(), "\n")
}
