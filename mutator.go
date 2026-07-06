// mutator.go — codebaseRetrieveMutator: auto-inject relevant chunks.

package codebase

import (
	"context"
	"errors"
	"fmt"
	"log"
	"strings"

	"github.com/taucentral/tau/pkg/tau"
)

// Compile-time assertion.
var _ tau.RequestMutator = (*codebaseRetrieveMutator)(nil)

// codebaseRetrieveMutator embeds the latest user message, queries the
// top-K chunks from the store, and prepends a single TextContent
// block to req.System. Non-aborting per the asymmetric contract:
// embed and non-ErrUnsupportedQuery query errors are logged and
// dropped.
type codebaseRetrieveMutator struct {
	store    tau.Store
	embedder Embedder
	limit    int
}

// MutateRequest implements tau.RequestMutator.
//
// Error precedence:
//
//  1. RetrieveLimit == 0    → mutator is a no-op (opt-out).
//  2. No user message       → return nil.
//  3. Embed query fails     → log "codebase: embed query: ..." and return nil.
//  4. Query returns
//     ErrUnsupportedQuery   → return nil silently (no log).
//  5. Query fails otherwise → log "codebase: query: ..." and return nil.
//  6. Query returns 0 rows  → return nil without injection.
//  7. Happy path            → prepend TextContent to req.System.
func (m *codebaseRetrieveMutator) MutateRequest(ctx context.Context, req *tau.Request) error {
	if m.limit <= 0 {
		return nil
	}
	if m.store == nil || m.embedder == nil {
		return nil
	}
	userText := latestUserText(req)
	if userText == "" {
		return nil
	}

	vec, err := m.embedder.Embed(ctx, userText)
	if err != nil {
		log.Printf("codebase: embed query: %v", err)
		return nil
	}

	entries, err := m.store.Query(ctx, tau.Query{
		EmbeddingQuery: vec,
		Limit:          m.limit,
	})
	if err != nil {
		if errors.Is(err, tau.ErrUnsupportedQuery) {
			return nil
		}
		log.Printf("codebase: query: %v", err)
		return nil
	}
	if len(entries) == 0 {
		return nil
	}

	block := tau.TextContent{Text: renderRetrieved(entries)}
	// Prepend; existing system blocks shift to higher indices.
	req.System = append([]tau.ContentBlock{block}, req.System...)
	return nil
}

// latestUserText extracts the text of the most recent user message.
// Returns empty string when there are no user turns or the latest
// user message has no text content.
func latestUserText(req *tau.Request) string {
	for i := len(req.Messages) - 1; i >= 0; i-- {
		msg := req.Messages[i]
		if msg.Role != "user" {
			continue
		}
		var sb strings.Builder
		for _, b := range msg.Content {
			if t, ok := b.(tau.TextContent); ok {
				sb.WriteString(t.Text)
				sb.WriteString("\n")
			}
		}
		text := strings.TrimSpace(sb.String())
		if text != "" {
			return text
		}
		// even if no text, this is the latest user turn — return "".
		return ""
	}
	return ""
}

// renderRetrieved formats entries as a system-prompt block.
//
// The header tells the model what the chunks are and how they were
// selected. Each chunk is numbered so the model can refer to them
// ([1], [2]) in its reasoning.
func renderRetrieved(entries []tau.Entry) string {
	var sb strings.Builder
	sb.WriteString("Relevant codebase chunks (semantic retrieval, top-")
	sb.WriteString(fmt.Sprintf("%d", len(entries)))
	sb.WriteString("):\n\n")
	for i, e := range entries {
		sb.WriteString(fmt.Sprintf("[%d] %s\n", i+1, sourceLabel(e)))
		// Trim very long chunks so the system prompt doesn't blow
		// the context budget. 1500 chars ≈ 400 tokens.
		text := e.Text
		const max = 1500
		if len(text) > max {
			text = text[:max] + "... (truncated)"
		}
		sb.WriteString(text)
		sb.WriteString("\n\n")
	}
	return strings.TrimRight(sb.String(), "\n")
}

// sourceLabel renders the Source + tag info for a chunk header.
func sourceLabel(e tau.Entry) string {
	if e.Source != "" {
		return e.Source
	}
	if len(e.Tags) > 0 {
		return strings.Join(e.Tags, ", ")
	}
	return e.ID
}
