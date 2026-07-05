// embedder.go — pluggable embedding interface and OpenAI-compatible default.
//
// The Embedder interface lets the plugin swap backends (network vs.
// custom) without touching retrieval logic. The default implementation
// speaks the OpenAI /v1/embeddings schema — the de facto standard that
// OpenAI direct, Ollama, vLLM, LMStudio, llama.cpp's OpenAI-compat
// server, and OpenRouter all expose. A BaseURL override points the
// client at any of them. Bespoke-schema providers (Voyage, Cohere,
// Google) are wired via cfg.Embedder — no plugin changes required.

package codebase

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
)

// Embedder turns text into dense vectors. Implementations MUST be
// safe for concurrent use — the indexer batch-embeds and the retrieve
// mutator embeds the user message on every turn.
type Embedder interface {
	// Embed returns a single vector for one text.
	Embed(ctx context.Context, text string) ([]float32, error)

	// EmbedBatch returns one vector per input text. The returned
	// slice MUST have the same length as `texts`; missing vectors
	// are an error.
	EmbedBatch(ctx context.Context, texts []string) ([][]float32, error)

	// Dim returns the dimensionality of every vector this embedder
	// produces. The vector store rejects entries whose Embedding
	// length does not match.
	Dim() int
}

// OpenAICompatibleEmbedder speaks the OpenAI `/v1/embeddings` HTTP
// schema — the de facto standard for embedding endpoints. The same
// schema is spoken by OpenAI direct, Ollama, vLLM, LMStudio,
// llama.cpp's OpenAI-compat server, OpenRouter, and similar. Point
// BaseURL at any of them.
//
// Default model: text-embedding-3-small (1536 dims).
// Auth: read from OpenAIAPIKey or the `OPENAI_API_KEY` env var.
// Endpoint: read from OpenAIBaseURL or the default
// `https://api.openai.com/v1` (so OpenAI users don't think about it;
// any compat endpoint is a BaseURL override).
type OpenAICompatibleEmbedder struct {
	APIKey  string
	Model   string
	BaseURL string
	HTTP    *http.Client
	dim     int
}

// Compile-time assertion: *OpenAICompatibleEmbedder implements Embedder.
var _ Embedder = (*OpenAICompatibleEmbedder)(nil)

// NewOpenAICompatibleEmbedder constructs an OpenAI-compatible embedder.
// If apiKey is empty, it falls back to OPENAI_API_KEY. If model is
// empty, defaults to text-embedding-3-small (1536 dims). If baseURL is
// empty, defaults to the public OpenAI endpoint.
func NewOpenAICompatibleEmbedder(apiKey, model, baseURL string) (*OpenAICompatibleEmbedder, error) {
	if apiKey == "" {
		apiKey = os.Getenv("OPENAI_API_KEY")
	}
	if apiKey == "" {
		return nil, errors.New("codebase: OpenAI-compatible embedder requires OPENAI_API_KEY")
	}
	if model == "" {
		model = "text-embedding-3-small"
	}
	if baseURL == "" {
		baseURL = "https://api.openai.com/v1"
	}
	return &OpenAICompatibleEmbedder{
		APIKey:  apiKey,
		Model:   model,
		BaseURL: baseURL,
		HTTP:    http.DefaultClient,
		dim:     openAIDimForModel(model),
	}, nil
}

// openAIDimForModel returns the documented dimension for known OpenAI
// embedding models. Unknown models default to 1536 (3-small); the
// first Embed call will surface any mismatch via the store's dimension
// check.
func openAIDimForModel(model string) int {
	switch model {
	case "text-embedding-3-small":
		return 1536
	case "text-embedding-3-large":
		return 3072
	case "text-embedding-ada-002":
		return 1536
	default:
		return 1536
	}
}

func (e *OpenAICompatibleEmbedder) Dim() int { return e.dim }

func (e *OpenAICompatibleEmbedder) Embed(ctx context.Context, text string) ([]float32, error) {
	vecs, err := e.EmbedBatch(ctx, []string{text})
	if err != nil {
		return nil, err
	}
	if len(vecs) != 1 {
		return nil, fmt.Errorf("codebase: openai-compatible embedder returned %d vectors for 1 input", len(vecs))
	}
	return vecs[0], nil
}

func (e *OpenAICompatibleEmbedder) EmbedBatch(ctx context.Context, texts []string) ([][]float32, error) {
	if len(texts) == 0 {
		return nil, nil
	}
	body, err := json.Marshal(map[string]any{
		"model": e.Model,
		"input": texts,
	})
	if err != nil {
		return nil, fmt.Errorf("codebase: openai marshal: %w", err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		strings.TrimRight(e.BaseURL, "/")+"/embeddings", bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("codebase: openai request: %w", err)
	}
	req.Header.Set("Authorization", "Bearer "+e.APIKey)
	req.Header.Set("Content-Type", "application/json")

	resp, err := e.HTTP.Do(req)
	if err != nil {
		return nil, fmt.Errorf("codebase: openai http: %w", err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("codebase: openai read: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("codebase: openai status %d: %s", resp.StatusCode, string(raw))
	}

	var parsed struct {
		Data []struct {
			Embedding []float32 `json:"embedding"`
			Index     int       `json:"index"`
		} `json:"data"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return nil, fmt.Errorf("codebase: openai decode: %w", err)
	}
	if len(parsed.Data) != len(texts) {
		return nil, fmt.Errorf("codebase: openai returned %d vectors for %d inputs",
			len(parsed.Data), len(texts))
	}
	// OpenAI may reorder by `index`; re-align to input order.
	out := make([][]float32, len(texts))
	for _, d := range parsed.Data {
		if d.Index < 0 || d.Index >= len(texts) {
			return nil, fmt.Errorf("codebase: openai returned out-of-range index %d", d.Index)
		}
		out[d.Index] = d.Embedding
	}
	for i, v := range out {
		if v == nil {
			return nil, fmt.Errorf("codebase: openai missing vector at index %d", i)
		}
	}
	return out, nil
}

// ErrEmbedderUnavailable is returned by selectEmbedder when no embedder
// source is configured.
var ErrEmbedderUnavailable = errors.New("codebase: no embedder configured (set cfg.Embedder or OPENAI_API_KEY)")

// selectEmbedder picks an embedder based on configuration. If cfg.Embedder
// is non-nil it wins. Otherwise an OpenAI-compatible embedder is built
// when an API key is available. Anything else is an error.
func selectEmbedder(cfg Config) (Embedder, error) {
	if cfg.Embedder != nil {
		return cfg.Embedder, nil
	}
	if cfg.OpenAIAPIKey != "" || os.Getenv("OPENAI_API_KEY") != "" {
		return NewOpenAICompatibleEmbedder(cfg.OpenAIAPIKey, cfg.OpenAIModel, cfg.OpenAIBaseURL)
	}
	return nil, ErrEmbedderUnavailable
}
