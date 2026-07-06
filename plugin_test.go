package codebase

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/taucentral/tau/pkg/tau"
)

// Test 1 + Test 2: chunk extraction.
func TestChunkFile(t *testing.T) {
	t.Run("small file becomes one chunk", func(t *testing.T) {
		lines := make([]string, 50)
		for i := range lines {
			lines[i] = "line " + itoa(i+1)
		}
		content := strings.Join(lines, "\n") + "\n"
		chunks := ChunkFile("a.txt", []byte(content), DefaultChunkConfig())
		if len(chunks) != 1 {
			t.Fatalf("want 1 chunk, got %d", len(chunks))
		}
		if chunks[0].StartLine != 1 || chunks[0].EndLine != 50 {
			t.Errorf("chunk line range: want 1-50, got %d-%d",
				chunks[0].StartLine, chunks[0].EndLine)
		}
	})

	t.Run("large file splits with overlap", func(t *testing.T) {
		cfg := ChunkConfig{MaxLines: 150, Overlap: 30, OneChunkMaxLines: 200}
		lines := make([]string, 1000)
		for i := range lines {
			lines[i] = "line " + itoa(i+1)
		}
		content := strings.Join(lines, "\n") + "\n"
		chunks := ChunkFile("big.txt", []byte(content), cfg)
		if len(chunks) < 2 {
			t.Fatalf("want multiple chunks, got %d", len(chunks))
		}
		// Test 3: adjacent chunks overlap by exactly Overlap lines.
		for i := 0; i < len(chunks)-1; i++ {
			a := chunks[i].Text
			b := chunks[i+1].Text
			aLines := strings.Split(a, "\n")
			bLines := strings.Split(b, "\n")
			overlap := 30
			if len(aLines) < overlap || len(bLines) < overlap {
				t.Fatalf("chunk %d/%d too small for overlap check", i, i+1)
			}
			tail := aLines[len(aLines)-overlap:]
			head := bLines[:overlap]
			for j := range tail {
				if tail[j] != head[j] {
					t.Fatalf("chunks %d→%d: tail[%d] %q != head[%d] %q",
						i, i+1, j, tail[j], j, head[j])
				}
			}
		}
	})
}

// Test 3: file filtering (include / exclude rules).
func TestWalkFilters(t *testing.T) {
	dir := t.TempDir()
	writeFile(t, dir, "pkg/main.go", "package main\n")
	writeFile(t, dir, "pkg/sub/util.go", "package util\n")
	writeFile(t, dir, "node_modules/dep/index.js", "module.exports = 1\n")
	writeFile(t, dir, "build/out.txt", "ignored\n")
	writeFile(t, dir, "data.bin", "\x00\x01")
	writeFile(t, dir, "README.md", "# hi\n")
	// vendor dir excluded by default
	writeFile(t, dir, "vendor/v.go", "package vendor\n")

	cfg := DefaultConfig()
	cfg.Root = dir
	cfg.MaxFileBytes = 1 << 20
	res, err := Walk(context.Background(), cfg)
	if err != nil {
		t.Fatalf("Walk: %v", err)
	}
	got := make(map[string]bool)
	for _, r := range res {
		got[r.Rel] = true
	}
	want := []string{"pkg/main.go", "pkg/sub/util.go", "README.md"}
	for _, w := range want {
		if !got[w] {
			t.Errorf("missing %q", w)
		}
	}
	notWant := []string{"node_modules/dep/index.js", "build/out.txt", "data.bin", "vendor/v.go"}
	for _, nw := range notWant {
		if got[nw] {
			t.Errorf("unexpected %q (should be filtered)", nw)
		}
	}
}

// Test 4 + Test 5: embedder round-trip.
func TestEmbedders(t *testing.T) {
	t.Run("fixed embedder is deterministic", func(t *testing.T) {
		e := newFixedEmbedder(384)
		v1, err := e.Embed(context.Background(), "hello")
		if err != nil {
			t.Fatal(err)
		}
		if len(v1) != 384 {
			t.Fatalf("want dim 384, got %d", len(v1))
		}
		v2, _ := e.Embed(context.Background(), "hello")
		for i := range v1 {
			if v1[i] != v2[i] {
				t.Fatalf("embedder not deterministic at index %d", i)
			}
		}
	})

	t.Run("OpenAICompatibleEmbedder rejects missing API key", func(t *testing.T) {
		old := os.Getenv("OPENAI_API_KEY")
		os.Unsetenv("OPENAI_API_KEY")
		defer os.Setenv("OPENAI_API_KEY", old)

		_, err := NewOpenAICompatibleEmbedder("", "text-embedding-3-small", "")
		if err == nil {
			t.Fatal("want error when API key missing")
		}
	})

	t.Run("OpenAICompatibleEmbedder Dim is 1536", func(t *testing.T) {
		e := &OpenAICompatibleEmbedder{APIKey: "x", Model: "text-embedding-3-small", dim: 1536}
		if e.Dim() != 1536 {
			t.Errorf("want 1536, got %d", e.Dim())
		}
	})

	// Real httptest round-trip: the OpenAI-compatible embedder POSTs
	// to {BaseURL}/embeddings, the server returns canned 1536-dim
	// vectors, the client parses them, the store round-trips them via
	// Put + Query. Satisfies task 12.4 properly (was constructor-only).
	t.Run("OpenAICompatibleEmbedder round-trip via httptest", func(t *testing.T) {
		const dim = 1536
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/embeddings" {
				http.NotFound(w, r)
				return
			}
			var req struct {
				Model string   `json:"model"`
				Input []string `json:"input"`
			}
			if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
				http.Error(w, err.Error(), 400)
				return
			}
			type vecItem struct {
				Embedding []float32 `json:"embedding"`
				Index     int       `json:"index"`
			}
			out := struct {
				Data []vecItem `json:"data"`
			}{Data: make([]vecItem, len(req.Input))}
			for i := range req.Input {
				vec := make([]float32, dim)
				// Deterministic non-zero vector per input index.
				for j := range vec {
					vec[j] = float32(i+1) / float32(j+1)
				}
				out.Data[i] = vecItem{Embedding: vec, Index: i}
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(out)
		}))
		defer srv.Close()

		emb, err := NewOpenAICompatibleEmbedder("k", "text-embedding-3-small", srv.URL)
		if err != nil {
			t.Fatal(err)
		}
		if emb.Dim() != dim {
			t.Fatalf("Dim: want %d, got %d", dim, emb.Dim())
		}
		vec, err := emb.Embed(context.Background(), "auth login")
		if err != nil {
			t.Fatalf("Embed: %v", err)
		}
		if len(vec) != dim {
			t.Fatalf("vec len: want %d, got %d", dim, len(vec))
		}

		// Round-trip through the store: Put the vector, query for it,
		// confirm it comes back as the nearest neighbour.
		s := newTempSQLiteStore(t, dim)
		ctx := context.Background()
		if err := s.Put(ctx, tau.Entry{
			ID:        "rt-1",
			Text:      "auth login",
			Embedding: vec,
			Timestamp: fixedTime(),
		}); err != nil {
			t.Fatalf("Put: %v", err)
		}
		res, err := s.Query(ctx, tau.Query{EmbeddingQuery: vec, Limit: 1})
		if err != nil {
			t.Fatalf("Query: %v", err)
		}
		if len(res) != 1 || res[0].ID != "rt-1" {
			t.Fatalf("round-trip: want [rt-1], got %+v", res)
		}
	})

	// Selector: cfg.Embedder wins; OPENAI_API_KEY constructs
	// *OpenAICompatibleEmbedder; nothing configured → ErrEmbedderUnavailable.
	t.Run("selectEmbedder branches", func(t *testing.T) {
		old := os.Getenv("OPENAI_API_KEY")
		defer os.Setenv("OPENAI_API_KEY", old)

		// Branch 1: cfg.Embedder wins.
		fixed := newFixedEmbedder(8)
		got, err := selectEmbedder(Config{Embedder: fixed})
		if err != nil {
			t.Fatalf("cfg.Embedder set: %v", err)
		}
		if got != fixed {
			t.Errorf("cfg.Embedder not returned verbatim")
		}

		// Branch 2: API key present → *OpenAICompatibleEmbedder.
		os.Setenv("OPENAI_API_KEY", "test-key")
		got, err = selectEmbedder(Config{})
		if err != nil {
			t.Fatalf("env key set: %v", err)
		}
		if _, ok := got.(*OpenAICompatibleEmbedder); !ok {
			t.Errorf("env key set: want *OpenAICompatibleEmbedder, got %T", got)
		}

		// Branch 3: nothing configured → ErrEmbedderUnavailable.
		os.Unsetenv("OPENAI_API_KEY")
		_, err = selectEmbedder(Config{})
		if !errors.Is(err, ErrEmbedderUnavailable) {
			t.Errorf("nothing set: want ErrEmbedderUnavailable, got %v", err)
		}
	})
}

// Test 6: vector store Put + Query (KNN ordering).
func TestSQLiteVecStorePutQuery(t *testing.T) {
	// Use a higher dim than 4 so bag-of-words test embedder separates
	// entries cleanly (in 4 dims random ±1 vectors are too correlated).
	const dim = 384
	s := newTempSQLiteStore(t, dim)
	ctx := context.Background()
	emb := newFixedEmbedder(dim)

	entries := []string{
		"alpha authentication login",
		"beta beta beta beta",
		"gamma networking socket",
		"delta database sql query",
		"epsilon logging telemetry",
		"zeta configuration yaml",
		"eta cache redis",
		"theta auth oauth",
		"iota session cookie",
		"kappa ratelimit quota",
	}
	for i, text := range entries {
		if err := s.Put(ctx, tau.Entry{
			ID:        "id-" + itoa(i),
			Text:      text,
			Tags:      []string{"codebase"},
			Embedding: mustEmbed(emb, text),
			Timestamp: fixedTime(),
		}); err != nil {
			t.Fatalf("Put %d: %v", i, err)
		}
	}

	q := mustEmbed(emb, "alpha authentication")
	res, err := s.Query(ctx, tau.Query{EmbeddingQuery: q, Limit: 3})
	if err != nil {
		t.Fatalf("Query: %v", err)
	}
	if len(res) == 0 {
		t.Fatal("want results, got none")
	}
	if res[0].ID != "id-0" {
		t.Errorf("want id-0 nearest, got %q", res[0].ID)
	}
}

// Test 7: vector store rejects oversized vectors.
func TestSQLiteVecStoreRejectsWrongDim(t *testing.T) {
	s := newTempSQLiteStore(t, 4)
	ctx := context.Background()
	err := s.Put(ctx, tau.Entry{
		ID:        "x",
		Text:      "x",
		Embedding: []float32{1, 2, 3, 4, 5}, // dim 5
	})
	if err == nil {
		t.Fatal("want error for wrong dim")
	}
	// store unchanged
	n, _ := s.CountChunks(ctx)
	if n != 0 {
		t.Errorf("store mutated: %d chunks", n)
	}
}

// Test 8: keyword fallback.
func TestSQLiteVecStoreKeyword(t *testing.T) {
	s := newTempSQLiteStore(t, 4)
	ctx := context.Background()
	if err := s.Put(ctx, tau.Entry{ID: "a", Text: "auth login session", Timestamp: fixedTime()}); err != nil {
		t.Fatalf("Put a: %v", err)
	}
	if err := s.Put(ctx, tau.Entry{ID: "b", Text: "database pool", Timestamp: fixedTime()}); err != nil {
		t.Fatalf("Put b: %v", err)
	}
	res, err := s.Query(ctx, tau.Query{KeywordQuery: "auth"})
	if err != nil {
		t.Fatalf("Query keyword: %v", err)
	}
	if len(res) != 1 || res[0].ID != "a" {
		t.Errorf("want [a], got %+v", res)
	}
}

// Test (3.3 tags branch): Query with TagsQuery returns only entries
// tagged with every queried tag (AND semantics).
func TestSQLiteVecStoreTagsQuery(t *testing.T) {
	s := newTempSQLiteStore(t, 4)
	ctx := context.Background()
	entries := []tau.Entry{
		{ID: "a", Text: "auth handler", Tags: []string{"codebase", "path:auth", "lang:go"}, Timestamp: fixedTime()},
		{ID: "b", Text: "auth middleware", Tags: []string{"codebase", "path:auth", "lang:ts"}, Timestamp: fixedTime()},
		{ID: "c", Text: "db pool", Tags: []string{"codebase", "path:db", "lang:go"}, Timestamp: fixedTime()},
	}
	for _, e := range entries {
		if err := s.Put(ctx, e); err != nil {
			t.Fatalf("Put %s: %v", e.ID, err)
		}
	}

	// Single-tag filter: every entry tagged codebase (all 3).
	res, err := s.Query(ctx, tau.Query{TagsQuery: []string{"codebase"}, Limit: 100})
	if err != nil {
		t.Fatalf("Query tags (single): %v", err)
	}
	if len(res) != 3 {
		t.Errorf("tags={codebase}: want 3 entries, got %d (%+v)", len(res), res)
	}

	// AND filter: codebase AND path:auth → a, b.
	res, err = s.Query(ctx, tau.Query{TagsQuery: []string{"codebase", "path:auth"}, Limit: 100})
	if err != nil {
		t.Fatalf("Query tags (AND): %v", err)
	}
	if len(res) != 2 {
		t.Errorf("tags={codebase,path:auth}: want 2 entries, got %d (%+v)", len(res), res)
	}
	got := make(map[string]bool, len(res))
	for _, e := range res {
		got[e.ID] = true
	}
	if !got["a"] || !got["b"] {
		t.Errorf("want [a,b], got %v", got)
	}

	// Three-tag AND: only a matches.
	res, err = s.Query(ctx, tau.Query{TagsQuery: []string{"codebase", "path:auth", "lang:go"}, Limit: 100})
	if err != nil {
		t.Fatalf("Query tags (triple): %v", err)
	}
	if len(res) != 1 || res[0].ID != "a" {
		t.Errorf("tags={codebase,path:auth,lang:go}: want [a], got %+v", res)
	}

	// No-match tag: empty result, no error.
	res, err = s.Query(ctx, tau.Query{TagsQuery: []string{"nonexistent"}, Limit: 100})
	if err != nil {
		t.Fatalf("Query tags (no-match): %v", err)
	}
	if len(res) != 0 {
		t.Errorf("tags={nonexistent}: want 0 entries, got %d", len(res))
	}
}

// Test 9: index walk (synthetic repo).
func TestIndexWalk(t *testing.T) {
	dir := newTempRepo(t)
	writeFile(t, dir, "main.go", "package main\nfunc main() {}\n")
	writeFile(t, dir, "util.go", "package main\n\nfunc util() int { return 42 }\n")
	cfg, err := LoadConfig(dir, "")
	if err != nil {
		t.Fatal(err)
	}
	cfg.Embedder = newFixedEmbedder(4)
	cfg.TimeNow = fixedTime

	stats, err := Index(context.Background(), cfg)
	if err != nil {
		t.Fatalf("Index: %v", err)
	}
	if stats.FilesIndexed != 2 {
		t.Errorf("want 2 files indexed, got %d", stats.FilesIndexed)
	}
	if stats.ChunksIndexed == 0 {
		t.Errorf("want > 0 chunks, got 0")
	}
}

// Test 10: incremental index (mtime skip).
func TestIndexIncremental(t *testing.T) {
	dir := newTempRepo(t)
	path := writeFile(t, dir, "a.go", "package main\nfunc a() {}\n")
	cfg, _ := LoadConfig(dir, "")
	cfg.Embedder = newFixedEmbedder(4)
	cfg.TimeNow = fixedTime

	if _, err := Index(context.Background(), cfg); err != nil {
		t.Fatal(err)
	}
	// Second run with no change → 0 embeds.
	stats2, err := Index(context.Background(), cfg)
	if err != nil {
		t.Fatalf("second Index: %v", err)
	}
	if stats2.EmbedCalls != 0 {
		t.Errorf("want 0 embed calls on no-op reindex, got %d", stats2.EmbedCalls)
	}
	// Touch the file with a newer mtime.
	newTime := time.Now().Add(5 * time.Second)
	if err := os.Chtimes(path, newTime, newTime); err != nil {
		t.Fatal(err)
	}
	stats3, err := Index(context.Background(), cfg)
	if err != nil {
		t.Fatalf("third Index: %v", err)
	}
	if stats3.EmbedCalls == 0 {
		t.Errorf("want > 0 embed calls after touch, got 0")
	}
}

// Test 11: index handles deleted files — their chunks are swept.
func TestIndexDeletesStale(t *testing.T) {
	dir := newTempRepo(t)
	writeFile(t, dir, "a.go", "package main\nfunc a() {}\n")
	bPath := writeFile(t, dir, "b.go", "package main\nfunc b() {}\n")
	cfg, _ := LoadConfig(dir, "")
	cfg.Embedder = newFixedEmbedder(4)
	cfg.TimeNow = fixedTime

	if _, err := Index(context.Background(), cfg); err != nil {
		t.Fatal(err)
	}

	// Open the store; record the chunk counts per file before delete.
	store, err := NewSQLiteVecStore(cfg.DBPath, 4)
	if err != nil {
		t.Fatal(err)
	}
	beforeA := countChunksForPath(t, store, "a.go")
	beforeB := countChunksForPath(t, store, "b.go")
	if beforeA == 0 || beforeB == 0 {
		t.Fatalf("expected both files indexed: a=%d b=%d", beforeA, beforeB)
	}
	if err := store.Close(); err != nil {
		t.Fatal(err)
	}

	// Delete b.go.
	if err := os.Remove(bPath); err != nil {
		t.Fatal(err)
	}

	// Re-index. Touching a.go gives it a newer mtime than the
	// first run's watermark, so it gets re-indexed; b.go is no
	// longer on disk, so the deletion sweep drops its chunks.
	cfg2, _ := LoadConfig(dir, "")
	cfg2.Embedder = newFixedEmbedder(4)
	cfg2.TimeNow = fixedTime
	aPath := filepath.Join(dir, "a.go")
	newTime := time.Now().Add(5 * time.Second)
	if err := os.Chtimes(aPath, newTime, newTime); err != nil {
		t.Fatal(err)
	}
	if _, err := Index(context.Background(), cfg2); err != nil {
		t.Fatalf("Index after delete: %v", err)
	}

	// Verify: a.go chunks remain; b.go chunks are gone.
	store2, err := NewSQLiteVecStore(cfg2.DBPath, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer store2.Close()
	if got := countChunksForPath(t, store2, "a.go"); got == 0 {
		t.Errorf("a.go chunks missing after sweep: got %d", got)
	}
	if got := countChunksForPath(t, store2, "b.go"); got != 0 {
		t.Errorf("b.go chunks not swept: got %d (want 0)", got)
	}
}

// countChunksForPath counts chunks whose Source matches `path`. It
// supports the TestIndexDeletesStale assertion.
func countChunksForPath(t *testing.T, s *SQLiteVecStore, path string) int {
	t.Helper()
	ctx := context.Background()
	rows, err := s.db.QueryContext(ctx, `SELECT COUNT(*) FROM chunks WHERE source = ?`, path)
	if err != nil {
		t.Fatalf("count chunks for %s: %v", path, err)
	}
	defer rows.Close()
	var n int
	if rows.Next() {
		if err := rows.Scan(&n); err != nil {
			t.Fatalf("scan: %v", err)
		}
	}
	return n
}

// Test (3.2 round-trip): Put a single entry and read it back via a
// uniquely-identifying query, asserting every stored field round-trips
// intact. The store exposes no public GetByID, so we exercise the
// full Put → Query → scan path via the keyword route with a unique
// tag; this is the "primary-key" round-trip in spirit.
func TestSQLiteVecStorePutRoundTrip(t *testing.T) {
	s := newTempSQLiteStore(t, 4)
	ctx := context.Background()
	want := tau.Entry{
		ID:        "primary-key-id",
		Text:      "unique sentinel text for round trip",
		Tags:      []string{"codebase", "test:round-trip"},
		Source:    "src/round_trip.go",
		Timestamp: fixedTime(),
	}
	if err := s.Put(ctx, want); err != nil {
		t.Fatalf("Put: %v", err)
	}
	// Read back via a tag nothing else has.
	res, err := s.Query(ctx, tau.Query{TagsQuery: []string{"test:round-trip"}, Limit: 10})
	if err != nil {
		t.Fatalf("Query: %v", err)
	}
	if len(res) != 1 {
		t.Fatalf("want 1 entry back, got %d (%+v)", len(res), res)
	}
	got := res[0]
	if got.ID != want.ID {
		t.Errorf("ID: want %q, got %q", want.ID, got.ID)
	}
	if got.Text != want.Text {
		t.Errorf("Text: want %q, got %q", want.Text, got.Text)
	}
	if got.Source != want.Source {
		t.Errorf("Source: want %q, got %q", want.Source, got.Source)
	}
	if !got.Timestamp.Equal(want.Timestamp) {
		t.Errorf("Timestamp: want %v, got %v", want.Timestamp, got.Timestamp)
	}
	// Tags should round-trip as a set; ordering is not contractual.
	if len(got.Tags) != len(want.Tags) {
		t.Errorf("Tags len: want %d, got %d (%v)", len(want.Tags), len(got.Tags), got.Tags)
	} else {
		wantSet := make(map[string]bool, len(want.Tags))
		for _, tag := range want.Tags {
			wantSet[tag] = true
		}
		for _, tag := range got.Tags {
			if !wantSet[tag] {
				t.Errorf("unexpected tag %q in result", tag)
			}
		}
	}
}

// Test 12: retrieve mutator injects chunks.
func TestRetrieveMutatorInjects(t *testing.T) {
	s := newTempSQLiteStore(t, 4)
	ctx := context.Background()
	emb := newFixedEmbedder(4)
	if err := s.Put(ctx, tau.Entry{
		ID:        "a",
		Text:      "auth handler code",
		Embedding: mustEmbed(emb, "auth"),
		Timestamp: fixedTime(),
	}); err != nil {
		t.Fatalf("Put: %v", err)
	}
	m := &codebaseRetrieveMutator{store: s, embedder: emb, limit: 3}
	req := &tau.Request{
		Messages: []tau.Message{
			{Role: "user", Content: []tau.ContentBlock{tau.TextContent{Text: "where is auth?"}}},
		},
	}
	if err := m.MutateRequest(ctx, req); err != nil {
		t.Fatalf("MutateRequest: %v", err)
	}
	if len(req.System) == 0 {
		t.Fatal("want req.System populated")
	}
	tc, ok := req.System[0].(tau.TextContent)
	if !ok {
		t.Fatalf("want TextContent at index 0, got %T", req.System[0])
	}
	if !strings.Contains(tc.Text, "auth") {
		t.Errorf("injected text missing 'auth': %q", tc.Text)
	}
}

// Test 13: mutator handles ErrUnsupportedQuery silently.
func TestRetrieveMutatorDegrades(t *testing.T) {
	store := newErrStore(tau.ErrUnsupportedQuery)
	emb := newFixedEmbedder(4)
	m := &codebaseRetrieveMutator{store: store, embedder: emb, limit: 3}
	req := &tau.Request{
		Messages: []tau.Message{
			{Role: "user", Content: []tau.ContentBlock{tau.TextContent{Text: "q"}}},
		},
	}
	if err := m.MutateRequest(context.Background(), req); err != nil {
		t.Errorf("want nil error on ErrUnsupportedQuery, got %v", err)
	}
	if len(req.System) != 0 {
		t.Errorf("want no system blocks injected, got %d", len(req.System))
	}
}

// Test 14: codebase_search returns matches formatted as numbered chunks.
func TestCodebaseSearchToolReturnsMatches(t *testing.T) {
	s := newTempSQLiteStore(t, 4)
	ctx := context.Background()
	emb := newFixedEmbedder(4)
	if err := s.Put(ctx, tau.Entry{
		ID:        "a",
		Text:      "auth login handler",
		Source:    "src/auth.go",
		Embedding: mustEmbed(emb, "auth login"),
		Timestamp: fixedTime(),
	}); err != nil {
		t.Fatalf("Put: %v", err)
	}
	tool := codebaseSearchTool{
		store: s, embedder: emb, defaultTopK: 5, maxTopK: 20,
	}
	args := []byte(`{"query": "auth"}`)
	res, err := tool.Execute(ctx, tau.ToolCall{ID: "1", Name: "codebase_search", Args: args})
	if err != nil {
		t.Fatalf("Execute: %v", err)
	}
	if res.IsError {
		t.Fatalf("want success, got error: %+v", res)
	}
	// Result text MUST contain the formatted-chunk markers per task 9.4:
	// format is "[1] <source>\n<text>".
	var text string
	for _, b := range res.Content {
		if tc, ok := b.(tau.TextContent); ok {
			text += tc.Text
		}
	}
	if !strings.Contains(text, "[1] src/auth.go") {
		t.Errorf("result text missing '[1] src/auth.go' marker\nGot: %q", text)
	}
	if !strings.Contains(text, "auth login handler") {
		t.Errorf("result text missing chunk body\nGot: %q", text)
	}
}

// Test (9.2 tool arg validation): table-driven coverage of the three
// acceptance branches — default top_k when omitted, cap at maxTopK,
// and missing-query rejected.
func TestCodebaseSearchToolArgValidation(t *testing.T) {
	s := newTempSQLiteStore(t, 4)
	ctx := context.Background()
	emb := newFixedEmbedder(4)
	// Seed enough entries that cap differences are observable in the
	// result count (default=5, max=20).
	for i := 0; i < 25; i++ {
		if err := s.Put(ctx, tau.Entry{
			ID:        "e" + itoa(i),
			Text:      "auth login session cookie token",
			Source:    "src/auth.go",
			Embedding: mustEmbed(emb, "auth login session cookie token"),
			Timestamp: fixedTime(),
		}); err != nil {
			t.Fatalf("Put %d: %v", i, err)
		}
	}

	cases := []struct {
		name       string
		args       string
		wantIsError bool
		wantInText  string
		// wantResultCount is the expected number of chunks in the result
		// text (counted by occurrences of "[N] src/auth.go"). Zero
		// means "don't check" (e.g. error path).
		wantResultCount int
	}{
		{
			name:        "default top_k when omitted",
			args:        `{"query": "auth"}`,
			wantInText:  "[1] src/auth.go",
			wantResultCount: 5,
		},
		{
			name:        "top_k capped at maxTopK (20)",
			args:        `{"query": "auth", "top_k": 100}`,
			wantInText:  "[20] src/auth.go", // last visible chunk under the cap
			wantResultCount: 20,
		},
		{
			name:        "explicit top_k below max is honored",
			args:        `{"query": "auth", "top_k": 3}`,
			wantInText:  "[3] src/auth.go",
			wantResultCount: 3,
		},
		{
			name:        "missing query is rejected",
			args:        `{}`,
			wantIsError: true,
			wantInText:  "'query' is required",
		},
		{
			name:        "empty query is rejected",
			args:        `{"query": "   "}`,
			wantIsError: true,
			wantInText:  "'query' is required",
		},
		{
			name:        "invalid JSON is rejected",
			args:        `not-json`,
			wantIsError: true,
			wantInText:  "invalid arguments",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			tool := codebaseSearchTool{
				store: s, embedder: emb, defaultTopK: 5, maxTopK: 20,
			}
			res, err := tool.Execute(ctx, tau.ToolCall{
				ID: "1", Name: "codebase_search", Args: []byte(tc.args),
			})
			if err != nil {
				t.Fatalf("Execute: %v (tool must return nil error even on arg failures)", err)
			}
			if res.IsError != tc.wantIsError {
				t.Fatalf("IsError: want %v, got %v (result=%+v)", tc.wantIsError, res.IsError, res)
			}
			var text string
			for _, b := range res.Content {
				if tcc, ok := b.(tau.TextContent); ok {
					text += tcc.Text
				}
			}
			if !strings.Contains(text, tc.wantInText) {
				t.Errorf("result text missing %q\nGot: %q", tc.wantInText, text)
			}
			if tc.wantResultCount > 0 {
				// Count occurrences of "[N] src/auth.go" — every result line starts with that.
				got := strings.Count(text, "] src/auth.go")
				if got != tc.wantResultCount {
					t.Errorf("chunk count: want %d, got %d (text=%q)", tc.wantResultCount, got, text)
				}
			}
		})
	}
}

// Test 15: /codebase reindex reports stats.
func TestCodebaseCommandReindex(t *testing.T) {
	dir := newTempRepo(t)
	writeFile(t, dir, "main.go", "package main\n")
	cfg, _ := LoadConfig(dir, "")
	cfg.Embedder = newFixedEmbedder(4)
	cfg.TimeNow = fixedTime
	cmd := &codebaseCommand{cfg: cfg}
	out, err := cmd.Execute(context.Background(), "reindex", nil)
	if err != nil {
		t.Fatalf("reindex: %v", err)
	}
	if !strings.Contains(out, "Indexed") {
		t.Errorf("want 'Indexed' in output, got %q", out)
	}
}

// Test 16: /codebase <query> slash command.
func TestCodebaseCommandQuery(t *testing.T) {
	dir := newTempRepo(t)
	writeFile(t, dir, "auth.go", "package main\n// auth handler\n")
	cfg, _ := LoadConfig(dir, "")
	cfg.Embedder = newFixedEmbedder(4)
	cfg.TimeNow = fixedTime
	if _, err := Index(context.Background(), cfg); err != nil {
		t.Fatal(err)
	}
	cmd := &codebaseCommand{cfg: cfg}
	out, err := cmd.Execute(context.Background(), "auth", nil)
	if err != nil {
		t.Fatalf("query: %v", err)
	}
	if out == "" {
		t.Errorf("want non-empty output")
	}
}

// Test 17: concurrent index and query (-race).
func TestConcurrentIndexQuery(t *testing.T) {
	s := newTempSQLiteStore(t, 4)
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	var wg sync.WaitGroup
	const N = 4
	var putErrs []error
	var putMu sync.Mutex
	// Indexers.
	for i := 0; i < N; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			id := "r" + itoa(i)
			if err := s.Put(ctx, tau.Entry{
				ID:        id,
				Text:      "concurrent " + id,
				Embedding: []float32{float32(i), 0, 0, 0},
				Timestamp: fixedTime(),
			}); err != nil {
				putMu.Lock()
				putErrs = append(putErrs, err)
				putMu.Unlock()
			}
		}(i)
	}
	// Queryers.
	for i := 0; i < N; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, _ = s.Query(ctx, tau.Query{KeywordQuery: "concurrent"})
		}()
	}
	wg.Wait()
	if len(putErrs) > 0 {
		t.Fatalf("concurrent Puts failed: %v", putErrs)
	}
	// Sanity: all N entries should be visible after the wait.
	res, err := s.Query(context.Background(), tau.Query{KeywordQuery: "concurrent", Limit: 100})
	if err != nil {
		t.Fatalf("post-Query: %v", err)
	}
	if len(res) != N {
		t.Errorf("want %d entries after concurrent Puts, got %d", N, len(res))
	}
	// Race detector reports failures on stderr at process exit.
}

// Test (10.2 command dispatch): table-driven coverage of all four
// Execute branches — reindex, status, query, empty-args.
func TestCodebaseCommandBranches(t *testing.T) {
	dir := newTempRepo(t)
	writeFile(t, dir, "auth.go", "package main\n// auth handler\n")
	cfg, _ := LoadConfig(dir, "")
	cfg.Embedder = newFixedEmbedder(4)
	cfg.TimeNow = fixedTime
	// Pre-index so query and status have data to return.
	if _, err := Index(context.Background(), cfg); err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		name       string
		args       string
		wantSubstr string
	}{
		{
			name:       "empty args returns description",
			args:       "",
			wantSubstr: "codebase plugin — semantic code search.",
		},
		{
			name:       "whitespace-only args returns description",
			args:       "   ",
			wantSubstr: "Usage:",
		},
		{
			name:       "reindex reports stats",
			args:       "reindex",
			wantSubstr: "Indexed",
		},
		{
			name:       "status reports fields",
			args:       "status",
			wantSubstr: "chunks:",
		},
		{
			name:       "query mode returns formatted results",
			args:       "auth",
			wantSubstr: "[", // any chunk marker
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cmd := &codebaseCommand{cfg: cfg}
			out, err := cmd.Execute(context.Background(), tc.args, nil)
			if err != nil {
				t.Fatalf("Execute(%q): %v", tc.args, err)
			}
			if !strings.Contains(out, tc.wantSubstr) {
				t.Errorf("Execute(%q): output missing %q\nGot: %q", tc.args, tc.wantSubstr, out)
			}
		})
	}
}

// Test 18: embedder failure does not abort the turn.
func TestEmbedderFailureNonAborting(t *testing.T) {
	s := newTempSQLiteStore(t, 4)
	emb := errEmbedder{err: errors.New("boom")}
	m := &codebaseRetrieveMutator{store: s, embedder: emb, limit: 3}
	req := &tau.Request{
		Messages: []tau.Message{
			{Role: "user", Content: []tau.ContentBlock{tau.TextContent{Text: "x"}}},
		},
	}
	if err := m.MutateRequest(context.Background(), req); err != nil {
		t.Errorf("want nil error on embed failure, got %v", err)
	}
	if len(req.System) != 0 {
		t.Errorf("want no injection on embed failure, got %d blocks", len(req.System))
	}
}

// Test 19: config loader rejects unknown fields.
func TestConfigRejectsUnknownFields(t *testing.T) {
	dir := newTempRepo(t)
	writeFile(t, dir, ".tau/codebase.toml", "bogus_field = 42\n")
	_, err := LoadConfig(dir, "")
	if err == nil {
		t.Fatal("want error for unknown field")
	}
	if !strings.Contains(err.Error(), "unknown field") {
		t.Errorf("want 'unknown field' in error, got %v", err)
	}
}

// Test 20: compile-time assertions for all four exported surfaces.
func TestCompileTimeAssertions(t *testing.T) {
	var _ tau.Store = (*SQLiteVecStore)(nil)
	var _ tau.HeadlessTool = codebaseSearchTool{}
	var _ tau.Command = (*codebaseCommand)(nil)
	var _ tau.RequestMutator = (*codebaseRetrieveMutator)(nil)
	// Dummy call to make this a real test (not just compile-only).
	t.Log("compile-time assertions hold")
}

// Test: plugin not in BuiltinTools.
func TestPluginNotInBuiltinTools(t *testing.T) {
	for _, tool := range tau.BuiltinTools() {
		if tool.Name() == "codebase_search" {
			t.Errorf("codebase_search must NOT appear in BuiltinTools")
		}
	}
}

// Test: plugin surface accessors return exactly the right shapes.
func TestPluginAccessors(t *testing.T) {
	dir := newTempRepo(t)
	cfg, _ := LoadConfig(dir, "")
	cfg.Embedder = newFixedEmbedder(4)
	cfg.RetrieveLimit = 5
	cfg.TimeNow = fixedTime
	plugin, err := New(cfg)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if got := len(plugin.Mutators()); got != 1 {
		t.Errorf("Mutators: want 1, got %d", got)
	}
	if got := len(plugin.Tools()); got != 1 {
		t.Errorf("Tools: want 1, got %d", got)
	}
	if got := len(plugin.Commands()); got != 1 {
		t.Errorf("Commands: want 1, got %d", got)
	}
}

// Test: RetrieveLimit == 0 opts the mutator out.
func TestRetrieveLimitZeroOptsOut(t *testing.T) {
	dir := newTempRepo(t)
	cfg, _ := LoadConfig(dir, "")
	cfg.Embedder = newFixedEmbedder(4)
	cfg.RetrieveLimit = 0
	cfg.TimeNow = fixedTime
	plugin, err := New(cfg)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if got := len(plugin.Mutators()); got != 0 {
		t.Errorf("Mutators: want 0 when RetrieveLimit=0, got %d", got)
	}
}

// Test: schema initializes idempotently.
func TestSchemaIdempotent(t *testing.T) {
	s := newTempSQLiteStore(t, 4)
	// Re-running initSchema on the same store should succeed.
	if err := s.initSchema(context.Background(), 4); err != nil {
		t.Fatalf("re-init schema: %v", err)
	}
}

// Test: Close releases the file handle.
func TestStoreClose(t *testing.T) {
	f, _ := os.CreateTemp("", "codebase-close-*.sqlite")
	path := f.Name()
	f.Close()
	defer os.Remove(path)
	s, err := NewSQLiteVecStore(path, 4)
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	// Closing twice is safe.
	if err := s.Close(); err != nil {
		t.Fatalf("Close twice: %v", err)
	}
}

// Test: /codebase status reports store size, embedder dim, last mtime.
func TestCodebaseCommandStatus(t *testing.T) {
	dir := newTempRepo(t)
	writeFile(t, dir, "auth.go", "package main\n// auth handler\n")
	writeFile(t, dir, "db.go", "package main\n// db pool\n")
	cfg, _ := LoadConfig(dir, "")
	cfg.Embedder = newFixedEmbedder(4)
	cfg.TimeNow = fixedTime
	if _, err := Index(context.Background(), cfg); err != nil {
		t.Fatal(err)
	}
	cmd := &codebaseCommand{cfg: cfg}
	out, err := cmd.Execute(context.Background(), "status", nil)
	if err != nil {
		t.Fatalf("status: %v", err)
	}
	for _, want := range []string{"chunks:", "embedder:", "last indexed:"} {
		if !strings.Contains(out, want) {
			t.Errorf("status output missing %q\nGot:\n%s", want, out)
		}
	}
	if !strings.Contains(out, "custom") {
		// The fixed embedder is not *OpenAICompatibleEmbedder, so the
		// label should fall through to "custom".
		t.Errorf("status output missing 'custom' embedder label\nGot:\n%s", out)
	}
}

// Test: tool returns tau.NewErrorResult on ErrUnsupportedQuery.
func TestCodebaseSearchToolUnsupportedQuery(t *testing.T) {
	store := newErrStore(tau.ErrUnsupportedQuery)
	emb := newFixedEmbedder(4)
	tool := codebaseSearchTool{
		store: store, embedder: emb, defaultTopK: 5, maxTopK: 20,
	}
	args := []byte(`{"query": "anything"}`)
	res, err := tool.Execute(context.Background(), tau.ToolCall{
		ID: "1", Name: "codebase_search", Args: args,
	})
	if err != nil {
		t.Fatalf("want nil error on ErrUnsupportedQuery, got %v", err)
	}
	if !res.IsError {
		t.Errorf("want IsError result, got: %+v", res)
	}
	// Result text should explain the backend limitation.
	var resultText string
	for _, b := range res.Content {
		if tc, ok := b.(tau.TextContent); ok {
			resultText += tc.Text
		}
	}
	if !strings.Contains(resultText, "does not support") {
		t.Errorf("result text should explain backend limit, got: %q", resultText)
	}
}

// Test: Index persists the last-indexed mtime to the store's meta
// table; a follow-up Index reads it back to skip unchanged files.
func TestIndexPersistsMtime(t *testing.T) {
	dir := newTempRepo(t)
	writeFile(t, dir, "a.go", "package main\nfunc a() {}\n")
	cfg, _ := LoadConfig(dir, "")
	cfg.Embedder = newFixedEmbedder(4)
	cfg.TimeNow = fixedTime

	if _, err := Index(context.Background(), cfg); err != nil {
		t.Fatal(err)
	}
	store, err := NewSQLiteVecStore(cfg.DBPath, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	v, err := store.GetMeta(context.Background(), metaKeyLastIndexedMtime)
	if err != nil {
		t.Fatalf("GetMeta: %v", err)
	}
	if v == "" {
		t.Fatal("last_indexed_mtime not persisted")
	}
	if n := parseInt64(v); n <= 0 {
		t.Errorf("last_indexed_mtime should be a positive Unix timestamp, got %d", n)
	}
}

// --- helpers used by tests ---

func mustEmbed(e Embedder, text string) []float32 {
	v, err := e.Embed(context.Background(), text)
	if err != nil {
		panic(err)
	}
	return v
}

// ensure filepath import is used even if no test uses it directly.
var _ = filepath.Join
