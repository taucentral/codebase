package codebase

import (
	"context"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/taucentral/tau/pkg/tau"
)

// newTempSQLiteStore returns a fresh SQLiteVecStore backed by a temp
// file, with dim 4 (small to keep tests fast). t.Cleanup closes it.
func newTempSQLiteStore(t *testing.T, dim int) *SQLiteVecStore {
	t.Helper()
	if dim == 0 {
		dim = 4
	}
	f, err := os.CreateTemp("", "codebase-test-*.sqlite")
	if err != nil {
		t.Fatalf("CreateTemp: %v", err)
	}
	path := f.Name()
	f.Close()
	t.Cleanup(func() {
		os.Remove(path)
	})
	s, err := NewSQLiteVecStore(path, dim)
	if err != nil {
		t.Fatalf("NewSQLiteVecStore: %v", err)
	}
	t.Cleanup(func() { s.Close() })
	return s
}

// newFixedEmbedder returns an embedder that hashes text into a stable
// dim-length vector. Deterministic — tests need reproducible vectors
// without network calls.
//
// Strategy: bag-of-words. Each unique word contributes a fixed
// pseudo-random unit vector; the embedding is the (normalized) sum.
// This gives nearest-neighbor semantics that match text overlap —
// the simplest scheme that produces sensible KNN ordering.
func newFixedEmbedder(dim int) Embedder {
	return &fixedEmbedder{dim: dim}
}

type fixedEmbedder struct {
	dim int
	mu  sync.Mutex
	cache map[string][]float32
}

func (e *fixedEmbedder) Dim() int { return e.dim }

func (e *fixedEmbedder) Embed(_ context.Context, text string) ([]float32, error) {
	return e.embedOne(text), nil
}

func (e *fixedEmbedder) EmbedBatch(_ context.Context, texts []string) ([][]float32, error) {
	out := make([][]float32, len(texts))
	for i, t := range texts {
		out[i] = e.embedOne(t)
	}
	return out, nil
}

func (e *fixedEmbedder) embedOne(text string) []float32 {
	v := make([]float32, e.dim)
	for _, w := range tokenize(text) {
		wv := e.wordVec(w)
		for i := range wv {
			v[i] += wv[i]
		}
	}
	// Normalize to unit length so L2 ordering matches cosine.
	var sum float32
	for _, x := range v {
		sum += x * x
	}
	if sum > 0 {
		inv := 1.0 / float32(sqrtf(float64(sum)))
		for i := range v {
			v[i] *= inv
		}
	}
	return v
}

func (e *fixedEmbedder) wordVec(w string) []float32 {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.cache == nil {
		e.cache = make(map[string][]float32, 64)
	}
	if v, ok := e.cache[w]; ok {
		return v
	}
	// Deterministic per-word pseudo-random vector seeded by the
	// word hash. FNV-1a gives a stable spread across dimensions.
	h := fnv1a(w)
	v := make([]float32, e.dim)
	for i := 0; i < e.dim; i++ {
		h = h*1103515245 + 12345
		bit := float32(1.0)
		if (h>>uint(i%31))&1 == 1 {
			bit = -1.0
		}
		v[i] = bit
	}
	e.cache[w] = v
	return v
}

func tokenize(s string) []string {
	// Lowercase and split on non-alphanumerics.
	out := make([]string, 0, 8)
	cur := make([]rune, 0, 16)
	for _, c := range s {
		if (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') {
			cur = append(cur, c)
		} else if c >= 'A' && c <= 'Z' {
			cur = append(cur, c+('a'-'A'))
		} else {
			if len(cur) > 0 {
				out = append(out, string(cur))
				cur = cur[:0]
			}
		}
	}
	if len(cur) > 0 {
		out = append(out, string(cur))
	}
	return out
}

func fnv1a(s string) uint32 {
	h := uint32(2166136261)
	for i := 0; i < len(s); i++ {
		h ^= uint32(s[i])
		h *= 16777619
	}
	return h
}

func sqrtf(x float64) float64 {
	if x <= 0 {
		return 0
	}
	// Newton's method, 4 iterations — good enough for test vectors.
	z := x
	for i := 0; i < 4; i++ {
		z = 0.5 * (z + x/z)
	}
	return z
}

// errStore is a tau.Store that returns the configured error from
// Query. Useful for testing graceful degradation paths.
type errStore struct {
	mu  sync.Mutex
	err error
}

func newErrStore(err error) *errStore { return &errStore{err: err} }

func (s *errStore) Put(context.Context, tau.Entry) error      { return nil }
func (s *errStore) Query(context.Context, tau.Query) ([]tau.Entry, error) {
	return nil, s.err
}
func (s *errStore) Close() error { return nil }

// errEmbedder is an Embedder that always returns err.
type errEmbedder struct{ err error }

func (e errEmbedder) Dim() int { return 4 }
func (e errEmbedder) Embed(context.Context, string) ([]float32, error) {
	return nil, e.err
}
func (e errEmbedder) EmbedBatch(context.Context, []string) ([][]float32, error) {
	return nil, e.err
}

// writeFile writes content under a fresh tmp dir. Returns the file path.
func writeFile(t *testing.T, dir, rel string, content string) string {
	t.Helper()
	path := filepath.Join(dir, rel)
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		t.Fatalf("MkdirAll %s: %v", filepath.Dir(path), err)
	}
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatalf("WriteFile %s: %v", path, err)
	}
	return path
}

// newTempRepo returns a fresh tmp dir configured as a tau root.
func newTempRepo(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, ".tau"), 0o700); err != nil {
		t.Fatalf("MkdirAll .tau: %v", err)
	}
	return dir
}

// fixedTime returns a deterministic time source for tests.
func fixedTime() time.Time {
	return time.Unix(1_700_000_000, 0).UTC()
}
