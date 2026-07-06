// index.go — Index: walk repo, chunk files, batch-embed, Put.

package codebase

import (
	"context"
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/taucentral/tau/pkg/tau"
)

// metaKeyLastIndexedMtime is the codebase_meta key recording the
// maximum file mtime seen during the most recent successful Index.
// Files whose mtime ≤ this value are skipped on subsequent runs.
const metaKeyLastIndexedMtime = "last_indexed_mtime"

// metaKeyEmbedderDim records the vector dim of the embedder that
// produced the current index. If the embedder changes dim, the
// indexer refuses to silently corrupt the store.
const metaKeyEmbedderDim = "embedder_dim"

// Index walks `cfg.Root`, chunks each included file, batch-embeds the
// chunks, and Puts them to the store. Incremental via mtime: files
// whose mtime is older than the recorded last-indexed mtime are
// skipped. Entries for files that no longer exist on disk are deleted.
//
// The store is constructed on first call when cfg.Store is nil — the
// default SQLiteVecStore at cfg.DBPath. The dim is taken from the
// embedder; the store's dimensionality is fixed at creation.
func Index(ctx context.Context, cfg Config) (*IndexStats, error) {
	start := cfg.TimeNow()
	stats := &IndexStats{}

	emb, err := selectEmbedder(cfg)
	if err != nil {
		return stats, err
	}
	dim := emb.Dim()

	store := cfg.Store
	if store == nil {
		s, err := NewSQLiteVecStore(cfg.DBPath, dim)
		if err != nil {
			return stats, err
		}
		defer s.Close()
		store = s
	}

	// Detect embedder-dim change vs. an existing store. We only do
	// this when the store is a SQLiteVecStore (the only vector-aware
	// backend in v1). Other Stores are trusted to validate their own
	// dim — and the first Put will fail loudly if mismatched.
	if vs, ok := store.(*SQLiteVecStore); ok {
		existing := vs.Dim()
		if existing != dim {
			return stats, fmt.Errorf(
				"codebase: embedder dim %d does not match store dim %d (re-index from scratch with the new embedder)",
				dim, existing)
		}
	}

	// Read last-indexed mtime for incremental skip.
	lastMtimeUnix, _ := readMetaInt(ctx, store, metaKeyLastIndexedMtime)
	embedderDimRecorded, _ := readMetaInt(ctx, store, metaKeyEmbedderDim)
	if embedderDimRecorded > 0 && int(embedderDimRecorded) != dim {
		return stats, fmt.Errorf(
			"codebase: store previously indexed with dim %d; current embedder is dim %d",
			embedderDimRecorded, dim)
	}

	// Record embedder dim so a future run with a different dim fails
	// fast instead of corrupting the index.
	if vs, ok := store.(*SQLiteVecStore); ok {
		_ = vs.SetMeta(ctx, metaKeyEmbedderDim, strconv.Itoa(dim))
	}

	// Walk.
	files, err := Walk(ctx, cfg)
	if err != nil {
		return stats, fmt.Errorf("codebase: walk: %w", err)
	}
	stats.FilesWalked = len(files)

	// Read existing known chunks so we can detect deletions.
	knownByPath := make(map[string]struct{})
	existingPaths, err := listKnownPaths(ctx, store)
	if err != nil {
		return stats, fmt.Errorf("codebase: list known paths: %w", err)
	}
	for _, p := range existingPaths {
		knownByPath[p] = struct{}{}
	}
	seenByPath := make(map[string]struct{})

	var maxMtime int64
	batch := newEmbedBatcher(emb, cfg.Chunk, store, cfg.TimeNow)
	for _, f := range files {
		if ctx.Err() != nil {
			return stats, ctx.Err()
		}
		info, err := os.Stat(f.Path)
		if err != nil {
			stats.FilesSkipped++
			continue
		}
		mtime := info.ModTime().Unix()
		if mtime > maxMtime {
			maxMtime = mtime
		}
		if mtime <= lastMtimeUnix {
			// unchanged — record for deletion-tracking, skip embedding.
			relKey := sanitizePath(f.Rel)
			seenByPath[relKey] = struct{}{}
			stats.FilesSkipped++
			continue
		}
		content, err := readFile(f.Path, cfg.MaxFileBytes)
		if err != nil {
			stats.FilesSkipped++
			continue
		}
		relKey := sanitizePath(f.Rel)
		seenByPath[relKey] = struct{}{}

		// Replace any prior chunks for this file before inserting new
		// ones. The ID format is `path:start:end`, so a per-file prefix
		// sweep catches all old chunks even when MaxLines changed.
		if vs, ok := store.(*SQLiteVecStore); ok {
			if _, err := vs.DeleteByPrefix(ctx, relKey+":"); err != nil {
				return stats, fmt.Errorf("codebase: delete old chunks for %s: %w", relKey, err)
			}
		}

		chunks := ChunkFile(f.Path, content, cfg.Chunk)
		// Attach a relative-path variant for the ID/stored Source so
		// the retrieve mutator can render stable paths in any cwd.
		for i := range chunks {
			chunks[i].Path = f.Rel
		}
		if err := batch.add(ctx, chunks); err != nil {
			return stats, fmt.Errorf("codebase: embed %s: %w", f.Rel, err)
		}
		stats.FilesIndexed++
		stats.ChunksIndexed += len(chunks)
	}
	if err := batch.flush(ctx); err != nil {
		return stats, fmt.Errorf("codebase: flush embeds: %w", err)
	}
	stats.EmbedCalls = batch.embedCalls

	// Deletion sweep: drop chunks for paths that disappeared.
	for path := range knownByPath {
		if _, seen := seenByPath[path]; !seen {
			if vs, ok := store.(*SQLiteVecStore); ok {
				if _, err := vs.DeleteByPrefix(ctx, path+":"); err != nil {
					return stats, fmt.Errorf("codebase: delete stale %s: %w", path, err)
				}
			}
		}
	}

	// Persist the new last-indexed mtime.
	if maxMtime > 0 {
		if vs, ok := store.(*SQLiteVecStore); ok {
			_ = vs.SetMeta(ctx, metaKeyLastIndexedMtime, strconv.FormatInt(maxMtime, 10))
		}
	}

	stats.Duration = cfg.TimeNow().Sub(start)
	return stats, nil
}

// embedBatcher buffers chunks, batch-embeds them at configurable
// granularity, and Puts each to the store.
type embedBatcher struct {
	emb        Embedder
	cfg        ChunkConfig
	store      tau.Store
	now        func() time.Time
	pending    []Chunk
	embedCalls int
}

func newEmbedBatcher(emb Embedder, cfg ChunkConfig, store tau.Store, now func() time.Time) *embedBatcher {
	return &embedBatcher{
		emb: emb, cfg: cfg, store: store, now: now,
		pending: make([]Chunk, 0, 64),
	}
}

func (b *embedBatcher) add(ctx context.Context, chunks []Chunk) error {
	b.pending = append(b.pending, chunks...)
	// Flush at 64-chunk batches — small enough to keep memory bounded,
	// large enough to amortize the OpenAI round-trip.
	for len(b.pending) >= 64 {
		if err := b.flush(ctx); err != nil {
			return err
		}
	}
	return nil
}

func (b *embedBatcher) flush(ctx context.Context) error {
	if len(b.pending) == 0 {
		return nil
	}
	batch := b.pending
	b.pending = b.pending[:0]

	texts := make([]string, len(batch))
	for i, c := range batch {
		texts[i] = c.Text
	}
	vecs, err := b.emb.EmbedBatch(ctx, texts)
	if err != nil {
		return err
	}
	b.embedCalls++
	if len(vecs) != len(batch) {
		return fmt.Errorf("embedder returned %d vectors for %d chunks", len(vecs), len(batch))
	}
	for i, c := range batch {
		entry := tau.Entry{
			ID:        chunkID(c),
			Text:      c.Text,
			Tags:      []string{"codebase", "path:" + sanitizePath(c.Path)},
			Source:    c.Path,
			Timestamp: b.now(),
			Embedding: vecs[i],
		}
		if err := b.store.Put(ctx, entry); err != nil {
			return err
		}
	}
	return nil
}

// listKnownPaths returns the distinct Source values in the store.
// The indexer uses this to detect deleted files.
func listKnownPaths(ctx context.Context, store tau.Store) ([]string, error) {
	vs, ok := store.(*SQLiteVecStore)
	if !ok {
		// Non-vector-aware store: no path tracking, no deletion sweep.
		return nil, nil
	}
	rows, err := vs.db.QueryContext(ctx, `SELECT DISTINCT source FROM chunks`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []string
	for rows.Next() {
		var s string
		if err := rows.Scan(&s); err != nil {
			return nil, err
		}
		if s = strings.TrimSpace(s); s != "" {
			out = append(out, sanitizePath(s))
		}
	}
	return out, rows.Err()
}

// readMetaInt reads a key from the store's meta table as int64.
func readMetaInt(ctx context.Context, store tau.Store, key string) (int64, error) {
	vs, ok := store.(*SQLiteVecStore)
	if !ok {
		return 0, nil
	}
	v, err := vs.GetMeta(ctx, key)
	if err != nil {
		return 0, err
	}
	if v == "" {
		return 0, nil
	}
	n, err := strconv.ParseInt(v, 10, 64)
	if err != nil {
		return 0, nil // be lenient — corrupt meta shouldn't block indexing
	}
	return n, nil
}

// EnsureSQLiteVecStore is a convenience helper used by tests and the
// CLI when they want to construct (or open) the default store without
// duplicating the dim/embedder wiring. Returns the existing store
// unchanged when cfg.Store is non-nil.
func EnsureSQLiteVecStore(cfg Config, dim int) (tau.Store, bool, error) {
	if cfg.Store != nil {
		return cfg.Store, false, nil
	}
	s, err := NewSQLiteVecStore(cfg.DBPath, dim)
	if err != nil {
		return nil, false, err
	}
	return s, true, nil
}
