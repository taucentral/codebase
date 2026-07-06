// vectorstore.go — SQLiteVecStore, the first vector-aware tau.Store.
//
// Backed by `modernc.org/sqlite` (pure-Go, CGO-free) plus its
// `modernc.org/sqlite/vec` blank-import sub-package. The sub-package's
// `init()` registers the `vec0` virtual table module and the
// `vec_f32`, `vec_distance_L2`, `vec_distance_cosine`, and
// `vec_version` SQL functions — so a single blank import is all the
// registration this store needs.

package codebase

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/taucentral/tau/pkg/tau"

	// Pure-Go SQLite driver. CGO-free per CLAUDE.md.
	_ "modernc.org/sqlite"

	// Blank import registers the vec0 virtual table module and the
	// vec_f32 / vec_distance_L2 / vec_distance_cosine / vec_version
	// SQL functions via package init(). No symbols are used directly.
	_ "modernc.org/sqlite/vec"
)

// Compile-time assertion: SQLiteVecStore satisfies tau.Store.
//
// tau.Store is an alias for internal/storage.Store; identity is
// preserved. The assertion catches signature drift at build time.
var _ tau.Store = (*SQLiteVecStore)(nil)

// defaultQueryLimit is the result cap when Query.Limit is zero.
// Mirrors internal/storage.DefaultLimit (100) without importing it.
const defaultQueryLimit = 100

// SQLiteVecStore is the plugin's vector-aware Store implementation.
// It is safe for concurrent use: the underlying *sql.DB manages a
// connection pool and SQLite's serial mode guards cross-connection
// writes via the `?_pragma=busy_timeout` DSN parameter.
type SQLiteVecStore struct {
	db  *sql.DB
	dim int
	mu  sync.RWMutex // guards schema-init-once flag
	now func() time.Time
}

// NewSQLiteVecStore opens (or creates) the sqlite file at `path` with
// the vector dimension fixed to `dim`. Schema creation is idempotent.
// The caller owns the Close lifecycle — the runtime does NOT close
// stores supplied via Options.Store.
func NewSQLiteVecStore(path string, dim int) (*SQLiteVecStore, error) {
	if dim <= 0 {
		return nil, fmt.Errorf("codebase: vector dimension must be > 0, got %d", dim)
	}
	if path == "" {
		return nil, errors.New("codebase: sqlite path is empty")
	}
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o700); err != nil {
			return nil, fmt.Errorf("codebase: create sqlite dir %s: %w", dir, err)
		}
	}
	dsn := buildDSN(path)
	db, err := sql.Open("sqlite", dsn)
	if err != nil {
		return nil, fmt.Errorf("codebase: open sqlite %s: %w", path, err)
	}
	// Single writer connection avoids SQLITE_BUSY under concurrent
	// indexing. The vec0 module registers per-DB; limiting to one
	// connection also makes module registration visible to every
	// subsequent query (modernc.org/sqlite isolates per-conn state).
	db.SetMaxOpenConns(1)
	s := &SQLiteVecStore{db: db, dim: dim, now: time.Now}
	if err := s.initSchema(context.Background(), dim); err != nil {
		db.Close()
		return nil, err
	}
	return s, nil
}

// buildDSN constructs the modernc.org/sqlite connection string with
// pragmas appropriate for an embedded vector store: WAL journaling,
// normal synchronous mode (safe with WAL), 5s busy timeout, and
// foreign keys off (we have none, but explicitly so).
func buildDSN(path string) string {
	// File URIs allow `?_pragma=...` query parameters.
	// modernc.org/sqlite accepts both `path?_pragma=...` and the
	// `file:path?...` URI form; the URI form is portable.
	abs, err := filepath.Abs(path)
	if err == nil {
		path = abs
	}
	// modernc.org/sqlite uses `?_pragma=NAME=VALUE` repeated.
	q := url.Values{}
	q.Add("_pragma", "busy_timeout(5000)")
	q.Add("_pragma", "journal_mode(WAL)")
	q.Add("_pragma", "synchronous(NORMAL)")
	q.Add("_pragma", "foreign_keys(OFF)")
	return "file:" + path + "?" + q.Encode()
}

// initSchema creates the metadata and vec0 virtual tables. Idempotent.
func (s *SQLiteVecStore) initSchema(ctx context.Context, dim int) error {
	stmts := []string{
		`CREATE TABLE IF NOT EXISTS chunks (
			entry_id TEXT PRIMARY KEY,
			text TEXT NOT NULL,
			tags TEXT NOT NULL DEFAULT '',
			source TEXT NOT NULL DEFAULT '',
			timestamp INTEGER NOT NULL DEFAULT 0
		)`,
		`CREATE TABLE IF NOT EXISTS codebase_meta (
			key TEXT PRIMARY KEY,
			value TEXT NOT NULL
		)`,
		`CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source)`,
	}
	for _, q := range stmts {
		if _, err := s.db.ExecContext(ctx, q); err != nil {
			return fmt.Errorf("codebase: sqlite schema (%s): %w", firstLine(q), err)
		}
	}
	// vec0 virtual table — dimensionality is fixed at creation.
	vecStmt := fmt.Sprintf(
		`CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(
			embedding float[%d],
			entry_id TEXT
		)`, dim)
	if _, err := s.db.ExecContext(ctx, vecStmt); err != nil {
		return fmt.Errorf("codebase: sqlite vec0 schema: %w", err)
	}
	return nil
}

// Put writes (or overwrites) a single entry. Entries with a non-empty
// Embedding MUST supply a vector of exactly `dim` floats; entries
// with an empty Embedding are stored without a vector (only the
// metadata row is written) so keyword / tag queries still serve them.
// Two Puts with the same ID overwrite both the metadata row and the
// vector row.
func (s *SQLiteVecStore) Put(ctx context.Context, e tau.Entry) error {
	if e.ID == "" {
		return errors.New("codebase: Put: entry ID is empty")
	}
	if len(e.Embedding) != 0 && len(e.Embedding) != s.dim {
		return fmt.Errorf("codebase: Put %q: embedding has dim %d, store requires %d",
			e.ID, len(e.Embedding), s.dim)
	}
	s.mu.RLock()
	defer s.mu.RUnlock()

	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return fmt.Errorf("codebase: Put begin: %w", err)
	}
	defer rollback(tx)

	// 1. upsert metadata
	tags := strings.Join(e.Tags, "\x00")
	ts := e.Timestamp.Unix()
	if ts == 0 {
		ts = s.now().Unix()
	}
	if _, err := tx.ExecContext(ctx, `
		INSERT INTO chunks(entry_id, text, tags, source, timestamp)
		VALUES (?, ?, ?, ?, ?)
		ON CONFLICT(entry_id) DO UPDATE SET
			text = excluded.text,
			tags = excluded.tags,
			source = excluded.source,
			timestamp = excluded.timestamp
	`, e.ID, e.Text, tags, e.Source, ts); err != nil {
		return fmt.Errorf("codebase: Put %q chunks: %w", e.ID, err)
	}

	// 2. replace vector. vec0 doesn't support ON CONFLICT; delete
	//    the existing row first, then insert. The metadata row above
	//    already committed-in-tx so this is consistent.
	if _, err := tx.ExecContext(ctx,
		`DELETE FROM vec_chunks WHERE entry_id = ?`, e.ID); err != nil {
		return fmt.Errorf("codebase: Put %q vec delete: %w", e.ID, err)
	}
	if len(e.Embedding) > 0 {
		vecJSON, err := json.Marshal(e.Embedding)
		if err != nil {
			return fmt.Errorf("codebase: Put %q embed marshal: %w", e.ID, err)
		}
		// vec_f32 parses a JSON array literal. Parameterized binding
		// avoids injection and works with modernc.org/sqlite/vec's
		// registered function.
		insertVec := `INSERT INTO vec_chunks(embedding, entry_id) VALUES (vec_f32(?), ?)`
		if _, err := tx.ExecContext(ctx, insertVec, string(vecJSON), e.ID); err != nil {
			return fmt.Errorf("codebase: Put %q vec insert: %w", e.ID, err)
		}
	}

	if err := tx.Commit(); err != nil {
		return fmt.Errorf("codebase: Put %q commit: %w", e.ID, err)
	}
	return nil
}

// Query routes per the documented precedence:
//
//   - EmbeddingQuery set → KNN on vec_chunks, joined to chunks for text.
//   - EmbeddingQuery unset, KeywordQuery set → LIKE search on chunks.
//   - Both unset, TagsQuery set → WHERE on tags.
//
// SinceQuery is applied to the chunks.timestamp column. Limit caps
// the result count; zero uses DefaultLimit (100).
func (s *SQLiteVecStore) Query(ctx context.Context, q tau.Query) ([]tau.Entry, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	switch {
	case len(q.EmbeddingQuery) > 0:
		return s.queryKNN(ctx, q)
	case q.KeywordQuery != "":
		return s.queryKeyword(ctx, q)
	case len(q.TagsQuery) > 0:
		return s.queryTags(ctx, q)
	default:
		return s.queryRecent(ctx, q)
	}
}

func (s *SQLiteVecStore) queryKNN(ctx context.Context, q tau.Query) ([]tau.Entry, error) {
	if len(q.EmbeddingQuery) != s.dim {
		return nil, fmt.Errorf("codebase: KNN query has dim %d, store requires %d",
			len(q.EmbeddingQuery), s.dim)
	}
	k := q.Limit
	if k <= 0 {
		k = defaultQueryLimit
	}
	vecJSON, err := json.Marshal(q.EmbeddingQuery)
	if err != nil {
		return nil, fmt.Errorf("codebase: KNN marshal: %w", err)
	}
	rows, err := s.db.QueryContext(ctx, `
		SELECT vec_chunks.entry_id, chunks.text, chunks.tags, chunks.source, chunks.timestamp
		FROM vec_chunks
		JOIN chunks ON chunks.entry_id = vec_chunks.entry_id
		WHERE vec_chunks.embedding MATCH vec_f32(?)
		  AND k = ?
		ORDER BY vec_chunks.distance
	`, string(vecJSON), k)
	if err != nil {
		return nil, fmt.Errorf("codebase: KNN query: %w", err)
	}
	defer rows.Close()
	return scanEntries(rows)
}

func (s *SQLiteVecStore) queryKeyword(ctx context.Context, q tau.Query) ([]tau.Entry, error) {
	limit := q.Limit
	if limit <= 0 {
		limit = defaultQueryLimit
	}
	like := "%" + q.KeywordQuery + "%"
	var args []any
	query := `SELECT entry_id, text, tags, source, timestamp FROM chunks WHERE text LIKE ?`
	args = append(args, like)
	query, args = applySince(query, args, q.SinceQuery)
	query += ` ORDER BY timestamp DESC LIMIT ?`
	args = append(args, limit)
	rows, err := s.db.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("codebase: keyword query: %w", err)
	}
	defer rows.Close()
	return scanEntries(rows)
}

func (s *SQLiteVecStore) queryTags(ctx context.Context, q tau.Query) ([]tau.Entry, error) {
	limit := q.Limit
	if limit <= 0 {
		limit = defaultQueryLimit
	}
	// tags are stored newline-separated; AND semantics: every queried
	// tag must appear as its own `%\n<tag>\n%` boundary in the joined
	// form. The cleanest portable approach is a Go-side filter — the
	// tag list is bounded by RetrieveLimit / DefaultLimit so the N+1
	// pattern is cheap.
	query := `SELECT entry_id, text, tags, source, timestamp FROM chunks`
	var args []any
	query, args = applySince(query, args, q.SinceQuery)
	query += ` ORDER BY timestamp DESC LIMIT ?`
	args = append(args, limit)
	rows, err := s.db.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("codebase: tags query: %w", err)
	}
	defer rows.Close()
	entries, err := scanEntries(rows)
	if err != nil {
		return nil, err
	}
	// in-Go AND filter
	return filterByTags(entries, q.TagsQuery), nil
}

func (s *SQLiteVecStore) queryRecent(ctx context.Context, q tau.Query) ([]tau.Entry, error) {
	limit := q.Limit
	if limit <= 0 {
		limit = defaultQueryLimit
	}
	query := `SELECT entry_id, text, tags, source, timestamp FROM chunks`
	var args []any
	query, args = applySince(query, args, q.SinceQuery)
	query += ` ORDER BY timestamp DESC LIMIT ?`
	args = append(args, limit)
	rows, err := s.db.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("codebase: recent query: %w", err)
	}
	defer rows.Close()
	return scanEntries(rows)
}

// Close releases the underlying *sql.DB. Safe to call multiple times.
func (s *SQLiteVecStore) Close() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.db == nil {
		return nil
	}
	err := s.db.Close()
	s.db = nil
	return err
}

// Dim returns the store's configured vector dimensionality. Useful for
// the indexer and the plugin constructor to validate the embedder
// matches the store before accepting any Put.
func (s *SQLiteVecStore) Dim() int { return s.dim }

// SetTimeNow overrides the timestamp source used when an Entry has a
// zero Timestamp. Tests use this to make assertions deterministic.
func (s *SQLiteVecStore) SetTimeNow(now func() time.Time) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.now = now
}

// --- helpers ---

func applySince(query string, args []any, since time.Time) (string, []any) {
	if since.IsZero() {
		return query, args
	}
	// Detect whether a WHERE clause is already present so we append
	// with AND instead of a second (invalid) WHERE.
	haveWHERE := strings.Contains(strings.ToUpper(query), " WHERE ")
	sep := " WHERE "
	if haveWHERE {
		sep = " AND "
	}
	return query + sep + "timestamp >= ?", append(args, since.Unix())
}

func scanEntries(rows *sql.Rows) ([]tau.Entry, error) {
	var out []tau.Entry
	for rows.Next() {
		var (
			id, text, tags, source string
			ts                     int64
		)
		if err := rows.Scan(&id, &text, &tags, &source, &ts); err != nil {
			return nil, fmt.Errorf("codebase: scan entries: %w", err)
		}
		e := tau.Entry{
			ID:        id,
			Text:      text,
			Tags:      splitTags(tags),
			Source:    source,
			Timestamp: time.Unix(ts, 0).UTC(),
		}
		out = append(out, e)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("codebase: rows err: %w", err)
	}
	return out, nil
}

func splitTags(joined string) []string {
	if joined == "" {
		return nil
	}
	parts := strings.Split(joined, "\x00")
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		if p != "" {
			out = append(out, p)
		}
	}
	return out
}

func filterByTags(entries []tau.Entry, want []string) []tau.Entry {
	if len(want) == 0 {
		return entries
	}
	need := make(map[string]struct{}, len(want))
	for _, t := range want {
		need[t] = struct{}{}
	}
	var out []tau.Entry
	for _, e := range entries {
		have := make(map[string]struct{}, len(e.Tags))
		for _, t := range e.Tags {
			have[t] = struct{}{}
		}
		ok := true
		for t := range need {
			if _, has := have[t]; !has {
				ok = false
				break
			}
		}
		if ok {
			out = append(out, e)
		}
	}
	return out
}

func rollback(tx *sql.Tx) {
	_ = tx.Rollback()
}

func firstLine(s string) string {
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		return strings.TrimSpace(s[:i])
	}
	return strings.TrimSpace(s)
}

// SetMeta records a key/value pair in the codebase_meta table. Used
// by the indexer for last-indexed mtime and the slash command's
// `status` mode.
func (s *SQLiteVecStore) SetMeta(ctx context.Context, key, value string) error {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if _, err := s.db.ExecContext(ctx, `
		INSERT INTO codebase_meta(key, value) VALUES (?, ?)
		ON CONFLICT(key) DO UPDATE SET value = excluded.value
	`, key, value); err != nil {
		return fmt.Errorf("codebase: SetMeta %q: %w", key, err)
	}
	return nil
}

// GetMeta reads a key from codebase_meta. Returns empty string and nil
// error if the key is absent.
func (s *SQLiteVecStore) GetMeta(ctx context.Context, key string) (string, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	var v string
	err := s.db.QueryRowContext(ctx, `SELECT value FROM codebase_meta WHERE key = ?`, key).Scan(&v)
	if errors.Is(err, sql.ErrNoRows) {
		return "", nil
	}
	if err != nil {
		return "", fmt.Errorf("codebase: GetMeta %q: %w", key, err)
	}
	return v, nil
}

// DeleteByPrefix removes chunks whose entry_id starts with `prefix`.
// Used by the indexer to invalidate stale chunks for a deleted file
// (all chunks for that file share the `path:` prefix).
func (s *SQLiteVecStore) DeleteByPrefix(ctx context.Context, prefix string) (int, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	tx, err := s.db.BeginTx(ctx, nil)
	if err != nil {
		return 0, fmt.Errorf("codebase: DeleteByPrefix begin: %w", err)
	}
	defer rollback(tx)
	res, err := tx.ExecContext(ctx,
		`DELETE FROM chunks WHERE entry_id LIKE ? ESCAPE '\'`,
		escapeLikePrefix(prefix))
	if err != nil {
		return 0, fmt.Errorf("codebase: DeleteByPrefix chunks: %w", err)
	}
	n64, _ := res.RowsAffected()
	if _, err := tx.ExecContext(ctx,
		`DELETE FROM vec_chunks WHERE entry_id LIKE ? ESCAPE '\'`,
		escapeLikePrefix(prefix)); err != nil {
		return 0, fmt.Errorf("codebase: DeleteByPrefix vec_chunks: %w", err)
	}
	if err := tx.Commit(); err != nil {
		return 0, fmt.Errorf("codebase: DeleteByPrefix commit: %w", err)
	}
	return int(n64), nil
}

// CountChunks returns the total number of metadata rows. Used by the
// `status` slash command and tests.
func (s *SQLiteVecStore) CountChunks(ctx context.Context) (int, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	var n int
	err := s.db.QueryRowContext(ctx, `SELECT COUNT(*) FROM chunks`).Scan(&n)
	if err != nil {
		return 0, fmt.Errorf("codebase: CountChunks: %w", err)
	}
	return n, nil
}

// escapeLikePrefix escapes `%`, `_`, and `\` in a prefix so it matches
// literally in a LIKE. The ESCAPE clause above sets `\` as the escape.
func escapeLikePrefix(p string) string {
	p = strings.ReplaceAll(p, `\`, `\\`)
	p = strings.ReplaceAll(p, `%`, `\%`)
	p = strings.ReplaceAll(p, `_`, `\_`)
	return p + "%"
}
