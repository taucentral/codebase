// config.go — configuration types and the `.tau/codebase.toml` loader.
//
// The plugin reads `.tau/codebase.toml` from the working directory
// (or `ConfigPath` when set) for include / exclude rules and chunk
// parameters. The decoder rejects unknown fields — matching the
// `json.Decoder.DisallowUnknownFields()` convention from CLAUDE.md.

package codebase

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/taucentral/tau/pkg/tau"
)

// Config configures the codebase plugin. Zero-value fields fall back
// to documented defaults via DefaultConfig().
type Config struct {
	// Embedder selects the embedding backend. When nil, the plugin
	// constructs an OpenAICompatibleEmbedder when OpenAIAPIKey (or
	// OPENAI_API_KEY) is present — see selectEmbedder in embedder.go.
	// Bespoke-schema providers (Voyage, Cohere, Google, an in-process
	// local runtime) are wired via this field.
	Embedder Embedder

	// Store is the vector-aware tau.Store. When nil, the plugin
	// constructs a SQLiteVecStore at DBPath on first use.
	Store tau.Store

	// DBPath is the sqlite file path used when Store is nil.
	// Defaults to `.tau/codebase.vec.sqlite` under Root.
	DBPath string

	// Root is the repository root indexed by the CLI and queried
	// by the mutator. Defaults to the process working directory.
	Root string

	// ConfigPath overrides the default `.tau/codebase.toml` lookup.
	ConfigPath string

	// IncludeExtensions limits the file walk to these suffixes
	// (case-insensitive, with the leading dot). Empty means use
	// DefaultConfig().IncludeExtensions.
	IncludeExtensions []string

	// ExcludeDirs are directory basenames skipped by the walker
	// (any depth). Defaults cover `.git`, `node_modules`, etc.
	ExcludeDirs []string

	// ExcludeFiles are file basenames skipped by the walker.
	ExcludeFiles []string

	// MaxFileBytes caps per-file read size. Files larger than this
	// are skipped during indexing. Default 1 MiB.
	MaxFileBytes int64

	// Chunk tunes ChunkFile. Zero fields fall back to defaults.
	Chunk ChunkConfig

	// RetrieveLimit is the top-K chunk count the mutator injects.
	// Zero disables the mutator (opt-out).
	RetrieveLimit int

	// ToolTopKDefault is the default top-K for codebase_search
	// when the model omits the parameter. Default 5.
	ToolTopKDefault int

	// ToolTopKMax caps the top-K the tool honors. Default 20.
	ToolTopKMax int

	// OpenAIAPIKey is the API key for the OpenAI-compatible
	// embedder. When empty, the loader reads `OPENAI_API_KEY` from
	// the environment.
	OpenAIAPIKey string

	// OpenAIModel overrides `text-embedding-3-small`.
	OpenAIModel string

	// OpenAIBaseURL overrides the default `https://api.openai.com/v1`.
	// Point it at any OpenAI-compat endpoint (Ollama, vLLM, LMStudio,
	// llama.cpp's OpenAI-compat server, OpenRouter).
	OpenAIBaseURL string

	// TimeNow is overridable for tests. Defaults to time.Now.
	TimeNow func() time.Time
}

// ChunkConfig tunes line-window chunking.
type ChunkConfig struct {
	// MaxLines is the sliding-window size. Default 150.
	MaxLines int

	// Overlap is the overlap between adjacent chunks. Default 30.
	Overlap int

	// OneChunkMaxLines is the threshold below which a file becomes
	// a single chunk. Default 200.
	OneChunkMaxLines int
}

// Chunk is a single chunk produced by ChunkFile.
type Chunk struct {
	Path      string
	StartLine int
	EndLine   int
	Text      string
}

// IndexStats reports the result of an Index run.
type IndexStats struct {
	FilesWalked   int
	FilesIndexed  int
	FilesSkipped  int
	ChunksIndexed int
	EmbedCalls    int
	Duration      time.Duration
}

// String renders the stats in the documented slash-command format.
func (s IndexStats) String() string {
	return fmt.Sprintf("Indexed %d files, %d chunks (skipped %d, walked %d), in %s",
		s.FilesIndexed, s.ChunksIndexed, s.FilesSkipped, s.FilesWalked, s.Duration.Round(time.Millisecond))
}

// DefaultConfig returns the documented defaults.
func DefaultConfig() Config {
	wd, _ := os.Getwd()
	return Config{
		Root: wd,
		DBPath: filepath.Join(wd, ".tau", "codebase.vec.sqlite"),
		IncludeExtensions: []string{
			".go", ".ts", ".tsx", ".js", ".jsx", ".py", ".rs",
			".java", ".kt", ".rb", ".php", ".c", ".cc", ".cpp", ".h", ".hpp",
			".cs", ".swift", ".m", ".scala", ".clj", ".ex", ".exs",
			".lua", ".pl", ".r", ".hs", ".ml", ".nim", ".zig", ".v",
			".md", ".txt", ".rst", ".adoc",
			".yaml", ".yml", ".toml", ".json", ".hcl",
			".sql", ".proto", ".graphql", ".thrift",
			".sh", ".bash", ".zsh", ".fish", ".ps1",
			".env", ".ini", ".cfg", ".conf",
		},
		ExcludeDirs: []string{
			".git", ".hg", ".svn", ".idea", ".vscode",
			"node_modules", "vendor", "dist", "build", "target",
			"__pycache__", ".pytest_cache", ".mypy_cache", ".tox",
			"bin", "obj", "out", "Debug", "Release",
			".next", ".nuxt", ".output", ".turbo", ".cache",
			"coverage", ".nyc_output",
		},
		ExcludeFiles: []string{
			".DS_Store", "Thumbs.db", "package-lock.json",
			"yarn.lock", "pnpm-lock.yaml", "Cargo.lock",
			"composer.lock", "go.sum",
		},
		MaxFileBytes:    1 << 20, // 1 MiB
		Chunk:           DefaultChunkConfig(),
		RetrieveLimit:   5,
		ToolTopKDefault: 5,
		ToolTopKMax:     20,
		OpenAIModel:     "text-embedding-3-small",
		TimeNow:         time.Now,
	}
}

// DefaultChunkConfig returns the documented chunk defaults.
func DefaultChunkConfig() ChunkConfig {
	return ChunkConfig{
		MaxLines:         150,
		Overlap:          30,
		OneChunkMaxLines: 200,
	}
}

// LoadConfig reads `.tau/codebase.toml` from `root` (or `overridePath`
// when non-empty), applies defaults for unset fields, and rejects
// unknown keys. Missing file → DefaultConfig() with Root overridden.
func LoadConfig(root, overridePath string) (Config, error) {
	cfg := DefaultConfig()
	cfg.Root = root
	cfg.DBPath = filepath.Join(root, ".tau", "codebase.vec.sqlite")

	path := overridePath
	if path == "" {
		path = filepath.Join(root, ".tau", "codebase.toml")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return cfg, nil
		}
		return cfg, fmt.Errorf("codebase: read config %s: %w", path, err)
	}

	parsed, err := parseTOML(string(data))
	if err != nil {
		return cfg, fmt.Errorf("codebase: parse %s: %w", path, err)
	}
	if err := applyTOML(&cfg, parsed); err != nil {
		return cfg, fmt.Errorf("codebase: %s: %w", path, err)
	}
	return cfg, nil
}

// applyTOML applies known keys from a parsed map and rejects unknowns.
// This is a hand-rolled decoder — see the rationale in the README. The
// only consumer of `.tau/codebase.toml` is this plugin, and we want
// DisallowUnknownFields semantics without dragging in a TOML library
// dependency for a 15-field config.
func applyTOML(cfg *Config, parsed map[string]any) error {
	known := map[string]func(any) error{
		"root":                      func(v any) error { return assignString(&cfg.Root, v) },
		"db_path":                   func(v any) error { return assignString(&cfg.DBPath, v) },
		"include_extensions":        func(v any) error { return assignStringSlice(&cfg.IncludeExtensions, v) },
		"exclude_dirs":              func(v any) error { return assignStringSlice(&cfg.ExcludeDirs, v) },
		"exclude_files":             func(v any) error { return assignStringSlice(&cfg.ExcludeFiles, v) },
		"max_file_bytes":            func(v any) error { return assignInt64(&cfg.MaxFileBytes, v) },
		"retrieve_limit":            func(v any) error { return assignInt(&cfg.RetrieveLimit, v) },
		"tool_top_k_default":        func(v any) error { return assignInt(&cfg.ToolTopKDefault, v) },
		"tool_top_k_max":            func(v any) error { return assignInt(&cfg.ToolTopKMax, v) },
		"openai_api_key":            func(v any) error { return assignString(&cfg.OpenAIAPIKey, v) },
		"openai_model":              func(v any) error { return assignString(&cfg.OpenAIModel, v) },
		"openai_base_url":           func(v any) error { return assignString(&cfg.OpenAIBaseURL, v) },
		"chunk_max_lines":           func(v any) error { return assignInt(&cfg.Chunk.MaxLines, v) },
		"chunk_overlap":             func(v any) error { return assignInt(&cfg.Chunk.Overlap, v) },
		"chunk_one_chunk_max_lines": func(v any) error { return assignInt(&cfg.Chunk.OneChunkMaxLines, v) },
	}
	for k, v := range parsed {
		fn, ok := known[strings.ToLower(k)]
		if !ok {
			return fmt.Errorf("unknown field %q (strict decode; allowed: %s)",
				k, strings.Join(sortedKeys(known), ", "))
		}
		if err := fn(v); err != nil {
			return fmt.Errorf("field %q: %w", k, err)
		}
	}
	return nil
}

func assignString(dst *string, v any) error {
	s, ok := v.(string)
	if !ok {
		return fmt.Errorf("want string, got %T", v)
	}
	*dst = s
	return nil
}

func assignInt(dst *int, v any) error {
	switch n := v.(type) {
	case int64:
		*dst = int(n)
	case int:
		*dst = n
	case float64:
		*dst = int(n)
	default:
		return fmt.Errorf("want integer, got %T", v)
	}
	return nil
}

func assignInt64(dst *int64, v any) error {
	switch n := v.(type) {
	case int64:
		*dst = n
	case int:
		*dst = int64(n)
	case float64:
		*dst = int64(n)
	default:
		return fmt.Errorf("want integer, got %T", v)
	}
	return nil
}

func assignStringSlice(dst *[]string, v any) error {
	arr, ok := v.([]any)
	if !ok {
		return fmt.Errorf("want array of strings, got %T", v)
	}
	out := make([]string, 0, len(arr))
	for i, e := range arr {
		s, ok := e.(string)
		if !ok {
			return fmt.Errorf("element %d: want string, got %T", i, e)
		}
		out = append(out, s)
	}
	*dst = out
	return nil
}

func sortedKeys(m map[string]func(any) error) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	// simple insertion sort — small N
	for i := 1; i < len(out); i++ {
		for j := i; j > 0 && out[j-1] > out[j]; j-- {
			out[j-1], out[j] = out[j], out[j-1]
		}
	}
	return out
}

// parseTOML is a minimal subset decoder supporting:
//   - key = "value"
//   - key = 123
//   - key = true|false
//   - key = ["a", "b"]
//   - comments with `#`
//
// Tables ([section]) are NOT supported — the codebase config is flat.
// The simplicity is intentional: avoids a TOML dependency.
func parseTOML(src string) (map[string]any, error) {
	out := make(map[string]any)
	for lineNo, raw := range strings.Split(src, "\n") {
		line := strings.TrimSpace(raw)
		// strip comment
		if i := strings.IndexByte(line, '#'); i >= 0 {
			line = strings.TrimSpace(line[:i])
		}
		if line == "" {
			continue
		}
		if strings.HasPrefix(line, "[") {
			return nil, fmt.Errorf("line %d: TOML tables are not supported", lineNo+1)
		}
		eq := strings.IndexByte(line, '=')
		if eq < 0 {
			return nil, fmt.Errorf("line %d: expected `key = value`, got %q", lineNo+1, raw)
		}
		key := strings.TrimSpace(line[:eq])
		val := strings.TrimSpace(line[eq+1:])
		if key == "" {
			return nil, fmt.Errorf("line %d: empty key", lineNo+1)
		}
		parsed, err := parseTOMLValue(val, lineNo+1)
		if err != nil {
			return nil, err
		}
		out[key] = parsed
	}
	return out, nil
}

func parseTOMLValue(s string, lineNo int) (any, error) {
	if len(s) == 0 {
		return nil, fmt.Errorf("line %d: empty value", lineNo)
	}
	if s[0] == '"' {
		// string
		if len(s) < 2 || s[len(s)-1] != '"' {
			return nil, fmt.Errorf("line %d: unterminated string", lineNo)
		}
		return s[1 : len(s)-1], nil
	}
	if s[0] == '[' {
		// array
		if len(s) < 2 || s[len(s)-1] != ']' {
			return nil, fmt.Errorf("line %d: unterminated array", lineNo)
		}
		body := s[1 : len(s)-1]
		if strings.TrimSpace(body) == "" {
			return []any{}, nil
		}
		parts := splitArray(body)
		out := make([]any, 0, len(parts))
		for _, p := range parts {
			v, err := parseTOMLValue(strings.TrimSpace(p), lineNo)
			if err != nil {
				return nil, err
			}
			out = append(out, v)
		}
		return out, nil
	}
	if s == "true" {
		return true, nil
	}
	if s == "false" {
		return false, nil
	}
	// number?
	if n, err := strconv.ParseInt(s, 10, 64); err == nil {
		return n, nil
	}
	if f, err := strconv.ParseFloat(s, 64); err == nil {
		return f, nil
	}
	// bare identifier — treat as string (TOML technically requires quotes
	// but be lenient for the common case of `key = value`).
	return s, nil
}

// splitArray splits `body` on commas not inside quotes.
func splitArray(body string) []string {
	var out []string
	depth := 0
	inStr := false
	start := 0
	for i := 0; i < len(body); i++ {
		c := body[i]
		switch {
		case c == '"' && (i == 0 || body[i-1] != '\\'):
			inStr = !inStr
		case !inStr && c == '[':
			depth++
		case !inStr && c == ']':
			depth--
		case !inStr && depth == 0 && c == ',':
			out = append(out, body[start:i])
			start = i + 1
		}
	}
	out = append(out, body[start:])
	return out
}
