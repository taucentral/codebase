// chunk.go — line-window chunking for v1.
//
// ChunkFile splits a file by a sliding window of MaxLines lines with
// Overlap lines of overlap. Files shorter than OneChunkMaxLines lines
// become a single chunk. Each chunk carries its file path and start
// line for traceability. AST-aware chunking is a follow-up.

package codebase

import (
	"bytes"
	"strings"
)

// ChunkFile splits `content` into line-windowed chunks per `cfg`.
// The path is attached verbatim to each chunk. Empty cfg fields fall
// back to DefaultChunkConfig() so callers can pass a zero-value
// ChunkConfig when they want the defaults.
func ChunkFile(path string, content []byte, cfg ChunkConfig) []Chunk {
	cfg = normalizeChunkConfig(cfg)

	// Split into lines preserving trailing newline information. We
	// do NOT use strings.Split("\n") because the last line commonly
	// has no trailing newline and we want the line count to match
	// what `wc -l` would report (i.e. the number of `\n` bytes
	// plus one if there's a non-empty tail).
	lines := splitLines(content)

	// Small files collapse to one chunk.
	if len(lines) <= cfg.OneChunkMaxLines {
		return []Chunk{{
			Path:      path,
			StartLine: 1,
			EndLine:   len(lines),
			Text:      strings.Join(lines, "\n"),
		}}
	}

	// Sanity: without overlap the windows are disjoint; with overlap
	// greater than or equal to MaxLines we'd loop forever. Clamp.
	step := cfg.MaxLines - cfg.Overlap
	if step <= 0 {
		step = cfg.MaxLines
	}

	var out []Chunk
	for start := 0; start < len(lines); start += step {
		end := start + cfg.MaxLines
		if end > len(lines) {
			end = len(lines)
		}
		chunk := Chunk{
			Path:      path,
			StartLine: start + 1, // 1-indexed
			EndLine:   end,
			Text:      strings.Join(lines[start:end], "\n"),
		}
		out = append(out, chunk)
		if end == len(lines) {
			break
		}
	}
	return out
}

// normalizeChunkConfig applies documented defaults to zero fields.
func normalizeChunkConfig(cfg ChunkConfig) ChunkConfig {
	dflt := DefaultChunkConfig()
	if cfg.MaxLines <= 0 {
		cfg.MaxLines = dflt.MaxLines
	}
	if cfg.Overlap < 0 {
		cfg.Overlap = dflt.Overlap
	}
	if cfg.OneChunkMaxLines <= 0 {
		cfg.OneChunkMaxLines = dflt.OneChunkMaxLines
	}
	if cfg.Overlap >= cfg.MaxLines {
		// Overlap ≥ MaxLines would stall the sliding window.
		cfg.Overlap = 0
	}
	return cfg
}

// splitLines is a thin wrapper over bytes.Split that strips a trailing
// empty element when content ends with a newline (so `wc -l` matches).
func splitLines(content []byte) []string {
	if len(content) == 0 {
		return nil
	}
	trimmed := bytes.Split(content, []byte("\n"))
	// Drop the phantom trailing empty line when the content ends with
	// a newline — joining will re-add the newline where appropriate.
	if len(trimmed) > 0 && len(trimmed[len(trimmed)-1]) == 0 {
		// Only drop if the *previous* byte was a newline.
		if bytes.HasSuffix(content, []byte("\n")) {
			trimmed = trimmed[:len(trimmed)-1]
		}
	}
	out := make([]string, len(trimmed))
	for i, l := range trimmed {
		out[i] = string(l)
	}
	return out
}

// chunkID returns the stable ID for a chunk: `path:start:end`. The
// indexer uses this so a re-index of an unchanged chunk overwrites
// the same row (idempotent), while a re-chunked file produces new IDs
// that replace the old ones via the DeleteByPrefix sweep.
func chunkID(c Chunk) string {
	// Normalize path separators so IDs are stable across platforms.
	path := sanitizePath(c.Path)
	return path + ":" + itoa(c.StartLine) + ":" + itoa(c.EndLine)
}

func itoa(n int) string {
	// avoid strconv import in this file; path IDs are not perf-critical
	if n == 0 {
		return "0"
	}
	neg := n < 0
	if neg {
		n = -n
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	if neg {
		i--
		buf[i] = '-'
	}
	return string(buf[i:])
}

// sanitizePath converts Windows backslashes to forward slashes so the
// same chunk produces the same ID on both platforms. The on-disk path
// is preserved in Chunk.Path for display; only the ID is normalized.
func sanitizePath(p string) string {
	return strings.ReplaceAll(p, "\\", "/")
}
