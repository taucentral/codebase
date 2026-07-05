// walker.go — directory walker applying include / exclude rules.

package codebase

import (
	"context"
	"errors"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// WalkResult is one file discovered by Walk. The content is read
// lazily by the indexer; the walker only stats.
type WalkResult struct {
	Path  string // absolute
	Rel   string // path relative to Root
	Bytes int64
}

// Walk traverses `root` and returns the files that match the include /
// exclude rules. The walk is deterministic: files are sorted by Rel
// path so two runs over the same tree return the same order.
func Walk(ctx context.Context, cfg Config) ([]WalkResult, error) {
	// Normalize include extensions once.
	extSet := make(map[string]struct{}, len(cfg.IncludeExtensions))
	for _, e := range cfg.IncludeExtensions {
		extSet[strings.ToLower(e)] = struct{}{}
	}
	excludedDirs := make(map[string]struct{}, len(cfg.ExcludeDirs))
	for _, d := range cfg.ExcludeDirs {
		excludedDirs[d] = struct{}{}
	}
	excludedFiles := make(map[string]struct{}, len(cfg.ExcludeFiles))
	for _, f := range cfg.ExcludeFiles {
		excludedFiles[f] = struct{}{}
	}

	var out []WalkResult
	rootAbs, err := filepath.Abs(cfg.Root)
	if err != nil {
		return nil, err
	}
	err = filepath.WalkDir(rootAbs, func(path string, d fs.DirEntry, walkErr error) error {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if walkErr != nil {
			return walkErr
		}
		if d.IsDir() {
			if path == rootAbs {
				return nil
			}
			if _, excluded := excludedDirs[d.Name()]; excluded {
				return filepath.SkipDir
			}
			// hidden by default — `.git`, `.venv`, etc. The user can
			// explicitly include via ExcludeDirs being empty (rare).
			// We don't blanket-skip dotfiles because some repos put
			// config under `.circleci/` etc.
			return nil
		}
		if d.Name() == "" {
			return nil
		}
		if _, excluded := excludedFiles[d.Name()]; excluded {
			return nil
		}
		ext := strings.ToLower(filepath.Ext(d.Name()))
		if len(extSet) > 0 {
			if _, ok := extSet[ext]; !ok {
				return nil
			}
		}
		info, err := d.Info()
		if err != nil {
			return err
		}
		if info.Size() > cfg.MaxFileBytes {
			return nil
		}
		rel, relErr := filepath.Rel(rootAbs, path)
		if relErr != nil {
			rel = path
		}
		out = append(out, WalkResult{
			Path:  path,
			Rel:   filepath.ToSlash(rel),
			Bytes: info.Size(),
		})
		return nil
	})
	if err != nil {
		return nil, err
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Rel < out[j].Rel })
	return out, nil
}

// readFile reads up to cfg.MaxFileBytes from path. Files larger than
// the cap are already filtered out by Walk; the second check here is
// defense-in-depth for direct Index callers that bypass Walk.
func readFile(path string, maxBytes int64) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	stat, err := f.Stat()
	if err != nil {
		return nil, err
	}
	size := stat.Size()
	if size > maxBytes {
		size = maxBytes
	}
	buf := make([]byte, 0, size+1)
	tmp := make([]byte, 4096)
	for {
		n, err := f.Read(tmp)
		if n > 0 {
			if int64(len(buf)+n) > maxBytes {
				remaining := maxBytes - int64(len(buf))
				if remaining > 0 {
					buf = append(buf, tmp[:remaining]...)
				}
				break
			}
			buf = append(buf, tmp[:n]...)
		}
		if err != nil {
			if errors.Is(err, io.EOF) {
				break
			}
			// io.EOF is the only expected "error" here; any other
			// error terminates the read with whatever was buffered.
			break
		}
		if len(buf) >= int(size) {
			break
		}
	}
	return buf, nil
}
