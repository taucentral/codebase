// env.go — env-var indirection so tests can stub.

package codebase

import "os"

func envLookup(key string) string { return os.Getenv(key) }
