// Command tau-codebase-index walks the repository at --root and
// (re)builds the codebase vector index. Run on demand or via a git
// hook (see README).
//
// Configuration is read from `.tau/codebase.toml` under --root, or
// overridden by flags.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"os"
	"os/signal"
	"syscall"

	"github.com/coevin/tau-plugins/codebase"
)

func main() {
	root := flag.String("root", ".", "Repository root to index.")
	configPath := flag.String("config", "", "Path to .tau/codebase.toml (defaults to <root>/.tau/codebase.toml).")
	flag.Parse()

	cfg, err := codebase.LoadConfig(*root, *configPath)
	if err != nil {
		log.Fatalf("codebase: load config: %v", err)
	}

	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()

	stats, err := codebase.Index(ctx, cfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "tau-codebase-index: %v\n", err)
		os.Exit(1)
	}
	fmt.Println(stats.String())
}
