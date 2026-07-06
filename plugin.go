// Package codebase is the codebase RAG plugin for tau.
//
// It activates the dormant Entry.Embedding and Query.EmbeddingQuery
// fields by shipping the first vector-aware tau.Store implementation
// (SQLiteVecStore), a pluggable Embedder interface with one default
// implementation (OpenAICompatibleEmbedder, which speaks the OpenAI
// /v1/embeddings schema — the de facto standard many endpoints mirror),
// line-window chunking, an external indexer CLI, and three retrieval
// surfaces (auto-inject mutator, model-invoked tool, user-invoked slash
// command).
//
// The plugin uses only landed Store, RequestMutator, HeadlessTool,
// and Command SDK surfaces — no internal/* imports. It is opt-in:
// the runtime does not auto-register it, and it does not appear in
// BuiltinTools().
//
// Construct via New, then add the returned mutators, tools, and
// commands to tau.Options:
//
//	plugin, err := codebase.New(cfg)
//	if err != nil { return err }
//	opts := tau.Options{
//	    Middleware: []any{
//	        plugin.Mutators()[0], // *codebaseRetrieveMutator
//	    },
//	    Tools:          append(tau.BuiltinTools(), plugin.Tools()...),
//	    SlashCommands:  reg, // with reg.Register(plugin.Commands()[0])
//	    Store:          store,
//	}
package codebase

import (
	"fmt"

	"github.com/taucentral/tau/pkg/tau"

	// Blank import registers the sqlite driver and the vec0 module.
	// Even when the plugin is constructed with an external Store
	// (e.g. for testing against an in-memory fake), keeping the
	// import here ensures the binary links the modernc.org/sqlite
	// driver + vec0 module so SQLiteVecStore remains constructible
	// at runtime.
	_ "modernc.org/sqlite"
	_ "modernc.org/sqlite/vec"
)

// Plugin is the constructed codebase plugin. Its accessor methods
// return the typed surfaces the embedder wires into tau.Options.
type Plugin struct {
	cfg      Config
	mutators []tau.RequestMutator
	tools    []tau.HeadlessTool
	commands []tau.Command
}

// New constructs the plugin from cfg. When cfg.Store and cfg.Embedder
// are nil, the plugin defers their construction until first use by
// the surfaces (the mutator builds the embedder on MutateRequest, the
// command builds the store on /codebase).
//
// Construction fails fast when:
//   - RetrieveLimit > 0 AND no embedder can be selected (no cfg.Embedder
//     and no OPENAI_API_KEY). The mutator needs a working embedder.
//   - The user provides an explicit cfg.Embedder AND an explicit
//     cfg.Store whose dimensions disagree. (When the store is nil,
//     the dim check is deferred to first Put.)
func New(cfg Config) (*Plugin, error) {
	// Apply defaults for unset fields.
	cfg = applyDefaults(cfg)

	// Embedder selection. We do NOT construct eagerly when the
	// store is also nil — the dim is needed for SQLiteVecStore and
	// only the embedder knows it. Instead, we validate that one of
	// the embedder sources is configured when RetrieveLimit > 0.
	needsEmb := cfg.RetrieveLimit > 0
	if needsEmb {
		if _, err := selectEmbedder(cfg); err != nil {
			return nil, fmt.Errorf("codebase: New: %w", err)
		}
	}

	p := &Plugin{cfg: cfg}
	// Mutator. Only constructed when RetrieveLimit > 0 (opt-out).
	if needsEmb {
		// embedder + store resolved lazily on MutateRequest; but
		// we still construct the mutator with whatever cfg has
		// (may be nil pointers; selectEmbedder already validated).
		m := &codebaseRetrieveMutator{
			store:    cfg.Store,
			embedder: cfg.Embedder,
			limit:    cfg.RetrieveLimit,
		}
		p.mutators = []tau.RequestMutator{m}
	}

	// Tool. Always constructed; it gracefully reports when no
	// embedder / store is configured.
	t := codebaseSearchTool{
		store:       cfg.Store,
		embedder:    cfg.Embedder,
		defaultTopK: cfg.ToolTopKDefault,
		maxTopK:     cfg.ToolTopKMax,
	}
	p.tools = []tau.HeadlessTool{t}

	// Command. Always constructed.
	p.commands = []tau.Command{&codebaseCommand{cfg: cfg}}
	return p, nil
}

// Mutators returns the RequestMutators the plugin exposes. The slice
// has exactly one element when RetrieveLimit > 0, or zero elements
// when RetrieveLimit == 0 (opt-out path).
func (p *Plugin) Mutators() []tau.RequestMutator { return p.mutators }

// Tools returns the HeadlessTools the plugin exposes (always one:
// codebase_search).
func (p *Plugin) Tools() []tau.HeadlessTool { return p.tools }

// Commands returns the slash Commands the plugin exposes (always one:
// /codebase).
func (p *Plugin) Commands() []tau.Command { return p.commands }

// Config returns the resolved Config the plugin was constructed with.
// Useful for embedders that want to inspect the defaults applied by
// New (e.g. to log the effective DBPath).
func (p *Plugin) Config() Config { return p.cfg }

// applyDefaults fills zero-value fields with documented defaults.
// Avoids mutating the caller's Config — returns a new value.
func applyDefaults(in Config) Config {
	out := in
	if out.Root == "" {
		out.Root = DefaultConfig().Root
	}
	if out.DBPath == "" {
		out.DBPath = DefaultConfig().DBPath
	}
	if len(out.IncludeExtensions) == 0 {
		out.IncludeExtensions = DefaultConfig().IncludeExtensions
	}
	if len(out.ExcludeDirs) == 0 {
		out.ExcludeDirs = DefaultConfig().ExcludeDirs
	}
	if len(out.ExcludeFiles) == 0 {
		out.ExcludeFiles = DefaultConfig().ExcludeFiles
	}
	if out.MaxFileBytes == 0 {
		out.MaxFileBytes = DefaultConfig().MaxFileBytes
	}
	if out.Chunk == (ChunkConfig{}) {
		out.Chunk = DefaultChunkConfig()
	}
	if out.ToolTopKDefault == 0 {
		out.ToolTopKDefault = DefaultConfig().ToolTopKDefault
	}
	if out.ToolTopKMax == 0 {
		out.ToolTopKMax = DefaultConfig().ToolTopKMax
	}
	if out.OpenAIModel == "" {
		out.OpenAIModel = DefaultConfig().OpenAIModel
	}
	if out.TimeNow == nil {
		out.TimeNow = DefaultConfig().TimeNow
	}
	if out.OpenAIAPIKey == "" {
		// Fall back to the env var so callers don't all repeat the lookup.
		out.OpenAIAPIKey = envOpenAIKey()
	}
	return out
}

// envOpenAIKey reads the OPENAI_API_KEY environment variable. Wrapped
// in a function so tests can stub it via the os package.
func envOpenAIKey() string {
	// Local import keeps the rest of the file free of os.
	return envLookup("OPENAI_API_KEY")
}
