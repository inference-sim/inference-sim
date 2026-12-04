// Package cataloglist defines the document `blis catalog list --json` writes: the models
// this build can price, the chips and the inter-node fabrics of the catalog it reads
// (SUB-19).
//
// A client reads it to learn the support facts a scenario may name — a model's shape, a
// chip's datasheet figures and packaging, the fabrics a cluster may state — without walking
// the catalog's file layout, which is a substrate detail. `catalog resolve` reports the same
// chip and drafter records, so both commands read the projections here and cannot drift.
//
// The document reports a catalog fact only. A figure the catalog does not state is reported
// as zero or omitted, never filled in from another source: what a deployment can do with a
// model on a chip is the engine's to say (`blis version`).
//
// Each yaml tag repeats its json tag: the document is written as JSON, and the schema
// generator (tools/schemagen) reads yaml tags. Chip.Facts is inline in both encodings, so a
// chip's record is one flat object.
package cataloglist

// Listing is catalog list's document: the catalog's three entity classes, each sorted by
// name.
type Listing struct {
	Models  []Model  `json:"models" yaml:"models"`
	Chips   []Chip   `json:"chips" yaml:"chips"`
	Fabrics []Fabric `json:"fabrics" yaml:"fabrics"`
}

// Model is one priceable model: the entry's identity, and the shape facts its graph states.
//
// The numbers are the graph's, not the vendor configuration's: the graph is what this build
// prices, so a client that shows a model's head count or context window beside a prediction
// shows the figures the prediction used. ContextWindow is the longest context the engine
// admits where the deployment states no other limit, which is not always the configuration's
// max_position_embeddings (a RoPE factor scales it, a sliding window caps it).
type Model struct {
	Name string `json:"name" yaml:"name"`
	// Source is the vendor repository the entry was derived from, and its pinned revision;
	// absent for an entry whose model.yaml states none.
	Source *ModelSource `json:"source,omitempty" yaml:"source,omitempty"`
	// Architecture is the model class the engine serves the checkpoint with, empty where the
	// graph states none.
	Architecture  string `json:"architecture,omitempty" yaml:"architecture,omitempty"`
	ContextWindow int    `json:"context_window,omitempty" yaml:"context_window,omitempty"`
	Layers        int    `json:"layers" yaml:"layers"`
	HiddenSize    int    `json:"hidden_size" yaml:"hidden_size"`
	VocabSize     int    `json:"vocab_size" yaml:"vocab_size"`
	WeightDType   string `json:"weight_dtype,omitempty" yaml:"weight_dtype,omitempty"`
	// Attention is the KV-holding attention layer kind's head shape, absent for a model with
	// no attention layer at all (a pure state-space stack).
	Attention *Attention `json:"attention,omitempty" yaml:"attention,omitempty"`
	// Experts is the routed experts of the first layer kind that states any, absent for a
	// dense model.
	Experts *Experts `json:"experts,omitempty" yaml:"experts,omitempty"`
	// Drafters is what the entry lists as able to draft for this model, as `blis catalog
	// resolve` reports it: omitted for a model that lists none.
	Drafters []Drafter `json:"drafters,omitempty" yaml:"drafters,omitempty"`
}

// ModelSource is a model's vendor origin.
type ModelSource struct {
	Provider string `json:"provider" yaml:"provider"`
	Repo     string `json:"repo" yaml:"repo"`
	Revision string `json:"revision,omitempty" yaml:"revision,omitempty"`
}

// Attention is the head shape of the attention layer kind that reads the engine's KV cache:
// the head counts and head width its node states. A zero field is one the graph does not
// state.
//
// A latent-attention node states the same fields, not a different set: an MLA layer's n_q
// query heads share one KV head (n_kv 1) whose latent width is d_h, so the record reports all
// three rather than implying the counts are a grouped-query-only view.
type Attention struct {
	Kind    string `json:"kind,omitempty" yaml:"kind,omitempty"`
	Heads   int    `json:"heads,omitempty" yaml:"heads,omitempty"`
	KVHeads int    `json:"kv_heads,omitempty" yaml:"kv_heads,omitempty"`
	HeadDim int    `json:"head_dim,omitempty" yaml:"head_dim,omitempty"`
}

// Experts is a routed mixture of experts: how many experts a token chooses among (Count) and
// how many it activates (TopK). Shared is the shared_experts count the routed node itself
// states, experts every token passes through inside that node; it is not a count of separate
// shared-expert nodes, which this record does not include. No shipped catalog graph states
// shared_experts, so it is 0 there, and a model whose shared experts are separate nodes (a
// GroupedGEMM with shared true) also reports 0: the value is what the routed node states, not
// a claim that the model has none.
type Experts struct {
	Count  int `json:"count" yaml:"count"`
	TopK   int `json:"top_k" yaml:"top_k"`
	Shared int `json:"shared,omitempty" yaml:"shared,omitempty"`
}

// Chip is one chip's record in the listing: the shared chip facts, under the chip's name.
type Chip struct {
	Name      string `json:"name" yaml:"name"`
	ChipFacts `yaml:",inline"`
}

// ChipFacts is one chip's datasheet figures, packaging and provenance. `catalog list`
// reports the whole record; `catalog resolve` surfaces only its Packaging, so a fact added
// here reaches clients through the listing. Every number is nominal: an achievable rate is a
// coefficient, not a chip fact, so nothing here is derated.
type ChipFacts struct {
	Provenance string `json:"provenance,omitempty" yaml:"provenance,omitempty"`
	// FieldProvenance names the fields whose source differs from Provenance, keyed by this
	// record's own field names ("memory_gib" for the catalog's MemoryGiB).
	FieldProvenance map[string]string `json:"field_provenance,omitempty" yaml:"field_provenance,omitempty"`

	BF16TFlops  float64 `json:"bf16_tflops" yaml:"bf16_tflops"`
	FP8TFlops   float64 `json:"fp8_tflops" yaml:"fp8_tflops"`
	NVFP4TFlops float64 `json:"nvfp4_tflops,omitempty" yaml:"nvfp4_tflops,omitempty"`
	// TDPWatts is the board power the vendor specifies for the part as shipped, in watts per
	// GPU: a configuration maximum, not a measured draw. It is omitted where the entry states
	// none, which means unstated, not a zero-watt part.
	TDPWatts float64 `json:"tdp_watts,omitempty" yaml:"tdp_watts,omitempty"`
	// MemoryGiB is the device's memory in GiB, the unit the catalog states it in; a client
	// showing bytes multiplies by 2^30.
	MemoryGiB          float64 `json:"memory_gib" yaml:"memory_gib"`
	MemoryBandwidthTBs float64 `json:"memory_bandwidth_tbs" yaml:"memory_bandwidth_tbs"`
	// IntraNodeBwGBps is per-GPU unidirectional on-node bandwidth; IntraRackBwGBps is the
	// within-rack tier where it differs from the inter-rack fabric, zero where the part has
	// none.
	IntraNodeBwGBps float64 `json:"intra_node_bw_gbps" yaml:"intra_node_bw_gbps"`
	IntraRackBwGBps float64 `json:"intra_rack_bw_gbps,omitempty" yaml:"intra_rack_bw_gbps,omitempty"`
	SMCount         int     `json:"sm_count" yaml:"sm_count"`
	// ComputeCapability is the CUDA capability, "major.minor", and HostCPU the architecture of
	// the CPU that drives the GPUs; each empty where the entry states none.
	ComputeCapability string `json:"compute_capability,omitempty" yaml:"compute_capability,omitempty"`
	HostCPU           string `json:"host_cpu,omitempty" yaml:"host_cpu,omitempty"`
	// Packaging is the GPUs per node and per rack the product fixes. Both are null where the
	// entry leaves the count to the scenario, which is a different fact from zero: one command
	// reporting the two as an absent field and the other as 0 is what made the shared
	// projection necessary.
	Packaging Packaging `json:"packaging" yaml:"packaging"`
}

// Packaging is what a chip's catalog entry states about its packaging: the GPUs per node and
// per rack the product fixes, each null where the entry leaves it to the scenario.
type Packaging struct {
	GPUsPerNode *int `json:"gpus_per_node" yaml:"gpus_per_node"`
	GPUsPerRack *int `json:"gpus_per_rack" yaml:"gpus_per_rack"`
}

// Drafter is one entry of a target's drafters: the word "speculator" for its own in-graph
// speculator, or the catalog name of a separate drafter checkpoint.
//
// Method and NumSpecTokens are the speculator the drafter's graph states (the target's own
// graph for the in-graph speculator) and the draft length its checkpoint defaults to, which
// is not a limit (the substrate model.Speculator.NumSpec). Both are omitted when the catalog
// ships no graph for the name: a separate drafter checkpoint need not have one, and an empty
// method or a zero length would read as a stated value.
type Drafter struct {
	Name          string  `json:"name" yaml:"name"`
	Method        *string `json:"method,omitempty" yaml:"method,omitempty"`
	NumSpecTokens *int    `json:"num_spec_tokens,omitempty" yaml:"num_spec_tokens,omitempty"`
}

// Fabric is one inter-node network class. A fabric is a property of the cluster a deployment
// runs on, not of a chip, so it is listed on its own.
type Fabric struct {
	Name       string `json:"name" yaml:"name"`
	Provenance string `json:"provenance,omitempty" yaml:"provenance,omitempty"`
	// FieldProvenance names the fields whose source differs from Provenance, keyed by this
	// record's own field names, as a chip's is.
	FieldProvenance map[string]string `json:"field_provenance,omitempty" yaml:"field_provenance,omitempty"`
	// InterNodeBwGBps is per-GPU unidirectional and nominal: a line rate, not a measurement.
	InterNodeBwGBps float64 `json:"inter_node_bw_gbps" yaml:"inter_node_bw_gbps"`
	// RDMA reports whether the fabric keeps the CPU out of the data path.
	RDMA bool `json:"rdma" yaml:"rdma"`
}
