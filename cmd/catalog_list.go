package cmd

import (
	"fmt"
	"io"

	"github.com/spf13/cobra"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/cataloglist"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
	specmodel "github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// catalogListCmd prints the catalog this build reads: every model it can price, every chip and
// every inter-node fabric. A client that needs the support facts a scenario may name -- a picker's
// model list with the shape facts it shows beside each name, a chip's datasheet figures, the
// fabrics a cluster may state -- reads them here rather than walking the catalog's file layout,
// which is a substrate detail and not part of any contract.
//
// It reports a catalog fact only. A figure the catalog does not state is reported as zero or
// omitted, never filled in from another source: what a deployment can do with a model on a chip is
// the engine's to say (`blis version`), and a number the catalog leaves out is not inferred here.
var catalogListCmd = &cobra.Command{
	Use:   "list",
	Short: "List the models, chips and fabrics of the catalog in use",
	Long: "List every model, chip and inter-node fabric in the catalog this build reads: the one " +
		"embedded in the substrate release it pins, or the directory --catalog or BLIS_CATALOG " +
		"names. A model is listed when the catalog ships its derived graph, that is, when this " +
		"build can price it, and its record states what the graph and the entry's model.yaml " +
		"state: the source repository and revision, the architecture, the context window the " +
		"engine admits, the stack's layer count and the global shapes, the attention heads and " +
		"expert routing of the layer kinds that state them (omitted where the model has none), " +
		"and the drafters the entry lists. A chip's record states its datasheet figures " +
		"(compute, memory, bandwidth, and the board power where the entry states one), its " +
		"packaging (gpus_per_node and gpus_per_rack, each null where the entry leaves the " +
		"count to the scenario), compute capability and host CPU, with its provenance and any " +
		"per-field provenance. A fabric's record states its nominal inter-node bandwidth, " +
		"whether it keeps the CPU out of the data path, and its provenance. With --json the " +
		"output is {\"models\": [...], \"chips\": [...], \"fabrics\": [...]}, each sorted by name, " +
		"and `blis schema catalog` is its published schema.",
	Args:         cobra.NoArgs,
	SilenceUsage: true,
	RunE: func(cmd *cobra.Command, _ []string) error {
		data, err := catalogData()
		if err != nil {
			return err
		}
		listing, err := catalogListingOf(data)
		if err != nil {
			return err
		}
		if substrateJSON {
			return writeJSON(cmd.OutOrStdout(), listing)
		}
		return printCatalogListing(cmd.OutOrStdout(), listing)
	},
}

// catalog list's document and its records are defined once in contracts/spec/cataloglist
// (SUB-19); the aliases below keep the builders readable in this package.
type (
	catalogListing     = cataloglist.Listing
	catalogModel       = cataloglist.Model
	catalogModelSource = cataloglist.ModelSource
	catalogAttention   = cataloglist.Attention
	catalogExperts     = cataloglist.Experts
	catalogChip        = cataloglist.Chip
	catalogFabric      = cataloglist.Fabric
)

// catalogListingOf builds the document from the catalog in use.
func catalogListingOf(data *load.Data) (catalogListing, error) {
	out := catalogListing{
		Models:  []catalogModel{},
		Chips:   []catalogChip{},
		Fabrics: []catalogFabric{},
	}
	for _, name := range data.Models() {
		m, err := catalogModelOf(data, name)
		if err != nil {
			return catalogListing{}, err
		}
		out.Models = append(out.Models, m)
	}
	for _, name := range data.Chips() {
		c, err := data.Chip(name)
		if err != nil {
			return catalogListing{}, err
		}
		out.Chips = append(out.Chips, catalogChip{Name: c.Name, ChipFacts: chipFactsOf(c)})
	}
	for _, name := range data.Fabrics() {
		f, err := data.Fabric(name)
		if err != nil {
			return catalogListing{}, err
		}
		out.Fabrics = append(out.Fabrics, catalogFabricOf(f))
	}
	return out, nil
}

// catalogModelOf is one model's record: its entry's identity, its graph's global shapes, and the
// head and expert shapes of the layer kinds that state them.
func catalogModelOf(data *load.Data, name string) (catalogModel, error) {
	g, err := data.Model(name)
	if err != nil {
		return catalogModel{}, err
	}
	drafters, err := draftersOf(data, name)
	if err != nil {
		return catalogModel{}, err
	}
	m := catalogModel{
		Name:          name,
		Architecture:  g.Global.Architecture,
		ContextWindow: g.Global.ContextWindow,
		Layers:        g.Stack.Layers(),
		HiddenSize:    g.Global.HiddenSize,
		VocabSize:     g.Global.VocabSize,
		WeightDType:   string(g.Global.WeightDType),
		Drafters:      drafters,
	}
	id, err := data.ModelIdentity(name)
	if err != nil {
		return catalogModel{}, err
	}
	if id.Source != nil {
		m.Source = &catalogModelSource{Provider: id.Source.Provider, Repo: id.Source.Repo, Revision: id.Source.Revision}
	}
	m.Attention, m.Experts = layerFactsOf(g)
	return m, nil
}

// layerFactsOf is the attention and expert shapes a graph's layer kinds state: the first kind's
// KV-holding attention node, and the first kind's routed experts. Absent where the model has none.
func layerFactsOf(g *specmodel.Graph) (*catalogAttention, *catalogExperts) {
	var attn *catalogAttention
	var experts *catalogExperts
	for _, kind := range g.LayerKinds {
		for _, n := range kind.Nodes {
			if attn == nil && n.ReadsEngineKV() {
				attn = &catalogAttention{
					Kind:    string(n.AttentionKind),
					Heads:   n.NumQHeads,
					KVHeads: n.NumKVHeads,
					HeadDim: n.HeadDim,
				}
			}
			if experts == nil && n.Op == specmodel.OpGroupedGEMM && !n.IsSharedExpert() {
				experts = &catalogExperts{Count: n.Experts, TopK: n.TopK, Shared: n.SharedExperts}
			}
		}
	}
	return attn, experts
}

// catalogFabricOf is one fabric's record: its provenance, rekeyed as a chip's is, its nominal
// inter-node bandwidth, and whether it keeps the CPU out of the data path.
func catalogFabricOf(f *hardware.Fabric) catalogFabric {
	out := catalogFabric{
		Name:            f.Name,
		Provenance:      string(f.Provenance),
		InterNodeBwGBps: f.InterNodeBwGBps,
		RDMA:            f.RDMA,
	}
	if len(f.FieldProvenance) > 0 {
		out.FieldProvenance = make(map[string]string, len(f.FieldProvenance))
		for k, v := range f.FieldProvenance {
			out.FieldProvenance[fabricFieldName(k)] = v
		}
	}
	return out
}

// fabricFieldName maps a catalog fabric field's wire name to the name this record reports it
// under; an unmapped field keeps its own name, as chipFieldName does.
func fabricFieldName(field string) string {
	if name, ok := fabricFieldNames[field]; ok {
		return name
	}
	return field
}

var fabricFieldNames = map[string]string{
	"InterNodeBwGBps": "inter_node_bw_gbps",
	"RDMA":            "rdma",
}

// printCatalogListing writes the text form: a count and one line a record, so the command is
// useful without --json.
func printCatalogListing(w io.Writer, l catalogListing) error {
	if _, err := fmt.Fprintf(w, "models: %d\n", len(l.Models)); err != nil {
		return err
	}
	for _, m := range l.Models {
		// The context clause is omitted where the graph states no window, as the JSON omits it:
		// a model the catalog leaves unstated is not reported as a window of zero.
		context := ""
		if m.ContextWindow > 0 {
			context = fmt.Sprintf(", %d context", m.ContextWindow)
		}
		if _, err := fmt.Fprintf(w, "  %s  %s  %d layers%s, %s\n",
			m.Name, m.Architecture, m.Layers, context, m.WeightDType); err != nil {
			return err
		}
	}
	if _, err := fmt.Fprintf(w, "chips: %d\n", len(l.Chips)); err != nil {
		return err
	}
	for _, c := range l.Chips {
		// Board power is printed only where the entry states it: an unstated figure is a
		// property of the part the catalog leaves out, not a zero-watt part.
		power := ""
		if c.TDPWatts > 0 {
			power = fmt.Sprintf(", %g W", c.TDPWatts)
		}
		if _, err := fmt.Fprintf(w, "  %s  %.2f GiB, %.2f TB/s, %.1f TFLOP/s bf16, %d SMs%s\n",
			c.Name, c.MemoryGiB, c.MemoryBandwidthTBs, c.BF16TFlops, c.SMCount, power); err != nil {
			return err
		}
	}
	if _, err := fmt.Fprintf(w, "fabrics: %d\n", len(l.Fabrics)); err != nil {
		return err
	}
	for _, f := range l.Fabrics {
		rdma := "no RDMA"
		if f.RDMA {
			rdma = "RDMA"
		}
		if _, err := fmt.Fprintf(w, "  %s  %.2f GB/s, %s\n", f.Name, f.InterNodeBwGBps, rdma); err != nil {
			return err
		}
	}
	return nil
}
