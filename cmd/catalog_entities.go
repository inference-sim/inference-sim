package cmd

import (
	"fmt"
	"slices"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/cataloglist"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
	specmodel "github.com/inference-sim/inference-sim/substrate/contracts/spec/model"
	"github.com/inference-sim/inference-sim/substrate/load"
)

// The catalog's per-entity projections. `catalog list` and `catalog resolve` report the same
// entities, so each entity is projected once and both commands read that projection. The
// record types are defined once in contracts/spec/cataloglist (SUB-19); the aliases below
// keep the builders readable in this package.

type (
	chipFacts     = cataloglist.ChipFacts
	chipPackaging = cataloglist.Packaging
	drafterInfo   = cataloglist.Drafter
)

// chipFactsOf is one chip's facts. The provenance map is rekeyed to the record's field names, so a
// client reads which of the numbers beside it came from another source than the file's own.
func chipFactsOf(c *hardware.Chip) chipFacts {
	out := chipFacts{
		Provenance:         string(c.Provenance),
		BF16TFlops:         c.BF16Peak,
		FP8TFlops:          c.FP8Peak,
		NVFP4TFlops:        c.NVFP4Peak,
		TDPWatts:           c.TDPWatts,
		MemoryGiB:          c.MemoryGiB,
		MemoryBandwidthTBs: c.MemoryBandwidthTBs,
		IntraNodeBwGBps:    c.IntraNodeBwGBps,
		IntraRackBwGBps:    c.IntraRackBwGBps,
		SMCount:            c.SMCount,
		ComputeCapability:  c.ComputeCapability,
		HostCPU:            c.HostCPU,
		Packaging:          packagingOf(c),
	}
	if len(c.FieldProvenance) > 0 {
		out.FieldProvenance = make(map[string]string, len(c.FieldProvenance))
		for k, v := range c.FieldProvenance {
			out.FieldProvenance[chipFieldName(k)] = v
		}
	}
	return out
}

// packagingOf is a chip's packaging, with an unstated count left null rather than encoded as zero:
// the scenario fills a null, and a zero would claim the product fixes none.
func packagingOf(c *hardware.Chip) chipPackaging {
	var p chipPackaging
	if c.GPUsPerNode > 0 {
		n := c.GPUsPerNode
		p.GPUsPerNode = &n
	}
	if c.GPUsPerRack > 0 {
		n := c.GPUsPerRack
		p.GPUsPerRack = &n
	}
	return p
}

// chipFieldName maps a catalog chip field's wire name to the name this record reports it under.
// A field this record does not report keeps its own name, so an unmapped entry is still readable.
func chipFieldName(field string) string {
	if name, ok := chipFieldNames[field]; ok {
		return name
	}
	return field
}

var chipFieldNames = map[string]string{
	"TFlopsPeak":        "bf16_tflops",
	"TFlopsFP8":         "fp8_tflops",
	"TFlopsNVFP4":       "nvfp4_tflops",
	"TDPWatts":          "tdp_watts",
	"MemoryGiB":         "memory_gib",
	"BwPeakTBs":         "memory_bandwidth_tbs",
	"IntraNodeBwGBps":   "intra_node_bw_gbps",
	"IntraRackBwGBps":   "intra_rack_bw_gbps",
	"SMCount":           "sm_count",
	"ComputeCapability": "compute_capability",
	"HostCPU":           "host_cpu",
	"GPUsPerNode":       "gpus_per_node",
	"GPUsPerRack":       "gpus_per_rack",
}

// draftersOf is what a model's entry lists as able to draft for it, in the entry's order, with the
// facts the drafter's graph states. It returns nothing, not an error, for a model that lists none.
func draftersOf(data *load.Data, target string) ([]drafterInfo, error) {
	id, err := data.ModelIdentity(target)
	if err != nil {
		return nil, err
	}
	if len(id.Drafters) == 0 {
		return nil, nil
	}
	var out []drafterInfo
	for _, d := range id.Drafters {
		graphOf := d
		if d == specmodel.InGraphSpeculator {
			graphOf = target
		}
		info := drafterInfo{Name: d}
		// A drafter checkpoint with no graph is the documented absence: data.Model refuses a
		// name the catalog has no entry for, and the entry list is the same map that refusal
		// consults, so absence is decided here and a read that still fails is a caller's error
		// to see rather than a fact silently dropped.
		if slices.Contains(data.Models(), graphOf) {
			g, err := data.Model(graphOf)
			if err != nil {
				return nil, fmt.Errorf("%s's drafter %s: %w", target, graphOf, err)
			}
			if g.Speculator != nil {
				m, n := g.Speculator.Method, g.Speculator.NumSpec
				info.Method, info.NumSpecTokens = &m, &n
			}
		}
		out = append(out, info)
	}
	return out, nil
}
