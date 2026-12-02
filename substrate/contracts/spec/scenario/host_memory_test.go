package scenario

import (
	"testing"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/hardware"
)

// A node's host memory comes from the cluster when the operator states it, from the chip's entry
// where the product fixes it, and from nowhere for a chip that ships in several node types.
func TestHostMemoryResolvesStatedThenCatalogThenNone(t *testing.T) {
	grace := &hardware.Chip{Name: "gb200-nvl72", HostMemoryGiBPerNode: 960}
	hgx := &hardware.Chip{Name: "h100"}
	cases := []struct {
		name    string
		cluster Cluster
		chip    *hardware.Chip
		want    HostMemory
	}{
		{"the entry's figure where the product fixes it", Cluster{}, grace, HostMemory{GiB: 960, Source: SourceCatalog}},
		{"the cluster overrides the entry for a node that differs", Cluster{HostMemoryGiB: 1920}, grace, HostMemory{GiB: 1920, Source: SourceStated}},
		{"the cluster states it for a chip whose entry cannot", Cluster{HostMemoryGiB: 2048}, hgx, HostMemory{GiB: 2048, Source: SourceStated}},
		{"a chip with several node types and no statement has none", Cluster{}, hgx, HostMemory{}},
		{"no chip, no statement", Cluster{}, nil, HostMemory{}},
	}
	for _, c := range cases {
		if got := c.cluster.HostMemory(c.chip); got != c.want {
			t.Errorf("%s: HostMemory = %+v, want %+v", c.name, got, c.want)
		}
	}
}

func TestClusterRefusesANegativeHostMemory(t *testing.T) {
	c := Cluster{Hardware: "h100", Nodes: 1, GPUsPerNode: 8, HostMemoryGiB: -1}
	if p := c.Validate(); p.OK() {
		t.Fatal("a cluster with host_memory_gib -1 validated")
	}
	c.HostMemoryGiB = 2048
	if p := c.Validate(); !p.OK() {
		t.Fatalf("a cluster with host_memory_gib 2048 was refused: %v", p)
	}
}
