// Original to blis-sglang.

package hicache

import (
	"fmt"

	"github.com/inference-sim/inference-sim/engines/sglang/core/cache"
)

// TierConfig is a host tier an engine runs: what init_hicache reads of the resolved server
// arguments (write policy, IO backend, layout), the host pool's size, and what a copy over the host
// link costs. Unlike the oracle's step-driven replay, the engine has time, so the copies take it
// (NewTimedClock, L2Engine.Price).
type TierConfig struct {
	WritePolicy string `json:"write_policy"`
	IOBackend   string `json:"io_backend"`
	Layout      string `json:"layout"`
	// HostTokens is the host pool's token capacity on a rank, page-aligned by the pool: the
	// deployment's tier bytes over a rank's bytes per token. Zero sizes the pool by Ratio times
	// the device pool, as --hicache-ratio does.
	HostTokens int     `json:"host_tokens,omitempty"`
	Ratio      float64 `json:"ratio,omitempty"`
	// DeviceTokens and PageSize are the device pool's, which the ratio and the pages come from.
	DeviceTokens int `json:"device_tokens"`
	PageSize     int `json:"page_size"`
	// BytesPerToken is what one token of KV takes on a rank, device or host: the host pool
	// mirrors the device's layout.
	BytesPerToken int64 `json:"bytes_per_token"`
	// Layers is the device pool's layers a load-back copies one at a time.
	Layers int `json:"layers"`
	// Price is the seconds a copy of tokens takes over the host link, in the write
	// (device-to-host) or the load (host-to-device) direction.
	Price func(write bool, tokens int) float64 `json:"-"`
}

// Tier is a radix cache with its host tier attached: the cache the scheduler drives, and the
// clock the tier's transfers complete on.
type Tier struct {
	*L2
	clock *Clock
}

// SetNow tells the tier the simulated time, in seconds: the copies that finish by then are done.
func (t *Tier) SetNow(seconds float64) { t.clock.SetNow(seconds) }

// HostSize is the host pool's slots on a rank.
func (t *Tier) HostSize() int { return t.L2.host.(*HostPool).Size() }

// NewTier is init_hicache (unified_radix_cache.py:550-677@c4af57ff) over rc on the KV-only path
// with no storage backend, on a timed clock. A setting the port does not model is refused by name.
func NewTier(rc *cache.RadixCache, alloc cache.Allocator, c TierConfig) (*Tier, error) {
	if c.Price == nil {
		return nil, fmt.Errorf("hicache: a host tier needs the host link's price of a copy")
	}
	if c.BytesPerToken <= 0 || c.Layers <= 0 || c.PageSize <= 0 {
		return nil, fmt.Errorf("hicache: a host tier needs bytes per token, layers and a page size (got %d, %d, %d)", c.BytesPerToken, c.Layers, c.PageSize)
	}
	l2cfg := L2Config{WritePolicy: c.WritePolicy, IOBackend: c.IOBackend, Layout: c.Layout}
	if err := l2cfg.Check(); err != nil {
		return nil, err
	}
	sizing := HostSizing{DeviceCapacityTokens: c.DeviceTokens, SizePerToken: c.BytesPerToken, HostToDeviceRatio: c.Ratio,
		PageSize: c.PageSize, Layout: c.Layout}
	if c.HostTokens > 0 {
		// A page-aligned capacity (the host pool of a fixed size, HostKVCache.__init__ :204-214).
		n := c.HostTokens / c.PageSize * c.PageSize
		if n == 0 {
			return nil, fmt.Errorf("hicache: the host tier holds %d tokens, under one page of %d", c.HostTokens, c.PageSize)
		}
		sizing.HostTokenCapacity = &n
	} else if c.Ratio <= 0 {
		return nil, fmt.Errorf("hicache: a host tier needs host tokens or a ratio")
	}
	host, err := NewHostPool(sizing)
	if err != nil {
		return nil, err
	}
	clock := NewTimedClock()
	eng := &L2Engine{Host: host, IOBackend: c.IOBackend, Clock: clock, Price: c.Price}
	ctrl, err := NewController(ControllerConfig{WritePolicy: c.WritePolicy, IOBackend: c.IOBackend, Layout: c.Layout,
		PageSize: c.PageSize, TransferLayerIDMax: c.Layers}, clock, host, host.Size(), deviceAlloc{alloc}, eng)
	if err != nil {
		return nil, err
	}
	l2, err := NewL2(rc, l2cfg, ctrl, host)
	if err != nil {
		return nil, err
	}
	return &Tier{L2: l2, clock: clock}, nil
}

// deviceAlloc is the device allocator as the controller calls it: the transfer-done events the
// allocator hands the forward pass are the port's own to track, so it keeps none.
type deviceAlloc struct{ cache.Allocator }

func (deviceAlloc) SetHicacheTransferDoneEvent(string, *Event) {}
