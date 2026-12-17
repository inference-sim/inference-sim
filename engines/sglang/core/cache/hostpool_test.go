// Original to blis-sglang.

package cache

import "testing"

// HiCache's host pool (HostKVCache.__init__, pool_host/base.py:463-482@c4af57ff): a stated
// hicache_size sets the capacity in tokens from its bytes; otherwise the device capacity times
// hicache_ratio does. Either way one padding page is added and the size is whole pages.
func TestTheHostPoolIsSizedAsSGLangSizesIt(t *testing.T) {
	for _, c := range []struct {
		name string
		in   HostPoolInput
		want int
	}{
		{"ratio 2, page 1", HostPoolInput{DeviceCapacityTokens: 1000, SizePerToken: 1, HostToDeviceRatio: 2, PageSize: 1}, 2001},
		{"ratio 2, page 64", HostPoolInput{DeviceCapacityTokens: 1000, SizePerToken: 1, HostToDeviceRatio: 2, PageSize: 64}, 2048},
		{"ratio 1.5 truncates", HostPoolInput{DeviceCapacityTokens: 999, SizePerToken: 1, HostToDeviceRatio: 1.5, PageSize: 1}, 1499},
		{"hicache_size wins", HostPoolInput{DeviceCapacityTokens: 1000, SizePerToken: 1 << 20, HostToDeviceRatio: 2, HostSizeGB: 10, PageSize: 16}, 9552},
		{"dcp halves the page", HostPoolInput{DeviceCapacityTokens: 100, SizePerToken: 1, HostToDeviceRatio: 1, PageSize: 64, DCP: 2}, 128},
	} {
		got, err := HostPoolTokens(c.in)
		if err != nil || got != c.want {
			t.Errorf("%s: %d tokens (%v), want %d", c.name, got, err, c.want)
		}
	}
	if _, err := HostPoolTokens(HostPoolInput{DeviceCapacityTokens: 1, SizePerToken: 1, HostToDeviceRatio: 1, PageSize: 3, DCP: 2}); err == nil {
		t.Error("a page that dcp does not divide is accepted")
	}
}

// A host pool larger than the host memory left to it is refused, as SGLang refuses it at
// allocation (base.py:497-512@c4af57ff); one that fits is not.
func TestAHostPoolLargerThanTheHostMemoryIsRefused(t *testing.T) {
	if err := CheckHostPoolFits(1000, 1000, 1_000_000); err != nil {
		t.Errorf("a pool of exactly the available bytes is refused: %v", err)
	}
	if err := CheckHostPoolFits(1001, 1000, 1_000_000); err == nil {
		t.Error("a pool above the available bytes is accepted")
	}
}
