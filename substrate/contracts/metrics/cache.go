package metrics

// CacheHits partitions the prompt tokens supplied by a cache or connector at
// first admission. The same counts describe one request or a sum of lookups.
type CacheHits struct {
	Device              int64 `yaml:"device" json:"device"`
	Host                int64 `yaml:"host" json:"host"`
	Disk                int64 `yaml:"disk" json:"disk"`
	P2P                 int64 `yaml:"p2p" json:"p2p"`
	ExternalUnspecified int64 `yaml:"external_unspecified" json:"external_unspecified"`
}

// External counts all connector hits, including those with no named tier.
func (h CacheHits) External() int64 {
	return h.Host + h.Disk + h.P2P + h.ExternalUnspecified
}

// Add accumulates token counts before rates are calculated.
func (h *CacheHits) Add(other CacheHits) {
	h.Device += other.Device
	h.Host += other.Host
	h.Disk += other.Disk
	h.P2P += other.P2P
	h.ExternalUnspecified += other.ExternalUnspecified
}
