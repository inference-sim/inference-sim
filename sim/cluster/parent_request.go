package cluster

import "github.com/inference-sim/inference-sim/sim"

// ParentRequest tracks the disaggregated lifecycle of a request that was split
// into prefill and decode sub-requests. Owned by ClusterSimulator.
type ParentRequest struct {
	gatewayDone     bool         // the gateway has been told the request ended
	ID              string       // Original request ID
	OriginalRequest *sim.Request // The original request (for metadata); once the parent ends, a copy of it without InputTokens (releaseParentTokens)
	PrefillSubReqID string
	PrefillSubReq   *sim.Request // Pointer to the prefill sub-request, set when the parent is created; its DepartureTime is when the KV the handoff moves exists.
	DecodeSubReqID  string
	DecodeSubReq    *sim.Request // Pointer to the decode sub-request. Set by KVTransferStartedEvent on successful ReserveTransferredKV (issue #1343); KVTransferCompletedEvent promotes it from StateWaitingForRemoteKVs to StateQueued and enqueues it on the decode instance. Nil after a late-drop (decode or prefill pod terminated at transfer complete) when reserved KV is released.
	// DecodeWaiting is the decode sub-request the decode engine holds among its waiting handoffs,
	// before its pull starts (cs.remotePulls). It is the request machine's waiting-for-decode-KV
	// state (SIM-8): DecodeSubReq stays nil until the pull starts, and the gateway can evict the
	// parent from here (evictParent).
	DecodeWaiting *sim.Request
	NumKVBlocks   int64 // the prompt's KV blocks (ceil(inputLen / blockSize))
	// promptTokens is the original request's prompt length, kept because the parent drops its
	// requests' tokens once it ends (releaseParentTokens).
	promptTokens int64
	// PulledKVBlocks are the blocks the decode side's NIXL pull moves: the prompt's blocks less
	// those the decode instance's prefix cache already held when it reserved them
	// (InstanceSimulator.ReserveTransferredKV). Set at transfer start; the handoff is priced
	// for these, and NewParentRequest sets it to NumKVBlocks until then.
	PulledKVBlocks int64

	// Phase timestamps (microseconds). Zero means phase not yet reached.
	ArrivalTime          int64
	PrefillEnqueueTime   int64
	PrefillCompleteTime  int64
	TransferStartTime    int64
	TransferCompleteTime int64
	// TransferAloneTicks is what the handoff would take alone on the fabric
	// (the Environment's demand for the pull, alone). TransferCompleteTime - TransferStartTime exceeds it
	// only by the time contended links added (INV-P2-2): the handoff's queueing delay.
	TransferAloneTicks int64
	DecodeEnqueueTime  int64
	// CompletionTime has four meanings depending on outcome:
	//   - Successful decode: set by detectDecodeCompletions to
	//     DecodeSubReq.DepartureTime + decodeInstance.PostDecodeFixedOverhead(): the
	//     end of the decode sub-request's last step (#1903), plus PostDecodeFixedOverhead
	//     so that projectPDMetrics() computes the same client-visible E2E as non-PD
	//     recordRequestCompletion (issue #846).
	//   - Dropped at transfer start (issue #1343): set to KVTransferStartedEvent
	//     time when ReserveTransferredKV fails or the decode or prefill pod has terminated.
	//     Signature: TransferStartTime > 0 && CompletionTime == TransferStartTime
	//     && TransferCompleteTime == 0. No KVTransferCompletedEvent is scheduled.
	//   - Dropped at transfer complete: set to KVTransferCompletedEvent time when
	//     the decode or prefill pod terminated during the transfer window.
	//     Reserved KV is released before the drop. Signature:
	//     TransferCompleteTime > 0 && DecodeSubReq == nil.
	//   - Decode timeout: set by detectDecodeCompletions to the cluster clock at
	//     timeout detection time. The session is cancelled via sessionCallback.
	CompletionTime int64

	// Instance assignment.
	// Both are the router's choice, set by dispatchDisaggregated (sim/cluster/gateway.go)
	// before the prefill sub-request is injected.
	PrefillInstanceID InstanceID
	DecodeInstanceID  InstanceID

	// P2P is whether the handoff goes through vLLM's p2p KV tier (p2pHandoff): the decode engine
	// loads the prompt from the prefill engine's WRITE, and the handoff's pull is not a transfer of
	// the cluster's. The WRITEs that served it are counted in P2PWrites; the first started at
	// P2PWriteStart and the last landed at P2PWriteLand. P2PWriteDurationTicks sums their durations
	// and P2PWriteQueueDelayTicks sums their excess over the cost of each WRITE alone.
	// If decode produces output without a landed WRITE, it already held the
	// prompt or recomputed it, for example after a rejected peer connect (inference-sim#2214).
	P2P                         bool
	P2PWrites                   int
	P2PWriteStart, P2PWriteLand int64
	P2PWriteDurationTicks       int64
	P2PWriteQueueDelayTicks     int64

	// Push is whether the pair runs as SGLang's disaggregation does (pd_push.go): both sub-requests
	// reach their engines when the gateway dispatches the request, and the engines move the KV by
	// peer messages and WRITEs. Room is the bootstrap room both carry. A push handoff has no pull:
	// TransferStartTime is the first WRITE's start and TransferCompleteTime the instant the last
	// landed (both the prefill's instant when no WRITE was needed), which is not later than
	// PrefillCompleteTime, and DecodeEnqueueTime is when the decode engine got its request, which
	// is not later than TransferCompleteTime. The decode sub-request runs only after the transfer
	// (INV-PD-1 for a push pair). PushWrites are the WRITEs that landed, PushWriteQueueDelayTicks
	// the time contended links added to them.
	Push                     bool
	Room                     int64
	PushWrites               int
	PushWriteQueueDelayTicks int64
	pushTransferOpen         bool
	pushWritesStarted        int   // WRITEs started
	pushLastLand             int64 // when the last WRITE landed so far

	// EncodeInstanceIDs are the encoders the router chose for a multimodal request, in the
	// router's order (x-llm-d-encoder-hosts-ports), empty when it was not encoded.
	EncodeInstanceIDs []InstanceID
}

// NewParentRequest creates a ParentRequest from the original request.
// blockSizeTokens must be > 0 (validated by KVCacheConfig constructor).
func NewParentRequest(req *sim.Request, blockSizeTokens int64) *ParentRequest {
	if blockSizeTokens <= 0 {
		panic("NewParentRequest: blockSizeTokens must be > 0")
	}
	inputLen := req.InputLen()
	numBlocks := (inputLen + blockSizeTokens - 1) / blockSizeTokens
	return &ParentRequest{
		ID:              req.ID,
		OriginalRequest: req,
		PrefillSubReqID: req.ID + "_prefill",
		DecodeSubReqID:  req.ID + "_decode",
		NumKVBlocks:     numBlocks,
		promptTokens:    inputLen,
		PulledKVBlocks:  numBlocks,
		ArrivalTime:     req.ArrivalTime,
	}
}
