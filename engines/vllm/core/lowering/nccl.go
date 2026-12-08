// Original to blis-vllm.

package lowering

import (
	"strconv"

	"github.com/inference-sim/inference-sim/engines/vllm/core/vllmsettings"
)

// ncclNotes states what the cost model does with the NCCL variables a deployment sets
// (core/vllm ncclEnv). No registry coefficient is keyed by an NCCL setting: the collectives are
// fitted on NCCL sweeps run at NCCL's defaults (gb200-nvl72: AISimulate nccl_perf, NCCL 2.29.2 at 2
// and 4 ranks, 2.27.7 at 8 and 16), which do not record the algorithm NCCL chose. So a value that
// can change NCCL's path is priced from those sweeps and the transfer is stated, never a value
// invented for it.
//
//   - NCCL_NVLS_ENABLE=0 turns NVLink SHARP off: on an NVLink Switch system NCCL then runs its
//     all-reduce, all-gather and reduce-scatter on ring or tree. That changes the collectives that
//     run on NCCL: the expert group's dispatch and combine, and a tensor-parallel all-reduce on NCCL
//     (custom all-reduce off, or a message above its limit). vLLM's custom all-reduce, which runs the
//     tensor-parallel all-reduce otherwise, does not use NCCL and is not changed.
//   - NCCL_MNNVL_ENABLE=1 is the default for a communicator that spans nodes, and for one inside a
//     node it forces the multi-node NVLink check (src/init.cc:1074, 1377 at NVIDIA/nccl v2.32.6-1
//     ad2d192c), which the sweeps did not run; on a part where the check passes the communicator
//     keeps the NVLink transport.
func ncclNotes(eng vllmsettings.Settings, lay layout, note func(name, value, reason string)) {
	if eng.NCCLNVLSEnable == "0" {
		ar := "the tensor-parallel all-reduce runs on vLLM's custom all-reduce, which does not use NCCL, so it is not changed"
		if !lay.CustomAllReduce {
			ar = "the tensor-parallel all-reduce runs on NCCL here and is among them"
		}
		note("nccl_nvls", "off: the NCCL collectives over "+strconv.Itoa(max(lay.MoEGroupWidth, 1))+" ranks priced from the default-settings sweep",
			"NCCL_NVLS_ENABLE=0 turns NVLink SHARP off, so NCCL runs all-reduce, all-gather and reduce-scatter on ring or "+
				"tree instead of NVLS on an NVLink Switch system; the registry's collectives are fitted on NCCL sweeps at "+
				"NCCL's defaults, which do not record the algorithm, and no coefficient is measured with NVLS off, so the "+
				"collectives that run on NCCL (the expert group's dispatch and combine over "+strconv.Itoa(max(lay.MoEGroupWidth, 1))+
				" ranks) are priced from those sweeps unchanged, a transfer from the default to NVLS off; "+ar)
	}
	if eng.NCCLMNNVLEnable == "1" && lay.GPUsPerNode > 0 && lay.TP <= lay.GPUsPerNode {
		note("nccl_mnnvl", "forced: single-node communicators priced from the default sweep",
			"NCCL_MNNVL_ENABLE=1 forces NCCL's multi-node NVLink check on communicators inside one node too (src/init.cc:1074, "+
				"1377 at NVIDIA/nccl v2.32.6-1 ad2d192c), here the tensor-parallel group of "+strconv.Itoa(lay.TP)+" ranks; "+
				"where the check passes the communicator keeps the NVLink transport, and the registry's sweeps, run at "+
				"the default 2, did not run that path, so such a communicator is priced from them, a transfer; a communicator "+
				"that spans nodes runs the check at the default too and is priced as measured")
	}
}
