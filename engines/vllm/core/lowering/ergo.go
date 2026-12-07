// Original to blis-vllm.

package lowering

// ergoSharedOutRuns is whether Ergo's shared-expert down projection all-reduces its own output:
// RowParallelLinear(reduce_results=not tp_experts), and tp_experts is the routed experts'
// tensor-parallel width above one (vllm/models/ergo/nvidia/moe.py:170-171,222-229@3b3ffc97).
// Under expert parallelism FusedMoEParallelConfig sets the experts' tp_size to 1, so the shared
// expert reduces itself over the attention TP group; without it the experts are TP-sharded and the
// shared rows travel with the routes in one all-reduce (moe_route_rows, moe.py:268-275).
func ergoSharedOutRuns(l layout) bool { return l.TP > 1 && l.ExpertWidth > 1 }
