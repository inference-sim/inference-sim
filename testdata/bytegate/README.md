# The byte gate

A fixed set of runs whose standard output must not change in a refactor (design SIM-4, X6,
X13). `internal/bytegate` builds `blis` from the checkout, runs each case in `cases.txt` at
GOMAXPROCS 1 and 4 against the catalog and registry embedded from `substrate/`, and compares standard output with `golden/<case>.json` byte for byte. The Result's
top-level `runtime` member, which holds the wall clock and the host, is the one part left out.

A case whose arguments begin with `!` is one the run must refuse. Its record is
`golden/<case>.refusal`, the text of the fatal message (the scenarios directory written
`<scenarios>`): the gate holds the reason an engine gives, so a refusal that changes its reason,
or turns into an answer, moves a golden like any other change.

The `sglang-*` cases cover the paths of an SGLang run the host reads: aggregated deployments
whose KV page, request bound and context length are stated or left to SGLang's default, a
multi-head-latent and a sparse-attention model, several instances behind the router, speculation,
a disaggregated pair, a host KV tier (HiCache's L2, run by the engine), and the refusals of a DeepSeek-V4 model and of a missing
`context_length`. They were recorded before the host stopped adopting SGLang runs through a
rewrite into a vLLM scenario (inference-sim#2587), so a later change to one of them is listed with its cause.

`scenarios/` holds fixed copies, at the engine release this build runs, so a scenario edited
elsewhere for its own reasons does not move the gate.

A change that moves a golden file is a behaviour change, not a refactor. Regenerate with

    go test ./internal/bytegate -update

and state the diff, the reason and the price-change report in the pull request. A commit message of
the change must carry a `Golden change:` line saying what moved and why; the `golden-change` workflow
(`scripts/golden-change-check.sh`) fails a pull request that moves a golden without one. The pull
request body is not read.
