# RFC to Plan: Claude Prompt Template

Use this prompt after the team agrees on an RFC (tracking issue with holes/surfaces/contracts). Give it to Claude to turn the design into sub-issues.

---

## Prompt

```
Here is the agreed tracking issue: #<NUMBER> [paste link or content]

Read the tracking issue discussions and final decisions. Then:

1. SUB-ISSUES: Create sub-issues under the tracking issue:
   - Sub-issue 0: "Create feature branch + persist the design to specs/NNN-feature/"
     This is always the first PR. It creates the feature branch (feature/<name>),
     commits the design files, and pushes. No implementation code.
   - Sub-issues 1–N: one per hole, ordered by dependency arrows.
     PRs for these target the feature branch (not main).
     Each sub-issue body contains:
     - Which hole it fills
     - Surface to implement (plain English)
     - Contracts to satisfy
     - Allowed imports (whitelist)
     - Which sub-issues must land first (dependencies)

2. Report: number of holes, delivery order.

Each sub-issue must include the full hole content (surface, contracts,
evidence types, invariants, no-op default) so blis-pr-review can verify
delivery from the sub-issue body alone.

CROSS-CHECK before filing: For each hole, verify its surface actually
requires every import it declares. If a declared import isn't reachable
from the surface as written, fix the surface or the import before filing.
```

---

## Branch Strategy

- **PR0** creates `feature/<name>` branch off main. Commits design files. No PR to main — just the branch.
- **PR1+** are worktrees off the feature branch, with PRs targeting the feature branch.
- **Final PR** merges the feature branch → main (includes design files + all implementation).

## Output

After running this prompt, you will have:
- Sub-issues created under the tracking issue with delivery order
- Each sub-issue is a self-contained, plain-English work order
- Sub-issue 0 ready for PR0 (creates feature branch + persists design files)
