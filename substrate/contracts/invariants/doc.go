// Package invariants loads and validates the invariant registry: one record for each rule of
// the BLIS design version design.lock names, in the format of design §13.1. A record holds the
// rule's scope, checks and status; the rule's text is in the design (X31).
//
// The records live in this directory, one YAML file per family (x.yaml holds the X rules,
// sub.yaml the SUB rules, t.yaml the trigger outcomes, and so on), and are compiled into the package with
// the embed directive, so every repository reads the invariant registry of the substrate version it pins
// (design §13.2). Embedded returns that copy; Load reads a directory of the same layout.
//
// A record has these fields:
//
//	id         the identifier, such as SUB-6. Its prefix names the family file it is in.
//	scope      the repositories that run any of its checks, sorted. It must equal the set
//	           of the checks' repo fields.
//	checks     one entry per check and repository:
//	             repo       the repository that runs it;
//	             check      what it checks;
//	             runs       pull_request, nightly or release for an automated check, or
//	                        practice for a maintainer practice (design §4.2): a rule a
//	                        person with write access keeps for a repository as a whole, such
//	                        as its branch protection or who may cut a release. A practice
//	                        names the repository it concerns and states its checklist item
//	                        in check; no program runs or audits it;
//	             status     ci (it runs in CI today) or new (it does not yet). For a practice,
//	                        ci means the practice is in place, as the maintainers' checklist
//	                        last recorded it;
//	             test       the test, script or workflow job that runs it; required when
//	                        status is ci, except for a practice, which has none;
//	             known_bad  the input, in repo, that must make the check fail (X18);
//	                        optional until X18's target milestone; none for a practice.
//	review     null, or one entry per review question the rule's section asks, in its order;
//	           the question itself is the design's. A review question is guidance for the review
//	           agent (design §13.2); no check waits on it. Each entry holds applies_when, which names the repositories and the path globs whose change lists the
//	           question in a pull request's description, with optional exclude globs; or it is
//	           {manual: true}, which a reviewer adds by label.
//	guidance   optional: true when the rule has a part an agent follows on every change it
//	           writes or reviews (design §4.2), such as how a commit message names agent help.
//	           The generator lists the rule, linked to its section, in AGENTS.md. A rule is automated
//	           when a program decides it, a maintainer practice when a person with write access
//	           keeps it for a repository as a whole, and agent guidance when it shapes how a
//	           change is written or judged and a program cannot decide it; one rule can be
//	           more than one.
//	status     ci (every check is ci), partial (some are), new (none is), or review (the
//	           invariant has no mechanical check, only a review question).
//	target     {status, milestone}: the status the invariant must reach, and the milestone
//	           of the current release plan by which it must reach it. The milestone is null
//	           when the status already equals the target.
//	note       optional: what is missing. Required for a rule with no check, to say why.
//
// Dependency direction holds for all three kinds (design §4.2, X7). An automated check reads
// only its own repository and the repositories it depends on, never another repository's
// settings, branches, issues or workflows. A practice is kept in the repository it concerns.
//
// Path globs use forward slashes. A "*" matches any run of characters other than "/", a
// "**" path segment matches zero or more whole segments, and "?" matches one character
// other than "/".
package invariants
