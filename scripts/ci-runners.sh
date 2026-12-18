#!/usr/bin/env bash
# ci-runners.sh — where ci.yml's jobs run: the runner labels the changes job exports.
#
# Usage: ci-runners.sh      (reads the environment below; prints `name=value` lines for $GITHUB_OUTPUT)
#
#   LARGE, ORACLE, SMALL  the repository variables CI_RUNS_ON_LARGE, CI_RUNS_ON_ORACLE and
#                         CI_RUNS_ON_SMALL (SMALL: a dispatch's runner_small input first)
#   EVENT                 github.event_name
#   FORK                  "true" when the run is a pull request from another repository
#   AUTHOR                the pull request author's login (github.event.pull_request.user.login)
#
# Prints large=, oracle=, small= (a scale set's label, or empty for hosted) and large-workers=
# (16 when the large jobs have a large pod, else empty), then one summary line on stderr.
#
# GitHub does not pass the repository's variables to a run for a pull request from a fork, as it
# does not pass the secrets: on such runs all three read as empty (the changes job of runs
# 47035361182 and 47130387387, fork pull requests, logged ubuntu-latest for every job, and of
# 46995026385, a branch of this repository, the scale sets). The Actions documentation states
# it only for secrets; the repository's variables settings page says "Variables are not passed
# to workflows that are triggered by a pull request from a fork" (quoted in GitHub community
# discussion 44322). So a fork's pull request
# whose author is on FORK_AUTHORS below gets the scale sets' labels from this file instead, the
# same ones the variables hold (k8s/ci, runnerScaleSetName); any other fork's pull request runs
# hosted. The defaults apply only when all three variables are empty and the run is a fork's
# pull request, so deleting a variable still sends this repository's own runs back to hosted
# (k8s/ci/README.md); to do the same for the forks, empty FORK_AUTHORS.
#
# The list is a default, not a security boundary: a pull request runs its own copy of this file
# and of ci.yml, so a fork can name any label it likes. What keeps an outside contributor's code
# off the cluster until someone has read it is the repository's setting that holds the workflow
# runs of outside contributors for a maintainer's approval (k8s/ci/README.md, Isolation).
set -euo pipefail

# The team members whose forks run on the scale sets. Each is an inference-sim organization member,
# but the list does not follow the organization: a new member is added here by hand.
FORK_AUTHORS="sriumcp susiejojo jgchn namasl kalantar vishakha-ramani atantawi mtoslalibu toslali-ibm"
# The labels CI_RUNS_ON_LARGE, CI_RUNS_ON_ORACLE and CI_RUNS_ON_SMALL hold (k8s/ci/values-*.yaml).
FORK_LARGE=blis-ci-large
FORK_ORACLE=blis-ci-oracle
FORK_SMALL=blis-ci-small

if [ "$#" -ne 0 ]; then echo "usage: ci-runners.sh (reads LARGE ORACLE SMALL EVENT FORK AUTHOR)" >&2; exit 2; fi
large="${LARGE:-}"; oracle="${ORACLE:-}"; small="${SMALL:-}"

if [ -z "$large$oracle$small" ] && [ "${EVENT:-}" = pull_request ] && [ "${FORK:-}" = true ]; then
  for a in $FORK_AUTHORS; do
    if [ "${AUTHOR:-}" = "$a" ]; then
      large=$FORK_LARGE; oracle=$FORK_ORACLE; small=$FORK_SMALL
      echo "a fork's pull request by $a, who is on the list in scripts/ci-runners.sh: the scale sets" >&2
      break
    fi
  done
fi

for v in "$large" "$oracle" "$small"; do
  [[ "$v" =~ ^[A-Za-z0-9._-]*$ ]] || { echo "a CI_RUNS_ON_* variable is not a runner label: $v" >&2; exit 1; }
done
echo "large=$large"
echo "oracle=$oracle"
echo "small=$small"
echo "large-workers=${large:+16}"
echo "large jobs: ${large:-ubuntu-latest}; oracle jobs: ${oracle:-ubuntu-latest}; other jobs: ${small:-ubuntu-latest}" >&2
