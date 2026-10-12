#!/usr/bin/env bash
# The release set's loop, run by check with stubs where a GPU would be: the
# runner build uses (reviewed-tests-runner.sh), its per-file launch, the real
# merge, the report of what ran and what did not, a shard that fails and a shard
# that cannot start. Only reviewed_tests_shard is the stub's: each writes the
# report a shard of reviewed_tests_plugin.py writes, or none, as a container
# that never started writes none.
#
# usage: scripts/reviewed_tests_runner_unit.sh BASE_IMAGE_TAG
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
readonly PROJECT_DIR
(($# == 1)) || { echo "usage: scripts/reviewed_tests_runner_unit.sh BASE_IMAGE_TAG" >&2; exit 2; }
BASE_IMAGE_TAG="$1"
# shellcheck source=scripts/reviewed-tests-runner.sh
source "${PROJECT_DIR}/scripts/reviewed-tests-runner.sh"
die() { printf 'DIED: %s\n' "$*"; exit 1; }
reviewed_test_files=(tests/a/test_passes.py tests/b/test_fails.py tests/c/test_never_starts.py)
reviewed_test_support_files=()
work="$(mktemp -d "${TMPDIR:-/tmp}/reviewed-tests-runner-unit.XXXXXX")"
trap 'rm -rf -- "${work}"' EXIT

# The report a release shard writes for the one file it held.
report() {
  local file="$1" passed="$2" failed="$3"
  printf 'REVIEWED_TESTS_JSON {"set": "release", "reviewed_files": 1, "ran_files": ["%s"], "counts": {"passed": %d, "failed": %d, "error": 0, "skipped": 0, "xfailed": 0, "xpassed": 0}, "reasons": {"skipped": {}, "xfailed": {}}, "declared_modules": {}, "declared_tests": {}, "support": [], "support_imported": [], "unaccounted": [], "collected_files": 1, "collected_tests": %d, "collection_errors": {}, "forking": []}\n' \
    "${file}" "${passed}" "${failed}" "$((passed + failed))"
}
# Shard I/N holds the I-th sorted reviewed file, as the plugin selects it.
mapfile -t sorted < <(printf '%s\n' "${reviewed_test_files[@]}" | LC_ALL=C sort)
reviewed_tests_shard() {
  local index="${1%/*}" file
  file="${sorted[index - 1]}"
  case "${file}" in
    *test_passes.py) echo "3 passed"; report "${file}" 3 0 ;;
    *test_fails.py) echo "1 failed, 2 passed"; report "${file}" 2 1; return 1 ;;
    *test_never_starts.py) echo "docker: Error response from daemon: could not select device driver"; return 125 ;;
  esac
}

expect() {
  grep -qF -- "$2" <<<"$1" || { printf 'RUNNER UNIT FAILED: %s\nmissing: %s\noutput:\n%s\n' "$3" "$2" "$1"; exit 1; }
}

# One file that passes, one that fails, one whose container never starts: each
# runs, in order, none stops the next, the merge names the one that wrote no
# report with the file it held, still counts the two that did, and the set fails.
install -d "${work}/release"
set +e
out="$(run_reviewed_shards release 3 "${work}/release" "; the stub image" 2>&1)"
rc=$?
set -e
((rc != 0)) || { printf 'RUNNER UNIT FAILED: a set with a failed and an unstarted shard passed\n%s\n' "${out}"; exit 1; }
for shard in 1 2 3; do
  expect "${out}" "Reviewed tests, release set, file ${shard} of 3:" "every file is launched, one after another"
done
expect "${out}" "  docker: Error response from daemon: could not select device driver" "a shard's own output is shown"
expect "${out}" "REVIEWED_TESTS NOT RUN: shard 3 of 3 wrote 0 reports, not one, so it did not start or did not finish: tests/c/test_never_starts.py" \
  "the shard that never started is named with its file"
expect "${out}" "Reviewed tests: of the 3 reviewed test files, build ran in the image it made, on the GPU and with the network, 2: 5 tests passed" \
  "the shards that reported still count"
expect "${out}" "; 1 failed, errored or passed against a strict xfail" "the failed test is counted"
expect "${out}" "; 1 of its 3 shards wrote no report, so the 1 files they held ran nowhere this says" \
  "the summary says a shard wrote no report"
expect "${out}" "DIED: The reviewed tests failed (the release set); the stub image." "the set fails, naming itself"

# Every file passes: the set passes, and its summary is the merge's.
reviewed_test_files=(tests/a/test_passes.py)
mapfile -t sorted < <(printf '%s\n' "${reviewed_test_files[@]}")
install -d "${work}/passing"
run_reviewed_shards release 1 "${work}/passing" "" >"${work}/passing.out" 2>&1
expect "${reviewed_tests_summary}" \
  "Reviewed tests: of the 1 reviewed test files, build ran in the image it made, on the GPU and with the network, 1: 3 tests passed" \
  "a passing set's summary"
echo "REVIEWED_TESTS_RUNNER_UNIT_OK release loop: launch, merge, report, a failing and an unstarted shard"
