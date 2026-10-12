#!/usr/bin/env bash
# The reviewed tests' runner, sourced by build-vllm.sh: how a set's shards are
# launched, merged and judged, apart from what each shard is. The caller defines
# reviewed_tests_shard I/N, which runs the I-th of N shares of the reviewed test
# files and writes their output; build-vllm.sh defines it as the container a
# set runs in, and scripts/reviewed_tests_runner_unit.sh, which check runs, as
# stubs where a GPU would be, so the release set's loop is run before a GPU run
# depends on it. The caller also gives die, PROJECT_DIR, BASE_IMAGE_TAG (the
# image the merge runs in) and the reviewed_test_files and
# reviewed_test_support_files arrays.

# run_reviewed_shards SET SHARDS LOG_DIR IMAGE_NOTE
# Runs every shard of SET, each output in LOG_DIR/shard-I.log: the collection
# one shard, the release set one reviewed file after another, each shown as it
# runs, and the offline set at once, reported in order once all have ended. A
# shard that fails or cannot start stops none after it. The merge then says what
# every shard did, and this dies, naming the set, unless every shard ran and
# passed. It sets reviewed_tests_summary either way, and a failure says it.
run_reviewed_shards() {
  local reviewed_set="$1" shards="$2" log_dir="$3" image_note="$4" shard failed=false
  local -a pids=() logs=()
  if [[ "${reviewed_set}" == collection ]]; then
    logs=("${log_dir}/shard-1.log")
    # A collection names each file's count; the merge below says what they add up to.
    reviewed_tests_shard 1/1 2>&1 | tee "${logs[0]}" |
      sed -e '/^REVIEWED_TESTS_JSON /d' -e '/^tests\/[^ ]*\.py: [0-9][0-9]*$/d' ||
      failed=true
  elif [[ "${reviewed_set}" == release ]]; then
    # One file at a time, each shown as it runs; a file that fails stops none
    # after it, and the merge below says what every one did.
    for ((shard = 1; shard <= shards; shard++)); do
      logs+=("${log_dir}/shard-${shard}.log")
      printf 'Reviewed tests, release set, file %d of %d:\n' "${shard}" "${shards}"
      reviewed_tests_shard "${shard}/${shards}" 2>&1 | tee "${logs[-1]}" |
        sed -e '/^REVIEWED_TESTS_JSON /d' -e 's/^/  /' || failed=true
    done
  else
    # The shards run at once, each its own pytest process in its own container,
    # and are reported in order once all have ended.
    for ((shard = 1; shard <= shards; shard++)); do
      logs+=("${log_dir}/shard-${shard}.log")
      reviewed_tests_shard "${shard}/${shards}" >"${logs[-1]}" 2>&1 &
      pids+=("$!")
    done
    for shard in "${!pids[@]}"; do
      wait "${pids[shard]}" || failed=true
      printf 'Reviewed tests, %s set, shard %d of %d:\n' \
        "${reviewed_set}" "$((shard + 1))" "${shards}"
      sed -e '/^REVIEWED_TESTS_JSON /d' -e 's/^/  /' "${logs[shard]}"
    done
  fi
  docker run --rm --network none --read-only --user "$(id -u):$(id -g)" \
    --volume "${log_dir}:/reviewed-tests:ro" \
    --volume "${PROJECT_DIR}/scripts/reviewed_tests_plugin.py:/test-runner-plugin/reviewed_tests_plugin.py:ro" \
    --env "REVIEWED_TEST_FILES=${reviewed_test_files[*]}" \
    --env "REVIEWED_TEST_SUPPORT_FILES=${reviewed_test_support_files[*]}" \
    --entrypoint python3 "${BASE_IMAGE_TAG}" \
    /test-runner-plugin/reviewed_tests_plugin.py merge "${reviewed_set}" \
    "${logs[@]/#"${log_dir}"//reviewed-tests}" \
    >"${log_dir}/merged.log" || failed=true
  sed '/^REVIEWED_TESTS_SUMMARY /d' "${log_dir}/merged.log"
  reviewed_tests_summary="$(sed -n 's/^REVIEWED_TESTS_SUMMARY //p' "${log_dir}/merged.log")"
  [[ "${failed}" == false ]] || \
    die "The reviewed tests failed (the ${reviewed_set} set)${image_note}." \
      "${reviewed_tests_summary:-The merge wrote no summary.}" \
      "Their output is above; the lines prefixed REVIEWED_TESTS say what ran and what did not." \
      "Next: fix what failed. A test that needs a GPU or the network this set does not give it says so with the gpu or network mark."
}
