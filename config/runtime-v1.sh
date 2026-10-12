#!/usr/bin/env bash
# Single source of truth for the only supported serving profile.

readonly PROFILE_VERSION="socket-isolated-nonroot-vision-k8v4-agent-v21"
readonly IMAGE_PROFILE_VERSION="socket-isolated-nonroot-vision-k8v4-agent-v29"
readonly CONTAINER_NAME="qwen38-agent-native"
readonly CONTAINER_LABEL="Qwen_best_model_ever"
readonly IMAGE_TAG="qwen38-vllm:qwen38-27b-nvfp4-k8v4-runtime-v29"
readonly EXPECTED_IMAGE_ID="sha256:792f473f34a38b5597a01467d71d9a903cbe99afbb3c1c9eac851f56bc9e53a0"
readonly IMAGE_BUILD_INPUTS_SHA256="3834ba24e10830d64741b23cea8069a077f012a36fec658bae89706615c07b1d"
readonly RELAY_IMAGE_TAG="qwen38-fixed-relay:1.0.0"
readonly EXPECTED_RELAY_IMAGE_ID="sha256:869cc8dc77736fe3f39dbfb07e1677df4a4b25928980f38efd22d1f0117c0b87"
readonly RELAY_SOURCE_SHA256="051dc82af7b9b12e229f9a127183d051ef47a6d44f03d99346762e84bd69c815"
readonly RELAY_SANDBOX="landlock-net-v4+seccomp-socket-v2"
readonly AGENT_SERVICE_PROFILE="qwen38-agent-service-v3"
readonly MODEL_BRIDGE_NAME="qwen38-model-bridge"
readonly MODEL_INGRESS_NAME="qwen38-model-ingress"
readonly AGENT_SERVICE_RUNTIME_ROOT="/home/user/Desktop/agent_service/.runtime"
readonly MODEL_SOCKET_DIR="/home/user/Desktop/agent_service/.runtime/model-socket"
readonly RELAY_MEMORY="32m"
readonly RELAY_PIDS_LIMIT="32"
readonly BASE_IMAGE_TAG="qwen38-vllm:main-9df9b0b"
readonly EXPECTED_BASE_IMAGE_ID="sha256:fa4a002a88b7043a1a89966dea8a500fe9696f84e75730d9da916f916048d401"
readonly IMAGE_ARCHIVE_NAME="qwen38-vllm-images-runtime-v29.tar"
readonly IMAGE_ARCHIVE_SHA256="78b561808d97670e52aa569810311b260fa04dcf11e015319b5a3ed79873fbcd"
readonly IMAGE_ARCHIVE_INPUTS_SHA256="7962e544a32aad81ee3a32e69e955b60ed4b0f41e81b30b309e3afc7ee206c1f"
# The runtime image and its archive are pinned by the steps that produce them,
# never by hand: ./scripts/build-vllm.sh build writes EXPECTED_IMAGE_ID and
# IMAGE_BUILD_INPUTS_SHA256, and ./scripts/save-images.sh writes
# IMAGE_ARCHIVE_SHA256 and IMAGE_ARCHIVE_INPUTS_SHA256. Each *_INPUTS_SHA256 is
# the digest of everything its step produced the artifact from: for the image,
# the base image, every build option and argument and every file of the build
# context; for the archive, the two images and the tags they are saved under.
# A step whose inputs have the recorded digest must reproduce the pinned
# identity and is refused otherwise; a step of other inputs writes both values.
# An empty digest records no inputs, so the next run of that step writes its
# pin. The image pin and the archive pin are committed together.
#
# IMAGE_TAG names the pinned image and nothing else: build-vllm.sh moves it only
# to a build it has just verified against EXPECTED_IMAGE_ID or written into it,
# and restore-images.sh only by loading the archive IMAGE_ARCHIVE_SHA256 pins.
# Every runtime image also carries an identity tag: the release its archive is
# named for (runtime-vN) and the image's own ID, so each tag names one image.
# The pinned image keeps a name when a re-pin moves IMAGE_TAG to another, and a
# build that does not reproduce the pin is named by its own identity instead of
# taking the pinned image's tag. Both tags are derived here, from what this
# lock already holds, and nowhere else.
readonly IMAGE_ARCHIVE_STEM="${IMAGE_ARCHIVE_NAME%.tar}"
readonly IMAGE_IDENTITY_TAG_PREFIX="${IMAGE_TAG%%:*}:${IMAGE_ARCHIVE_STEM#qwen38-vllm-images-}-"
readonly IMAGE_IDENTITY_TAG="${IMAGE_IDENTITY_TAG_PREFIX}${EXPECTED_IMAGE_ID#sha256:}"

readonly MODEL_DIR_NAME="Qwen3.8-27B-NVFP4-Corrected"
readonly MODEL_REPOSITORY="unsloth/Qwen3.8-27B-NVFP4"
readonly MODEL_REVISION="16b6615af3548b88e2d8e382457bc705b00479cf"
readonly OFFICIAL_MODEL_REPOSITORY="Qwen/Qwen3.8-27B"
readonly OFFICIAL_MODEL_REVISION="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
readonly MODEL_CORRECTION="restore-161-offset-rmsnorms-from-official-bf16-v1"
readonly MODEL_SHA256="5fd70b38b3708e47adc1e9e9ab90f5d688ec01177d0718fdd16678696fdb0988"
readonly MTP_SHA256="1d8268aa85ace093a561e3e7b63b9d390dac1cd55a90cd55b5ec509c3c9da9fe"
readonly MODEL_MANIFEST_NAME="model-corrected-16b6615a-norms-1d4bf0f2.sha256"
readonly MODEL_MANIFEST_SHA256="3a86177c30b97035d27ad0cf516fc4c2ddb83701c4de4fc6adcb23c7c2531bfc"
MODEL_FILES=(
  .gitattributes
  README.md
  chat_template.jinja
  config.json
  generation_config.json
  model.safetensors
  model.safetensors.index.json
  model_mtp.safetensors
  preprocessor_config.json
  tokenizer.json
  tokenizer_config.json
  video_preprocessor_config.json
  vocab.json
)
readonly -a MODEL_FILES

readonly VLLM_COMMIT="9df9b0b0a1816b6d0d0f6ecd0da563cc37fd72f5"
readonly TURBOQUANT_PATCH_DIFF_SHA256="a9721067f1a7ee9497a4bd51e47e3a474561189e881b4704bfc4beac8ea48380"
readonly TOOL_SCHEMA_PATCH_DIFF_SHA256="4f75c793a9c2cdcfb2fd0768ba49a4e34748d3a37d8392b07d3592ca50939c07"
readonly AGENT_DEFAULTS_PATCH_DIFF_SHA256="a87f99e29c13fce2db3d6f9af2e38468383ed1d406ab1eebcdeb39840f7a433b"
readonly PHASE_BUDGET_PATCH_DIFF_SHA256="f2d88c9ec42e62dcb079d77136d8cbb11443a12304d632924c2e0071098e2b00"
readonly IMPLICIT_TOOL_GRAMMAR_PATCH_DIFF_SHA256="d231c6e2e7040c4cd4b38432cb8c794805afddbf2c6e4f7ff6febb78e3fd9f48"
readonly ANTHROPIC_VALIDATION_PATCH_DIFF_SHA256="2950d1e6659bc961aeb55e8061fad84ee8f9b1295dfb6793f9efa365d28432e5"
readonly TOOL_TRUNCATION_PATCH_DIFF_SHA256="7ee55158f31b5243b14b9d25ac250511a2fec7f8fca2101d2990d105eaa6b5a0"
readonly VISION_RUNTIME_PATCH_DIFF_SHA256="03e091a252702011556eca614c0b41dee9b3643973431004415f3ee2ae987227"
readonly NUMERICAL_AUDITS_PATCH_DIFF_SHA256="dc0b947db3727b522427a204edd1a930d637476a0f66d7d30e2da65c144ac944"
readonly TURBOQUANT_GUARDS_PATCH_DIFF_SHA256="df0a32bb40ca8495cf636e1dcc8da97c82654b99f4f54969bae420d3dcf81e28"
readonly KV_OFFLOAD_PINNING_PATCH_DIFF_SHA256="56ecf2d6f79c20fa7d6f17527ae4f86149e9a1a73f84c00c7b938b257b5e9927"
readonly GENERATION_AGENT_ID_PATCH_DIFF_SHA256="692ca68034a9ab3b826310b4098127eb392ce87903d99df39e342aa8db4e3125"
readonly ATTENTION_PREFIX_HASH_PATCH_DIFF_SHA256="a6c38a841c05bcd4f5bfc573c99f1c4a849e7399af05b1e53096e15a43a97632"
readonly GROUPED_SPEC_GEOMETRY_PATCH_DIFF_SHA256="6bb249bc143a179ca317c72d2bf70ec118baa6f12dca19c0a59da2e3c935b814"
readonly AGENT_OFFLOAD_RETENTION_PATCH_DIFF_SHA256="1141e2ad5e72e11c608c2ea73228cbce3939844b0d32155f140ee246e033744d"
readonly AGENTLESS_ROUTES_PATCH_DIFF_SHA256="c485cf9d7d862c0f4214cd625d598fd8903c43c0e42947e9f847ce4052b156ff"
readonly KV_DECLARED_USERS_PATCH_DIFF_SHA256="9c981d09677970327e3051eff8678c375d677470a160387eb1f04ab6efe8ddc4"
readonly KV_PHYSICAL_BOUND_PATCH_DIFF_SHA256="a8386795dc7792ed06f63d92159c22323b986bb93e25a0798417243e00a643e5"
readonly EXACT_REASONING_USAGE_PATCH_DIFF_SHA256="34a3291cda667e89ffa97f399b821a06adf9a0b14c7429b121e2b01492b7a8e6"
readonly CANONICAL_FRAMING_PATCH_DIFF_SHA256="d438f9106c4a989d64837c21f5491d946065e6721570ad47664513347f150064"
readonly QWEN_OWNED_GRAMMAR_PATCH_DIFF_SHA256="d081081a31d3fdc74c52dcb03c37a7bfd0487a7b185535eb64934c6016eb3f69"
readonly QWEN_UNIQUE_PARAMETERS_PATCH_DIFF_SHA256="a85108911b0e12757c5f88e2b3a8d4356e9a37c17f866a54049ef6aa6da42074"
readonly GENERATION_ADMISSION_PATCH_DIFF_SHA256="c3d197cdbe166b8f4a24596775297c6755a51dd7dd9af6b511f6b03ba357ebe2"
readonly KV_SCOPE_SINGLE_FLIGHT_PATCH_DIFF_SHA256="b84b915c38e2c1d32b278bf88dcd5ac7228b9a680b746e2842783dbe1942540a"
readonly TEMPLATE_AUTHORED_CONTROL_TOKENS_PATCH_DIFF_SHA256="96dd50fe1c738b4211901f9dd041396b0afc69511ff9877bc1d0d1369d84d1df"
readonly NVFP4_NATIVE_KERNEL_PATCH_DIFF_SHA256="9d9ce188b6670d687a725c4cdca37478f9dc78ef9f19685ddbcf5e9edd53b8b7"
readonly QWEN_ARGUMENTS_READ_BY_GRAMMAR_PATCH_DIFF_SHA256="8e66284107f33305459b322d930d686a5ae859c9d3f033c79cc58a759028c7ca"
readonly STARTUP_PLAN_BOUND_PATCH_DIFF_SHA256="1d84af83471624421b048587487d40675e87a4ecdc14c24d084518a0d21a5ff0"
readonly TEMPLATE_REFUSAL_PARAMETER_PATCH_DIFF_SHA256="1f428332be39e4fb7f3c7f7eb5d6e3297f5dc70638fcd7f81d69b32f69d1fa26"
readonly QWEN_REPEATED_PARAMETER_REFUSAL_PATCH_DIFF_SHA256="c33acb95bc8e9954695a101afb44b944782b6d7461a1176ad7c9a1b1323fdd03"
readonly GENERATED_TOKENS_SURVIVE_PARSING_PATCH_DIFF_SHA256="3ba024b45d8f49106edb82da9cb9e4ea1c2c1abe55d0de4d6245947f1056a5f4"
readonly INCLUDE_REASONING_SHAPES_RESPONSE_PATCH_DIFF_SHA256="572f3538786b5e1c9df14988b5dac00411a507d4a2d8dc7d6fc4d12bbc97690d"
readonly UNSPECIFIED_TOOL_CHOICE_PATCH_DIFF_SHA256="ca12d7491b3635e6a970ff7f47c0624fc189e3f1bec97a08822f67227b4e1f20"
readonly CALL_ONLY_ANSWER_BLANK_LINE_PATCH_DIFF_SHA256="ee0a60323a8369fd240d876d8a9cdb3028123e5e944bdfa2a75d485284d7b2c8"
readonly RESPONSES_ONE_FUNCTION_LIST_PATCH_DIFF_SHA256="118a75e952188c4b659912e0a781486678c87a62caeb80438edb26de4b36096d"
readonly BATCH_PARSE_FROM_PROMPT_PATCH_DIFF_SHA256="dfb567c2dc26619754aa5d3e9475e1176ee6c1cf62956aea6d54d0c4a9d3e1b4"
readonly DERENDER_STOP_TOKEN_TEXT_PATCH_DIFF_SHA256="4d8f1ba48144cd820bfc8e1a1ec81cd410840f5e45efddfed38ce4f3245b09a2"
readonly OUTPUT_CONSTRAINT_BESIDE_TOOLS_PATCH_DIFF_SHA256="63c51d73a14b6e26114ce09f634833fa3a5f7663c6b5b4c746559ceb6d4ad3f2"
readonly BATCH_INVARIANT_NATIVE_FP4_PATCH_DIFF_SHA256="c79baaee0a51275f5f522d266fe6b315c200e6951920c2454d5c80cadbb92f44"
readonly RENDER_EVERY_IMAGE_PATCH_DIFF_SHA256="fffaffa0ad8a75f44fd701347c33325eab00e33e4e3aff1e4d004ad6305c20db"
readonly RENDERED_PROMPT_NOT_TRUNCATED_PATCH_DIFF_SHA256="da95a9111aa39163dc344439ab699478fa0149b844135d23fc918ff1be8817c7"
readonly KV_TRANSFER_PARAMS_DECLARED_PATCH_DIFF_SHA256="79fdec1387802c9fcd952c1b0094598f5d0853bc75401e5040701feab4ea4f14"
readonly RESPONSES_TOOLS_NEVER_GIVEN_PATCH_DIFF_SHA256="5c3106c820032060101e732329f2d234c9c3c84bcd5e21c4e05ebf55679aecd2"
readonly CHAT_STREAM_LOGPROBS_PATCH_DIFF_SHA256="082f2ffa9c5999287d3bac99831a6c8aa9083246d6396b7b521972b94cb2ef79"
readonly CHAT_MESSAGES_ONE_RULE_PATCH_DIFF_SHA256="5b8648ba48900da0cffc9b57c34cf723f9829d4ee79111fa5f1145528afa6f3a"
readonly RESPONSES_REFUSES_UNHONOURED_PATCH_DIFF_SHA256="eb7495a9eae9ad46cd5466d5f61354619012feba5b4bf79bcff6956b19af0cff"
readonly REVIEWED_TESTS_DECLARE_NEEDS_PATCH_DIFF_SHA256="c51c6ba3ef8114aba3e85c75a9a2e7b0ab531521307f6dc239c67d9c1f1f3c8c"
readonly PRIORITY_REFUSED_PATCH_DIFF_SHA256="96346e5bf71726008f4449389d91a18531fd57fe63f930b2400e059ab168571a"
readonly FORCED_CHOICE_THROUGH_REASONING_PATCH_DIFF_SHA256="a07e81d8e4b0a4d354f46886b09c1f4ab4d2e7309b9f1ae8864ef798bb29ff0e"
readonly QWEN_ONE_ENGINE_PATCH_DIFF_SHA256="13b974924d9dcbaa832986f9430948958d50e27f26665bae49b19d0d44b616d4"
readonly REVIEWED_TESTS_KV_DECLARATIONS_PATCH_DIFF_SHA256="c2a08534d934e8de184f2bd735e54405ced06f4537fc351d8d7fa4c12942fd64"
readonly GENERATION_TURN_PATCH_DIFF_SHA256="cf525e82a9f4cb724fcbf30cff9718ef51445ee434a2e52afc41928983196889"
readonly STRING_CONTENT_MEDIA_PATCH_DIFF_SHA256="80dd159fec8c7ee2967353186d0b4adf71bd95fbdcb10babd88fcaa83f9449f6"
readonly REFUSALS_NAME_CAUSE_PATCH_DIFF_SHA256="a8905940a03e9878c5556f58cf76fb082d072e3ea1f1a248576748ddf445ef47"
readonly HARMONY_REAL_READER_PATCH_DIFF_SHA256="52bddd35cbe0fbb2ecfc68eaca1e1c4aed67e11f94967ab747bd9bf6eb7f8ead"
readonly HARMONY_FLUSH_PATCH_DIFF_SHA256="0f276823f884db57842d8400d4b2e8df9cc693fe678e4f6e1294f139530a1a14"
readonly REQUEST_TEXT_AUTHORSHIP_PATCH_DIFF_SHA256="f7bc9b86bd686284aa0041f3f217b3dcd737d39fdf886d623622bcac3b5098e7"
readonly EVERY_RENDERER_TURN_PATCH_DIFF_SHA256="791c2cea7ff6d5398988c59fb8c1db5ab591f5ef2b98b42d6662601f57d19c0b"
readonly SOURCE_PATCH_MANIFEST_SHA256="b871577edc25be7cc00e26ff1437ba4b341c7f1dff85a38ded0c12fb9e8c3097"
# Cardinality of config/deployment-inputs.sha256. The hash manifest alone
# proves the listed bytes but cannot see a quietly grown or shrunk allowlist,
# so the reviewed file count is pinned as well. It is declared exactly once,
# here: this value used to live independently in the generator and in the
# runtime validator, and the two copies drifted the first time a build input
# was added — the validator then refused a correct manifest. Every consumer
# (build-vllm.sh, runtime-common.sh, generate-deployment-input-manifest.sh)
# reads this declaration.
readonly DEPLOYMENT_INPUT_FILE_COUNT="171"
readonly TURBOQUANT_PATCHED_FILE_SHA256="c3fef60cfa031a139bed6f413b2c40d0ea3bc6b48992455404a09459abbfa282"
readonly TURBOQUANT_STORE_PATCHED_FILE_SHA256="298645bff68c6adab58261862602b86e7e714c3552a9fd89102d9ccd2b83e9f7"
readonly TURBOQUANT_DECODE_PATCHED_FILE_SHA256="dab8b65ab7ddd6582de16e1fc7b1360ab0061b4a2a2b114f5d87ea0532fd726f"
readonly TOOL_SCHEMA_PATCHED_FILE_SHA256="6bc6415c2710ff3522afb6ac8ca88a5468a81841a7dfdafe98bd18f27a2c31af"
readonly MODEL_CONFIG_PATCHED_FILE_SHA256="08fc7b086c31e4f0118afc40abbda2407438a3da20cef3164649b0bc55a1c538"
readonly ANTHROPIC_PROTOCOL_PATCHED_FILE_SHA256="a6b36585ab26bf55c15205b03f6bad9da3534a9ddd5918ea358f2945ff303fdc"
readonly ANTHROPIC_SERVING_PATCHED_FILE_SHA256="e268ce5922cefa06377dc7b0abe70b96bd9c33f82c5f5c9a53ce91375ba5bbdf"
readonly CHAT_PROTOCOL_PATCHED_FILE_SHA256="e3fb80f2224e1c13a9cf5434bd501f8f66b542544e47b1d77a82405ae5836247"
readonly SAMPLING_PARAMS_PATCHED_FILE_SHA256="940b8315be0572b1ff85614220583d196f5ccbd057dfa66acbb29bd73ca04bcb"
readonly SCHED_UTILS_PATCHED_FILE_SHA256="bd79fd9adb8cff3a89559afa415ac7beca093ed523a0e86b73e72cd0628c4368"
readonly INPUT_PROCESSOR_PATCHED_FILE_SHA256="b37380c180e3f187ee8ab5b7795dd7cc04958f89869bfa8bbdfc57d97341d716"
readonly REQUEST_PATCHED_FILE_SHA256="3c84a41a030aa2d09d329ec63ee6c4527c80043b1f4abb8d85a8cf132cfeea21"
readonly QWEN3_PARSER_PATCHED_FILE_SHA256="a7884cb03c536102d8d233e95b062e6e153f689e507b2d24fbf91c5255b799ac"
readonly STRUCTURED_OUTPUT_PATCHED_FILE_SHA256="3ac80fb92f5ff57a44fcb800d96b46ad37987df55830568ea49ac303c4b472c8"
readonly ANTHROPIC_API_ROUTER_PATCHED_FILE_SHA256="8d7d742f6e7d9f2fa9bbe1e57d6adbd4f2753075a083c7a7f93d39fc5ab474b6"
readonly CHAT_SERVING_PATCHED_FILE_SHA256="7178cce12a1dae20641c0b94ec2110858c502ac3c584ab2c2059c42d729fc395"
readonly RESPONSES_CONTEXT_PATCHED_FILE_SHA256="451371f21b525f886a01a99641f6c962b1517a916ea6b988f0c98aff142e522b"
readonly RESPONSES_PROTOCOL_PATCHED_FILE_SHA256="5717b9b12990227472abc32dfcde585352f8702355f32b7eb401ba5cbe28c77c"
readonly RESPONSES_SERVING_PATCHED_FILE_SHA256="965e7935108797872aea575a47261026cc802240c9eb805e71d45e1f991f7d87"
readonly RESPONSES_STREAMING_PATCHED_FILE_SHA256="86a2600626f9100b6dcecca1876a5c4b9b9ac671297e025cd95e3bcb93fa7aba"
readonly RESPONSES_UTILS_PATCHED_FILE_SHA256="27228c0eb46d68278d35a8d5558e86935b47b04378d6d62df9cd6500b8c3fa0a"
readonly PARSER_ENGINE_PATCHED_FILE_SHA256="e4456bd2cbfcd29ef89115fd6d196a1b3f2041628b0a38683014c4e8edeab418"
readonly KV_OFFLOAD_WORKER_PATCHED_FILE_SHA256="0cd50f3deea7c8e91de072dde5d55f96edb6c0b35525c2d144ade7ae4e1b8a91"
readonly WORKSPACE_PATCHED_FILE_SHA256="8dc9c9066dc131800837f3ca640adb642b3734dc6cc95698958805e4e55426e2"
readonly GPU_MODEL_RUNNER_PATCHED_FILE_SHA256="acbe02a1a30ee0cf288e1809f483918c089bebcbfbd821ea2279dfa78991b35a"
readonly API_UTILS_PATCHED_FILE_SHA256="3e3a36b5884cdcd7949b87de4e1077f197b33c96ff96b4a227489bcfa4153b44"
readonly ENVS_PATCHED_FILE_SHA256="8deb7d4d06ed01a6088501286c282c12427c3d80f24a80aa19f390d7a6bbf422"
readonly CHAT_UTILS_PATCHED_FILE_SHA256="0a52bb17559d5491327b67cde19d30ecf70b9310cf8c3e8f3130b6dac364d15b"
readonly MEDIA_CONNECTOR_PATCHED_FILE_SHA256="3f95bb96764cc7214c3a11e7f15e48525c5f65a2ba12c1185baa0d9e5108fc6e"
readonly IMAGE_MEDIA_PATCHED_FILE_SHA256="2858f153037359fc0a089e2b4aa21bfe97f1c38860a2118f48b501c0259cd329"
readonly RENDER_PARAMS_PATCHED_FILE_SHA256="31572224d8ea355fb77d80e3725779436533108c78f779b94760c6e55e6f3bfd"
readonly QWEN3_VL_MODEL_PATCHED_FILE_SHA256="1ebac7f85d4e0aa1a4d0b5905f7b4ce090f33f4f9a6344818479e2be33192815"
readonly CACHE_CONFIG_PATCHED_FILE_SHA256="82ab839cacb2e30f62f485c9e3ea32440fbf27beef00d1c60220f9776eb1ef43"
readonly VLLM_CONFIG_PATCHED_FILE_SHA256="53392057d78f5fb9f5beec65f097a0a1151bf66a8de7802455dfe418da70fd07"
readonly ARG_UTILS_PATCHED_FILE_SHA256="88582e97c98ffcd16416e48eeea3db415cab1f33673c7ff8c1613fa83aad1eac"
readonly LLM_ENTRYPOINT_PATCHED_FILE_SHA256="79f9bb1212884746964a347f7e4b39087b5ac084b1d72821a12efd2fb85bcb03"
readonly KV_CACHE_UTILS_PATCHED_FILE_SHA256="b552f99b71992372066e5eec7e49afeaca12f2c4f1a3171be10bbafca55eded9"
readonly GPU_WORKER_PATCHED_FILE_SHA256="05102a0517c7474ced720a9ec3e697608c8f9cd7c65aa41581d01fec1bc1917c"
readonly STARTUP_PLAN_PATCHED_FILE_SHA256="72ead8346492acdcf1961352aea969cf96b97e615021dcfb198e9889b3084ef1"
readonly KV_OFFLOAD_CONFIG_PATCHED_FILE_SHA256="50daea7891442fa779743796c343fe0a09bdcd0266910bf83b35509e533c3b89"
readonly KV_OFFLOAD_BASE_PATCHED_FILE_SHA256="83a4596fc49aa5c23f8bb7cbb58f87df6e2746da26bbad123295236e036900a5"
readonly KV_OFFLOAD_CPU_SPEC_PATCHED_FILE_SHA256="87c0a6cc2560ab6e4203b17eacd87deb8c4dafe4185daf0fdd0770cfdb4bb25b"
readonly KV_OFFLOAD_CPU_MANAGER_PATCHED_FILE_SHA256="fba0d578c3322f39ec4d889d16dac1fdf6dbb7c705890050ff1fe63afde956cd"
readonly KV_TIERING_SPEC_PATCHED_FILE_SHA256="772f19230d5ebecae44ae06538589a51f0f204d320325b7745bfe43767199fe1"
readonly KV_TIERING_MANAGER_PATCHED_FILE_SHA256="b63a0d85d3cff32a27f82ebc9df6749cf2e64e6fe439dcae7adad00000817a13"
readonly OFFLOAD_CONNECTOR_CONFIG_PATCHED_FILE_SHA256="328033f5240090ed684eeb4a96e67658b6839be9ccb6886483569c7bc2702c21"
readonly OFFLOAD_CONNECTOR_SCHEDULER_PATCHED_FILE_SHA256="260d245424bc0399259a633f0f7ab2ed7275a33ef26d7835e7fcebbff5af0b55"
readonly GENERATE_API_ROUTER_PATCHED_FILE_SHA256="dffeda2c3ccc6cfe3d4945720a7378bab34e7c7c9959d020a9643675895a3ffd"
readonly CLI_ARGS_PATCHED_FILE_SHA256="2c74b481652e1b7154df7836a98eb3ef1377092dc8ac4ae02095160907b5e36e"
readonly COMPLETION_PROTOCOL_PATCHED_FILE_SHA256="a92405770e6d4f3b3732b0a42ebdc335441a448be9fc2ce4f92b02d16e6e0ca2"
readonly TITOTO_PROTOCOL_PATCHED_FILE_SHA256="29488a4819c8b9d6476d9b909341949a5fff434a5b485959b1338ec703cd1c23"
readonly TITOTO_SERVING_PATCHED_FILE_SHA256="8c1ebc921d377363cd26d2c9edf759e1192e4d4ad2f939e6bbd6daf1ec53f8ee"
readonly ABSTRACT_PARSER_PATCHED_FILE_SHA256="e8b8a55370160f447e674af1a04d19e3613df05def3e3cb420d5c40bef770b1a"
readonly PARSER_ADAPTERS_PATCHED_FILE_SHA256="dadb674c29b4bef109c3dfe53b82f6f6207d8c58b14798485b43bdc68f8c2352"
readonly ENGINE_PROTOCOL_PATCHED_FILE_SHA256="d5cfa07d9c7afaa4b1ed372384df1b862115b285eeb04826705a812317feaf53"
# Derived, not edited: scripts/derive-chat-template.py reconstructs these
# bytes from the model's own template through named stages, and
# ./scripts/build-vllm.sh check refuses if it cannot reproduce them.
readonly AGENT_CHAT_TEMPLATE_SHA256="3b5bcc18141cca486335c8f16c2cfa8f5bf4aa3529b6f6cfb3ed4d7513d5cd85"
# Derived, not edited: the wire type each member of ToolCallRefusedError in the
# reviewed tree declares, sorted (scripts/served_refusal_types.py) -- the
# refusals of a call the model wrote that an image built from the tree serves.
# ./scripts/build-vllm.sh refuses, in every mode, a tree whose members declare
# other types. The paired agent_service reads this pin from the commit that pins
# the image it runs against, and its build refuses a table of the refusals it
# redraws that is not exactly these.
readonly SERVED_TOOL_CALL_REFUSAL_TYPES="RepeatedToolParameterError ToolCallOutsideSchemaError ToolCallUncarriableValueError"
readonly PHASE_BUDGET_UNIT_SHA256="9833b3c96dc2e672bbbf733b5efe5be3b71d8cd56533f161bc834b9a50d26fb0"
readonly VISION_WORKSPACE_UNIT_SHA256="87be44201479cb37868a6b889a74fa46b38ad0efad2db3fce0de842a386eaf13"
readonly VISION_CONTRACT_UNIT_SHA256="c6053d63fbd62b84aa8698c61b7d3aeda0cea2596afe52fcf20b49319d4712ef"
readonly VISION_MLP_UNIT_SHA256="857ba547a099c6ba646210eb33dd7b159bf9a1972d1772ea396071c8d8e4f2e3"
readonly TURBOQUANT_K8V4_UNIT_SHA256="2121146ae781bb94bd4ae257fb6a26c40ef7f3b212e626845d0939756fe8a494"
readonly CHAT_TEMPLATE_RETENTION_UNIT_SHA256="30190265789d0daa7bb9e9dd00e8dc91eab94b3043c1413e6b88944ce0a0df36"
readonly QWEN38_CONTEXT_UNIT_SHA256="a5da40f00592eeb6ca83ad35607977b55369198e99b3eba58abc3950d76b8e6b"
readonly NVFP4_KERNEL_UNIT_SHA256="2fce56060c9589d46e50371c8de456a6b9a65b906d95d9e3e1079cc70f790302"
readonly REASONING_USAGE_UNIT_SHA256="9b58f5d192e3dd9d06c69e8ce9b47db13f04a033d5108b4e660d8acfe0d21ad3"
readonly QWEN_GRAMMAR_UNIT_SHA256="6471231998e95455f3a73b8e6c735eb556aea22e0baf41a56ea754cdfea1c077"
readonly TEMPLATE_AUTHORSHIP_UNIT_SHA256="78f17c3ee861f4cb6a3bb56304cee6a6b1dd98bc62dce2403d79162a3bf0b1cb"
readonly NATIVE_FP4_SELECTION_UNIT_SHA256="7caa8523dc6f485875678a87e23a7098ae04ee9515ebd04849a4697bc07e4c72"
readonly TURBOQUANT_UPSTREAM_FILE_SHA256="48994be137f3d25d4ee4f79ba2b89b0a6c3d988085079ffea1d241a34c2c755f"
readonly TOOL_SCHEMA_UPSTREAM_FILE_SHA256="015b989c567c6794e6dbbba72af88694470421adab13775c95b50efe9eedd2b7"
readonly MODEL_CONFIG_UPSTREAM_FILE_SHA256="17c687232886184f0390f38fc1c2c8ae078eaf24ebd1960a6b0c6a0669a35a98"
readonly ANTHROPIC_PROTOCOL_UPSTREAM_FILE_SHA256="a159978048c4cc8a409ca74b638618c5ccd2b1ffbc6a922702bc09b2918f9dc4"
readonly ANTHROPIC_SERVING_UPSTREAM_FILE_SHA256="cc99303714b88b7138ff5411cc367a66f98bf851c55f63bff226f562f5b528ef"
readonly CHAT_PROTOCOL_UPSTREAM_FILE_SHA256="cb756e3d18e9061a2b306f305e10bd71d43f01ad1b236d0e9cbbb8756cd504dc"
readonly SAMPLING_PARAMS_UPSTREAM_FILE_SHA256="a29d80a2dc533c9a560f96acc3538fffcd00bf0412a6a7aa105d46553afb8359"
readonly SCHED_UTILS_UPSTREAM_FILE_SHA256="85e82eae555a03497ad2ac1540ed562a6c36fc26185aa6233725c914816aa1b3"
readonly INPUT_PROCESSOR_UPSTREAM_FILE_SHA256="f9a7946a16acc2374ff2bdfc22f212cb43461d9ef4d99c5e19a536339f11212f"
readonly REQUEST_UPSTREAM_FILE_SHA256="0287844f70eeaeb077d714e833a4b449a15e045a6516f8530182e357a5bec82f"
readonly QWEN3_PARSER_UPSTREAM_FILE_SHA256="8a7ee658322de7b736ea5b0f802d70dd07a124b5878b4f8ad2f99eca8e1d35fb"
readonly STRUCTURED_OUTPUT_UPSTREAM_FILE_SHA256="355f6f1193c15d5d6901a0f567e2e16005e3681f04f70079c6ba11e020b4d33a"
readonly ANTHROPIC_API_ROUTER_UPSTREAM_FILE_SHA256="0e5f655dd0ff66cfb5c53e5413ca90713eb5d5b16547e8ef01891845fb047e37"
readonly CHAT_SERVING_UPSTREAM_FILE_SHA256="a42294241a5a2f0cfb115dfa09ded8cb08647f9c6ad98d22c71d3fac3bae3520"
readonly RESPONSES_CONTEXT_UPSTREAM_FILE_SHA256="04f25b6fb1180c9e4e24045d77f8eed880ea3e26b01f070951a1ae6112ba129b"
readonly RESPONSES_PROTOCOL_UPSTREAM_FILE_SHA256="0d7335e0ea5b361f26dba13223c277b2af3eed0c2a86333a657b4ec04e4fd343"
readonly RESPONSES_SERVING_UPSTREAM_FILE_SHA256="ac586de722ddada5032c760da0dfb8faae281fbec4e5d324204cafdad00b5e30"
readonly RESPONSES_STREAMING_UPSTREAM_FILE_SHA256="cf1d8f5e0619148374ce10be15b1a9f7640016d810f1fe766c2dd451a918aa1f"
readonly RESPONSES_UTILS_UPSTREAM_FILE_SHA256="577100edd0951f7f2936d2b37b7b4ec9a03d85088b35e49de6c0e9633a59adc2"
readonly PARSER_ENGINE_UPSTREAM_FILE_SHA256="3ac89a7f22f0e4f0d3f6f2365d79f64da9da217969793f6a33a6db9cf5ef60ff"
readonly KV_OFFLOAD_WORKER_UPSTREAM_FILE_SHA256="5105d0455682704e93c69e7f21554e0ec959225484af000184c1014456dd095a"
readonly WORKSPACE_UPSTREAM_FILE_SHA256="d0650393bc657064acc97fe2b227ebff8f85799a8f727a8c136098f1f79964df"
readonly GPU_MODEL_RUNNER_UPSTREAM_FILE_SHA256="7d5888ea176f34441553a4a0262f137433369e7b86076503ea54fbaee52d5554"
readonly API_UTILS_UPSTREAM_FILE_SHA256="14ca06f57d110b05f561812f84115bd7c380ad18e0fd0d0b2acaaab0e21fdd74"
readonly ENVS_UPSTREAM_FILE_SHA256="6bca0f24e5e9eec31b374c17cd9a7dac8cc548c95a9846826c08c62d4e04189f"
readonly CHAT_UTILS_UPSTREAM_FILE_SHA256="e77285d290ec7ad0fd8aaff8bcccfa9be3e77ff7fd355a1fb4b77bae0e8686e1"
readonly MEDIA_CONNECTOR_UPSTREAM_FILE_SHA256="b368a50c80d8fe01cf150cea02f39477d9c0ff76bfaea1a2b72883d8081a7326"
readonly IMAGE_MEDIA_UPSTREAM_FILE_SHA256="2605d8ca98c29fa9f2b208358f1049e2c60948b7494fcb08c4b334fe8acb1a38"
readonly RENDER_PARAMS_UPSTREAM_FILE_SHA256="b9667d21614cc474e881124b44762db6a1d43efe21b9ec0350fc5c80229bf67d"
readonly QWEN3_VL_MODEL_UPSTREAM_FILE_SHA256="b7ae6775e74cbcdb6e62d7fca9284e848f1f653caf53912f4dec64dc16ab96e3"
readonly CACHE_CONFIG_UPSTREAM_FILE_SHA256="8790351601be188ed1cc7ad9de2af1978b238269da4724873af1185c91165ef6"
readonly VLLM_CONFIG_UPSTREAM_FILE_SHA256="9048c652dd028757b972e36cfd46e1b3ce8db072fa1a5141c5899a0ed8bff0e1"
readonly ARG_UTILS_UPSTREAM_FILE_SHA256="75636c2a7903738f0e8954394fcedfced318d30a41598a8aca533be2ea2c38c4"
readonly LLM_ENTRYPOINT_UPSTREAM_FILE_SHA256="52de4ac99489e004ef6c61d0bedc84aa96020dd58b8bd1ae500814b548b2b83e"
readonly KV_CACHE_UTILS_UPSTREAM_FILE_SHA256="088f2201bee86fade694e78141b6e99a5cd0cdd23c5c7ab3526dd119f76e4aec"
readonly GPU_WORKER_UPSTREAM_FILE_SHA256="7ed4d59ee05cfefcdf16ffc901767e3c8a51d0fb0da4309cbd7b389bca96b7d2"
readonly STARTUP_PLAN_UPSTREAM_FILE_SHA256="84bcbb4f7a9fd7c8d10c9c895aadd9673d44c767b9132368d11eb5e017afe86b"
readonly KV_OFFLOAD_CONFIG_UPSTREAM_FILE_SHA256="92fbcc19d9e863c80676f03540c4a4b68b3943979b80123cc219ff114a92f955"
readonly KV_OFFLOAD_BASE_UPSTREAM_FILE_SHA256="8c999cc328d61e8cbaa0bc27b9f2488eb5323218807717ded69e9f6ecdfe7ef4"
readonly KV_OFFLOAD_CPU_SPEC_UPSTREAM_FILE_SHA256="f7e3fda4ea318c87aa740cf02b466db0798d3a9c2b5660e899ed095e087bd222"
readonly KV_OFFLOAD_CPU_MANAGER_UPSTREAM_FILE_SHA256="64b7ade9508fc4d1af5d7e67f030c05b3fe4b5dca0bcb6e91469ca0a127906c2"
readonly KV_TIERING_SPEC_UPSTREAM_FILE_SHA256="ff882d9e406e084d845cdc476771ace68a55843efe7735d74525cdf45b13cb77"
readonly KV_TIERING_MANAGER_UPSTREAM_FILE_SHA256="ebf34d67e83071b88be0e955c399f524c026965d8d41a0e3ffce68fd8ebee90c"
readonly OFFLOAD_CONNECTOR_CONFIG_UPSTREAM_FILE_SHA256="d400d0b0fadc06f2ad60a1356a6fee730a187dbcc4e48656da523de813419ec9"
readonly OFFLOAD_CONNECTOR_SCHEDULER_UPSTREAM_FILE_SHA256="616e7fd4cb0d09064cbc4d5735f607b37964c6be3b81e26de00d5913e0a9a3e3"
readonly GENERATE_API_ROUTER_UPSTREAM_FILE_SHA256="e428a6de4c01659de90e3cd88aed179595f4e48ffdf02ece0a6649750ebc71ab"
readonly CLI_ARGS_UPSTREAM_FILE_SHA256="5b6c1c61bc9d25c703086b92a3e0040d21cc054305d9a0fbe69767dfd26af646"
readonly COMPLETION_PROTOCOL_UPSTREAM_FILE_SHA256="fce5b234ae7f7d4cddea55357d18a3cb79e979f4d249a96968146bf9ef3e25c0"
readonly TITOTO_PROTOCOL_UPSTREAM_FILE_SHA256="89cc87f17da8223c0467361d89daa0eb74d2647a896af88682a061c4e0c39e0d"
readonly TITOTO_SERVING_UPSTREAM_FILE_SHA256="9e840e76e30863769ca653eabfa89c1e0e17c998751cd29da5313192404419ce"
readonly POLICY_PKG_INIT_UPSTREAM_FILE_SHA256="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
readonly POLICY_BASE_UPSTREAM_FILE_SHA256="a019b4b59ee4acacca12e6b4057ad27c80d99b2da7f7a72f1484e6a0b5bd2eda"
readonly POLICY_FACTORY_UPSTREAM_FILE_SHA256="3c8d4be50478408b434d65851bb5f67003dcab54748ae7f3eb8fc0439378e8c6"
readonly POLICY_LRU_UPSTREAM_FILE_SHA256="d9fa56860f8a9d34ba7c16b9061da9d74c6fdefa2e538778add4fb582e0febfe"
readonly POLICY_ARC_UPSTREAM_FILE_SHA256="ff12419f9cb4fb84c4029ff3346319d43d02365a8c74748c35fbbdb3066e91d6"
readonly ABSTRACT_PARSER_UPSTREAM_FILE_SHA256="e567186750002ed7d0f5c5efeaffc9b9cfbec18060bdc080420b24cade713e13"
readonly PARSER_ADAPTERS_UPSTREAM_FILE_SHA256="dc1c1317dbfb298e54b8d94ca0e66d2b0cb1e481c35cdcc60a815284bd8a6ef7"
readonly ENGINE_PROTOCOL_UPSTREAM_FILE_SHA256="1c11f63c48fb3a48fdcc60371cb8eff4f03ed28ea7fc226450379b20bf8aa319"
readonly TURBOQUANT_STORE_UPSTREAM_FILE_SHA256="6e6e2fe74a307d40f0be786ccbaea76d989e3c7b5985f3144a5218c61bf6d902"
readonly TURBOQUANT_DECODE_UPSTREAM_FILE_SHA256="8e52678136449e4bbca2195fbcbb87426c955a2b1b8422e7ab9511e45ee5f5c6"
readonly TURBOQUANT_GUARD_UNIT_SHA256="657189807e2966824c556a08eb78a9ed7891331f6de4f3b563cf6cfded15cf47"
readonly SOURCE_DATE_EPOCH="1786751423"
readonly RUNTIME_DOCKERFILE_SHA256="335091d0c1ebaadb8b9e53f84777f448544c15fc4e6bf749d0f4afb7a0b29c83"

# Functional host contract only. Exact host software versions, binary
# hashes, and GPU/driver identity are deliberately not pinned: they tie the
# deployment to one specific computer without making inference any more
# correct. The AppArmor profile every container is verified to run under is
# the property the profile actually depends on; what the Docker daemon must
# report about container isolation is the rule in scripts/host-isolation.sh,
# asserted against the live daemon. Whether a GPU's memory holds the declared
# KV pool is the engine's measurement, not a number here. Everything inside the
# pinned images remains exact.
readonly EXPECTED_CONTAINER_APPARMOR_PROFILE="docker-default"
# The one GPU compute capability this image is built and validated for. The
# pinned base image compiles vLLM's kernels with TORCH_CUDA_ARCH_LIST=12.0, and
# every GPU gate -- the NVFP4 kernel unit, the numerical audits and the probes --
# ran on 12.0. It names an instruction set, not a card: every 12.0 GPU passes.
# Whether a GPU can compute these weights natively is the engine's own refusal.
readonly VALIDATED_CUDA_CAPABILITY="12.0"

readonly LISTEN_HOST="127.0.0.1"
readonly LISTEN_PORT="8000"
readonly ENDPOINT="http://${LISTEN_HOST}:${LISTEN_PORT}"
readonly SERVED_MODEL="qwen3.8-27b-nvfp4-k8v4"
readonly MAX_MODEL_LEN="262144"
readonly CACHE_VOLUME="qwen38-vllm-cache-socket-isolated-nonroot-vision-agent-v21"
readonly TMP_TMPFS_OPTIONS="rw,nosuid,nodev,exec,size=2g,mode=1777"
readonly RUN_TMPFS_OPTIONS="rw,nosuid,nodev,noexec,size=64m,uid=2000,gid=0,mode=0700"
# The /dev/shm of every container that runs this image's engine: the server's,
# which start.sh creates and status.sh checks, and each reviewed-test container
# check and build start, so a test engine maps its offload region where the
# served one maps its own. The served engine's KV offload connector maps its
# host region there: one declared resident user context, ~6.6 GB, whose bytes
# vLLM derives from max_model_len and the KV cache spec (the
# --kv-transfer-config entry below). A test engine's region is sized by its own
# test. The size is declared, not derived: it holds the served region with
# about 2 GB to spare, and no measurement stands behind that margin.
readonly CONTAINER_SHM_SIZE_BYTES="8589934592"
readonly STARTUP_TIMEOUT_SECONDS="600"

readonly EXPECTED_RUNTIME_REPORT=$'python=3.12.3\nvllm=0.27.2rc1.dev106+g9df9b0b0a\ntorch=2.13.0+cu130\ntransformers=5.15.0\ntokenizers=0.22.2\nsafetensors=0.8.0\ncompressed-tensors=0.17.0\nflashinfer-python=0.6.16.post3\ntriton=3.7.1\nnumpy=2.3.5\nfastapi=0.136.3\nuvicorn=0.52.3\ntorch_cuda=13.0'

RUNTIME_ENV=(
  "HOME=/home/vllm"
  "VLLM_CACHE_ROOT=/home/vllm/.cache/vllm"
  "XDG_CACHE_HOME=/home/vllm/.cache/vllm/xdg-cache"
  "XDG_CONFIG_HOME=/home/vllm/.cache/vllm/xdg-config"
  "CUDA_CACHE_PATH=/home/vllm/.cache/vllm/cuda"
  "HF_HOME=/home/vllm/.cache/vllm/huggingface"
  "TRITON_HOME=/home/vllm/.cache/vllm/triton"
  "TRITON_CACHE_DIR=/home/vllm/.cache/vllm/triton/cache"
  "TORCHINDUCTOR_CACHE_DIR=/home/vllm/.cache/vllm/torchinductor"
  "FLASHINFER_WORKSPACE_BASE=/home/vllm/.cache/vllm/flashinfer"
  "PYTHONDONTWRITEBYTECODE=1"
  "HF_HUB_OFFLINE=1"
  "TRANSFORMERS_OFFLINE=1"
  # The startup log then records every workspace's size, and each release and
  # restore around the vision encoder with the driver's free memory: the record
  # the KV bound and the encoder's room are checked against. It changes no
  # allocation; it logs, querying the driver's free memory to do so.
  "VLLM_DEBUG_WORKSPACE=1"
  "VLLM_ENFORCE_STRICT_TOOL_CALLING=1"
  "GLOO_SOCKET_IFNAME=lo"
  "NCCL_SOCKET_IFNAME=lo"
)
readonly -a RUNTIME_ENV

VLLM_ARGS=(
  /model
  --served-model-name "${SERVED_MODEL}"
  --host "${LISTEN_HOST}"
  --port "${LISTEN_PORT}"
  --model-impl vllm
  --config-format hf
  --load-format safetensors
  --tokenizer /model
  --chat-template /opt/qwen38/chat_template.jinja
  --chat-template-content-format openai
  --generation-config /model
  --override-generation-config
  '{"temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0,"presence_penalty":0.0,"repetition_penalty":1.0}'
  --quantization compressed-tensors
  --dtype bfloat16
  --kv-cache-dtype turboquant_k8v4
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-seqs 1
  # Upstream's default prefill chunk for an API server on a GPU with less than
  # 70 GiB (EngineArgs.get_batch_defaults, beside "TODO(woosuk): Tune the
  # default values for other hardware"), declared so that it does not move with
  # the device; not measured on this card (README, Exact launch contract).
  --max-num-batched-tokens 2048
  # Both KV tiers are declared as counts of resident 262,144-token user
  # contexts; vLLM derives the bytes post-engine-init from the KV cache spec,
  # where page sizes and the hybrid group structure actually exist. The byte
  # constants this replaces (6,925,634,765 B VRAM / 7,747,584,000 B DDR5) were
  # hand-measured on this one GPU and silently wrong anywhere else; the same
  # two declarations here are correct unchanged on a B200 or a TP-8 DGX.
  # Supplying the old byte or eviction knobs is a startup failure, not a
  # fallback.
  --kv-cache-users 1
  # The declaration is authoritative over the pool size, exactly as the byte
  # flag it replaced was: profiling's conservative availability estimate
  # (utilization budget minus every observed resident) may prefer a smaller
  # pool but cannot shrink or veto it. What CAN refuse the declaration is the
  # bound the engine derives: the device memory free at startup profiling,
  # minus what serving holds beside its pool -- the residents profiling
  # measured, the workspaces among them, and the peak of the phases it runs
  # in the residency serving runs them in, each at its largest: the vision
  # encoder with the TurboQuant continuation workspace released, the text
  # step (attention executed at full context), its sampler and its prompt
  # log probabilities with it resident -- and the frontend reservations. The startup log states each term ("physical KV
  # bound") and, after warm-up, the pool admitted against it.
  # Utilization stays at the vLLM default; it governs the startup
  # free-memory requirement and the informational estimate, not the
  # declared pool.
  --cpu-offload-gb 0
  # Host-RAM KV offload. A foreground subagent's context competes for the
  # one-context GPU pool of the session that launched it, so at long main
  # contexts any subagent run evicts the main agent's blocks. On this hybrid
  # model that is disproportionately expensive: losing the few GDN state blocks
  # collapses the whole GPU prefix hit, forcing a full re-prefill rather than
  # just the evicted tail. Offloading keeps those blocks in DDR5 and restores
  # them by DMA instead.
  #
  # The copy is opaque bytes: the cache registers as int8 and whole pages move
  # by pointer, and K8V4 keeps its fp16 scale and min inline in each 388-byte
  # slot, so a token costs the same in DDR5 as in VRAM (24,832 B across the 16
  # full-attention layers). Nothing is dequantized.
  #
  # cpu_kv_cache_users:1 = one resident full-length context: every attention
  # chunk plus the trailing recurrent-state chunk a full-length re-entry
  # actually reads (~6.6 GB, inside the container's /dev/shm mmap
  # (CONTAINER_SHM_SIZE_BYTES, 8 GiB),
  # pre-faulted and page-locked — hard, unswappable host memory). Lookup
  # matches content and cache_salt only; agent IDs group what is retained.
  # Shared chunks carry each retaining context's references. Pressure releases
  # complete agent contexts while preserving the shared references and
  # complete working sets of surviving contexts.
  --kv-transfer-config
  '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_kv_cache_users":1}}'
  --enable-prefix-caching
  --enable-chunked-prefill
  --attention-config.flash_attn_version=2
  --kernel-config.enable_flashinfer_autotune=False
  --reasoning-parser qwen3
  --enable-auto-tool-choice
  --tool-call-parser qwen3_coder
  # Usage is served exactly or not at all: completion_tokens_details counts
  # the generated ids before the reasoning-end id (the reviewed
  # exact-reasoning-usage stage), and prompt_tokens_details reports the
  # prefix-cached prompt tokens the scheduler actually reused. Without this
  # flag vLLM omits the cached count and a client can only invent a zero.
  --enable-prompt-tokens-details
  --default-chat-template-kwargs
  '{"enable_thinking":true,"reasoning_effort":"xhigh","add_vision_id":false}'
  --limit-mm-per-prompt
  '{"image":{"count":15,"width":4096,"height":4096},"video":0}'
  --mm-processor-kwargs
  '{"size":{"longest_edge":16777216,"shortest_edge":65536}}'
  --mm-processor-device cpu
  --no-mm-device-do-normalize
  --mm-encoder-tp-mode weights
  --mm-processor-cache-gb 4
  --mm-processor-cache-type lru
  --mm-hasher-algorithm sha256
  --mm-tensor-ipc direct_rpc
  --no-skip-mm-profiling
)
readonly -a VLLM_ARGS

readonly ERROR_RESPONSE_UPSTREAM_FILE_SHA256="91e23742a98c6ab629ec1fb41d63e3537b4a618c2f1310a32ee79e384b31d047"

readonly ERROR_RESPONSE_PATCHED_FILE_SHA256="7fb8a62dbfe6176a820bc61f7b9ffb5c00df1dce0381fb87dc5347e1bd1e3fef"

readonly EXCEPTION_EXCEPTION_HANDLER_UPSTREAM_FILE_SHA256="20a933aab30e36fd72c03f07915625fceaf76651314a0686c6e23416c389b4f6"

readonly EXCEPTION_EXCEPTION_HANDLER_PATCHED_FILE_SHA256="644dbe4bca975923d66f5a929b10f61efb182667e33cd04f09ab496891af2764"

readonly HTTP_EXCEPTION_HANDLER_UPSTREAM_FILE_SHA256="a4642e0b141e078cf64a6e4192cb7c0f61cc9917bc561534a79da44dc087f78d"

readonly HTTP_EXCEPTION_HANDLER_PATCHED_FILE_SHA256="41021774f2fb3555129c74b8768ce200973f5fbcd0a5dbf8a017863657368868"

readonly VALIDATION_EXCEPTION_HANDLER_UPSTREAM_FILE_SHA256="015286b0a27faa08bea1cc3286afa66b922f24926356d316cb3cddb795c6704b"

readonly VALIDATION_EXCEPTION_HANDLER_PATCHED_FILE_SHA256="eabace8c08e9412607fcaaaed0180ceaa5e57c8c812121663b0c3becc1c37c2c"

readonly VLLM_ERROR_EXCEPTION_HANDLER_UPSTREAM_FILE_SHA256="049ed8a85212377dc8dadadeada6d7acc9078e40e9b574cd7a702341a45b691f"

readonly VLLM_ERROR_EXCEPTION_HANDLER_PATCHED_FILE_SHA256="973d2f726ce22110eece27e8dbf77b4fc0f0b64d229a5468e286dcd29fae4709"

readonly ANTHROPIC_INPUTS_PATCH_DIFF_SHA256="3252e25a6c2e9d8ee0eec4cb383fc292bff2afaac2e3becdc1006c68b3b02c3c"

readonly PARSER_EVENTS_UPSTREAM_FILE_SHA256="493543e5832b721c67640c09a6ad664823423a98afe0bb53ba78518608047f0a"

readonly PARSER_EVENTS_PATCHED_FILE_SHA256="d0ed492bbe28c19b6ec0446770a21754bfa844a70888ef5706587b0bbea51405"

readonly PARSER_ENGINE_CONFIG_UPSTREAM_FILE_SHA256="f7350e0ca9124001684f1f874ee72bf6a34932d3e4b84cc84567bbccf2f3e4b9"

readonly PARSER_ENGINE_CONFIG_PATCHED_FILE_SHA256="8bf66e2f858682d6b4f7d24f7c9d38a94eefec7c6c2e891e0e5026e8cc0a92a7"

readonly STREAMING_PARSER_ENGINE_UPSTREAM_FILE_SHA256="bd2060822cd587efaaf8a1e0c282dd95642ce97976098461617cdf3e8d9afc6d"

readonly STREAMING_PARSER_ENGINE_PATCHED_FILE_SHA256="fda540aea5362d0e90ff947ec9e1e1ee73590954ec3d062fd8040b0b4124c4e7"

readonly TOKEN_ID_SCANNER_UPSTREAM_FILE_SHA256="c9db6d6a29865d65ba1adc523015488aad4d7dbef46b7539041e9efbe81bd034"

readonly TOKEN_ID_SCANNER_PATCHED_FILE_SHA256="8e0f784b533cbc72801e4eef787cf96ec0e221e4c9d55098ee89b9bcb088059c"

readonly QWEN_LANGUAGE_PATCH_DIFF_SHA256="59b8cf13cbd9f3d036eb1f2fe5d4ce52dbdfdb41bee641b84c85de95525170ed"

readonly RESPONSES_STREAM_RULE_SHA256="78c5b4729ef2b67cf3674311da822b40f697af093cd3b92d3bbaa8a11ef9eace"
readonly TOOL_OUTPUT_PARSER_UNIT_SHA256="9e8c509fc09ef3eec6bf5e627cb78366e081e88bc35e7b3701d1d2b06e52edb4"

readonly PNG_SOURCE_PATCH_DIFF_SHA256="b1b684a96d7243ae647d4d8ce2fe69b7330b3ab243ea77903c4cfb346bc80549"

readonly KV_PHYSICAL_PATCH_DIFF_SHA256="3b589b4c876bb8bd4b530679072a7870b27046b8d4322e99f5d27330db881c47"

readonly TOOL_PARSER_ABSTRACT_UPSTREAM_FILE_SHA256="5826dee6676d2ffc88856ab498c6271296b17c6f743a96646a2fc49a9008d1d7"

readonly TOOL_PARSER_ABSTRACT_PATCHED_FILE_SHA256="f8bac92a9d48e192656f987940fed5a9562fa6ce9fa45c8241b8c643bbb6f1ef"

readonly TOOL_CALL_FILTER_UPSTREAM_FILE_SHA256="8439c3798fefaecd689f499b48ed4e151fff104b4c92c992ce4455ded25cb186"

readonly SINGLE_CALL_PATCH_DIFF_SHA256="e3859bebf3b97cc05446859f1cb13b1ba6c4048728394f876bd3a109fa9a80d9"

readonly RESPONSES_HISTORY_PATCH_DIFF_SHA256="d2c6343087fc287eb6afe315cdfb9caa2909de140c82b57ee9d0c3ed9473983c"

readonly RESPONSES_IDENTITY_PATCH_DIFF_SHA256="9a3f1fb54f3e22f3df621ab681e675f7a916849bdceb6e555242df29d6028095"


readonly BLOCK_POOL_PATCHED_FILE_SHA256="7370727256c2743a952053572503e6bd8f51c61edf8cddf030e34898c8d2903f"
readonly BLOCK_POOL_UPSTREAM_FILE_SHA256="ddee56dccb2208411b3a035918e917ce8f56a9858471e9ca12b420d5d79bc69c"




readonly SINGLE_TYPE_KV_CACHE_MANAGER_PATCHED_FILE_SHA256="c96644fbb3404fe67151abdb46dcbfbde6788f7d65eb29c1ab8060caa0c628df"
readonly SINGLE_TYPE_KV_CACHE_MANAGER_UPSTREAM_FILE_SHA256="dc6d2e64cc4cd8cbb3f4bd77d2d035038658d75b6e52f9ace0cf637a4897f71f"

readonly KV_OFFLOAD_CPU_COMMON_PATCHED_FILE_SHA256="9144fd869fa0c6df122081be01f2d81fa70f2e407f187564aad874e679b832c4"
readonly KV_OFFLOAD_CPU_COMMON_UPSTREAM_FILE_SHA256="0b7952a73376f04eb89a974e443d2dd5ce27b1a1001d8ebb628bce755c913f67"


readonly SHARED_PREFIX_CACHE_UNIT_SHA256="fef4871f6a970c1f89fab4aec98529977b546f15bba3d3340903df443cac1b63"

readonly ANTHROPIC_TERMINAL_PATCH_DIFF_SHA256="532d0087c42445ffa19f0d1ce190fd72b9eb238fda4100f17aa071af598dee6c"

readonly SAMPLING_RESOLUTION_PATCH_DIFF_SHA256="c651b66f9818aebb5250eea01fcaab3ba982e52e9d9313d0e4f967a20599d019"

readonly COMPLETION_SERVING_PATCHED_FILE_SHA256="62fbce0e3424e693ba8b9afbb54b204113ee4f467de7c52ff5d268a584a275b1"
readonly COMPLETION_SERVING_UPSTREAM_FILE_SHA256="c4348ccaf254e4a6b729f9c452aa02f899df64a1fb6d3ab7b7dde199f53dff40"
readonly INPUTS_ENGINE_PATCHED_FILE_SHA256="ac5e8a6be39a13456c265e0711e230ee509dbc6c72023d32452525997264e35d"
readonly INPUTS_ENGINE_UPSTREAM_FILE_SHA256="0b0df265976794d23d23abb02070c7bee15626fd837337ab4ebe61195f724428"
readonly INPUTS_LLM_PATCHED_FILE_SHA256="47a8234f5082eb7ee437e3959b8175070b41b7a9752507420cd1a2baafa4d1b7"
readonly INPUTS_LLM_UPSTREAM_FILE_SHA256="d7bf21f71d089709b5566c9232ce20bf3da7029228ca6256b5e1e61057fba5d2"
readonly CHAT_API_ROUTER_PATCHED_FILE_SHA256="9cb8a56328bcfea734cc252e1291b17aee6c42e7208c9c8f883ad5a434bace17"
readonly CHAT_API_ROUTER_UPSTREAM_FILE_SHA256="118e4e7dfd74d09a296fe4aa8ad094ea829cee5e107c7ac78fed92249db12d1a"
readonly CHAT_BATCH_SERVING_PATCHED_FILE_SHA256="eb15f77c25fc03d2e72a01f6742c78e768cd20d1d5cca0782f6f985cd8f92812"
readonly CHAT_BATCH_SERVING_UPSTREAM_FILE_SHA256="513d361daddf0db460fce2279674c61da07abfc98c03dc296bfe0381035aff09"
readonly COMPLETION_API_ROUTER_PATCHED_FILE_SHA256="95f7e88069d896bb2a616a50ca3c3c9d1fd1b2314b785b87696ad936fd205363"
readonly COMPLETION_API_ROUTER_UPSTREAM_FILE_SHA256="9347872bbdd3f2488b35a9db59bdb85e4dd990a6559a2615145e8a1e5dd3239a"
readonly TITOTO_API_ROUTER_PATCHED_FILE_SHA256="e5f8519bfe5fd44989a1228df00886aefc13dce36bf6b59a430f64fd92b5165a"
readonly TITOTO_API_ROUTER_UPSTREAM_FILE_SHA256="a0d5c3601e9cf6ef3df110aeebc18e55351d4447b67210356bc8035ecb89ab0c"
readonly RUN_BATCH_PATCHED_FILE_SHA256="b33bb5bb911b300914c10ac7068610330706a4c3371211ea7a165c219139f89e"
readonly RUN_BATCH_UPSTREAM_FILE_SHA256="b7585f8c8e1bfc872bf4ac3e9ae1960bb24076fb1a1433d4471039ede0cf917d"
readonly ENGINE_CLIENT_PROTOCOL_PATCHED_FILE_SHA256="2b0e0da7e5fdd88b7edc4c7a2c9b9648dfb5d41c152bcf0825073cb3bfe31fd9"
readonly ENGINE_CLIENT_PROTOCOL_UPSTREAM_FILE_SHA256="0ff96be1d77568bb3409702d1c460013170197bf1787c4bc5bcf0f07392290b3"

readonly RENDER_SERVING_PATCHED_FILE_SHA256="5e144dd7d773e3af7f462dfe58c780b65c45cb5bd759234bb76f7a8b0725b0df"
readonly RENDER_SERVING_UPSTREAM_FILE_SHA256="6326c83faf9a70c931b462b764121aadcf9eb47b61d9c409f5658cbdf84b9566"

readonly SAMPLING_BOUNDARY_PATCH_DIFF_SHA256="e5909686b9aa4e591a35e66bcd78fb0fbc7b0ea56bf2210779d934d86c7b28c8"

readonly ONLINE_DERENDERER_PATCHED_FILE_SHA256="92ccc04032f9bcda1296aacb30e5ea8923b5e80ac354e5fb278c8bfc7aad40ca"
readonly ONLINE_DERENDERER_UPSTREAM_FILE_SHA256="6de70ba61f1ecb5d0b36d8357fa141b882c527324100a89fc30e80e45b9620eb"

readonly GENERATE_RESULT_PATCH_DIFF_SHA256="bcb8e56c7f9f53563c16bc3adb8fc10796d0463ac5b85e52ecb367948efbb93e"

readonly GENERATE_RESULT_UNIT_SHA256="7dd31e72f4383ce86f8678f749bf9e3f1ec859ecd5fdd808558c0febff3037d3"

readonly DERENDER_SERVING_PATCHED_FILE_SHA256="a0e5d8bb78802f26e77849ef9622a4863d9596aa13bf6bd808c3399099431321"
readonly DERENDER_SERVING_UPSTREAM_FILE_SHA256="6b666c2f89d9e044bd8d9bf506524479687de0975c2691e87f72821f35a3a2d6"

readonly MM_PROCESSOR_INPUTS_PATCHED_FILE_SHA256="7a0720aee40ef4fa4f42a1a9fa580408eb6f8160d80f09b502baf8f333c337a0"
readonly MM_PROCESSOR_INPUTS_UPSTREAM_FILE_SHA256="99952b8128ec5d2962a2f98e72951062ee165f353e371bbac68e63e5583a0b7e"

readonly MM_PROCESSOR_PATCHED_FILE_SHA256="8e56025de03e6ff1c387588cda9a01bcdbb46bf36c36ab1cfc62e3b4dc223e2e"
readonly MM_PROCESSOR_UPSTREAM_FILE_SHA256="9f76ea12806f7e79c8015fdbd8a0f00f6a4e77c6922139bad9e449171133c7a1"

readonly BASE_RENDERER_PATCHED_FILE_SHA256="403ae0a46265fb1912788e647c5d313d56615502d90fa9c3f796aed87c588380"
readonly BASE_RENDERER_UPSTREAM_FILE_SHA256="a358921359b241df2e5c08b547897b874a0eb5c73bc9051293bab800511aeedb"

readonly RAW_IMAGE_TRANSPORT_PATCH_DIFF_SHA256="7ff7f7fdc9d72fec7948de4cd8968e157756345ab8487281a36689ed3aa82a63"

readonly RAW_MEDIA_UNIT_SHA256="d67bbb128a83d3d33a72f66d2087dac04f8278e26753a319da708033a4e27d6e"

readonly MM_SERDE_UPSTREAM_FILE_SHA256="31f30054faeeaf3ac4fa6c989df4eb7daaab55741dda33472e483ccc95929e02"

readonly DEEPSEEK_V32_PARSER_PATCHED_FILE_SHA256="1fe0aec597caf6c10ff9905a3b1918c2a8608b5b1df32127ff8038c10f5d9b1c"
readonly DEEPSEEK_V32_PARSER_UPSTREAM_FILE_SHA256="e5111aa22cc318028235812e950ed888150270d7d04014395e8f7c4b2d9f9ffb"

readonly DEEPSEEK_V4_PARSER_PATCHED_FILE_SHA256="a95f86eb4146d3096a73f1076260bbc58630a74c377b9da1d7e66d65e898465f"
readonly DEEPSEEK_V4_PARSER_UPSTREAM_FILE_SHA256="e03e05595209fe6a665839a3120e9c1153d9f9c54f6352976751926e3f6d8598"

readonly INKLING_PARSER_PATCHED_FILE_SHA256="cf2cf56da08af417457b76cf9a335b5724d2d75855906e957c83069171ff2354"
readonly INKLING_PARSER_UPSTREAM_FILE_SHA256="cb2f269ebd08698105ed895906b6d0d95e6539dea7959cbf138ff51cfd572ee7"

readonly KIMI_K2_PARSER_PATCHED_FILE_SHA256="45e79bcf8dfe770fd43a5943c0df1128b2254c3298777c25111e86812365fa0a"
readonly KIMI_K2_PARSER_UPSTREAM_FILE_SHA256="e85c1598225aba9dbe0c0caedab94ae80cd3db5d4d6ae302e6681b42c593bbcf"
readonly KIMI_K3_PARSER_PATCHED_FILE_SHA256="3568a92c47069aab37b11a11a4bd0fe1b38216cc667106f440a6b0742f7d9659"
readonly KIMI_K3_PARSER_UPSTREAM_FILE_SHA256="1ab73f26e66a11c97c898438555ef6571d39c0cd361f921bcc45c624b1dd6c98"

readonly XML_TEXT_FIDELITY_PATCH_DIFF_SHA256="fea2ea6b6837aa30c59a5758837eb039649af16bffd49ffcad603058d59742d3"

readonly GEMMA4_PARSER_PATCHED_FILE_SHA256="8c9988dc7fd71ffb19c90b435d8b0b1d80b24cb9a383562a6ce5184cae571928"
readonly GEMMA4_PARSER_UPSTREAM_FILE_SHA256="8aac67a8147779dc9526b895b57edb3a45d7384c86c57e1d8cc3f8b7b67bb149"

readonly GLM47_PARSER_PATCHED_FILE_SHA256="b0c121dddf46e6c74ee6cae1d47eccddbdd0e1622e2f41b985e4e06bd017ed73"
readonly GLM47_PARSER_UPSTREAM_FILE_SHA256="ce3629319e56e882d25cb75d62e3e7088a4eec1518885fc69fc696eafb4a97b2"

readonly MINIMAX_M2_PARSER_PATCHED_FILE_SHA256="38577327262d3df29c052240f7bbb1369b82a6d3697d85bd4e5c29d130662fa1"
readonly MINIMAX_M2_PARSER_UPSTREAM_FILE_SHA256="31c0816e323fd957ff0a2a28222dca411e6811f914e2743a279d05413f839086"

readonly MISTRAL_PARSER_PATCHED_FILE_SHA256="5beb61717a4afca899bffcf8da2bd58efb44ab80972bca37a49f2ccf6b41f456"
readonly MISTRAL_PARSER_UPSTREAM_FILE_SHA256="d361421339cfe4daa0c0e924bf255eabbb3bc34eb9a1be0aeb37f95e6c66295a"
readonly HARMONY_PARSER_PATCHED_FILE_SHA256="b392e93df2eb81dffb221152eb6360670171046a2310de4e2901a3953b6138eb"
readonly HARMONY_PARSER_UPSTREAM_FILE_SHA256="9dbaf2b2797e36864780267660c63a479a1d9953f58e24d7d66c9d3f47f39685"

readonly PHASE_AWARE_PARSER_TERMINALS_PATCH_DIFF_SHA256="8310845e39bed950883182690894f3ed94d0e55c8ef16d89c750d925fef65b21"

readonly ASYNC_LLM_PATCHED_FILE_SHA256="b1d06c39ee0cf2988496fac25ae87a079a9a2019fe9b9da8ef7a3a52bc9052a7"
readonly ASYNC_LLM_UPSTREAM_FILE_SHA256="bceed0b3f5f0c834fef79525f2462a092f082390f0070526280abc95945837dd"
readonly INPUT_STREAM_AGENT_IDENTITY_PATCH_DIFF_SHA256="caee1588ff260cb866404a91889b3962f8f94b468fa5f5eb81720f1e8c88d67a"

readonly V1_SCHEDULER_PATCHED_FILE_SHA256="92a95c3223987c7eacafecb30d4cceb32bfc8a754718a69f97bc094f6253abf9"
readonly V1_SCHEDULER_UPSTREAM_FILE_SHA256="4b79ab760c3864af6838d555c01335deea3aac97c9be2be415fa0e5dab32f07e"

readonly V1_DETOKENIZER_PATCHED_FILE_SHA256="49c4f4c012b9fc6b1a6363b56a7aa04b14a7791575db5ecac3d9fa669405c704"
readonly V1_DETOKENIZER_UPSTREAM_FILE_SHA256="213d71cf6eefcea061b28b656cf8a08af60c9f3513403e724b16876995f3de93"

readonly V1_OUTPUT_PROCESSOR_PATCHED_FILE_SHA256="1b980af57c2dfe27dcda769d30aac09e4f97daa1a31cb51032075eb7a2097736"
readonly V1_OUTPUT_PROCESSOR_UPSTREAM_FILE_SHA256="c310a768931ab46ec9ac14ccbb433f07253b65553b7c859d1ca10f453efcb37c"

readonly STRUCTURED_OUTPUT_BACKEND_TYPES_PATCHED_FILE_SHA256="5b8b80b82ba998b8e860866c2d499d1412eb480d82f5bcf4e99fe742ed1c52e4"
readonly STRUCTURED_OUTPUT_BACKEND_TYPES_UPSTREAM_FILE_SHA256="a52481f7de1661f508b07c2808368baf2e3fd456a77280c9931322d08f7e3b17"

readonly XGRAMMAR_BACKEND_PATCHED_FILE_SHA256="5f3263aefa001c4efb968cfb7accfb4d5dfaa584e3874d24af1e637f674019ff"
readonly XGRAMMAR_BACKEND_UPSTREAM_FILE_SHA256="a7a3db785318616c6a8397b9453cb35016e56737fb6444593a66a5f5aa0f76e8"

readonly STRUCTURAL_TAG_STOP_CHECKER_PATCHED_FILE_SHA256="066c27f3cb7e173d514fab55adde2d5d86120c9ed0402beb6cf089d27b86263a"

readonly TOOL_OUTPUT_COMPLETION_PATCH_DIFF_SHA256="d316e9c93efd68b1940d93e924bfff0bde744f884a0cd429510f52abe8c349e3"

readonly REASONING_CONFIG_PATCHED_FILE_SHA256="29a3bb76af99f67a7706f365fbcd3362205ef8af9db46b7f167374e68f8146ae"
readonly REASONING_CONFIG_UPSTREAM_FILE_SHA256="2c4f7bdee48a9fb3d93787c4c32361c2411417cce452cfde86808d8759977861"

readonly BASE_REASONING_PARSER_PATCHED_FILE_SHA256="f386d2591f01dca1970ff6ca3c6579a3376d47becd30d276d321695b9dbcdf69"
readonly BASE_REASONING_PARSER_UPSTREAM_FILE_SHA256="f1b0977ebbf92cc1fed3b6d6c8040bcd2d418fee1ef013df3d24d915068cb021"

readonly V1_THINKING_BUDGET_PATCHED_FILE_SHA256="2de2bd4623f27a3f610c9f84b37cab0a9fb17d4da7574748994d4e209d89cb07"
readonly V1_THINKING_BUDGET_UPSTREAM_FILE_SHA256="f73274268a72988a540e7e58ec5bdfb1515fcb689da4bf2e6b60017d8f28f99c"

readonly ONE_WAY_THINKING_BOUNDARY_PATCH_DIFF_SHA256="0d438c545d4d49f159dd76e6d709e43fad0434c4a8e46c1abd330d7ee87ff9d3"

readonly TOOL_PARSER_UTILS_PATCHED_FILE_SHA256="e2e93609470191c021cc9b67a781257b0bdb64954ca5a737faf972d27434f4a6"
readonly TOOL_PARSER_UTILS_UPSTREAM_FILE_SHA256="7d1dae2075f0ae425648b91f8c94358ea874db4972d5263f44ef8b268187fbe4"

readonly SCHEMA_FAITHFUL_XML_PATCH_DIFF_SHA256="165d05cf34e20f0d0be6b05b48ab2da44a35557da23d8195d22750c0c3e766a9"

readonly DETOKENIZER_UTILS_PATCHED_FILE_SHA256="7718979d813ed00d41116d92a5abf81524e393693a6b28fa1c2a6d8ff66c880d"
readonly DETOKENIZER_UTILS_UPSTREAM_FILE_SHA256="e17ef23dae7bbb1db5875024c249567b988d8611b560d095c3f786d1e697fe11"

readonly TOKEN_TEXT_PROVENANCE_PATCH_DIFF_SHA256="954b36cb444f7e644e29d13f7a9d3c000512a0d616bbf2b6cd3cb8f4e880dd44"

readonly EXCEPTION_REGISTRATION_PATCHED_FILE_SHA256="258381b32ca89f2df8b1eeda31f67d6a97bbf351e940f214b5251ab61acfc92c"
readonly EXCEPTION_REGISTRATION_UPSTREAM_FILE_SHA256="d7719b4b63416dcca30177db7890475e4d446a2188de7094847402bf970f7dbf"

readonly HF_RENDERER_PATCHED_FILE_SHA256="4e7ce583a22881c2e6d00ef272ccd59de3da2ac22aedfdd92561c1836fbb61d6"
readonly HF_RENDERER_UPSTREAM_FILE_SHA256="b0e83d95fc0aca6e248e28aa727d795bd74da681296634b15a0a0cf68a9feb48"
readonly ONLINE_RENDERER_PATCHED_FILE_SHA256="6778559a9c3c445cbd196c908f4adc193d64e4d595fbbf240328d15a97a6b9a3"
readonly ONLINE_RENDERER_UPSTREAM_FILE_SHA256="0135c6ba5dcd837f605ac111ccfb84e391096df9fdbc853b0580ff0a0de30d43"
readonly TEMPLATE_AUTHORSHIP_PATCHED_FILE_SHA256="168cfa06c3919c675fc8436f0b06a480e7ac6fa1028d6f7c8660f9c7c232801b"
readonly SCORING_IO_PROCESSOR_PATCHED_FILE_SHA256="aaa0d78c9432298095134f2fc5f07ca18f613b139912aef01a43ade162bdb5d4"
readonly SCORING_IO_PROCESSOR_UPSTREAM_FILE_SHA256="d10e7153cb345d8a34d8c4d6e1c53e7b6adcf29d494368f03e3a0f07ebe290f2"
readonly LINEAR_KERNELS_PATCHED_FILE_SHA256="3aa9c9f4c24e9c6130a851d3c87413dca0500b8107539feb262a6aa0b127122f"
readonly LINEAR_KERNELS_UPSTREAM_FILE_SHA256="813ef122fb5d50555eaa46eecd2a7a2b28b808b397e12cb81c3b36f9c91f02d5"
readonly TOKENIZE_PROTOCOL_PATCHED_FILE_SHA256="d171a47deef61621eb8dd815c90312346187f332ca4a0924c9ebb419e47e693c"
readonly TOKENIZE_PROTOCOL_UPSTREAM_FILE_SHA256="5cc5cb021b827ae34e5e3ce8fdd72ee0e07b6e6b95de74d3f075f3b3edb8ac21"

readonly ENGINE_CORE_REQUEST_PATCHED_FILE_SHA256="1f52819297cc78bbe01450af3a1069c86513066a54eb4ac2b530565a96b55c46"
readonly ENGINE_CORE_REQUEST_UPSTREAM_FILE_SHA256="ac6a8de4fb5ffbbb1e30fa414e6d29fa977e425face6faf92439b15e4e35ca76"

readonly GENERATE_BASE_SERVING_PATCHED_FILE_SHA256="45a5c4e3d081b82b32e660cc4f62d7cc083dbda966ca40169827207d2d61af07"
readonly GENERATE_BASE_SERVING_UPSTREAM_FILE_SHA256="09b0237bd37c7dd719ed04e5b447efbb54941e0c19825e62138c8f6db4d3064e"

readonly GENERATE_INVOCATION_TYPES_PATCHED_FILE_SHA256="d40aa14aad43cbb67b51568c56d5de76e43a3f9d8dc12a813b85d0e079323298"
readonly GENERATE_INVOCATION_TYPES_UPSTREAM_FILE_SHA256="5689c967b4d707666e8c609152900cbd2caab01f5e50f71b91db38c227895eb3"

readonly NEMOTRON_V3_PARSER_PATCHED_FILE_SHA256="544d2dcece372db535614d77ca6e4e276b8d1814df7ac47461192cd5737a0518"
readonly NEMOTRON_V3_PARSER_UPSTREAM_FILE_SHA256="9d77b45debb4fb820cc448dfbeeccb53b384f8124b0ef6627ddba9777dcfa6df"

readonly KV_CONNECTOR_FACTORY_PATCHED_FILE_SHA256="81a1025b6c3a89b301d102549e0576fc4d1639e3efe1a1f8c3ecffc8fde356bf"
readonly KV_CONNECTOR_FACTORY_UPSTREAM_FILE_SHA256="00dfbc3e6c9472bbeab63ba3a9d93d5b1d49e66a306a189d3d0996a935b6532a"

readonly KV_CONNECTOR_BASE_PATCHED_FILE_SHA256="69ba8adf653f385f5ca99e3e0c0e15147008de513f97bd09cf3ab19573b2b848"
readonly KV_CONNECTOR_BASE_UPSTREAM_FILE_SHA256="c4dcdf1a86896ef10e668b3656bfe1537679f91ac7083e4122a7204a4abef3ab"

readonly MULTI_CONNECTOR_PATCHED_FILE_SHA256="9a80cfe1695bce87a1b6402011ea41530ac680e350c8c97c6001bd862f4651ac"
readonly MULTI_CONNECTOR_UPSTREAM_FILE_SHA256="179853b7956bd6104307612c54b5685ccfe4217d6a4dc40df084b2b15b1db0ed"

readonly OFFLOAD_CONNECTOR_PATCHED_FILE_SHA256="795109a6d06903c2143557badfddc6033b2e5d75fdc703905394c7582510a011"
readonly OFFLOAD_CONNECTOR_UPSTREAM_FILE_SHA256="b5ddf7c1c8c50f6183dcdc4247759865b88e2b1b415e605c7993f615534912e0"

readonly NIXL_CONNECTOR_PATCHED_FILE_SHA256="caffbb4f2bc56c204ebb155d5ea3a9030493e55b1439e27d1b6c412b1ab1a0fd"
readonly NIXL_CONNECTOR_UPSTREAM_FILE_SHA256="b4d632ade1e3c6f49a09dce3d9877e5e71e4fb30ce751bd930f7fee2147f58fd"

readonly MOONCAKE_CONNECTOR_PATCHED_FILE_SHA256="cfac9925e34daa62563f92c6c1fd68f7f7e4a41ad24b9b29472e2a85672616af"
readonly MOONCAKE_CONNECTOR_UPSTREAM_FILE_SHA256="ebc0299dd6630032ed4b6897bf1bb2166b04a1379811527f0c74567092beb59a"

readonly MORIIO_CONNECTOR_PATCHED_FILE_SHA256="8880074caae263d55955c8eed75a8e2aa0db1e1faf251e360c5936fb59414ef3"
readonly MORIIO_CONNECTOR_UPSTREAM_FILE_SHA256="e58925a9d70647b73cc8f58a5c5f8f93957b61205d0429d1315d971915796a00"

readonly LMCACHE_CONNECTOR_PATCHED_FILE_SHA256="c1c6f1d757b67bd76c14b41886f94bdc2e24036fdf9d80e75dc2cbf236f64583"
readonly LMCACHE_CONNECTOR_UPSTREAM_FILE_SHA256="ae9fa2de201a5df9329e2cf8900ebf3e4bee1f4ba8d6658b69c785bae86b339d"

readonly LMCACHE_MP_CONNECTOR_PATCHED_FILE_SHA256="3370a40b0ed33f00870e27d75e07423d25148e29d8d4a089511d1f37693645bd"
readonly LMCACHE_MP_CONNECTOR_UPSTREAM_FILE_SHA256="d67e83ae883092daab29a3b0ddf10c5a17caa7a8c11854b3fd8043fcf24c32a9"

readonly HIDDEN_STATES_CONNECTOR_PATCHED_FILE_SHA256="d28da3cdafd53a29686d4b63a2b151d17ccde609ce7c58965127f7ac21ff83ca"
readonly HIDDEN_STATES_CONNECTOR_UPSTREAM_FILE_SHA256="f7addcd445c0e55581d475beba99351f67d1539608ff73d1d5b158db84f160a7"

readonly KV_TIERING_BASE_PATCHED_FILE_SHA256="d598f2ed12385ca8cfaeabdce4a304bcbbc88d1f8b8468c73f6397260de7f0f5"
readonly KV_TIERING_BASE_UPSTREAM_FILE_SHA256="ea750d8c17056f3423c05cf8eaf0b07e9d467007454d7b2083abc133ca3af0ec"

readonly KV_TIERING_P2P_MANAGER_PATCHED_FILE_SHA256="93cec15e9329c2a77419008f7f0209ad24fbfb07d1685128f0782f79edf20afb"
readonly KV_TIERING_P2P_MANAGER_UPSTREAM_FILE_SHA256="1fae3dc09c9ec4af1451cc8252ae180480cf87563ddfdd247dcd2937d1992148"

readonly BASIC_REASONING_PARSERS_PATCHED_FILE_SHA256="daf62cc0685705b5cac7c4c6e2c6d9a0182960b5d8ebafc2ca3c45f39653c598"
readonly BASIC_REASONING_PARSERS_UPSTREAM_FILE_SHA256="2270653840ec1c7a82a60989938ea46c36ecb9d476d20e781a9212dd9cae2cc6"

readonly MINIMAX_M3_REASONING_PARSER_PATCHED_FILE_SHA256="d91a8f1c7c34bc4d32d374e68038c719e61a1cac456c0538025bcbba0daf3cab"
readonly MINIMAX_M3_REASONING_PARSER_UPSTREAM_FILE_SHA256="62b35a09e322787a5c9831bd8c12512e8594d8df16f92ccb80da40d63cde4769"

readonly POOLSIDE_V1_TOOL_PARSER_PATCHED_FILE_SHA256="5c99ae314256ef4e5ca076a96c9863413dc57bf074f3ac070b527be2d3fe0d8c"
readonly POOLSIDE_V1_TOOL_PARSER_UPSTREAM_FILE_SHA256="4a690d9c0b3398fff5ba4fdc778eac29c1eb6a3ddf1311b16c3a164f7c56772e"

readonly PARSER_MANAGER_PATCHED_FILE_SHA256="c3174da47cf85db7fb8a2db4e70014814697f724feb0a86fe3b7b244be7b2789"
readonly PARSER_MANAGER_UPSTREAM_FILE_SHA256="3269f2fcd71bfe90c76d1056701befa7eb5e753c599e6ce1b605d24b969ee100"

readonly QWEN3_ENGINE_TOOL_PARSER_PATCHED_FILE_SHA256="665c41e9b430c3194f8268926316f4924293752bdbd94e3b598193fde52457f7"
readonly QWEN3_ENGINE_TOOL_PARSER_UPSTREAM_FILE_SHA256="3cf83a2a9408d72c79082825464b2c4dea1147ff390289dfb8936c5501114be9"

readonly ENGINE_CORE_PATCHED_FILE_SHA256="53d7905d7a1a5f47b13c9a524251f14bdbb1a9285310527b77db2f4abb46b625"
readonly ENGINE_CORE_UPSTREAM_FILE_SHA256="32498774cc1b4c31e902cd002f8d01a38123a6f2ca1800b4337a7376b9edf0bf"

readonly POOLING_BASE_PROTOCOL_PATCHED_FILE_SHA256="59c55f568cb5b333272ca122f302f667bf971613d1628602373b50e12898844b"
readonly POOLING_BASE_PROTOCOL_UPSTREAM_FILE_SHA256="f42dc70590a379e1109dd47666586aa82df915e1401c4d4cb16f8cb0202b9275"

readonly MISTRAL_TOOL_PARSER_PATCHED_FILE_SHA256="cbf301445f81aaf820d2efe65133d3439a389a001b14564269e442599f05fef5"
readonly MISTRAL_TOOL_PARSER_UPSTREAM_FILE_SHA256="d5e859a54ad44b3e2d2e12ba318cb9ab29203b20206a2b1dca8cb6cc7fce1a04"
readonly KIMI_K2_TOOL_PARSER_PATCHED_FILE_SHA256="178c3aed95e4c8bacf24a2b6dd517d445735c540b455d6c479c5058ed0ab80c9"
readonly KIMI_K2_TOOL_PARSER_UPSTREAM_FILE_SHA256="a01feaa4519b31af087ab4cb32f032778c3e2c16eb3cf3165580520d3fec9f7b"

readonly SEED_OSS_PARSER_PATCHED_FILE_SHA256="9e50fd8b12f8bac832bbe79eaccd19ed9b667cc23b1b53cd08434c4e8c0b627b"
readonly SEED_OSS_PARSER_UPSTREAM_FILE_SHA256="db0206257e19ce94859a458c1e95fe2e31e233a68d631d5ae4dff064aa9c960c"

readonly SEED_OSS_ENGINE_TOOL_PARSER_PATCHED_FILE_SHA256="6528c2738bc250cdb0f19d88f451e7eae8978e4281a458d7e940b41ea145b648"
readonly SEED_OSS_ENGINE_TOOL_PARSER_UPSTREAM_FILE_SHA256="79a3fe7f00090de0c861a8db795616dcdf0a42f214f449eb418d7afb811bb24a"

readonly CPU_TRITON_UTILS_PATCHED_FILE_SHA256="02f2fd58becfe31a40efa1bd116820e78a242d4db23c36a80a2c28becd3b0ff1"
readonly CPU_TRITON_UTILS_UPSTREAM_FILE_SHA256="5d6240779b43c5c4c996fee02c2eacd2f658f4088d435d9587e5c6f3bdb73533"

readonly CPU_MODEL_RUNNER_PATCHED_FILE_SHA256="cdbf1e49056c3e929f8421978ab4251d1a465cd3c2f1b82b20bf83dd377ef07c"
readonly CPU_MODEL_RUNNER_UPSTREAM_FILE_SHA256="3e3aa138b484e94fb4424f1b4a0104e613304fadcf7e130285a4ca44a9273a99"

readonly P2P_ZMQ_TRANSPORT_PATCHED_FILE_SHA256="abc4c162720cd762e7e6cd205807753cce315ca79990685531fedbf2c66e2b39"
readonly P2P_ZMQ_TRANSPORT_UPSTREAM_FILE_SHA256="55be43570ef68c69db506a996d68869f8d76006cc85c55115b1f85d7a9431eff"

readonly MODEL_REGISTRY_PATCHED_FILE_SHA256="63a8e648cf1c2696abcf148cbb47ed46fe83899f31c8ee44ed8ae2eecfbd2ac9"
readonly MODEL_REGISTRY_UPSTREAM_FILE_SHA256="1b47a85b3c9a415fcec99e2eca6347a361c21fa896b75075ce649f642069a18e"

readonly LONGCAT_FLASH_NGRAM_MODEL_PATCHED_FILE_SHA256="841207d4f7ab69682913bd6d0a6f4ef5b2017a2d6f0702e5b1a197a95b7046af"
readonly LONGCAT_FLASH_NGRAM_MODEL_UPSTREAM_FILE_SHA256="9aaadadc56c195569e4769bccf4ae998fcabc9e8d85077ece41f43414b28eb5a"

readonly PLATFORM_INTERFACE_PATCHED_FILE_SHA256="79d62b073ff1c2b0e953738967db71a00090d6e70a4ecc68cc34f21c658486f3"
readonly PLATFORM_INTERFACE_UPSTREAM_FILE_SHA256="ace47344b0d65e4351fa57285c6df74f3f30ca66b6ddbe24cdc2d6a4a7ee8768"

readonly COHERE_RENDERER_PATCHED_FILE_SHA256="6cd0f5e61c3d93189ee9398d00e5bce7b459c0ee84481b8208c0866e9ce37545"
readonly COHERE_RENDERER_UPSTREAM_FILE_SHA256="5165892ab729cbfe628539b59927a625205fee0b30007f9cb55ebf4216c206f4"

readonly INKLING_RENDERER_PATCHED_FILE_SHA256="8541be350ed40a23735f1c23bb545343b3a42138f74278bc5acba52ac20c6198"
readonly INKLING_RENDERER_UPSTREAM_FILE_SHA256="f213d6959a3dd8125ab2ec5be18a82b7c196d714fde79c45a3e36acfee080ae5"

readonly MISTRAL_RENDERER_PATCHED_FILE_SHA256="bd4c969efcc07e1bb8ccd5b4a2cfa556aa7516caf50bc261fd9fe52c7c1f9269"
readonly MISTRAL_RENDERER_UPSTREAM_FILE_SHA256="586b99a78050d99172b742fa81be535eea91b82967f2837f8c43a8ed6f5434d8"

readonly MINICPMV_PROCESSOR_PATCHED_FILE_SHA256="f524503ab219e764623f989ba5d7536b81b1f275a2052d694ef5c7492654865e"
readonly MINICPMV_PROCESSOR_UPSTREAM_FILE_SHA256="912ad8546d151cf0df7b52c30f0a62acecd299b563200e14ab28c01c9913f94e"

readonly NANO_NEMOTRON_VL_PROCESSOR_PATCHED_FILE_SHA256="6492999a6e1aebd701fb588ca88cafa9c96605bfc0136704237dbd1ee5108628"
readonly NANO_NEMOTRON_VL_PROCESSOR_UPSTREAM_FILE_SHA256="5c51d498a15a785cf63f6dfceca0ad3cff29d4b6bc8cd16343ecb678f2c125ee"

readonly DEEPSEEK_V32_RENDERER_PATCHED_FILE_SHA256="a79858576ec770545766fc19d69943b4fb3c0f5c7b69194ed2d9d0a6edee9ca6"
readonly DEEPSEEK_V32_RENDERER_UPSTREAM_FILE_SHA256="538f6b2b2db0e0e013318e7ebca7b46c084b865cc7658c76fd499f9bf5ecd85c"

readonly DEEPSEEK_V4_RENDERER_PATCHED_FILE_SHA256="a85e92679136a2a47171218d5ef864f94e7e01158a4a6c30e5af761eb1a1d4b4"
readonly DEEPSEEK_V4_RENDERER_UPSTREAM_FILE_SHA256="b989ea4b4240df0f5eeb832942d1aaa8e72e56743b45186b1b6145d7e7bbbd3a"

readonly KIMI_K3_RENDERER_PATCHED_FILE_SHA256="1c9d3356ccc4658cf04a66d6245ba954641dd030655f8c74a927594ec20a1701"
readonly KIMI_K3_RENDERER_UPSTREAM_FILE_SHA256="1b51e2bc6af29466d1f15c2f8211990903a947da5995e95e9bc68ed1104ecdb4"

readonly TERRATORCH_RENDERER_PATCHED_FILE_SHA256="31355e539d2d403c0d50d5d38dd26b7d8ca3dc5b48794b614ddb5e9237e188b1"
readonly TERRATORCH_RENDERER_UPSTREAM_FILE_SHA256="9b0cfefcd707d89964b97abc21b638d347c3e44e5ecc66a499652db6d20656ca"

readonly DEEPSEEK_V32_TOKENIZER_PATCHED_FILE_SHA256="410313352bf87bec11a74239e8daec9714cd5e5095f2ac7252ccf1b419a6554f"
readonly DEEPSEEK_V32_TOKENIZER_UPSTREAM_FILE_SHA256="aeb6dcc82190697a372132bb49947e23bd45d554f701b77625242f6fca1f4c57"

readonly DEEPSEEK_V32_ENCODING_PATCHED_FILE_SHA256="33e616e86c7c4fedf9015961f4fc1352d17ca5234586470f24a33e52c7ec6b13"
readonly DEEPSEEK_V32_ENCODING_UPSTREAM_FILE_SHA256="db7b067aaf87511aea140dd8d208cc420858ab0ced160408bc7593a118120278"

readonly DEEPSEEK_V4_TOKENIZER_PATCHED_FILE_SHA256="8e3b14de6071cbad38ae4f9bd7a7c3412af1b2a63334f5c86f5f5d776abdf153"
readonly DEEPSEEK_V4_TOKENIZER_UPSTREAM_FILE_SHA256="3fa2754daf5c215d123b7a061a1d57e98936ec9ec331709bc554f2226ea68a2c"

readonly DEEPSEEK_V4_ENCODING_PATCHED_FILE_SHA256="e37a5e0b47708a07ca42f158dbf239f3993b79565297ccca263b52ccbb6fff55"
readonly DEEPSEEK_V4_ENCODING_UPSTREAM_FILE_SHA256="3a959c7c1e78fe16d968b3c71d7e5649f773e4fb4362d364b551014b3edf9fa4"

readonly HARMONY_UTILS_PATCHED_FILE_SHA256="b424f2a73fc7e8e7aeaf4619acbeb87e8f0d1f291949040640b162f9b0976b53"
readonly HARMONY_UTILS_UPSTREAM_FILE_SHA256="570b3069b8ccea4ce9e9833057f9800cd1bf1e0c2dba207ed1f84e1ac7d33435"

readonly PRECISE_REQUEST_ERRORS_PATCH_DIFF_SHA256="b7e45dd43f5317946b18594b3906dce0a6f6f88dae2187ce066d1b9f66511172"
