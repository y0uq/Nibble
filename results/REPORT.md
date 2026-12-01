# Nib mixed-KV and template validation

Paths under `runs/` refer to local validation artifacts.

## Build and renderer

The baseline is upstream Nib v0.4.1 at `67290a3871893ffca0fe72b5c9d35cb1d8ab5fe9`. Candidate build directory is `build/candidate-gfx1200`, Release, HIP gfx1200. The final configure and build completed successfully. The build log has no compiler warnings or errors. `nib --version` identifies the Radeon RX 9060 XT / gfx1200 target. Logs are `runs/configure-candidate-final.log` and `runs/build-candidate-final.log`.

The shared help and every mode synopsis that accepts `--kv-type` now list both per-class flags. Invalid and missing values for all three KV options are rejected before model loading, including a repeat of all six host-only CLI rejection cases. The 8K loopback health run with `--kv-type q8_0 --kv-type-global q4_0 --kv-type-swa q4_1` reported `kv_type=mixed`, `kv_type_global=q4_0`, `kv_type_swa=q4_1`, and `max_ctx=8192`. Startup reported 75,759,616 global and 78,888,960 SWA bytes. Health evidence is in `runs/health-order-a-final/`.

The no-flag automatic-context health case also passed, reporting Q4_1/Q4_1 and 262,144 context. A legacy Q8_0/Q8_0 health case passed at 8192 context. Their logs are under `runs/health-default-final/` and `runs/health-legacy-retry/`.

The remaining health combinations passed with a runner that recorded GPU utilization while retaining Power Saver and no-KFD checks. Specific global and SWA flags correctly override legacy values in either order. Legacy fallback applies independently to the unspecified side. Q4_0 was accepted. Logs are `runs/health-global-final2/`, `health-swa-final2/`, `health-order-b-final2/`, `health-global-legacy-final2/`, and `health-swa-legacy-final2/`.

The mixed-format `selftest` passed on gfx1200 with the GSQ-RCO IQ3_XXS model. At 4096 context it allocated 42,074,112 global and 133,939,200 SWA bytes. Prefill and one-token decode chose the same next token (108), with maximum logit difference 0.27502 and cosine similarity 0.9999237. All four sampler checks passed. Log: `runs/mixed-selftest-final.log`.

The imported llama.cpp Jinja evaluator uses revision `115deee8ecfbbacb1ab8a6137b62aac1f2f0724d`, with upstream and nlohmann license notices. The opt-in `serve --embedded-chat-template` compiles the GGUF template at server start and uses a per-request rendering context. The native renderer remains default. Integrated fixture checks matched reference text and IDs, were repeatable, and had stable prefixes in all nine cases. They cover ordinary text, prior reasoning, developer normalization, Unicode and literal marker text, tool declarations, distinct tool calls/results, string and object arguments, and zero effort with tools both present and absent. Log: `runs/template-probe-integrated.log`.

## Full-context serving

Both servers used loopback-only ephemeral ports, one slot, dense global attention, batch/ubatch 512, no CPU embeddings, no vision, and no MTP. Sampling was temperature 1, top-k 64, top-p 1, min-p 0. The workload script checked CPU Power Saver, GPU idle, and KFD process state before each run. Power Saver remained selected. No serving binary, launcher, model, or other server was changed.

| KV formats | Actual context | Minimum free VRAM | PP 32K | TG512 32K | PP 128K | TG512 128K | Warm prefix reuse |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline Q8_0 / Q8_0 | 262,144 | 0.943 GiB | 2097.62 tok/s | 49.85 tok/s | 1683.36 tok/s | 39.18 tok/s | 32,062 / 131,072 tokens |
| Candidate Q4_1 / Q8_0 | 262,144 | 2.692 GiB | 2078.87 tok/s | 51.44 tok/s | 1689.22 tok/s | 43.89 tok/s | 32,062 / 131,072 tokens |

Each cold completion generated exactly 512 tokens. The respective cold prompts were 32,062 and 131,072 tokens, and both follow-up requests reused the full cold prompt. Logs and raw request/response JSON are in `runs/baseline-http-final/` and `runs/mixed-http-gfx1200-final/`. The mixed candidate left 2.70 GiB after allocation, exceeding the 0.60 GiB headless target. A desktop-target claim is not made because KDE presence was not recorded during the run.

The mixed candidate retrieved the planted key `JADE-OTTER-6187` in both the 4,847-token short case and the 256,847-token near-full case. The near-full request meets the 250K target and ran at 1361.98 prompt tok/s. Log and memory samples are in `runs/retrieval-mixed-gfx1200-final/`.

Uniform Q8_0 baseline and uniform Q4_1 candidate controls also retrieved the key at both 4,847 and 256,847 tokens. The baseline near-full prefill measured 1362.10 tok/s and 27.76 generated tok/s. Uniform Q4_1 measured 1349.47 prompt tok/s and 32.71 generated tok/s. GPU utilization was high during these comparisons, so treat those speeds as observations under concurrent external GPU activity. The memory monitor still recorded 0.943 GiB minimum free VRAM for baseline and 2.769 GiB for Q4_1. Logs are `runs/retrieval-q8-final/` and `runs/retrieval-q4-final/`.

Fixed token IDs at depths 64, 512, 1024, 1536, and 2049 were compared using raw FP32 oracle outputs. Candidate outputs using legacy uniform flags were byte-identical to per-class uniform flags. The upstream baseline outputs were also byte-identical to candidate outputs for both uniform Q8_0 and Q4_1. Against uniform Q8_0, the mixed run agreed on top-1 at all five depths, with mean KL 0.0739541 nats. Against uniform Q4_1 it agreed at four of five depths, with mean KL 0.930478 nats. The single top-1 mismatch was at depth 64. Eight-chunk teacher-forced PPL over 2,040 evaluated tokens was 1.1037 for Q8_0, 1.0913 for Q4_1, 1.1037 for the no-flag explicit-only default, and 1.0915 for mixed. The test includes positions past the 1,536-token SWA capacity. Raw data and metrics are `runs/oracle-*.bin`, `runs/logit-metrics.log`, and `runs/ppl-*-final.log`.

Dense rewind at context 16,384 and sparse rewind with 112 pages both hit the prompt-end checkpoint, restored all 2,568 or 12,340 cached prefix tokens respectively, and produced the same reply as a fresh branch. An unrelated request had no cache hit. Evidence is in `runs/mixed-rewind-final/` and `runs/mixed-sparse-rewind-final/`.

Four-slot concurrent generation used slots 0 and 2 for the two requests, and both returned the full 96 tokens. Follow-up isolated requests had no cache hit. The captured requests used temperature 0. The red-prompt answer diverged during greedy decode and the blue-prompt answer matched. The [fork audit](audit/REPORT.md) tracks the matched controls and the remaining multi-slot fidelity question. Original evidence is in `runs/mixed-concurrent-final/`.

Pi completed live streamed tool round trips using both the embedded GGUF template and the native renderer. Each read `fixture.txt` and returned `COBALT-WREN-94731`. The embedded capture contains tool call ID `call_chatcmpl-nib-6_0` and name `read`. Pi’s follow-up request replays that same ID and name, includes the matching tool result, and includes prior assistant reasoning. Capture bodies and responses are in `runs/pi-embedded/capture-*-{request.json,response.txt}`. Nib logged 812 prefix tokens reused on the embedded follow-up. Final client outputs are `runs/pi-embedded/pi-output-captured.txt` and `pi-output-native.txt`.

## Validation limits

The initial mixed KV and text template validation used the pre-merge implementation. The later [CPU vision report](vision/REPORT.md) records the merged tree's 13-suite kernel run, full-context image and text checks, and the embedded image/tool round trip.
