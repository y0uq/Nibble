# CPU vision validation

Paths under `runs/` refer to local validation artifacts.

## Result

Native CPU image encoding and HTTP image chat work on the target Nibble checkout. The opt-in and default gfx1200 builds compile; F16 CPU outputs are bit-identical to PolyStrata’s standalone encoder for all three fixtures. The large text-card request returned the expected OCR, streamed image chat worked, image prefill after the 1,536-token SWA window returned the expected value, and the 1,024-row image history reused its prefix with identical deterministic output against a fresh replay.

The configuration tested was Nibble `e70fb43fad6926bd82a7239e9b70bfe3079afafb`, RX 9060 XT `gfx1200`, GSQ-RCO IQ3_XXS, F16 projector, CPU Power Saver, one lane, 262,144 context, dense attention, ubatch 512, no CPU embeddings, no MTP, and Q4_1 global / Q8_0 SWA KV. Direct serving used temperature 1, top-k 64, top-p 1, min-p 0. The full-context server reported 2.69 GiB free VRAM after a 1,024-row image output allocation; the headless 0.60 GiB target passed. No desktop headroom claim is made.

No launcher, installed binary, model, other server, CPU power profile, or GPU tuning was changed. Test servers were bound to loopback and stopped after each run.

## Builds and checks

| Configuration | Result |
|---|---|
| `Release`, `gfx1200`, `NIB_CPU_VISION=ON`, target `nib` | Passed |
| `Release`, `gfx1200`, `NIB_CPU_VISION=OFF`, target `nib` | Passed |
| CPU build target `nib_kernel_test` | All 13 gfx1200 suites passed, including mixed KV kernels and the synthetic vision kernel suite |
| CPU mode on the disabled build | Rejected with the expected build-time option message |
| Invalid backend, thread count, token limit, missing projector, `--no-vision` conflict | Rejected before model load |
| Text-only 262K server from the CPU-enabled binary | Passed cold/warm 32K and 128K workloads |

There were no compiler warnings in either build. No `.hip` source changed, so the spill audit was not applicable. The kernel test log is [nib-kernel-test.log](runs/nib-kernel-test.log). Text control commands, health and memory samples, prompts, and raw responses are in [vision-text-control](runs/vision-text-control/).

Reproduction commands from the repository root:

```sh
cmake -S . -B build/vision-cpu-gfx1200 -DCMAKE_BUILD_TYPE=Release -DGPU_TARGET=gfx1200 -DNIB_CPU_VISION=ON
cmake --build build/vision-cpu-gfx1200 --target nib -j4
cmake -S . -B build/vision-default-gfx1200 -DCMAKE_BUILD_TYPE=Release -DGPU_TARGET=gfx1200 -DNIB_CPU_VISION=OFF
cmake --build build/vision-default-gfx1200 --target nib -j4
cmake --build build/vision-cpu-gfx1200 --target nib_kernel_test -j4
build/vision-cpu-gfx1200/nib_kernel_test

model=models/Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf
projector=models/mmproj-F16.gguf
build/vision-cpu-gfx1200/nib vision -m "$model" -c 8192 \
  --kv-type-global q4_1 --kv-type-swa q8_0 --sparse-pages 0 --ubatch 512 --no-cpu-embd \
  --vision-backend cpu --mmproj "$projector" --vision-threads 8 --vision-max-tokens 1024 \
  --image tests/test_vision_card.png --prompt 'Read the large text on the card.' -n 32 \
  --bench-vision 5 --dump-embeds results/vision/runs/nib-card.f32

build/vision-cpu-gfx1200/nib serve -m "$model" -c 262144 \
  --kv-type-global q4_1 --kv-type-swa q8_0 --sparse-pages 0 --ubatch 512 --no-cpu-embd \
  --vision-backend cpu --mmproj "$projector" --vision-threads 8 --vision-max-tokens 1024 \
  --slots 1 --host 127.0.0.1 --port <unused-loopback-port> --default-temp 1.0 \
  --default-top-k 64 --default-top-p 1.0 --default-min-p 0.0

python3 results/validate-http.py build/vision-cpu-gfx1200/nib \
  results/vision/runs/vision-text-control perf --ctx 262144 --slots 1 --sparse 0 \
  --kv-type-global q4_1 --kv-type-swa q8_0
```

The text control used a 262,144-token allocation for both prompt sizes. Cold/warm results:

| Prompt | Cold PP | Cold TG512 | Warm prefix hit | Minimum free VRAM |
|---:|---:|---:|---:|---:|
| 32,062 tokens | 2,095.99 tok/s | 51.49 tok/s | 32,062 tokens | 2.694 GiB |
| 131,072 tokens | 1,696.02 tok/s | 43.91 tok/s | 131,072 tokens | 2.694 GiB |

Power Saver stayed selected. Available RAM remained at least 28.45 GiB and peak GTT delta was 6.1 MiB during that workload.

## Projector parity and speed

The F16 projector `mmproj-F16.gguf` had SHA-256 `3bff75ffeb2d6e0371ba7bd42e30d26a7d98aea681fa44b03b5a20891cfa2c5f`. Nib CPU dispatch selected AVX-512 with eight threads. The standalone PolyStrata build used revision `36e654b1b7eb4cb462202445be296ba012c75edf`. The llama.cpp reference harness used revision `115deee8ecfbbacb1ab8a6137b62aac1f2f0724d` and its `libmtmd` CPU backend.

| Fixture | Input SHA-256 | Rows | Nib warm CPU encode | Nib vs PolyStrata | Nib vs llama.cpp |
|---|---|---:|---:|---|---|
| Test card, 1024×512 | `4b8cc4c61bc672a24c87594d04f271ff3b86446ea415d99c07de2edefe962810` | 338 | 769.24 ± 5.71 ms, 5 reps | Bit-identical; Poly median 766 ms | RMSE 0.0002070; mean row cosine 0.9999982 |
| Odd image, 1023×511 | `3592471f77e773e043bfc448ab58d3ba932ff03e88369216bd25e9ce23c2f2e1` | 338 | 764.40 ms | Bit-identical; Poly median 768 ms | RMSE 0.0002249; mean row cosine 0.9999977 |
| Synthetic detailed grid, 1280×1280 | `7b8cc5478cb9c1776243945248bf0e93d01b6a217fcf89ce71a1cd3a85d1ab30` | 1,024 | 3,069.63 ms | Bit-identical; Poly median 3,102 ms | RMSE 0.0001170; mean row cosine 0.9999996 |

PolyStrata repeated output was bit-identical across five warm runs per fixture. The llama.cpp warm medians were about 917 ms for the card and 4,041 ms for the detailed image. Its maximum absolute element errors were 0.00386, 0.00467, and 0.00281 respectively. CPU output files, reference binaries, and logs are in [runs](runs/). PolyStrata SVE payloads begin at byte 20. The detailed grid and odd image are generated test fixtures.

Nib’s first card encode measured 3.85 ms preprocessing, 769.04 ms CPU encode, and 1.38 ms upload. At the 1,024-row cap it measured 11.06 ms preprocessing, 3,069.63 ms CPU encode, and 1.89 ms upload. Output rows are width 2,304. This meets the PolyStrata CPU timing on the same host and is faster than the local llama.cpp CPU reference for these fixtures.

## HTTP and image behavior

- Full-context health reported `max_ctx=262144`, `kv_type=mixed`, global `q4_1`, SWA `q8_0`, `vision_backend=cpu`, native renderer, zero GPU ViT workspace, and the configured image-output allocation. Snapshot: [health-262144-after-images.json](runs/health-262144-after-images.json). Full server logs: [server-262144.log](runs/server-262144.log) and [server-262144-deterministic.log](runs/server-262144-deterministic.log).
- Non-streamed OCR returned the card title and all printed values, including `Beta: 42`; streamed image chat returned the title. A 2,317-token prompt placed the image after 1,536 context positions and returned `42` for Beta.
- A 1,024-row HTTP image allocated 8.8 MiB of reusable embedding output and was prefilled in two 512-row chunks. A deterministic follow-up reused 1,059 prompt tokens and returned `no`, identical to a fresh replay of the same branch. The multimodal prompt-end checkpoint log confirms the image was not re-encoded on the warm request. Evidence: [warm/fresh run](runs/http-262k-warm-fresh.log).
- Four concurrent CPU image requests on a strict four-slot server occupied slots 0–3. Card/odd-card OCR returned 42 and 18 as expected; the synthetic grid classifier returned `no`. A separate 1,024-row image history also hit the checkpoint and reused 1,059 tokens. Snapshot: [health-4slot.json](runs/health-4slot.json). Evidence: [four-slot server](runs/server-4slot.log), [concurrent answers](runs/http-4slot-images.log), and [multimodal checkpoint replay](runs/http-1024-image-history.log).
- Corrupt image bytes and a 16,385-pixel image dimension both returned HTTP 400; `/health` remained healthy afterward. Invalid CLI/backend cases and incompatible projector rejection are captured in `cli-*.log` files.
- Swapped two-image tests correctly identified the first image after reversing the inputs. A prompt asking specifically about the second image returned “card” for both orders on CPU and on the existing GPU BF16 path. Since the same prompt limitation reproduced on the GPU control, it is not evidence of a CPU-only ordering defect; the model’s response to that second-image probe is unresolved. Different projector precision makes the GPU comparison diagnostic only. Evidence: [CPU order checks](runs/http-two-image-first.log), [second-image checks](runs/http-two-image-order-followup.log), [equal-size checks](runs/http-two-image-equal-size.log), and [GPU BF16 control](runs/http-gpu-two-image-order.log).

The CPU-only 262K process used about 886 MiB RSS in one sample. Device free VRAM was 2.69 GiB at full context. The four-slot 16K diagnostic server left 4.56 GiB free. GPU utilization and KFD process checks were clear before each server run; brief GPU utilization after server shutdown settled back to 0% before the next measured run.

## Embedded renderer status

Both gfx1200 Release builds passed. The 13-case integrated probe matched the GGUF Jinja reference for token IDs and repeatable output. It verified zero image extraction from literal marker text, two images in original and reversed order, and a tool history with three image payloads. Image bytes and their order matched the native adapter for all image cases. The native renderer differs in tool JSON formatting and zero-effort priming. The embedded template's zero-effort smoke test returned no visible answer within eight generated tokens.

The full-context embedded CPU server reported `chat_renderer=embedded`, `vision_backend=cpu`, `max_ctx=262144`, global Q4_1, SWA Q8_0, and zero GPU vision workspace. It retained 2.69 GiB free VRAM.

- Non-streamed image OCR returned `INKLING-2-MINI VISION TEST CARD` and `Beta: 42`. It used the same F16 projector and CPU vision path as the native run. The complete response used 329 generated tokens, most in its reasoning field.
- A deterministic sampled image-history follow-up returned `no` on both the warm and fresh branch. Warm prefix reuse hit 1,153 tokens, and the log recorded no second CPU image encode. The fresh branch hit zero prefix tokens and encoded the image again. Raw results are [http-image-warm-fresh-sampled.log](runs/embedded/http-image-warm-fresh-sampled.log), with server timings in [server-262k.log](runs/embedded/server-262k.log).
- A streamed tool call returned `read` with call ID `call_chatcmpl-nib-5_0`, path `fixture.txt`, and prior assistant reasoning. The follow-up replayed the user image, supplied the result under the matching ID and name, and returned `COBALT-WREN-94731` and Beta value `42`. The final response consumed 345 tokens, including reasoning. Raw exchanges are in [http-tool-image-roundtrip.log](runs/embedded/http-tool-image-roundtrip.log).
- An invalid URL and an image attached to an assistant message each returned HTTP 400. Health remained OK afterward. The full-context CPU/KV headroom matched the native report.
- Five warmed CLI samples averaged 749.27 ± 3.10 ms for the 338-row odd image and 3,044.63 ± 10.87 ms for the 1,024-row detailed grid. CPU projector stayed in AVX-512 at eight threads. Per-sample output is in [bench-odd.log](runs/embedded/bench-odd.log) and [bench-detail.log](runs/embedded/bench-detail.log).

Build and fixture logs are under [runs/embedded](runs/embedded/). The [fork audit](../audit/REPORT.md) covers the later checks for exact CPU image token counts and sampled OCR.
