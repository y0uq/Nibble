# Nibble

> **Modified by the Nibble project.** This README was rewritten for the fork.

Nibble is a fork of [Nib](https://github.com/Chromadera/nib) for serving
Inkling 2 Mini on AMD GPUs. Its main profile keeps the language model on the
GPU, encodes images on the CPU, and uses sampled decoding with thinking enabled.

## What Nibble adds

- **Separate KV formats.** `--kv-type-global` and `--kv-type-swa` each accept
  `q8_0`, `q4_1`, or `q4_0` and use Nib's Hadamard rotation. Each flag takes
  precedence over `--kv-type`, which still sets both formats on its own.
  `--kv-type-global q5_1` also supports rotated five-bit K and V with
  `--slots 1 --sparse-pages 0` and direct decode. Q5_1 is experimental on this
  branch. See the [fidelity report](results/q5_1/REPORT.md).
- **CPU vision.** Build with `-DNIB_CPU_VISION=ON` and pass
  `--vision-backend cpu` with an Inkling projector GGUF. The PolyStrata encoder
  runs on the CPU and uploads the projected image embeddings. Tune it with
  `--vision-threads` and `--vision-max-tokens` (1,024 image tokens by default).
- **GGUF chat template.** Pass `--embedded-chat-template` to use the model's
  template for text, images, and tool history. The native renderer is the default.

## Tested single-slot setup

On an RX 9060 XT (`gfx1200`), Inkling 2 Mini GSQ-RCO IQ3_XXS served at
262,144 context using Q4_1 global KV, Q8_0 sliding-window KV, and the F16
projector on the CPU. This setup had about 2.69 GiB of free VRAM and passed
long-context retrieval, image OCR, and a tool round trip with prior reasoning.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGPU_TARGET=gfx1200 -DNIB_CPU_VISION=ON
cmake --build build --target nib -j
./build/nib serve -m models/Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf \
  --mmproj models/mmproj-F16.gguf --vision-backend cpu --vision-threads 8 \
  -c 262144 --slots 1 --ubatch 512 --no-cpu-embd --sparse-pages 0 \
  --kv-type-global q4_1 --kv-type-swa q8_0 --embedded-chat-template \
  --default-temp 1.0 --default-top-k 64 --default-top-p 1.0 --default-min-p 0.0 \
  --host 127.0.0.1 --port 4444
```

Send Chat Completions requests to `http://127.0.0.1:4444/v1/chat/completions`.
Use `"reasoning_effort": "high"` and send images as base64 `data:image/...` URLs.
The [fork audit](results/audit/REPORT.md) records the fidelity checks and an
open issue in batched mixed-KV decoding.

## Further reading

- Nib upstream: [build prerequisites](https://github.com/Chromadera/nib#building),
  [model weights](https://github.com/Chromadera/nib#weights-setup), and
  [usage](https://github.com/Chromadera/nib#usage).
- Nibble results: [mixed KV](results/REPORT.md) and [CPU vision](results/vision/REPORT.md).
- Licensing: [Nibble](LICENSE), [llama.cpp Jinja](third_party/llama-jinja/), and
  [PolyStrata CPU vision](third_party/polystrata-vision/).
