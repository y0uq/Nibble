# Nibble

> **Modified by the Nibble project.** This README describes the fork.

Nibble is a fork of [Nib](https://github.com/Chromadera/nib) for serving Inkling 2 Mini on AMD GPUs. It adds two opt-in features.

- **Embedded GGUF chat templates.** Use `--embedded-chat-template` to render chat requests with the model's Jinja template, including images, tool calls, tool results, and prior reasoning.
- **CPU vision.** Build with `-DNIB_CPU_VISION=ON` and use `--vision-backend cpu` with an Inkling projector GGUF. The PolyStrata encoder runs on the CPU and uploads the projected rows to Nib. Set `--vision-threads` to tune CPU parallelism and `--vision-max-tokens` to change the default 1,024-token image budget.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGPU_TARGET=gfx1200 -DNIB_CPU_VISION=ON
cmake --build build --target nib -j
./build/nib serve -m models/Inkling-2-Mini-GSQ-RCO-IQ3_XXS.gguf \
  --mmproj models/mmproj-F16.gguf --vision-backend cpu --vision-threads 8 \
  --embedded-chat-template --slots 1 -c 262144 --kv-type q8_0 \
  --no-cpu-embd --host 127.0.0.1 --port 4444
```

Send OpenAI Chat Completions requests to `/v1/chat/completions`. Set `reasoning_effort` to `medium` or `high` for thinking and use base64 data URLs for images.

See Nib for [build prerequisites](https://github.com/Chromadera/nib#building), [weights](https://github.com/Chromadera/nib#weights-setup), and [serving options, including speculative decoding](https://github.com/Chromadera/nib#usage).

License notices are in [LICENSE](LICENSE), [llama.cpp Jinja](third_party/llama-jinja/), and [PolyStrata CPU vision](third_party/polystrata-vision/).
