# PolyStrata CPU vision encoder

The CPU encoder, CPU kernel dispatch, projector GGUF reader, and image
preprocessor here come from `terminal/tools/vision/own` at PolyStrata revision
`36e654b1b7eb4cb462202445be296ba012c75edf`. Nibble compiles those sources
with its existing stb_image header and limits the adapter to Inkling 2 Mini.
[Pinned source](https://github.com/simplexai-labs/PolyStrata/tree/36e654b1b7eb4cb462202445be296ba012c75edf/terminal/tools/vision/own)

The import includes PolyStrata's MIT license. The image resize code also
derives from llama.cpp and Pillow. Their notices are included alongside it.
