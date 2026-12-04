# llama.cpp Jinja evaluator

Imported from llama.cpp revision `115deee8ecfbbacb1ab8a6137b62aac1f2f0724d`.
This subset includes the lexer, parser, runtime, values, and their Unicode and
JSON dependencies. See [LICENSE](LICENSE) and [LICENSE-jsonhpp](licenses/LICENSE-jsonhpp).

Nib removes the ggml assertion dependency from `common/json.cpp` and marks
`tojson` output as input text in `common/jinja/value.cpp`. The Inkling template
emits its control markers outside serialized JSON. Marking JSON keeps literal
marker spellings inside tool arguments and specs as plain text.
