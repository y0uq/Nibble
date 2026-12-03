# Global Q5_1 development report

Q5_1 passes packing, attention, and serving checks. It still misses the fidelity gate. This branch preserves the 32-level affine min/max encoder and the diagnostic work. The experimental patches are available separately from the build.

## Where the loss starts

1. [The rotated KV writer](../../src/kernels_core.hip#L1619) is the first place to work. K and V go through the same normalized Hadamard-128 as Q4_1. The first format-specific loss comes when each 32-value block is rounded to its affine grid, with scale and offset stored in FP16. The independent convolution, normalization, rotation, and encoding calculation matched 1,048,574 of 1,048,576 Q5_1 codes. The two differences were near rounding ties. A control that encoded identical Q4_1 reconstruction values in the Q5_1 layout exercised the fifth bit and reproduced native Q4_1 attention and final logits byte for byte. The rotation and packing checks support keeping those pieces and working on the encoding objective.
2. [Global prefill attention](../../src/kernels_fa_relbias.hip#L1106) is the next place to look. WMMA prefill rounds Q, reconstructed K/V, and the softmax weights fed into the value product to FP16. Direct decode keeps Q and the accumulation in FP32. The two paths can send different perturbations downstream. An independent FP64 attention rewrite matched a CPU calculation on all 4.77 million checked output values after float32 rounding. It helped Q5_1 at 64 and hurt Q4_1 prefill at 65. The individual contributions of Q, reconstructed K/V, and probability rounding still need isolated measurement on the failing run.
3. [The prefill expert router](../../src/kernels_core.hip#L3052) amplifies the loss. The first large Q5_1 effect comes from the keys for earlier positions at global visit 5, using zero-based visit numbering. In the 64-token prefill, replacing those keys with the exact Q4_1 grid in the Q5_1 layout takes KL from 1.729 to 0.158. Replaying Q8_0 expert choices and weights brings it to 0.000044. Q8_0 itself picked different experts and next tokens at 65 when changing first-visit attention by at most 2.75e-6. Router arithmetic is a diagnostic priority. Native top-eight selection passed an independent audit on 6,240 direct-decode rows.

## Measured behavior

Inkling 2 Mini GSQ-RCO IQ3_XXS, gfx1200, GPU-resident language weights, one slot, dense global attention, Q8_0 SWA, and 262,144 allocated context. KL is measured against native Q8_0 on identical tokens in the same execution path.

| Fixed prompt | Q4_1 prefill | Q5_1 prefill | Q4_1 direct | Q5_1 direct |
| --- | ---: | ---: | ---: | ---: |
| 64 tokens | 0.09425 | 1.72926 | 0.08093 | 0.20767 |
| 65 tokens | 0.88402 | 1.77805 | 2.73864 | 1.83623 |

Q5_1 wins native direct KL on five of six independent short prefixes. The original 64-token case still loses direct KL even though Q5_1 assigns more probability to the reference top token. In a separate 2,044-row prefill corpus, native Q5_1 improves mean KL (0.001804 vs 0.002495) and worsens p99.9 KL (0.06948 vs 0.06483) and perplexity. The native build passed all 13 kernel suites and the spill audit. It retrieved the planted key at 256,847 tokens, left 2.194 GiB free compared with Q4_1’s 2.694 GiB, and completed sampled high-thinking requests in a short-context smoke test. [Prefix sweep](prefix-sweep.jsonl) · [Prefill corpus](native-corpus.json)

## Tried and still open

- Tried nested grids, rounding against the stored FP16 grid, mean and least-squares affine fits, query-weighted fits, range searches, and an independently calibrated covariance fit. Several reduce local key and attention error. Their end-to-end results vary. One fitted encoder plus a pairwise direct kernel passes both 64-token checks and fails the adjacent-65 prefill and fresh holdout tail/perplexity checks. Exact FP64 attention and router rewrites, individually and together, fail the joint comparison. [Holdout](fitted-holdout.json) · [Independent rewrites](combined-reference.json)
- Still open. Replay the first global visit with the same captured activations and bytes while changing only Q rounding, K/V reconstruction rounding, or softmax-weight rounding. This can identify which prefill operation deserves a targeted change. For the encoder, test a fit that weights the error by attention mass and preserves competing high-score positions, with calibration and holdout on separate documents. Compare all eight visits and both execution paths, including p99/p99.9 attention-logit error, full-vocabulary KL, top positions, and perplexity. Full-distribution fidelity at near-full context remains unmeasured.

The [diagnostic snapshots](experiments/) are review material. The branch build uses the native encoder. The original fixture is [72 token IDs](original-prefix.ids). Take its first 64 or 65 lines for `nib oracle -m <model.gguf> -t <prefix.ids> -o <logits.bin> --kv-type-global q5_1 --kv-type-swa q8_0`. Add `--decode-ub1` for the direct comparison.
