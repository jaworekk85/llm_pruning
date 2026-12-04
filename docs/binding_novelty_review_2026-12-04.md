# Binding under compression: quick novelty review (2026-12-04)

Scope: does any work test whether weight pruning/quantization of vision(-language)
models damages attribute binding more than recognising objects and attributes?
Quick review, not a full audit. Project: [ICCV side application](projects/iccv2027.md).

## Method

Web search, about 15 arXiv API queries (compression × compositional/binding/CLIP/
SugarCrepe/T2I-CompBench/SAE), and OpenAlex forward citations filtered by
pruning/quantization/compression for: Campbell et al. 2411.00238 (124 citers), Assouel
et al. 2506.15871 (22), Saravanan et al. 2505.22200 (7), SugarCrepe 2306.14610 (373).

## Verdict

No paper found that decomposes compression damage into constituents vs binding on the
same items. The gap looks open but closing: two close 2026 papers appeared.
Must-cite neighbours and what they do not do:

| Work | Does | Does not |
|---|---|---|
| Mechanistically Interpreting Compression in VLMs, 2603.25035 (ICML 2026) | Circuits/crosscoders, pruning vs quantization | Safety focus; no binding |
| BEFORE THE FLIP, 2609.06922 | Quantization shrinks VLM yes/no score margins before answers flip | No composition |
| LVLM-Compress-Bench, 2503.04982 | Capability-specific damage incl. spatial reasoning | Benchmark level, no decomposition |
| Structural pruning of LVLMs, 2604.24380 (IJCV 2026) | Mild pruning hurts alignment first | Aggregate scores |
| Token pruning (Nüwa, AgilePruner 2603.01236, CoverPrune 2608.13226) | Visual token reduction breaks spatial relations | Tokens, not weights; crowded |
| 1.58-bit FLUX, 2412.18653 | Reports T2I-CompBench for a quantized model | Aggregate only |

Binding mechanisms (the mechanistic hook): Campbell et al. 2411.00238; position IDs,
Assouel et al. 2506.15871; binding IDs, Saravanan et al. 2505.22200; Grounding IDs
2509.24072; binding failures as representational compression, 2602.07025.

## Risks

- CLIP binds poorly even dense (2502.03566, 2212.10537): use a generative VLM and
  scenes it solves dense (competence gate).
- Fast-moving area: re-run forward citations of 2603.25035 and 2609.06922 before writing.
- Concept-forgetting variant (SAE features under compression) is largely taken:
  Hooker et al. 1911.05248, Sparse but Not Simpler 2603.15919, and 2603.25035 crosscoders.
