# Composition under compression — related work for the paper (2026-12-17)

Refresh of the [13 Oct review](composition_novelty_review_2026-10-13.md) after the
findings it did not anticipate (margin-matched extra composition loss; back-patching
and the "stage vector" repair, `icml2027_results.md` obs. 18–25). Purpose: a
related-work list for the paper and the novelty boundary before freezing claims.

**Reading depth** (state it before citing a number):
R = methods/results read (HTML full text, parts via summary; details marked in the
agent notes of this session), S = abstract / search snippet only, K = known from
earlier reading, not re-checked in this refresh: verify the citation and numbers.

## 1. Closest precedents (must be discussed and contrasted)

| Work | Depth | What it does | Overlap / how we differ |
|---|---|---|---|
| Wang et al., *Through a Compressed Lens* (arXiv 2505.13963 v3; TrustNLP @ ACL 2026) | R | GPTQ/AWQ/bitsandbytes, 4 and 8 bit, Llama3-8B, Qwen2.5-7B/14B on TwoHop-Fact; bridge-entity recall (EntRec), one-hop/two-hop consistency. First hop drops up to 30%, second hop ~4%; two-hop loss tracks bridge recall (ρ = .93). Conclusion: first-hop failure propagates. No control for single-hop damage or confidence; no pruning. | **Main foil.** We measure composed damage *beyond* the staged chain of the same facts, margin-matched, and find extra loss when both hops survive (context tasks), under pruning and 3-bit quantization. Their "first hop" story is our null; our closed-book results (small/no extra loss) partly agree with them. |
| Biran et al., *Hopping Too Late* (EMNLP 2024, arXiv 2406.12775) | K/S | Bridge entity resolved early, second hop late; back-patching (later hidden state → earlier layer) fixes 32–66% of failed two-hop queries in dense models. | **Source of our intervention.** We apply it to compressed models, show it repairs compression-induced failures, and find that the *episode-specific* content is not needed (mean / other-episode state works; same-layer state does not). |
| Feng et al., *RestoreLCC* (NeurIPS 2025 spotlight, arXiv 2510.21834) | R | Repairs pruned LLMs (Wanda 50%, SparseGPT 2:4, SlimGPT) by adding learned constant components to selected attention-head outputs (SVD of pruning-induced activation loss; contrastive probes; trained magnitudes). Commonsense QA + perplexity; no multi-hop. | **Closest repair method.** Ours is training-free: one mean residual state from a later layer, estimated on held-out prompts, inserted at one earlier layer at the answer position; targeted at composition; with mechanism controls. Must compare or at least contrast; claim no "first activation-level repair of pruned LLMs". |
| Nguyen et al., *To Reason but Not to Stop* (arXiv 2610.19934, Oct 2026) | R | Pruned reasoning models (SparseGPT/Wanda 10–70%) fail to terminate; difference-of-means "termination" direction stable across sparsities; training-free steering (TGAS) at one layer, +1.3–3.7 points on MATH/AIME/LiveCodeBench. | **Parallel finding**: pruning disturbs a control signal, not knowledge, and a steering direction partly restores it. Our failure is the opposite (stopping at the intermediate), the setting is latent two-hop composition, and our repair is far larger on lookup_add. Cite as convergent evidence. |
| Todd et al., *Function Vectors in LLMs* (ICLR 2024); Hendel et al., *In-Context Learning Creates Task Vectors* (Findings EMNLP 2023) | K | A compact last-position representation (head outputs / mid-layer residual) encodes the task; patched into another prompt it triggers the task. | Our task-mean later-layer state behaves like a task/"stage" vector. Novel part: it repairs *compression* damage, needs a *later* layer (depth), and transfers across tasks asymmetrically (addition vector fixes lookup). Avoid claiming the vector concept itself. |
| Yu, Belinkov, Ananiadou, *Back Attention* (arXiv 2502.10835) | R | Logit flow: two-hop failures arise in relation-attribute extraction; trained back-attention module (lower layers attend to higher-layer states) raises TwoHop accuracy, e.g. Llama3-8B 11.5 → 47.8. | Trained architectural fix for dense models; supports "later states help earlier layers". Not compression. |
| PRISM (Springer IR journal, 2026; see Oct review) | K | Under PTQ separates stored recall, context copying and context composition; component/precision interventions. | Closest context-composition-under-quantization diagnostic. We add pruning, staged control with margin matching, dose-response, and the repair. |
| Jaiswal et al., *Compressing LLMs: The Truth is Rarely Pure and Never Simple* (LLM-KICK, ICLR 2024) | S | Pruning hurts knowledge-intensive tasks even at 25–30% sparsity; pruned models stay good *in-context retrievers* at ≥ 50%. | Our context tasks: single-hop retrieval survives (A/B/staged), composing two retrieved facts does not. Refines their "context retrieval is robust" result. |

## 2. Composition and latent multi-hop reasoning (background)

| Work | Depth | Note |
|---|---|---|
| Press et al., *Measuring and Narrowing the Compositionality Gap* (Findings EMNLP 2023) | K | Compositionality gap; Compositional Celebrities (our closed-book source, MIT). |
| Yang et al., *Do LLMs Latently Perform Multi-Hop Reasoning?* (ACL 2024) | S | First hop scales with size, second does not. |
| Yang et al., *... without Exploiting Shortcuts?* (SOCRATES, arXiv 2411.16679) | S | Shortcut-free latent two-hop benchmark; our importer; infeasible for 7B (obs. 14). |
| Zhang et al., *Why Knowing Both Hops Is Not Enough* (Findings EMNLP 2026, arXiv 2608.07261) | R | Toy 8-layer models: upper layers map atomic facts rather than reason over the bridge state; looped architecture helps. No compression. |
| Wang et al., *Grokked Transformers are Implicit Reasoners* (NeurIPS 2024) | K | Depth-limited composition, cross-layer memory sharing. |
| Circuit Compositions (ACL 2025); Circuit Claims (2026); CircuitLoRA (ICML 2025) | K | Composition circuits / extra support beyond atomic circuits (Oct review). |

## 3. Compression methods and compression × reasoning

| Work | Depth | Note |
|---|---|---|
| Sun et al., *Wanda* (ICLR 2024); Frantar & Alistarh, *SparseGPT* (ICML 2023); Lin et al., *AWQ* (MLSys 2024) | K | Methods we use. |
| UniComp (arXiv 2602.09130) | S | Reasoning degrades most under compression, recall least; calibration-data mismatch. |
| *Reasoning Models Can be Accurately Pruned via CoT Reconstruction* (RAC, ICLR 2026, arXiv 2509.12464); RESP (arXiv 2512.02185) | S | Reasoning-aware calibration; calibration is a confound to discuss. |
| Bhandari & Wade, *Steering Under Compression* (arXiv 2609.06473) | R | Whether CAA steering survives INT8/NF4; no restoration of lost capability. |
| Quantization Trap (arXiv 2602.13595) | K | Multi-step math accuracy with hardware cost (Oct review). |

## 4. Interpretability tools we use

| Work | Depth | Note |
|---|---|---|
| nostalgebraist, logit lens (2020); Belrose et al., tuned lens (2023) | K | Our per-layer readout is a plain logit lens. |
| Turner et al., *Activation Addition* (arXiv 2308.10248) | S | Steering by adding activation differences; our patch replaces, not adds. |
| Ghandeharioun et al., *Patchscopes* (ICML 2024) | K | General hidden-state patching framework. |

## Novelty boundary (what we may claim)

Not new: composition/multi-hop degrades under compression; back-patching; task
vectors; activation-level repair of pruned models; steering directions in pruned
reasoning models. Candidate contributions:
1. Composition-specific damage *beyond* the staged chain of the same facts, margin-matched,
   dose-dependent, across pruning (Wanda, SparseGPT at high sparsity) and 3-bit quantization,
   two families; bounded for parametric facts.
2. Mechanism: the damage is repaired by a later-layer, task-level state at the answer
   position (not episode content, not same-layer perturbation), asymmetric across tasks.
3. A training-free, held-out-estimated single-vector repair, contrasted with RestoreLCC
   (trained, head-level) and TGAS (termination direction).
Falsifiers checked on validation (2026-12-17): norm-matched random and dimension-shuffled
vectors destroy the model and the same-layer mean repairs nothing (obs. 26). Remaining
falsifier: the effect disappears on the frozen test split.
