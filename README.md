# Does sparse activation still save anything over a whole answer?

Measurement code for a one-page position paper in the TUM Master Seminar "Networked AI Systems" (IN2107, WS 2026/27).
It examines [Attribution-based Sparse Activation in Large Language Models](https://mlsys.org/virtual/2026/oral/3779)
(Song et al., MLSys 2026).

## Question

The paper computes a new sparsity mask for every forward pass (Sec. 6), but measures its latency and memory savings
with one weight load per request ("cold start", Sec. 7.6, Table 5). Over a generated answer, the weights a request
needs are the **union of its per-token masks**. The savings hold only while that union stays below the activation
ratio at which the sparse model stops beating the dense one.

Linear interpolation of Table 5 (Phi-2, TruthfulQA) puts that break-even at about **53% active neurons for latency**
(between AR 40%, 1.26 s, and AR 60%, 1.78 s; dense 1.59 s) and about **65% for memory** (between AR 60%, 12.33 GB,
and AR 70%, 15.23 GB; dense 13.76 GB).

## Method ([union.py](union.py))

- `microsoft/phi-2`, bfloat16, greedy decoding, batch size 1 (run on an Apple M4 via MPS).
- 20 questions from TruthfulQA (generation split, seeded sample), lm-evaluation-harness 6-shot QA prompt, stop at a
  blank line or "Q:", at most 128 new tokens.
- Mask as described in the paper: F = log-probability of the next generated token; score of each MLP neuron =
  signed Gradient × Output, dF/dx · x, on the output of its activation function (Sec. 3); the top AR fraction per layer
  is kept (32 layers × 10,240 neurons). A fresh mask is computed for every forward pass, and the masked model generates
  the next token (dense forward + backward to score, then a masked forward to decode).
- Variants: AR 30 / 40 / 50% with GxO; Corrected GxO, g·x + ½·|x|·sqrt(Σ_k g_k²) over the same layer (Theorem 5.3);
  SNIP-style |g·x|; a magnitude proxy (|x| · ‖W_fc2 column‖); a long run without the stop condition.
- U(N) = share of MLP neurons used by at least one of the first N forward passes (N = 1 is the prompt prefill),
  averaged over layers. For the prefill pass, scores are summed over prompt positions (not specified in the paper).

## Results ([analyse.py](analyse.py), [union-phi2.png](union-phi2.png))

| run | AR | mask | answer length (passes, median) | U at end (median) | passes to cross 53% (median, crossed) | passes to cross 65% (median, crossed) | consecutive-mask Jaccard |
|---|---|---|---|---|---|---|---|
| gxo-ar40 | 40% | GxO (paper) | 11.5 | 98.5% | 2 (20/20) | 3 (19/20) | 0.29 |
| cgxo-ar40 | 40% | Corrected GxO (paper) | 13 | 91.9% | 2 (20/20) | 3 (20/20) | 0.38 |
| gxo-ar30 | 30% | GxO | 21 | 98.2% | 3 (19/20) | 4 (18/20) | 0.21 |
| gxo-ar50 | 50% | GxO | 14.5 | 99.9% | 2 (20/20) | 2 (20/20) | 0.35 |
| gxo-ar40-long | 40% | GxO, no stop | 26 | 99.9% | 2 (10/10) | 3 (10/10) | 0.29 |
| snip-ar40 | 40% | \|g·x\| | 16 | 97.4% | 2 (20/20) | 3 (20/20) | 0.31 |
| mag-ar40 | 40% | magnitude proxy | 14.5 | 95.4% | 2 (20/20) | 3 (20/20) | 0.38 |

- 129 of 130 sessions crossed the latency break-even and 127 of 130 the memory break-even; the misses are very short
  answers (2 to 3 passes).
- Consecutive masks overlap little: Jaccard 0.21 to 0.38, close to what two random masks of the same size would share
  (0.18 at 30%, 0.25 at 40%, 0.33 at 50%). The union therefore grows quickly and reaches 92 to 99% of MLP neurons
  (medians) by the end of an ordinary answer.
- `results/v1-abs/` holds an earlier run that used |g·x| for "GxO" and a Corrected GxO without the square root
  (found in code review); the conclusions are unchanged.

![U(N) over the session](union-phi2.png)

## Limitations

- Exact per-pass attribution masks, as in the paper's accuracy experiments. The paper's deployment path uses a trained
  lightweight predictor (Sec. 6), whose masks may be smoother; not tested here.
- Only MLP neurons are counted and masked (about 60% of Phi-2's parameters); attention-head masks are not applied,
  while Table 5's AR covers MLP neurons and attention heads. If attention stayed at AR, the whole-model fraction would
  cross the break-even up to about two passes later (latency mostly unchanged, memory 0 to 2 passes).
- The gradient target is the dense model's top token, while the emitted token comes from the masked model; at AR 40%
  with plain GxO the sparse model's answers are visibly degraded (sometimes repetitive), and the union is measured on
  the sparse model's own generation.
- 20 questions, one model, greedy decoding, bfloat16 on Apple MPS instead of the paper's H100 (a code-review check
  found the fp32 union curve identical to bf16).
- Break-even values are linear interpolations between measured Table 5 points.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python union.py --metric gxo --ar 0.4 --n 20 --out results/gxo-ar40.json
.venv/bin/python union.py --metric gxo --ar 0.4 --n 10 --no-stop --max-new 128 --out results/gxo-ar40-long.json
.venv/bin/python analyse.py   # prints the table, writes union-phi2.png
```

About 2 to 4 minutes per run on an Apple M4; the first run downloads Phi-2 (~5.5 GB) and TruthfulQA.

## Note on AI assistance

Code written with AI coding assistance (Claude Code), as permitted by the course policy for code that backs up the
write-up. The position paper itself is written by the author.
