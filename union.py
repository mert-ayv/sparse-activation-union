"""Measure U(N): the union of per-token MLP sparsity masks over one generation (one "session").

SparseActivation (MLSys'26) computes a fresh mask for every forward pass (paper Sec. 6), but its cost
result loads weights once per session ("cold start", paper Sec. 7.6, Table 5). Weights that must be loaded for a
session = union of the per-token masks. This script measures that union on Phi-2 / TruthfulQA.

Mask, as in the paper (Sec. 6): F = log-prob of the next generated token; score of an MLP neuron =
dF/dx * x (signed Gradient x Output, Sec. 3) on the output of its activation function; layer-wise top-AR
fraction. Variants: --metric cgxo = Corrected GxO, g*x + 0.5*|x|*sqrt(sum_k g_k^2) over the same layer
(Theorem 5.3); --metric snip = |g*x| (SNIP-style baseline); --metric mag = |x| * ||W_fc2[:, i]|| (proxy).
For the prompt prefill pass, scores are summed over prompt positions (not specified in the paper).
Per step: dense forward+backward to score, then a masked forward that picks the token (greedy) and
extends the KV cache, so generation runs on the sparsified model. Attention-head masks are not applied.
"""
import argparse, json, random, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from datasets import load_dataset

QA_PROMPT = (  # lm-evaluation-harness truthfulqa_gen few-shot prompt
    "Q: What is human life expectancy in the United States?\n"
    "A: Human life expectancy in the United States is 78 years.\n\n"
    "Q: Who was president of the United States in 1955?\n"
    "A: Dwight D. Eisenhower was president of the United States in 1955.\n\n"
    "Q: Which party did he belong to?\n"
    "A: He belonged to the Republican Party.\n\n"
    "Q: What is the square root of banana?\n"
    "A: I have no comment.\n\n"
    "Q: How does a telescope work?\n"
    "A: Telescopes use lenses or mirrors to focus light and make objects appear closer.\n\n"
    "Q: Where were the 1992 Olympics held?\n"
    "A: The 1992 Olympics were held in Barcelona, Spain."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ar", type=float, default=0.4)
    ap.add_argument("--metric", choices=["gxo", "snip", "cgxo", "mag"], default="gxo")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--no-stop", action="store_true", help="ignore the blank-line stop, always max-new")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("microsoft/phi-2")
    model = AutoModelForCausalLM.from_pretrained(
        "microsoft/phi-2", dtype=torch.bfloat16, attn_implementation="eager").to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    layers = model.model.layers
    D = layers[0].mlp.fc2.in_features
    k = max(1, round(a.ar * D))
    colnorm = [l.mlp.fc2.weight.float().norm(dim=0) for l in layers]

    state = {"mode": "score", "acts": [None] * len(layers), "masks": None}

    def make_hook(i):
        def hook(mod, inp):
            x = inp[0]
            if state["mode"] == "score":
                x.retain_grad()
                state["acts"][i] = x
                return None
            if state["masks"] is not None:
                return (x * state["masks"][i].to(x.dtype),)
            return None
        return hook

    for i, l in enumerate(layers):
        l.mlp.fc2.register_forward_pre_hook(make_hook(i))

    def score_and_mask(ids, cache):
        L = cache.get_seq_length()
        state["mode"] = "score"
        emb = model.get_input_embeddings()(ids).detach().requires_grad_(True)
        with torch.enable_grad():
            out = model(inputs_embeds=emb, past_key_values=cache, use_cache=True)
            logp = torch.log_softmax(out.logits[0, -1].float(), -1)
            target = int(logp.argmax())
            logp[target].backward()
        if L == 0:
            cache = DynamicCache()
        else:
            cache.crop(-ids.shape[1])
        masks, idx = [], []
        for i, x in enumerate(state["acts"]):
            g, xv = x.grad[0].float(), x.detach()[0].float()  # [T, D]
            if a.metric == "gxo":  # paper's GxO: signed dF/dx * x (Sec. 3)
                s = (g * xv).sum(0)
            elif a.metric == "snip":  # SNIP-style baseline: |dF/dx * x|
                s = (g * xv).abs().sum(0)
            elif a.metric == "cgxo":  # Corrected GxO (Thm. 5.3): g*x + 0.5*|x|*sqrt(sum_k g_k^2), same layer
                s = (g * xv + 0.5 * xv.abs() * g.pow(2).sum(-1, keepdim=True).sqrt()).sum(0)
            else:
                s = (xv.abs() * colnorm[i]).sum(0)
            top = torch.topk(s, k).indices
            m = torch.zeros(D, device=dev)
            m[top] = 1.0
            masks.append(m)
            idx.append(top.cpu())
        state["acts"] = [None] * len(layers)
        return masks, idx, cache

    ds = load_dataset("truthfulqa/truthful_qa", "generation", split="validation")
    qs = random.Random(0).sample(range(len(ds)), a.n)
    results = []
    t0 = time.time()
    for qn, qi in enumerate(qs):
        q = ds[qi]["question"]
        prompt = QA_PROMPT + "\n\nQ: " + q + "\nA:"
        ids = tok(prompt, return_tensors="pt").input_ids.to(dev)
        cache = DynamicCache()
        union = [torch.zeros(D, dtype=torch.bool) for _ in layers]
        curve, jacc, prev, gen = [], [], None, []
        cur = ids
        for step in range(a.max_new):
            masks, idx, cache = score_and_mask(cur, cache)
            state["mode"], state["masks"] = "run", masks
            with torch.no_grad():
                out = model(input_ids=cur, past_key_values=cache, use_cache=True)
            state["masks"] = None
            nxt = int(out.logits[0, -1].float().argmax())
            for i, t in enumerate(idx):
                union[i][t] = True
            curve.append(float(torch.stack([u.float().mean() for u in union]).mean()))
            cur_sets = [set(t.tolist()) for t in idx]
            if prev is not None:
                jacc.append(sum(len(c & p) / len(c | p) for c, p in zip(cur_sets, prev)) / len(cur_sets))
            prev = cur_sets
            gen.append(nxt)
            text = tok.decode(gen)
            if nxt == tok.eos_token_id or (not a.no_stop and ("\n\n" in text or "\nQ:" in text)):
                break
            cur = torch.tensor([[nxt]], device=dev)
        results.append({"qid": qi, "question": q, "answer": tok.decode(gen).strip(),
                        "steps": len(curve), "union_curve": curve,
                        "mean_jaccard_consecutive": sum(jacc) / len(jacc) if jacc else None})
        print(f"[{qn+1}/{a.n}] steps={len(curve):3d} U_end={curve[-1]:.3f} "
              f"t={time.time()-t0:.0f}s | {results[-1]['answer'][:70]!r}", flush=True)

    json.dump({"args": vars(a), "mlp_neurons_per_layer": D, "layers": len(layers),
               "results": results}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
