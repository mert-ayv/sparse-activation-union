"""Summarise union runs and plot U(N) against the Table 5 break-even lines (Phi-2, TruthfulQA; linear interpolation)."""
import json, glob, os, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BE_LAT, BE_MEM = 0.53, 0.65  # break-even AR from Table 5 (Phi-2, TruthfulQA), linear interpolation
here = os.path.dirname(os.path.abspath(__file__))
rows = []
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for f in sorted(glob.glob(os.path.join(here, "results", "*.json"))):
    name = os.path.basename(f)[:-5]
    if name.startswith("smoke"):
        continue
    d = json.load(open(f))
    R = d["results"]
    ar = d["args"]["ar"]
    steps = [r["steps"] for r in R]
    u_end = [r["union_curve"][-1] for r in R]

    def first_cross(th):
        xs = [next((i + 1 for i, u in enumerate(r["union_curve"]) if u >= th), None) for r in R]
        xs = [x for x in xs if x is not None]
        return (st.median(xs) if xs else None), len(xs)

    lat_n, lat_k = first_cross(BE_LAT)
    mem_n, mem_k = first_cross(BE_MEM)
    jac = [r["mean_jaccard_consecutive"] for r in R if r["mean_jaccard_consecutive"] is not None]
    rows.append((name, ar, d["args"]["metric"], len(R), st.median(steps), min(steps), max(steps),
                 st.median(u_end), min(u_end), lat_n, lat_k, mem_n, mem_k, st.mean(jac) if jac else None))
    L = max(steps)
    mean_curve = []
    for i in range(L):
        vals = [r["union_curve"][i] for r in R if len(r["union_curve"]) > i]
        if len(vals) < max(3, len(R) // 4):
            break
        mean_curve.append(st.mean(vals))
    ax.plot(range(1, len(mean_curve) + 1), mean_curve, label=f"{name} (n={len(R)})")

ax.axhline(BE_LAT, ls="--", c="k", lw=1)
ax.axhline(BE_MEM, ls=":", c="k", lw=1)
ax.text(1, BE_LAT + 0.01, "latency break-even ~53%", fontsize=8)
ax.text(1, BE_MEM + 0.01, "memory break-even ~65%", fontsize=8)
ax.set_xscale("log")
ax.set_xlabel("forward passes in the session (1 = prompt prefill)")
ax.set_ylabel("union of MLP masks U(N)")
ax.set_ylim(0, 1.02)
ax.legend(fontsize=7, loc="lower right")
ax.set_title("Phi-2, TruthfulQA: weights a session needs vs Table 5 break-even", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(here, "union-phi2.png"), dpi=200)

hdr = ("run", "AR", "metric", "n", "steps med", "min", "max", "U_end med", "U_end min",
       "N>53% med", "#crossed", "N>65% med", "#crossed", "Jaccard t,t+1")
print("| " + " | ".join(hdr) + " |")
print("|" + "---|" * len(hdr))
for r in rows:
    print("| " + " | ".join("-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v)) for v in r) + " |")
