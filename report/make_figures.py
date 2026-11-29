"""Figures for the HiPEAC report, from the result CSVs in the sten-reproduce repository."""
import csv, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results") + "/"
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "legend.fontsize": 7, "figure.dpi": 300,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True})
FULL, COL = 7.1, 3.45
BLUE, GREY, ORANGE, DGREY = "#1f5fbf", "#9a9a9a", "#e07b39", "#555555"
LV = ["50", "60", "67", "71", "80", "90", "95"]
NM = ["3:6", "2:5", "2:6", "2:7", "1:5", "1:10", "1:20"]
XT = [f"{a}%\n{b}" for a, b in zip(LV, NM)]
ORIG, OURS = "original paper", "our reproduction"

# ---------- Fig. 12: energy ----------
rows = list(csv.DictReader(open(R + "energy.csv")))
lv = sorted({float(r["sparsity"]) for r in rows})
E = lambda m: [float(r["energy"]) for s in lv for r in rows if r["method"] == m and float(r["sparsity"]) == s]
methods = ["unstructured", "n:m", "n:m:g g=16", "n:m:g g=4", "n:m:g g=1", "blocked b=2", "blocked b=4", "blocked b=8"]
labels = ["unstructured", "n:m", "n:m:g, g=16", "n:m:g, g=4", "n:m:g, g=1", "blocked 2x2", "blocked 4x4", "blocked 8x8"]
paper50 = [0.80, 0.76, 0.75, 0.74, 0.72, 0.62, 0.56, 0.53]
fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.75), gridspec_kw={"width_ratios": [1, 1.25]})
ys = list(range(len(methods)))[::-1]
for y, m, l, p in zip(ys, methods, labels, paper50):
    o = E(m)[0]
    a.plot([p, o], [y, y], color="#c8c8c8", lw=2, zorder=1)
    a.scatter(p, y, s=34, facecolor="white", edgecolor=DGREY, lw=1.2, zorder=2, label="original paper" if y == ys[0] else None)
    a.scatter(o, y, s=26, color=BLUE, zorder=3, label="ours" if y == ys[0] else None)
    d = round(o - p, 3)
    a.text(0.835, y, "\u00b10.000" if d == 0 else f"{d:+.3f}", va="center", fontsize=7, color="black" if abs(o - p) > 0.015 else DGREY,
           fontweight="bold" if abs(o - p) > 0.015 else "normal")
a.set_yticks(ys); a.set_yticklabels(labels); a.set_xlim(0.5, 0.86); a.set_ylim(-0.7, 7.7)
a.text(0.835, 7.45, "ours \u2212 paper", fontsize=6.5, color=DGREY, va="bottom")
a.set_xlabel("Energy at 50% sparsity (kept L1 / total L1)"); a.set_title("(a) Original paper vs. ours, 50% sparsity", loc="left", pad=12)
a.legend(loc="upper center", bbox_to_anchor=(0.45, -0.27), ncol=2, frameon=False); a.grid(axis="y", visible=False)
cols = ["#1f5fbf", "#5b8fd9", "#8fb3e6", "#b7cdee", "#e07b39", "#eba574", "#f3cba9"]
base = E("unstructured")
for m, l, c in zip(methods[1:], labels[1:], cols):
    b.plot(range(7), [v / u for v, u in zip(E(m), base)], "-o", color=c, ms=3, lw=1.3, label=l)
b.set_xticks(range(7)); b.set_xticklabels(XT); b.set_ylim(0.4, 1.0)
b.set_ylabel("Energy relative to unstructured"); b.set_title("(b) Ours, all sparsity levels", loc="left", pad=12)
b.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
fig.tight_layout(w_pad=2.5); fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "fig12_energy.pdf")); plt.close(fig)

# ---------- Fig. 15a: GEMM ----------
amd = ([9.6, 10.3, 9.0, 8.3, 7.3, 4.4, 2.8], [20.5, 17.0, 15.9, 14.3, 12.4, 11.4, 11.4])
intel = ([10.0, 8.0, 7.5, 7.0, 5.7, 3.7, 3.3], [13.5, 11.4, 10.3, 9.3, 7.7, 5.8, 5.0])
med = lambda f: [float(r["median_ms"]) for r in csv.DictReader(open(R + f))][1:]
st2, st5 = med("fig15a_sten_avx2.csv"), med("fig15a_sten_avx512.csv")
ds, ds2 = med("fig15a_deepsparse.csv"), med("fig15a_deepsparse_avx2.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.85))
a.plot(range(7), st2, "-o", color=BLUE, ms=3, lw=1.4, label="STen, AVX2 kernel")
a.plot(range(7), st5, "--s", color=BLUE, ms=3, lw=1.0, mfc="white", label="STen, AVX-512 kernel")
a.plot(range(7), ds, "-o", color=ORANGE, ms=3, lw=1.4, label="DeepSparse, own choice (AVX-512)")
a.plot(range(7), ds2, "--s", color=ORANGE, ms=3, lw=1.0, mfc="white", label="DeepSparse, forced AVX2")
a.set_ylim(0, 36); a.set_xticks(range(7)); a.set_xticklabels(LV); a.set_xlabel("Sparsity [%]"); a.set_ylabel("Time [ms]")
a.set_title("(a) Our reproduction: time per GEMM (lower is better)", loc="left")
a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, columnspacing=1.0)
a.text(6.0, 33.5, "dense PyTorch: 42\u201346 ms (off scale)", fontsize=6.5, color=DGREY, ha="right")
b.plot(range(7), [d / s for s, d in zip(*amd)], "--o", color=GREY, ms=3, lw=1.2, label=ORIG + ", EPYC 7742 (64 cores)")
b.plot(range(7), [d / s for s, d in zip(*intel)], ":s", color=GREY, ms=3, lw=1.2, label=ORIG + ", Xeon Gold 6130 (16 cores)")
b.plot(range(7), [d / s for s, d in zip(st2, ds2)], "-o", color=BLUE, ms=3, lw=1.6, label=OURS + ", Ryzen 7 7840HS (8 cores)")
b.axhline(1, color=DGREY, lw=0.8, ls="-"); b.text(6.3, 1.06, "equal speed", fontsize=6.5, color=DGREY, ha="right")
b.text(3.0, 0.15, "below 1: DeepSparse faster", fontsize=6.5, color=ORANGE, ha="center"); b.text(2.0, 3.6, "above 1: STen faster", fontsize=6.5, color=DGREY, ha="center")
b.set_ylim(0, 4.5); b.set_xticks(range(7)); b.set_xticklabels(LV); b.set_xlabel("Sparsity [%]"); b.set_ylabel("DeepSparse time / STen time")
b.set_title("(b) Who is faster? (paper values read from its plot)", loc="left")
b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)
fig.tight_layout(w_pad=2.5); fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "fig15a_spmm.pdf")); plt.close(fig)
print("ratio ours", [round(d / s, 2) for s, d in zip(st2, ds2)])

# ---------- Fig. 15b: BERT ----------
paper = [2.30, 2.39, 2.35, 2.54, 2.68, 3.02, 3.19]
r1 = [r for r in csv.DictReader(open(R + "bert_base_run1.csv"))]
r2 = [r for r in csv.DictReader(open(R + "bert_base_run2_merged.csv"))]
s1 = [float(r["speedup"]) for r in r1 if r["format"] != "dense"]; s2 = [float(r["speedup"]) for r in r2 if r["format"] != "dense"]
ours = [(x + y) / 2 for x, y in zip(s1, s2)]
fig, (a, b) = plt.subplots(1, 2, figsize=(FULL, 2.85), gridspec_kw={"width_ratios": [1.15, 1]})
a.plot(range(7), paper, "--o", color=GREY, ms=3.5, lw=1.3, label=ORIG + " (read from plot)")
a.errorbar(range(7), ours, yerr=[[o - min(x, y) for o, x, y in zip(ours, s1, s2)], [max(x, y) - o for o, x, y in zip(ours, s1, s2)]],
           fmt="-o", color=BLUE, ms=3.5, lw=1.6, capsize=2, label=OURS + " (mean of 2 runs)")
for i in (0, 6):
    a.annotate(f"{paper[i]:.2f}x", (i, paper[i]), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=6.5, color=DGREY)
    a.annotate(f"{ours[i]:.2f}x", (i, ours[i]), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=6.5, color=BLUE)
a.axhline(1, color=DGREY, lw=0.8); a.text(0.0, 0.8, "1x = dense PyTorch", fontsize=6.5, color=DGREY)
a.set_ylim(0, 3.7); a.set_xticks(range(7)); a.set_xticklabels([f"{x}\n{y}:4" for x, y in zip(LV, NM)])
a.set_xlabel("Sparsity [%] and n:m:g format"); a.set_ylabel("Speedup over dense PyTorch")
a.set_title("(a) End-to-end speedup", loc="left")
a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2)
get = lambda rows, f, k: next(float(r[k]) for r in rows if r["format"] == f)
cases = [("dense", "dense"), ("50%", "3:6:4"), ("90%", "1:10:4"), ("95%", "1:20:4")]
paper_lin = {"dense": None, "3:6:4": 0.51, "1:10:4": 0.22, "1:20:4": 0.17}
xs, w = [], 0.36
for i, (lab, f) in enumerate(cases):
    lin, oth = get(r1, f, "linear_s"), get(r1, f, "other_s")
    b.bar(i + w / 2, lin, w, color=BLUE, label="linear layers (sparse)" if i == 0 else None)
    b.bar(i + w / 2, oth, w, bottom=lin, color="#a9c4ec", label="everything else" if i == 0 else None)
    if paper_lin[f] is not None:
        b.bar(i - w / 2, paper_lin[f], w, color=DGREY, label="paper: linear layers" if i == 1 else None)
        b.bar(i - w / 2, 0.73, w, bottom=paper_lin[f], color="#cfcfcf", label="paper: everything else" if i == 1 else None)
    else:
        b.bar(i - w / 2, 2.87, w, color="#cfcfcf", hatch="///", edgecolor="white", lw=0, label="paper: dense (no split given)")
b.set_xticks(range(4)); b.set_xticklabels([l for l, _ in cases])
b.set_ylabel("Time per batch [s]"); b.set_title("(b) Time split (left bar: paper, right bar: ours)", loc="left")
hs, ls = b.get_legend_handles_labels()
order = [ls.index(x) for x in ("linear layers (sparse)", "everything else", "paper: linear layers", "paper: everything else", "paper: dense (no split given)")]
b.legend([hs[k] for k in order], ["ours: linear layers", "ours: everything else", "paper: linear layers", "paper: everything else", "paper: dense (no split given)"],
         frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=6.5)
b.text(-0.18, 2.93, "2.87 s", fontsize=6.3, color=DGREY, ha="center", va="bottom"); b.set_ylim(0, 3.4)
fig.tight_layout(w_pad=2.5); fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "fig15b_bert.pdf")); plt.close(fig)

# ---------- Fig. 14 ----------
rows = list(csv.DictReader(open(R + "fig14/merged.csv")))
lab = [r["config"].replace("-", " ") for r in rows]
pt, stn, sp, step = ([float(r[k]) for r in rows] for k in ("pytorch_s", "sten_s", "sparsification_s", "step_s"))
cap = 1.6
fig, ax = plt.subplots(figsize=(COL, 2.6))
for i in range(len(rows)):
    ax.bar(i, pt[i], color="#bdbdbd", label="PyTorch (normal training)" if i == 0 else None)
    ax.bar(i, stn[i], bottom=pt[i], color=BLUE, label="STen overhead" if i == 0 else None)
    s = min(sp[i], cap - pt[i] - stn[i])
    ax.bar(i, s, bottom=pt[i] + stn[i], color=ORANGE, label="mask computation" if i == 0 else None,
           hatch="////" if sp[i] > s else None, edgecolor="white" if sp[i] > s else None, lw=0)
    if step[i] > cap:
        ax.text(i + 0.45, cap + 0.03, f"{step[i]:.0f} s per step\n(mask {sp[i]:.0f} s, bar cut)", ha="right", fontsize=6.3)
    else:
        ax.text(i, step[i] + 0.03, f"{step[i]/step[0]:.2f}x", ha="center", fontsize=6.5)
ax.set_xticks(range(len(rows))); ax.set_xticklabels(lab, rotation=30, ha="right")
ax.set_ylim(0, cap + 0.25); ax.set_ylabel("Time per step [s]")
ax.legend(frameon=False, loc="upper left", ncol=1, fontsize=6.3, handlelength=1)

fig.tight_layout(); fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "fig14_training.pdf")); plt.close(fig)
