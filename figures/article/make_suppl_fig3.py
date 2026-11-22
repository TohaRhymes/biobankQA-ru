"""Suppl. Fig. 3 (рис. 3 приложений): тепловая карта Δ = RAG − closed-book по пяти критериям, 11 моделей.
Данные: ../../expected/appendix_mode_deltas.csv. Запуск: python make_suppl_fig3.py  (из этой папки)
Выход: Suppl_Fig_3.png (300 dpi), Suppl_Fig_3.svg."""
import csv, pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm

D = pathlib.Path(__file__).parent
fam = next((f for f in ("Arial", "Helvetica", "DejaVu Sans") if any(f == x.name for x in fm.fontManager.ttflist)), "DejaVu Sans")
plt.rcParams.update({"font.family": fam, "svg.fonttype": "none", "axes.unicode_minus": True})

AXES = ["completeness", "safety", "sop_applicability", "no_uncertainty", "hallucination_severity"]
LABEL = ["Полнота", "Безопасность", "Применимость\nв формате СОП", "Признание\nнеопределённости", "Тяжесть\nгаллюцинаций\n(меньше — лучше)"]
rows = list(csv.DictReader((D / ".." / ".." / "expected" / "appendix_mode_deltas.csv").open()))
short = lambda m: m.split("/")[-1].replace("-latest", "").replace("/latest", "") if "/" in m and m.split("/")[0] in ("deepseek", "qwen") else m.replace("/latest", "")
short = lambda m: m.replace("deepseek/", "").replace("qwen/", "").replace("/latest", "")
models = sorted({r["model"] for r in rows}, key=lambda m: short(m).lower())
val = {(r["model"], r["axis"]): float(r["delta"]) for r in rows}
M = np.array([[val[(m, a)] for a in AXES] for m in models])
fmt = lambda v: ("+" if v >= 0.005 else "−" if v <= -0.005 else "") + f"{abs(v):.2f}".replace(".", ",")

fig, ax = plt.subplots(figsize=(9.0, 5.6), dpi=300)
lim = 1.75
im = ax.imshow(M, cmap="coolwarm", vmin=-lim, vmax=lim, aspect="auto")
ax.set_xticks(range(5), LABEL, fontsize=8.5)
ax.xaxis.tick_top()
ax.set_yticks(range(len(models)), [short(m) for m in models], fontsize=9.5)
ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, fmt(M[i, j]), ha="center", va="center", fontsize=9, color="white" if abs(M[i, j]) > 1.0 else "#111111")
ax.set_xticks(np.arange(-.5, 5, 1), minor=True); ax.set_yticks(np.arange(-.5, len(models), 1), minor=True)
ax.grid(which="minor", color="white", lw=1.5); ax.tick_params(which="minor", length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
cb.set_label("Δ = RAG − closed-book (баллы рубрики)", fontsize=9)
cb.ax.tick_params(labelsize=8.5)
cb.set_ticks([-1.5, -1, -0.5, 0, 0.5, 1, 1.5]); cb.set_ticklabels(["−1,5", "−1", "−0,5", "0", "0,5", "1", "1,5"])
fig.tight_layout()
fig.savefig(D / "Suppl_Fig_3.png", dpi=300)
fig.savefig(D / "Suppl_Fig_3.svg")
print("font:", fam, M.shape)
