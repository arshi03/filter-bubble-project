"""Draws the five figures from the small tables in results/. Usage: python make_figures.py"""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd, numpy as np
from matplotlib.patches import FancyBboxPatch, Circle
H = Path(__file__).parent; R, F = H / "results", H / "figures"; F.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": .03, "legend.frameon": False, "axes.titlelocation": "left"})
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#C4570A", "#00795A", "#8A8A8A"
save = lambda fig, n: (fig.savefig(F / n), plt.close(fig))

# 1. The feedback loop
fig, ax = plt.subplots(figsize=(3.4, 2.5)); ax.set_xlim(0, 10); ax.set_ylim(0, 7.4); ax.axis("off")
def box(x, y, t, c): ax.add_patch(FancyBboxPatch((x, y), 3.7, 1.5, boxstyle="round,pad=.02,rounding_size=.2", fc=c, ec="#444444", lw=.8)); ax.text(x + 1.85, y + .75, t, ha="center", va="center", fontsize=7.6)
box(.2, 5.6, "1. System shows\na short list", "#DCE9F5"); box(6.1, 5.6, "2. User clicks\nsomething on it", "#FFF1D6"); box(6.1, .4, "3. Click is saved\nas new data", "#E3F1EA"); box(.2, .4, "4. System learns\nfrom that data", "#F6DFDC")
for a, b in (((3.95, 6.35), (6.05, 6.35)), ((7.95, 5.55), (7.95, 1.98)), ((6.05, 1.15), (3.95, 1.15)), ((2.05, 1.95), (2.05, 5.55))): ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color="#444444", lw=1.3))
ax.text(5, 3.75, "A small imbalance\ncan grow a little\nin every round", ha="center", va="center", fontsize=8, weight="bold"); save(fig, "fig1_feedback_loop.png")

# 2. Two kinds of bubble
fig, axs = plt.subplots(1, 2, figsize=(3.4, 1.85), gridspec_kw=dict(wspace=.08)); P = [(-.62, .55), (.62, .55), (0, -.55)]; col = [BLUE, ORANGE, GREEN]
for ax, t in zip(axs, ("Personal bubbles", "One shared bubble")):
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-1.3, 1.3); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(t, loc="center")
for (x, y), c, n in zip(P, col, ("Asha\nHorror", "Ravi\nComedy", "Meera\nDrama")):
    axs[0].add_patch(Circle((x, y), .52, fc=c, alpha=.18, ec=c, lw=1.2)); axs[0].text(x, y, n, ha="center", va="center", fontsize=7.2)
axs[1].add_patch(Circle((0, 0), 1.12, fc=GREY, alpha=.18, ec="#555555", lw=1.2)); axs[1].text(0, 0, "Same popular\nfilms", ha="center", va="center", fontsize=8, weight="bold")
for x, y, n in ((-.55, .6, "Asha"), (.55, .6, "Ravi"), (0, -.68, "Meera")): axs[1].text(x, y, n, ha="center", va="center", fontsize=7.2)
save(fig, "fig2_two_bubbles.png")

# 3. Share of popular films, both datasets
DATA = {"MovieLens": "MovieLens (1997\u201398)", "MovieTweetings": "MovieTweetings (2013\u201321)"}
names = ["Users' own likes", "Similar users", "Similar users, 3 places reserved"]; y = np.arange(3)
fig, axs = plt.subplots(2, 1, figsize=(3.4, 3.0), sharex=True, gridspec_kw=dict(hspace=.3))
for ax, (d, title) in zip(axs, DATA.items()):
    v = pd.read_csv(R / d / "part_a_lists.csv", index_col=0).popular_share[names]; ax.barh(y, v, color=[GREY, BLUE, GREEN], height=.64); ax.invert_yaxis(); ax.set_xlim(0, 112); ax.set_title(title)
    for i, k in enumerate(v): ax.text(k + 1.5, i, f"{k:.0f}%", va="center", fontsize=8, weight="bold")
    ax.set_yticks(y, ["Liked by users\nthemselves", "Recommended", "Recommended,\n3 places reserved"]); ax.set_xticks([0, 25, 50, 75, 100]); ax.tick_params(axis="y", length=0)
axs[1].set_xlabel("Share of popular films (%)"); save(fig, "fig3_popular_share.png")

# 4. Genres (MovieLens)
g = pd.read_csv(R / "MovieLens" / "part_a_genres.csv", index_col=0)[names[:2]]; g = g[g.iloc[:, 0] >= 9].sort_values(names[0], ascending=False); y = np.arange(len(g))
fig, ax = plt.subplots(figsize=(3.4, 2.9)); ax.barh(y - .19, g.iloc[:, 0], .37, color=GREY, label="Users' own likes"); ax.barh(y + .19, g.iloc[:, 1], .37, color=BLUE, label="Recommended"); ax.invert_yaxis()
for i, (p, q) in enumerate(g.to_numpy()): ax.text(p + .7, i - .19, f"{p:.0f}", va="center", fontsize=7); ax.text(q + .7, i + .19, f"{q:.0f}", va="center", fontsize=7)
ax.set_yticks(y, g.index); ax.set_xlabel("Films that have this genre (%)"); ax.legend(loc="lower right", fontsize=7.4); ax.tick_params(axis="y", length=0); save(fig, "fig4_genres.png")

# 5. Simulated loop, both datasets
fig, axs = plt.subplots(1, 2, figsize=(3.4, 2.1), gridspec_kw=dict(wspace=.5))
for ax, d in zip(axs, DATA):
    b = pd.read_csv(R / d / "part_b_loop.csv")
    for s, c, m, ls in (("Never updated", GREY, "s", "--"), ("Learns from clicks", BLUE, "o", "-")):
        q = b[b.system == s]; e = q.films_clicked_so_far.iloc[-1]; ax.plot(q["round"], q.films_clicked_so_far, color=c, marker=m, ms=2.8, ls=ls, lw=1.4, label=s); ax.text(10.5, e, f"{e:.0f}", va="center", fontsize=8, weight="bold")
    ax.set_title(d); ax.set_xlim(.5, 11); ax.set_ylim(0, None); ax.set_xticks([1, 5, 10]); ax.set_xlabel("Simulated round")
axs[0].set_ylabel("Different films\nclicked so far"); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(.5, -.28)); save(fig, "fig5_simulation.png")
