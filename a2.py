"""
ECO346 Assignment 2 (Fall 2026) - FA24-BED-033
Countries: Brazil (focus), South Africa, Costa Rica, Morocco, Greece + Pakistan (benchmark)

Run from the repository root:   python code/a2.py
Data are read directly from the course repository (no local copies).
Figures are written to figures/ as SVG; key numbers are printed to the console.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from statsmodels.tsa.filters.hp_filter import hpfilter

BASE = "https://raw.githubusercontent.com/rafi-amiruddin/DVTE/main/data/"
FIG = Path(__file__).resolve().parent.parent / "figures"
FIG.mkdir(exist_ok=True)

MINE = ["BRA", "ZAF", "CRI", "MAR", "GRC", "PAK"]
FOCUS = "BRA"
NAMES = {"BRA": "Brazil", "ZAF": "South Africa", "CRI": "Costa Rica",
         "MAR": "Morocco", "GRC": "Greece", "PAK": "Pakistan"}
COLORS = {"BRA": "#1b9e77", "ZAF": "#d95f02", "CRI": "#7570b3",
          "MAR": "#e7298a", "GRC": "#1f78b4", "PAK": "#666666"}

plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "svg.fonttype": "none"})

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
wdi = pd.read_csv(BASE + "wdi_multi.csv")
mpd = pd.read_csv(BASE + "mpd2023.csv")

IND = ["gdppc_ppp", "life_exp", "u5mr", "ter_gross", "internet",
       "lfp_female", "fertility", "urban"]

# Cross-section: latest non-missing value 2019-2024 for each indicator
w = wdi[(wdi.year >= 2019) & (wdi.year <= 2024)].sort_values("year")
cs = w.groupby("iso3")[IND].last().dropna()
print("Cross-section countries:", len(cs))          # 137
assert len(cs) == 137

# Panel: 1950-2022, complete gdppc, drop overlapping former states
p = mpd[(mpd.year >= 1950) & (mpd.year <= 2022)].dropna(subset=["gdppc"])
n_years = p.groupby("countrycode").year.nunique()
keep = n_years[n_years == 73].index.difference(["RUS", "SUN", "CSK", "YUG"])
panel = (p[p.countrycode.isin(keep)]
         .pivot(index="year", columns="countrycode", values="gdppc"))
print("Panel countries:", panel.shape[1])            # 141
assert panel.shape[1] == 141
assert set(MINE) <= set(cs.index) and set(MINE) <= set(panel.columns)

# ---------------------------------------------------------------------------
# Question 1: three indices and ranks
# ---------------------------------------------------------------------------
GOAL = {  # indicator: (min, max); u5mr reversed by putting 200 as min
    "gdppc_ppp": (np.log(100), np.log(75000)),
    "life_exp": (20, 85),
    "u5mr": (200, 0),
    "ter_gross": (0, 100),
    "internet": (0, 100),
    "lfp_female": (0, 100),
}
scores = pd.DataFrame(index=cs.index)
for k, (lo, hi) in GOAL.items():
    x = np.log(cs[k]) if k == "gdppc_ppp" else cs[k]
    scores[k] = ((x - lo) / (hi - lo)).clip(0, 1)

FIVE = ["gdppc_ppp", "life_exp", "u5mr", "ter_gross", "internet"]
idx = pd.DataFrame(index=cs.index)
idx["I1"] = scores[FIVE].mean(axis=1)
idx["I2"] = np.exp(np.log(scores[FIVE]).mean(axis=1))   # geometric mean
idx["I3"] = scores[FIVE + ["lfp_female"]].mean(axis=1)
ranks = idx.rank(ascending=False, method="min").astype(int)

print("\nQ1 ranks of my six countries (out of 137):")
print(ranks.loc[MINE].rename(index=NAMES))
print("Mean absolute rank change, my six: I1->I2 =",
      (ranks.loc[MINE, "I2"] - ranks.loc[MINE, "I1"]).abs().mean(),
      " I1->I3 =", (ranks.loc[MINE, "I3"] - ranks.loc[MINE, "I1"]).abs().mean())
print("Mean absolute rank change, all 137: I1->I2 =",
      round((ranks.I2 - ranks.I1).abs().mean(), 2),
      " I1->I3 =", round((ranks.I3 - ranks.I1).abs().mean(), 2))

# Figure 1: slopegraph of ranks
def spread(vals, gap):
    """Nudge label positions apart so they are at least `gap` units apart."""
    out, prev = {}, -np.inf
    for k, v in sorted(vals.items(), key=lambda kv: kv[1]):
        out[k] = max(v, prev + gap)
        prev = out[k]
    return out


fig, ax = plt.subplots(figsize=(7, 6))
xs = [0, 1, 2]
yl = spread({c: ranks.loc[c, "I1"] for c in MINE}, 4.5)
ym = spread({c: ranks.loc[c, "I2"] for c in MINE}, 4.5)
yr = spread({c: ranks.loc[c, "I3"] for c in MINE}, 4.5)
for c in MINE:
    r = ranks.loc[c, ["I1", "I2", "I3"]].values
    lw = 3 if c == FOCUS else 1.8
    fw = "bold" if c == FOCUS else "normal"
    ax.plot(xs, r, marker="o", color=COLORS[c], lw=lw)
    ax.text(-0.06, yl[c], f"{NAMES[c]}  {r[0]}", ha="right", va="center",
            color=COLORS[c], fontweight=fw)
    ax.text(2.06, yr[c], f"{r[2]}  {NAMES[c]}", ha="left", va="center",
            color=COLORS[c], fontweight=fw)
    ax.text(1.04, ym[c] - 1.5, f"{r[1]}", ha="left", va="bottom", color=COLORS[c],
            fontsize=8, fontweight=fw)
ax.invert_yaxis()
ax.set_xlim(-0.9, 2.9)
ax.set_xticks(xs, ["I1\nArithmetic, 5 scores", "I2\nGeometric, 5 scores",
                   "I3\nArithmetic, 6 scores\n(+ women's LFP)"])
ax.set_ylabel("World rank (1 = highest, of 137)")
ax.spines["bottom"].set_visible(False)
ax.tick_params(axis="x", length=0)
ax.set_title("Figure 1. World ranks of six countries under three development indices",
             loc="left", fontsize=11)
fig.text(0.01, 0.01, "Source: World Development Indicators, latest value 2019-2024. "
         "Brazil (focus) in bold.", fontsize=8, color="grey")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(FIG / "fig1_slopegraph_ranks.svg")
plt.close(fig)

# ---------------------------------------------------------------------------
# Question 2: Spearman heatmap and country profiles
# ---------------------------------------------------------------------------
cs2 = cs.copy()
cs2["gdppc_ppp"] = np.log(cs2["gdppc_ppp"])
rho = cs2.corr(method="spearman")

# order by hierarchical clustering on distance 1 - rho
dist = squareform(1 - rho.values, checks=False)
order = rho.columns[leaves_list(linkage(dist, method="average"))]
rho_o = rho.loc[order, order]

LABEL = {"gdppc_ppp": "log GDP pc (PPP)", "life_exp": "Life expectancy",
         "u5mr": "Under-5 mortality", "ter_gross": "Tertiary enrolment",
         "internet": "Internet use", "lfp_female": "Women's LFP",
         "fertility": "Fertility", "urban": "Urban share"}

mean_abs = (rho.abs().sum() - 1) / (len(rho) - 1)
print("\nQ2 mean |Spearman rho| with the other seven indicators:")
print(mean_abs.sort_values().round(3))
print("Least correlated:", mean_abs.idxmin())
print("\nSpearman correlation matrix:\n", rho_o.round(2))

fig, ax = plt.subplots(figsize=(7.5, 6.5))
im = ax.imshow(rho_o.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(order)), [LABEL[c] for c in order], rotation=40, ha="right")
ax.set_yticks(range(len(order)), [LABEL[c] for c in order])
for i in range(len(order)):
    for j in range(len(order)):
        v = rho_o.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                color="white" if abs(v) > 0.6 else "black")
ax.spines[:].set_visible(False)
cb = fig.colorbar(im, ax=ax, shrink=0.8)
cb.set_label("Spearman rank correlation")
ax.set_title("Figure 2a. Rank correlations among eight indicators (137 countries)",
             loc="left", fontsize=11)
fig.text(0.01, 0.01, "Rows and columns ordered by hierarchical clustering "
         "(distance = 1 - rho). Source: WDI.", fontsize=8, color="grey")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(FIG / "fig2a_spearman_heatmap.svg")
plt.close(fig)

# Figure 2b: small multiples, one panel per country
SIX = ["gdppc_ppp", "life_exp", "u5mr", "ter_gross", "internet", "lfp_female"]
SHORT = ["GDP pc\n(log)", "Life\nexp.", "U5 surv.\n(rev.)", "Tertiary", "Internet", "Women's\nLFP"]
world_med = scores[SIX].median()
print("\nQ2 goalpost scores of my six countries:")
print(scores.loc[MINE, SIX].rename(index=NAMES).round(3))
print("World median:", world_med.round(3).to_dict())

fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), sharex=True, sharey=True)
for ax, c in zip(axes.flat, MINE):
    ax.bar(range(6), scores.loc[c, SIX], color=COLORS[c], width=0.65)
    ax.scatter(range(6), world_med, marker="_", s=300, color="black", zorder=3,
               label="World median (137)")
    ax.set_title(f"{NAMES[c]}  (I1 rank {ranks.loc[c, 'I1']})", loc="left",
                 color=COLORS[c], fontweight="bold" if c == FOCUS else "normal")
    ax.set_ylim(0, 1)
    ax.set_xticks(range(6), SHORT, fontsize=8)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
for ax in axes[:, 0]:
    ax.set_ylabel("Goalpost score (0-1)")
axes[0, 0].legend(loc="upper right", fontsize=8, frameon=False)
fig.suptitle("Figure 2b. Profiles of six countries on the six goalpost scores",
             x=0.01, ha="left", fontsize=11)
fig.text(0.01, 0.01, "Bars: country score; black tick: world median. "
         "Under-5 mortality reversed so higher = better. Source: WDI.",
         fontsize=8, color="grey")
fig.tight_layout(rect=(0, 0.03, 1, 0.96))
fig.savefig(FIG / "fig2b_profiles_small_multiples.svg")
plt.close(fig)

# ---------------------------------------------------------------------------
# Question 3: focus country, four views
# ---------------------------------------------------------------------------
BASE_YEAR = 1980
y = panel[FOCUS]
ly = np.log(y)
ma5 = ly.rolling(5, center=True).mean()
_, hp_trend = hpfilter(ly, lamb=100)
growth = 100 * (ly.loc[2022] - ly.loc[1950]) / 72
print(f"\nQ3 {NAMES[FOCUS]}: gdppc 1950 = {y.loc[1950]:.0f}, 2022 = {y.loc[2022]:.0f}")
print(f"Average annual growth 1950-2022 = {growth:.2f}%")
print(f"Base year = {BASE_YEAR}; index 2022 = {100 * y.loc[2022] / y.loc[BASE_YEAR]:.1f}")
print("Last years (log): MA5 vs HP vs actual")
print(pd.DataFrame({"log_y": ly, "MA5": ma5, "HP": hp_trend}).loc[2015:2022].round(4))

fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
a, b, c_, d = axes.flat
a.plot(y.index, y, color=COLORS[FOCUS], lw=2)
a.set_title("(a) Level, linear axis", loc="left")
a.set_ylabel("GDP per capita (2011 int. $)")

b.plot(y.index, y, color=COLORS[FOCUS], lw=2)
b.set_yscale("log")
b.set_yticks([2000, 4000, 8000, 16000], ["2,000", "4,000", "8,000", "16,000"])
b.minorticks_off()
b.set_title("(b) Level, log axis", loc="left")

ix = 100 * y / y.loc[BASE_YEAR]
c_.plot(ix.index, ix, color=COLORS[FOCUS], lw=2)
c_.axhline(100, color="grey", lw=0.8, ls="--")
c_.axvline(BASE_YEAR, color="grey", lw=0.8, ls=":")
c_.set_title(f"(c) Index, {BASE_YEAR} = 100", loc="left")
c_.set_ylabel("Index")

d.plot(ly.index, ly, color="#bbbbbb", lw=1.5, label="log GDP per capita")
d.plot(ma5.index, ma5, color=COLORS[FOCUS], lw=2, label="Centred 5-year MA")
d.plot(hp_trend.index, hp_trend, color="black", lw=1.6, ls="--", label="HP trend (λ = 100)")
d.set_title("(d) log GDP per capita with MA(5) and HP trend", loc="left")
d.set_ylabel("ln GDP per capita")
d.legend(frameon=False, fontsize=8, loc="upper left")
for ax in axes.flat:
    ax.set_xlim(1950, 2022)
    ax.grid(color="#eeeeee", lw=0.6)
fig.suptitle(f"Figure 3. {NAMES[FOCUS]}: GDP per capita 1950-2022, four views",
             x=0.01, ha="left", fontsize=11)
fig.text(0.01, 0.01, "Source: Maddison Project Database 2023.", fontsize=8, color="grey")
fig.tight_layout(rect=(0, 0.03, 1, 0.96))
fig.savefig(FIG / "fig3_brazil_four_views.svg")
plt.close(fig)

# ---------------------------------------------------------------------------
# Question 4: trajectories, event time, sigma convergence
# ---------------------------------------------------------------------------
# 4a spaghetti plot
fig, ax = plt.subplots(figsize=(10, 6.5))
for c in panel.columns:
    if c not in MINE:
        ax.plot(panel.index, panel[c], color="#cccccc", lw=0.5, alpha=0.7)
ends = {}
for c in MINE:
    ax.plot(panel.index, panel[c], color=COLORS[c], lw=2.6 if c == FOCUS else 1.8)
    ends[c] = panel.loc[2022, c]
# spread end labels so they do not overlap (in log space)
lab = sorted(ends.items(), key=lambda kv: kv[1])
pos, prev = {}, -np.inf
for c, v in lab:
    lv = max(np.log10(v), prev + 0.075)
    pos[c], prev = lv, lv
for c, v in ends.items():
    ax.annotate(NAMES[c], xy=(2022, v), xytext=(2024, 10 ** pos[c]),
                va="center", color=COLORS[c], fontweight="bold" if c == FOCUS else "normal",
                arrowprops=dict(arrowstyle="-", color=COLORS[c], lw=0.6))
ax.set_yscale("log")
ax.set_yticks([500, 1000, 2000, 5000, 10000, 20000, 50000, 100000],
              ["500", "1,000", "2,000", "5,000", "10,000", "20,000", "50,000", "100,000"])
ax.minorticks_off()
ax.set_xlim(1950, 2036)
ax.set_xticks(range(1950, 2030, 10))
ax.set_ylabel("GDP per capita (2011 int. $, log scale)")
ax.set_title("Figure 4a. GDP per capita trajectories of 141 countries, 1950-2022",
             loc="left", fontsize=11)
fig.text(0.01, 0.01, "Grey: the other 135 countries. Source: Maddison Project Database 2023.",
         fontsize=8, color="grey")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(FIG / "fig4a_trajectories.svg")
plt.close(fig)

# 4b event time
dbl = {}
for c in MINE:
    s = panel[c]
    hit = s[s >= 2 * s.loc[1950]]
    dbl[c] = int(hit.index[0]) if len(hit) else None
print("\nQ4 doubling years:", {NAMES[k]: v for k, v in dbl.items()})

fig, ax = plt.subplots(figsize=(9, 6))
for c in MINE:
    t0 = dbl[c]
    s = panel[c]
    win = s.loc[max(1950, t0 - 10):min(2022, t0 + 25)]
    t = win.index - t0
    ax.plot(t, 100 * win / s.loc[t0], color=COLORS[c], lw=2.6 if c == FOCUS else 1.8)
    ax.text(t[-1] + 0.4, 100 * win.iloc[-1] / s.loc[t0], f"{NAMES[c]} ({t0})",
            color=COLORS[c], va="center", fontsize=9,
            fontweight="bold" if c == FOCUS else "normal")
ax.axvline(0, color="grey", lw=0.8, ls="--")
ax.axhline(100, color="grey", lw=0.8, ls="--")
ax.set_xlim(-10, 33)
ax.set_xticks(range(-10, 26, 5))
ax.set_xlabel("Years since GDP per capita first reached twice its 1950 level (t = 0)")
ax.set_ylabel("GDP per capita index (t = 0 = 100)")
ax.set_title("Figure 4b. Event time: growth around each country's doubling year",
             loc="left", fontsize=11)
fig.text(0.01, 0.01, "Doubling year in brackets. Window t = -10 to +25, cut at 1950 and 2022. "
         "Source: Maddison 2023.", fontsize=8, color="grey")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(FIG / "fig4b_event_time.svg")
plt.close(fig)

# 4c sigma convergence (sample SD, ddof = 1)
lp = np.log(panel)
sd_mine = lp[MINE].std(axis=1, ddof=1)
sd_world = lp.std(axis=1, ddof=1)
print(f"SD of log GDP pc, my six: 1950 = {sd_mine.loc[1950]:.2f}, 2022 = {sd_mine.loc[2022]:.2f}")
print(f"SD of log GDP pc, all 141: 1950 = {sd_world.loc[1950]:.2f}, 2022 = {sd_world.loc[2022]:.2f}")
print("(population SD, ddof=0, my six: 1950 = "
      f"{lp[MINE].std(axis=1, ddof=0).loc[1950]:.2f}, 2022 = {lp[MINE].std(axis=1, ddof=0).loc[2022]:.2f})")

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.plot(sd_world.index, sd_world, color="black", lw=2)
ax.plot(sd_mine.index, sd_mine, color=COLORS[FOCUS], lw=2)
ax.text(2023, sd_world.loc[2022], "All 141 countries", va="center")
ax.text(2023, sd_mine.loc[2022], "My six countries", va="center", color=COLORS[FOCUS])
ax.set_xlim(1950, 2036)
ax.set_xticks(range(1950, 2030, 10))
ax.set_ylim(0, None)
ax.set_ylabel("Standard deviation of ln GDP per capita")
ax.grid(color="#eeeeee", lw=0.6)
ax.set_title("Figure 4c. Sigma convergence: dispersion of log GDP per capita, 1950-2022",
             loc="left", fontsize=11)
fig.text(0.01, 0.01, "Sample standard deviation across countries in each year. "
         "Source: Maddison 2023.", fontsize=8, color="grey")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(FIG / "fig4c_sigma_convergence.svg")
plt.close(fig)

print("\nFigures written to", FIG)
