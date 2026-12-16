# ECO346 Assignment 2 (Fall 2026): FA24-BED-033, Section A

**Countries:** Brazil (BRA, focus), South Africa (ZAF), Costa Rica (CRI), Morocco (MAR), Greece (GRC), plus Pakistan (PAK) as the benchmark.

**Language:** Python 3 (pandas, numpy, scipy, statsmodels, matplotlib).
**Reproduce:** `python code/a2.py` from the repository root. The script reads all data directly from the course repository and writes every figure to `figures/` as SVG.
**Checks:** the cross-section has 137 countries and the panel has 141, as the brief requires (the script asserts both).

---

## Question 1: Ranking the world three ways

![Figure 1](figures/fig1_slopegraph_ranks.svg)

**Brazil's world ranks (of 137):** I1 = **62**, I2 = **55**, I3 = **59**

| Country | I1 | I2 | I3 |
|---|---|---|---|
| Brazil | 62 | 55 | 59 |
| Costa Rica | 58 | 58 | 61 |
| Greece | 16 | 14 | 23 |
| Morocco | 80 | 80 | 89 |
| South Africa | 105 | 101 | 102 |
| Pakistan | 116 | 117 | 128 |

**Written answer.**
Changing the indicators moved my countries more than changing the formula. The average shift from I1 to I3 is 6.2 places, compared with 2.3 from I1 to I2. The five original scores are strongly correlated (Spearman 0.7–0.9), so most profiles are fairly even. A geometric mean only penalises uneven profiles, so I2 barely reorders countries; Brazil, with balanced scores, gains seven places. Women's labour force participation is almost uncorrelated with the rest (ρ ≈ 0), so adding it brings genuinely new information. Morocco (score 0.20) falls nine places and Pakistan (0.24) falls twelve. Caveat: a gap of a few places reflects the analyst's choices of formula, goalposts and indicators. It does not show that one country is truly more developed than its neighbours in the table.

---

## Question 2: How the indicators move together

![Figure 2a](figures/fig2a_spearman_heatmap.svg)

![Figure 2b](figures/fig2b_profiles_small_multiples.svg)

**Least correlated indicator:** women's labour force participation (`lfp_female`); its mean |ρ| with the other seven indicators is 0.04.

**Written answer.**
(i) Women's labour force participation is the least correlated indicator (|ρ| ≤ 0.13). An index that includes it adds a separate dimension and can reorder countries sharply. Because participation is high in both poor agrarian and rich economies, a low score does not simply mean a country is poor.
(ii) The heatmap shows internet use tracking log income closely (ρ = 0.86). Morocco breaks this: its internet score (0.91) beats the world median, Brazil and Greece, while its income score (0.68) is well below the median.
(iii) I chose small multiples because each panel shows one country's whole shape against world-median ticks, so strengths and gaps stand out. The cost is that comparing one indicator across countries is harder, since the bars sit in separate panels.

---

## Question 3: One country, four views (Brazil)

![Figure 3](figures/fig3_brazil_four_views.svg)

**Base year:** 1980
**Average annual growth of GDP per capita, 1950–2022:** 100 × (ln 14,640 − ln 2,236) / 72 = **2.61%**

**Written answer.**
(i) Panel (b) gives the truer picture. On a log axis equal vertical distances mean equal growth rates, so it shows that Brazil grew fastest from 1950 to 1980 and slowly since. The linear axis flattens the early decades and exaggerates the absolute swings after 2010.
(ii) I chose 1980 because it is the peak before the debt crisis and the "lost decade". With this base, the index shows Brazil not holding above its 1980 level until 1994, and reaching only 178 by 2022. A 1950 base would show a six-and-a-half-fold rise and stress long-run success. A 2013 base would put every later year below 100 and stress stagnation. The line's shape never changes; only the reference point and the reader's takeaway do.
(iii) A centred five-year average needs two years on each side, so it ends in 2020, and its last values absorb the COVID dip. The HP trend runs to 2022 but has no future data at the end. Pulled by the 2015–16 recession and the 2020 fall, it bends downward and sits below the 2022 recovery: the HP endpoint problem.

---

## Question 4: Brazil's group among the world's trajectories

![Figure 4a](figures/fig4a_trajectories.svg)

![Figure 4b](figures/fig4b_event_time.svg)

![Figure 4c](figures/fig4c_sigma_convergence.svg)

**Doubling year of Brazil:** 1970 (GDP per capita 4,635 vs 2 × 2,236 = 4,472)
Other doubling years: Greece 1963, Costa Rica 1972, Pakistan 1983, Morocco 1998, South Africa 2002.

**Standard deviation of ln GDP per capita across my six countries:** 1950 = **0.48**, 2022 = **0.53**
(All 141 countries: 0.94 in 1950, 1.27 in 2022. Sample standard deviation, n − 1.)

**Written answer.**
(i) My six countries diverged slightly: the standard deviation rose from 0.48 to 0.53. Dispersion peaked near 0.75 in 1973, when Greece and Brazil boomed and Morocco and Pakistan lagged. It then fell, especially after 2008, as Greece's crisis and steady growth in Pakistan and Morocco narrowed the gaps. The world diverged far more, from 0.94 to 1.27, levelling off only after about 2000.
(ii) Figure 4b aligns each country at its own take-off, so post-doubling growth can be compared regardless of date or income level. It shows Greece and Brazil accelerating fast and Costa Rica stalling after the 1980s debt crisis. It also shows how long doubling took: 13 years for Greece, 52 for South Africa. Figure 4a hides all this because take-offs happen decades apart.
(iii) With six hand-assigned countries, one extreme country such as Greece or Pakistan can drive the statistic. The group is not a sample of the world, so its result cannot support general conclusions about convergence.
