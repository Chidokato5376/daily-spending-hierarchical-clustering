# Daily Spending Behaviour Patterns from Personal Transaction Records

Hierarchical (Ward-linkage) clustering of one individual's daily spending (Family B: Representation & Profiling).
Final Individual Project, *Research Through Data Visualisation*, Faculty of Data Science and Artificial Intelligence,
National Economics University.

**Author:** Tuan Nguyen-Hoang (11247363, AI66A)

## 0. Deliverables in this repository

| Deliverable | File | Source |
|---|---|---|
| Research paper (IEEE conference format, 6 pages) | [`paper/paper.pdf`](paper/paper.pdf) | [`paper/paper.tex`](paper/paper.tex) |
| Defence slides (16:9, 10-minute talk + backup slides) | [`slides/slides.pdf`](slides/slides.pdf) | [`slides/slides.tex`](slides/slides.tex) |
| Reproducible analysis | [`analysis.py`](analysis.py), [`spending_behaviour_clustering.ipynb`](spending_behaviour_clustering.ipynb) | data in [`data/`](data/) |

Every number, figure and table in the paper and the slides is produced by `analysis.py` (see section 3).

## 1. Research questions

1. **RQ1.** What distinct types of **daily** spending behaviour can be identified from one individual's transaction
   history, based on spending amount, transaction frequency and category mix?
2. **RQ2.** How do these types differ in their share of total spending, and in their timing (weekday, proximity to a
   large income payment)?

## 2. Data (what was used)

| | |
|---|---|
| Source | Kaggle, *Financial Transactions Dataset (Expenses & Income)*, owner "Artem" (`artemkabseu`), version 4, CC0 licence. Details in [`data/DATA_SOURCE.md`](data/DATA_SOURCE.md) |
| Files | `data/Expenses_clean.csv` (938 rows x 6 columns), `data/Income_clean.csv` (349 rows x 6 columns) |
| Quality | 0 missing values in either file; a single currency (BYN); 145 repeated expense rows (kept: mostly genuine repeats such as several 1 BYN bus fares on one day) |
| Period | 7 Jan 2025 to 30 Nov 2025 (328 calendar days) |
| Scope | **One person**, no user ID. The `account` column is the person's different wallets/accounts |

Because there is a single individual, the unit of analysis is the **calendar day**. Findings describe this person's habits and
cannot be generalised to other people.

## 3. How to reproduce

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python analysis.py                                      # or: jupyter lab  ->  open spending_behaviour_clustering.ipynb -> Run All
```

Run from the project root (the folder containing `data/`). The run takes about 10 seconds. All randomness (used only
for the stability subsamples and the permutation tests, not for the clustering itself, which is deterministic) is
seeded (`SEED = 42`), so every figure and table is identical on each run. `analysis.py` and the notebook contain the
same code; the notebook adds the written explanations.

To rebuild the PDFs (needs a LaTeX distribution such as MiKTeX or TeX Live; run each command twice so cross-references
resolve):

```bash
cd paper  && pdflatex paper.tex  && pdflatex paper.tex
cd ../slides && pdflatex slides.tex && pdflatex slides.tex
```

Both documents read the figures directly from `figures/`, so re-running `analysis.py` updates them.

### Which step produces which output

| Output | Used in | Content |
|---|---|---|
| `figures/fig0_data_profile.png` | Paper Fig. 1, slide 3 | Data profile: transactions and money by category |
| `figures/fig1_data_overview.png` | Paper Fig. 2, slide 5 | EDA: skewed amounts, monthly spending vs income |
| `figures/fig2_hclust_explained.png` | Paper Fig. 3, slide 7 | How hierarchical clustering works (24-day toy example) |
| `figures/fig3_choose_k.png` | Paper Fig. 4, slide 8 | Choosing K: merge height, silhouette, stability |
| `figures/fig4_dendrogram_full.png` | Paper Fig. 5, slide 9 | Dendrogram of all 277 active days, cut at K = 4 |
| `figures/fig5_cluster_profiles.png` | Slide 10 | What each day type looks like |
| `figures/fig6_days_vs_spend.png` | Paper Fig. 6, slide 11 | Share of days vs share of spending |
| `figures/fig7_calendar.png` | Backup slide | Calendar of day types |
| `figures/fig8_timing.png` | Paper Fig. 7, slide 12 | Weekday and income-timing profiles |
| `figures/fig9_validation.png` | Slide 13 | Silhouette per day and robustness ARIs |
| `results/cluster_profile.csv` | Paper Table I | Profile of each day type |
| `results/key_results.json` | Paper Table II | Headline numbers and robustness ARIs |
| `results/k_selection.csv` | Backup slide | Merge height, silhouette, stability for K = 2…8 |
| `results/income_timing_sensitivity.csv` | Paper III-C, backup slide | Income-timing test under 12 alternative definitions |
| `results/daily_clusters.csv`, `results/category_summary.csv` | — | Cluster label of every day; category totals |

## 4. Visualisation structure

The figures follow the four parts of the research process:

1. **Data profiling & preparation:** `fig0` (what the data contains) and the preparation pipeline (slide 4, paper II-A)
2. **Exploratory data analysis:** `fig1` (skewed amounts motivate the log transform; irregular spikes motivate a
   separate Irregular group)
3. **Technique diagram / architecture:** analysis architecture (slide 6) and `fig2` (build the tree, then cut it)
4. **Results, findings and validation:** `fig3`, `fig4`, `fig5`, `fig6`, `fig8`, `fig9`, Tables I and II

## 5. Method in brief

1. **Clean** (counted in the code): 14 rows with `amount = 0` and 5 `Job` rows in the expense file dropped (919 expense
   rows kept). Repeated identical rows are kept.
2. **Group categories** into *Essential* (food, public transport, taxi, health, university), *Social* (cafe, leisure, gifts),
   *Irregular* (other, bought for myself, clothes, fines) and *Loan* (loan given). Loans are a transfer, not consumption, so
   they are **excluded** from the features (and tested as a sensitivity check).
3. **Daily features** (277 days with consumption spending): log(1 + total spend), number of transactions, and the share of
   spend in each of the three groups. Features are standardised to mean 0 and standard deviation 1.
4. **No-spend days** (51 of 328, 15.5%) are reported separately and not clustered.
5. **Hierarchical clustering (Ward linkage)** is fitted once on all 277 active days. The tree is cut at K = 2…8 and the
   cuts are compared using merge height ("elbow"), mean silhouette, and stability. Stability is the mean Adjusted Rand
   Index between the full-data clustering and re-clusterings of 100 random 80% subsamples drawn **without replacement**
   (a subsampling variant of the bootstrap; labelled "bootstrap" in the figures).
6. **Weekday and income timing are not features.** They are used afterwards to describe the clusters, tested with a
   permutation test on the chi-square statistic (5,000 shuffles for the main tests, 2,000 per setting in the
   sensitivity grid).

## 6. Results (from the final run)

**Choice of K.** Silhouette peaks at K = 3 (0.442). K = 4 (0.386) was kept because it remains stable (ARI 0.78)
and splits routine days into two interpretable types; K = 3 is reported as the coarser alternative. Cophenetic
correlation (how faithfully the tree represents the original distances) is 0.68, a moderate value.

| Day type | Days | % of calendar days | Avg spend/day | Transactions/day | % of consumption spend |
|---|---|---|---|---|---|
| C1 Light routine (100% essential) | 78 | 23.8% | 8 BYN | 1.6 | 5.2% |
| C2 Leisure & social (80% social) | 106 | 32.3% | 37 BYN | 3.7 | 32.5% |
| C3 Busy errand (85% essential, 15% social) | 71 | 21.6% | 38 BYN | 4.4 | 22.8% |
| C4 Big-purchase (84% irregular) | 22 | 6.7% | 214 BYN | 3.9 | **39.5%** |
| No-spend days | 51 | 15.5% | 0 | 0 | 0% |

* **RQ1:** four day types are found: light routine, leisure & social, busy errand and big-purchase days.
* **RQ2 (share):** big-purchase days are rare (6.7% of days) but account for 39.5% of consumption spending.
* **RQ2 (timing):** no clear evidence that the day type depends on weekday (permutation p = 0.47) or on being within 2
  days after a large income day (daily income ≥ 138.5 BYN, the top quartile of income days; p = 0.74). In a
  sensitivity grid of 12 threshold/window combinations, 11 give p > 0.05 and one gives p = 0.021 (threshold 300 BYN,
  3-day window, only 17 income days at that threshold), which is about what chance alone would produce across 12 tests.
  The conclusion is "no consistent evidence", not "proof of no effect".
* The top 5% of transactions by size account for 63% of all recorded expenses (57% if loans are excluded).

## 7. Checks and what they show

| Check | Result |
|---|---|
| Mean silhouette (K = 4) | 0.386: moderate separation. 7.2% of days have a negative silhouette |
| Cophenetic correlation | 0.681: the tree represents the true distances moderately well |
| 80% subsample stability (mean ARI) | 0.778: reasonably stable under resampling |
| Average linkage vs Ward (ARI) | 0.665: broadly similar partition under a different merge rule |
| Complete linkage vs Ward (ARI) | 0.604: broadly similar, somewhat more different |
| Single linkage vs Ward (ARI) | 0.130: very different, which is **expected** because single linkage "chains" long, straggly clusters together rather than finding compact ones |
| Loans added back into the features (ARI) | 0.693: the loan-exclusion decision shifts the partition somewhat but does not overturn it |
| K-means (K = 4, cross-check) vs Ward (ARI) | 0.704: a different clustering family finds a broadly similar grouping |

## 8. Limitations (please read before citing results)

* **One person, one year.** No generalisation to other people or other years.
* **Clusters partly reflect how features were built.** Because shares of spending groups are features, clusters are close
  to "the dominant spending group of the day". The method adds value mainly through the *intensity* (spend, transaction
  count) and the split of routine days, not through discovering unexpected categories.
* **The cut point (K) is a choice, not a fact.** Deciding where to cut the tree is a judgement call, informed but not
  dictated by silhouette and stability. K = 3 is a defensible alternative.
* **Moderate cophenetic correlation (0.68).** The dendrogram is a reasonable but imperfect summary of the true
  day-to-day distances; individual merge heights should not be over-interpreted.
* **Small cluster.** C4 has 22 days; its weekday and income-timing percentages are noisy.
* **Subjective choices:** category grouping, excluding loans and `Job` rows, the large-income definition, the linkage
  method, and K = 4. Each is documented and, where possible, stress-tested.
* **Data provenance:** the files are labelled `_clean` by the dataset author. How they were cleaned, and whether the
  records are complete, is unknown.

## 9. Project structure

```
spending_clustering/
├── README.md
├── requirements.txt
├── analysis.py                              # full analysis as a script (cells marked with # %%)
├── spending_behaviour_clustering.ipynb      # same code + explanations
├── data/                                    # input CSVs + DATA_SOURCE.md
├── figures/                                 # fig0 … fig9 (PNG), produced by analysis.py
├── results/                                 # CSV / JSON outputs, produced by analysis.py
├── paper/                                   # paper.tex + paper.pdf (IEEE conference format)
└── slides/                                  # slides.tex + slides.pdf (LaTeX Beamer)
```

## 10. Use of AI assistance

*(Edit this paragraph so it reflects what you actually did.)* The analysis code and documentation were drafted with the help of
a generative AI assistant (Claude, Anthropic). I reviewed the code, ran it, checked the outputs, and I am responsible for
the choices and conclusions reported here.

## 11. References

1. J. H. Ward, "Hierarchical grouping to optimize an objective function," *Journal of the American Statistical Association*, vol. 58, no. 301, pp. 236–244, 1963.
2. P. J. Rousseeuw, "Silhouettes: A graphical aid to the interpretation and validation of cluster analysis," *Journal of Computational and Applied Mathematics*, vol. 20, pp. 53–65, 1987.
3. R. R. Sokal and F. J. Rohlf, "The comparison of dendrograms by objective methods," *Taxon*, vol. 11, no. 2, pp. 33–40, 1962.
4. L. Hubert and P. Arabie, "Comparing partitions," *Journal of Classification*, vol. 2, no. 1, pp. 193–218, 1985.
5. G. Punj and D. W. Stewart, "Cluster analysis in marketing research: Review and suggestions for application," *Journal of Marketing Research*, vol. 20, no. 2, pp. 134–148, 1983.
6. M. Wedel and W. A. Kamakura, *Market Segmentation: Conceptual and Methodological Foundations*, 2nd ed. Boston, MA, USA: Kluwer Academic, 2000.
7. J. J. Gladstone, S. C. Matz, and A. Lemaire, "Can psychological traits be inferred from spending? Evidence from transaction data," *Psychological Science*, vol. 30, no. 7, pp. 1087–1096, 2019.
8. M. Stephens Jr., "'3rd of tha month': Do social security recipients smooth consumption between checks?" *American Economic Review*, vol. 93, no. 1, pp. 406–422, 2003.
9. M. Gelman, S. Kariv, M. D. Shapiro, D. Silverman, and S. Tadelis, "Harnessing naturally occurring data to measure the response of spending to income," *Science*, vol. 345, no. 6193, pp. 212–215, 2014.
10. Artem (Kaggle user `artemkabseu`), "Financial Transactions Dataset (Expenses & Income)," Kaggle, version 4, Dec. 2025. https://www.kaggle.com/datasets/artemkabseu/financial-transactions-dataset-expenses-and-income
11. P. Virtanen *et al.*, "SciPy 1.0: Fundamental algorithms for scientific computing in Python," *Nature Methods*, vol. 17, pp. 261–272, 2020.
12. F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.
