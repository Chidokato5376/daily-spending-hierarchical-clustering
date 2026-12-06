# %% [markdown]
# # Daily Spending Behaviour Patterns from Personal Transaction Records
# ### Hierarchical (Ward) clustering of one individual's daily spending (Family B: Representation & Profiling)
#
# **Research questions**
#
# 1. What distinct types of *daily* spending behaviour can be identified from one individual's transaction history, using
#    spending amount, transaction frequency and category mix?
# 2. How do these types differ in their share of total spending, and in their timing (weekday, proximity to large income)?
#
# This analysis uses a **single technique** — agglomerative (Ward-linkage) hierarchical clustering — together with its own
# native visualisation, the **dendrogram**. No dimensionality-reduction technique (e.g. PCA) is used anywhere: the
# dendrogram, the cluster-profile heatmap and the other charts below all come directly from the clustering itself or from
# plain descriptive statistics.
#
# **How to run:** place this notebook in the project root (next to the `data/` folder) and run all cells.
# Figures are written to `figures/`, tables to `results/`. Everything is seeded, so results are repeatable.

# %%
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, silhouette_samples, adjusted_rand_score
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram, cophenet
from scipy.spatial.distance import pdist

warnings.filterwarnings("ignore")

# ---- paths -------------------------------------------------------------
ROOT = Path.cwd()
DATA, FIGS, RES = ROOT / "data", ROOT / "figures", ROOT / "results"
FIGS.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

# ---- analysis parameters (change here, re-run everything) ---------------
SEED = 42                 # random seed (used only for bootstrap resampling; the clustering itself is deterministic)
LINKAGE_METHOD = "ward"   # primary linkage method
K_RANGE = range(2, 9)     # candidate numbers of clusters
K_FINAL = 4               # chosen K (justified in the "Choose K" section)
LARGE_INCOME_QUANTILE = 0.75   # a "large income" day = daily income above this quantile of income days
INCOME_WINDOW_DAYS = 2         # the large-income day itself + this many following days count as "post-income"
N_PERM = 5000             # permutations for association tests
N_BOOT = 100              # bootstrap resamples for cluster stability

# ---- plot style --------------------------------------------------------
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False,
})
GROUP_COL = {"Essential": "#6C8EAD", "Social": "#E3B778", "Irregular": "#A04668", "Loan": "#B0B0B0"}
CLUSTER_COL = ["#0072B2", "#009E73", "#E69F00", "#D55E00", "#CC79A7", "#56B4E9", "#999999"]  # colour-blind safe
NOSPEND_COL = "#E6E6E6"
ABOVE_CUT_COL = "#BBBBBB"
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def save(fig, name):
    fig.savefig(FIGS / name)
    plt.show()


def cluster_link_color_func(Z, labels, color_map):
    """Colour every dendrogram link by the final cluster it belongs to, so the dendrogram's colours are
    guaranteed to match the cluster colours used everywhere else, rather than scipy's own left-to-right default."""
    n = len(labels)
    node_cluster = {i: int(labels[i]) for i in range(n)}
    for i, row in enumerate(Z):
        a, b = int(row[0]), int(row[1])
        ca, cb = node_cluster.get(a), node_cluster.get(b)
        node_cluster[n + i] = ca if (ca is not None and ca == cb) else None
    return lambda node_id: color_map.get(node_cluster.get(node_id), ABOVE_CUT_COL)


# %% [markdown]
# ## 1. Load and clean the data
#
# The dataset is one person's expense and income log (single currency, BYN). It has no user ID, so the
# **unit of analysis is the calendar day**, not the customer. Cleaning decisions are explicit and counted:
#
# | Decision | Reason |
# |---|---|
# | Drop rows with `amount == 0` | They carry no spending information |
# | Drop `Job` rows inside the *expense* file | Income-type label in the expense file; likely mis-entered |
# | Keep repeated identical rows | Mostly genuine repeats (e.g. 1 BYN bus fares on one day) |
# | Treat `Loan given` separately | Lending is a transfer, not consumption; it would dominate the features |

# %%
exp_raw = pd.read_csv(DATA / "Expenses_clean.csv", parse_dates=["date_time"])
inc_raw = pd.read_csv(DATA / "Income_clean.csv", parse_dates=["date_time"])

assert exp_raw.currency.nunique() == 1 and inc_raw.currency.nunique() == 1, "multiple currencies found"

exp = exp_raw[(exp_raw.amount > 0) & (exp_raw.category != "Job")].copy()
inc = inc_raw[inc_raw.amount > 0].copy()

audit = {
    "expense_rows_raw": len(exp_raw),
    "dropped_zero_amount": int((exp_raw.amount <= 0).sum()),
    "dropped_job_in_expenses": int(((exp_raw.category == "Job") & (exp_raw.amount > 0)).sum()),
    "expense_rows_clean": len(exp),
    "income_rows": len(inc),
    "exact_duplicate_rows_kept": int(exp.duplicated().sum()),
    "date_min": str(exp.date_time.min().date()),
    "date_max": str(exp.date_time.max().date()),
}
print(json.dumps(audit, indent=2))

# Category -> behavioural group. 'Loan' is kept out of the clustering features.
GROUP = {
    "Food": "Essential", "Public transport": "Essential", "Taxi": "Essential",
    "Health": "Essential", "University": "Essential",
    "Cafe": "Social", "Leisure": "Social", "Gifts": "Social",
    "Other": "Irregular", "Bought for myself": "Irregular", "Clothes": "Irregular", "Fines": "Irregular",
    "Loan given": "Loan",
}
exp["group"] = exp.category.map(GROUP)
assert exp.group.notna().all(), f"unmapped categories: {set(exp.category[exp.group.isna()])}"
exp["month"] = exp.date_time.dt.to_period("M")

summary_cat = (exp.groupby(["group", "category"]).amount.agg(["count", "sum", "median"])
               .sort_values("sum", ascending=False))
summary_cat.to_csv(RES / "category_summary.csv")
summary_cat.head(14)

# %% [markdown]
# ### 1b. Data profile
#
# *Job of this figure:* profile the cleaned expense data before any modelling. It shows which categories are
# frequent and which carry the money: public transport is the most frequent category but moves little money, while
# a few rare categories (Other, Loan given, Bought for myself) move a large share. This is why the features use
# category *shares* of spend and why loans are treated separately.

# %%
prof_cat = (exp.groupby(["group", "category"]).amount.agg(n="count", total="sum").reset_index()
            .sort_values(["group", "total"], ascending=[True, True]))
grp_order = ["Loan", "Irregular", "Social", "Essential"]
prof_cat["group"] = pd.Categorical(prof_cat.group, grp_order, ordered=True)
prof_cat = prof_cat.sort_values(["group", "total"]).reset_index(drop=True)
prof_cat["pct_n"] = prof_cat.n / prof_cat.n.sum() * 100
prof_cat["pct_total"] = prof_cat.total / prof_cat.total.sum() * 100

fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
y = np.arange(len(prof_cat))
colors = [GROUP_COL[g] for g in prof_cat.group]
ax[0].barh(y, prof_cat.pct_n, color=colors)
ax[1].barh(y, prof_cat.pct_total, color=colors)
for i, r in prof_cat.iterrows():
    ax[0].text(r.pct_n + 0.6, i, f"{r.n:.0f}", va="center", fontsize=8.5)
    ax[1].text(r.pct_total + 0.4, i, f"{r.total:,.0f} BYN", va="center", fontsize=8.5)
ax[0].set_yticks(y)
ax[0].set_yticklabels(prof_cat.category)
ax[0].set_xlabel("% of transactions (label = count)")
ax[1].set_xlabel("% of total amount (label = BYN)")
ax[0].set_title("(a) How often each category occurs", loc="left")
ax[1].set_title("(b) How much money each category moves", loc="left")
ax[0].set_xlim(0, prof_cat.pct_n.max() * 1.18)
ax[1].set_xlim(0, prof_cat.pct_total.max() * 1.35)
ax[0].legend(handles=[Patch(color=GROUP_COL[g], label=g) for g in reversed(grp_order)],
             loc="lower right", title="Behavioural group")
fig.suptitle(
    f"Data profile: {audit['expense_rows_raw']} expense rows x 6 columns, 0 missing values, 1 currency (BYN); "
    f"{audit['dropped_zero_amount']} zero-amount and {audit['dropped_job_in_expenses']} 'Job' rows removed "
    f"-> {audit['expense_rows_clean']} kept",
    x=0.01, ha="left", fontsize=11, fontweight="bold")
fig.tight_layout()
save(fig, "fig0_data_profile.png")

# %% [markdown]
# ## 2. Explore: what does the raw data look like?
#
# *Job of this figure:* show why the features need care. Amounts are extremely skewed (so we use a log scale),
# and a handful of large transactions dominate the monthly totals.

# %%
top5_share = exp.nlargest(int(np.ceil(0.05 * len(exp))), "amount").amount.sum() / exp.amount.sum()

fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4), gridspec_kw={"width_ratios": [1, 1.35]})

edges_int = np.unique(np.round(np.logspace(0, np.log10(exp.amount.max()) + 0.02, 30)).astype(int))
bins = np.append(edges_int - 0.5, edges_int[-1] + 0.5)
ax[0].hist(exp.amount, bins=bins, color="#6C8EAD", edgecolor="white")
ax[0].set_xscale("log")
ax[0].axvline(exp.amount.median(), color="#333", ls="--", lw=1)
ax[0].text(exp.amount.median() * 1.12, ax[0].get_ylim()[1] * 0.92, f"median = {exp.amount.median():.0f} BYN", fontsize=9)
ax[0].set_xlabel("Transaction amount (BYN, log scale)")
ax[0].set_ylabel("Number of transactions (bins widen to the right)")
ax[0].set_title("(a) Most transactions are tiny")

monthly = (exp.groupby(["month", "group"]).amount.sum().unstack(fill_value=0)
           .reindex(columns=["Essential", "Social", "Irregular", "Loan"], fill_value=0))
inc_month = inc.groupby(inc.date_time.dt.to_period("M")).amount.sum().reindex(monthly.index, fill_value=0)
x = np.arange(len(monthly))
bottom = np.zeros(len(monthly))
for g in monthly.columns:
    ax[1].bar(x, monthly[g], bottom=bottom, color=GROUP_COL[g], label=g if g != "Loan" else "Loan given", width=0.72)
    bottom += monthly[g].values
ax[1].plot(x, inc_month.values, color="#222", marker="o", lw=1.6, ms=4, label="Income")
ax[1].set_xticks(x)
ax[1].set_xticklabels([p.strftime("%b") for p in monthly.index])
ax[1].set_ylabel("BYN per month")
ax[1].set_title("(b) Monthly spending by behaviour group vs income")
ax[1].legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=9)
fig.suptitle(f"The top 5% of transactions account for {top5_share:.0%} of all spending", x=0.01, ha="left",
             fontsize=13, fontweight="bold", y=1.03)
save(fig, "fig1_data_overview.png")

# %% [markdown]
# ## 3. Build the dataset to cluster: one row per day
#
# Clustering needs numeric rows of comparable observations. For each **calendar day with consumption spending**
# (loans excluded) we compute five behavioural features:
#
# | Feature | Meaning | Treatment |
# |---|---|---|
# | `log_total` | log(1 + total spent that day) | log tames the heavy right tail |
# | `n_txn` | number of transactions | count |
# | `share_Essential` | share of the day's spend on food, transport, taxi, health, university | 0-1 |
# | `share_Social` | share on cafe, leisure, gifts | 0-1 |
# | `share_Irregular` | share on other, big personal purchases, clothes, fines | 0-1 |
#
# **No-spend days** are *not* clustered: they are trivially different (zero spend) and would artificially inflate the
# silhouette score. They are reported as their own group.
#
# **Weekday and income timing are deliberately *not* features.** They are used afterwards to describe the clusters (RQ2),
# which avoids circular reasoning.

# %%
FEATURES = ["log_total", "n_txn", "share_Essential", "share_Social", "share_Irregular"]


def daily_features(df, calendar):
    """One row per calendar day with spending totals, counts and group shares."""
    tot = df.groupby("date_time").amount.sum().reindex(calendar, fill_value=0)
    cnt = df.groupby("date_time").size().reindex(calendar, fill_value=0)
    piv = (df.pivot_table(index="date_time", columns="group", values="amount", aggfunc="sum", fill_value=0)
           .reindex(calendar, fill_value=0))
    out = pd.DataFrame({"total": tot, "n_txn": cnt})
    for g in ["Essential", "Social", "Irregular"]:
        out["share_" + g] = (piv[g] / tot.replace(0, np.nan)).fillna(0) if g in piv else 0.0
    out["log_total"] = np.log1p(out["total"])
    return out


calendar = pd.date_range(exp.date_time.min().normalize(), exp.date_time.max().normalize(), freq="D")
cons = exp[exp.group != "Loan"]
daily = daily_features(cons, calendar)

active = daily[daily.total > 0].copy()
n_days, n_active = len(daily), len(active)
n_nospend = n_days - n_active
print(f"{n_days} calendar days | {n_active} days with consumption spending | {n_nospend} no-spend days")

scaler = StandardScaler()
Z = scaler.fit_transform(active[FEATURES])      # distance-based clustering -> features must share one scale
n = len(Z)                                      # number of leaves in the dendrogram
active[FEATURES].describe().round(2)

# %% [markdown]
# ## 4. The technique: hierarchical (Ward) clustering, explained
#
# **What problem does it solve?** We have hundreds of days and no labels saying "this was a leisure day".
# Hierarchical clustering groups days that look alike, from the ground up, so we can describe a few typical *kinds*
# of day without having to guess a number of groups in advance.
#
# **Why does it fit our RQs?** RQ1 asks which kinds of spending day exist — a grouping question. Unlike K-means,
# hierarchical clustering does not need K chosen before it runs: it builds one tree of all possible groupings, and K
# is chosen afterwards by cutting that tree. This also makes the method **deterministic** — the same data always
# produces the same tree, with no random initial centroids to worry about.
#
# **What data does it need?** One numeric row per observation, all columns on a comparable scale
# (hence `StandardScaler`) and without extreme outliers (hence the log transform) — the same requirements as any
# distance-based method.
#
# **How does it work?** Start with every day as its own cluster. Repeatedly merge the two *closest* clusters into one,
# using **Ward's linkage**: at each step, merge whichever pair increases the total within-cluster variance the least.
# Keep merging until only one cluster (all days) remains. The result is a **tree (dendrogram)** that records every
# merge and the distance at which it happened. Cutting the tree at a chosen height, or asking for a chosen number of
# leaves, gives the final groups.
#
# **What do the outputs mean?** Each day gets a cluster label from the cut, and the merge distances show how
# different two groups were when they joined — a low merge means the groups were very alike; a high merge means they
# were quite different. The tree itself is the technique's own, built-in visualisation, so no separate
# dimensionality-reduction technique is needed to display the result.
#
# The figure below builds the tree by hand on a small, readable sample of **24 days** using **two** of the features,
# purely as a teaching example (the real clustering below uses all 277 active days and all 5 features).

# %%
cols2 = ["log_total", "share_Social"]
rng = np.random.default_rng(SEED)
toy_idx = rng.choice(len(active), 24, replace=False)
toy = active.iloc[toy_idx]
X2 = StandardScaler().fit_transform(toy[cols2])
L2 = linkage(X2, method=LINKAGE_METHOD)
K_TOY = 3
thr2 = L2[-(K_TOY - 1), 2] - 1e-9
col3 = ["#0072B2", "#E69F00", "#009E73"]
toy_labels = fcluster(L2, K_TOY, criterion="maxclust")
toy_cmap = {c: col3[i] for i, c in enumerate(sorted(set(toy_labels)))}

fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6))
dendrogram(L2, link_color_func=cluster_link_color_func(L2, toy_labels, toy_cmap), no_labels=True, ax=ax[0])
ax[0].axhline(thr2, color="#333", ls=":", lw=1.2)
ax[0].text(ax[0].get_xlim()[1] * 0.98, thr2 + 0.1 * ax[0].get_ylim()[1], f"cut here -> {K_TOY} groups",
           ha="right", fontsize=9, color="#333")
ax[0].set_ylabel("Merge distance (Ward)")
ax[0].set_title("(a) Build a tree: always merge the\ntwo closest clusters next")
for c in sorted(set(toy_labels)):
    m = toy_labels == c
    ax[1].scatter(X2[m, 0], X2[m, 1], s=70, color=toy_cmap[c], edgecolor="white", lw=0.6)
ax[1].set_xlabel("log daily spend (standardised)")
ax[1].set_ylabel("share of social spend (standardised)")
ax[1].set_title(f"(b) Cutting the tree at that height\ngives {K_TOY} day-groups")
fig.suptitle("Hierarchical clustering on a small example (24 days, 2 features, for illustration)",
             x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.04)
save(fig, "fig2_hclust_explained.png")

# %% [markdown]
# ## 5. Build the full tree and choose the number of clusters
#
# Ward's method is applied once to all 277 active days (all 5 features); this single tree is then **cut** at different
# numbers of clusters to compare them. Three checks, each addressing a different question:
#
# * **Merge height ("elbow"):** the distance at which the (K-1)-th-from-last merge happened. A big jump between K and
#   K+1 suggests a natural place to cut.
# * **Silhouette:** how well separated each day is from other clusters (-1 to 1; higher is better).
# * **Bootstrap stability:** re-running the clustering on an 80% subsample and comparing to the full-data clustering
#   with the Adjusted Rand Index (ARI; 1 = identical, 0 = random). Because Ward's method is deterministic, this is the
#   relevant stability check here — there is no random seed to restart from, unlike K-means.

# %%
Zfull = linkage(Z, method=LINKAGE_METHOD)
coph_corr, _ = cophenet(Zfull, pdist(Z))
print(f"Cophenetic correlation (how faithfully the tree represents the true distances): {coph_corr:.3f}")


def boot_ari_hier(Z, k, ref_labels, n_boot, seed, method=LINKAGE_METHOD):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        idx = rng.choice(len(Z), int(0.8 * len(Z)), replace=False)
        Lb = linkage(Z[idx], method=method)
        lab = fcluster(Lb, k, criterion="maxclust")
        out.append(adjusted_rand_score(ref_labels[idx], lab))
    return float(np.mean(out))


rows = []
for k in K_RANGE:
    labs_k = fcluster(Zfull, k, criterion="maxclust")
    merge_height = Zfull[-(k - 1), 2] if k > 1 else Zfull[-1, 2]
    rows.append({
        "k": k, "merge_height": merge_height, "silhouette": silhouette_score(Z, labs_k),
        "bootstrap_ari": boot_ari_hier(Z, k, labs_k, N_BOOT, SEED),
        "smallest_cluster_days": int(np.bincount(labs_k)[1:].min()),
    })
ksel = pd.DataFrame(rows).set_index("k")
ksel.round(3).to_csv(RES / "k_selection.csv")
ksel.round(3)

# %%
fig, ax = plt.subplots(1, 3, figsize=(12, 3.7))
ks = ksel.index
ax[0].plot(ks, ksel.merge_height, marker="o", color="#333")
ax[0].set_ylim(0, ksel.merge_height.max() * 1.08)
ax[0].set_title("(a) Merge height (elbow)")
ax[0].set_ylabel("Merge height")
ax[1].plot(ks, ksel.silhouette, marker="o", color="#0072B2")
ax[1].set_ylim(0, 0.6)
ax[1].set_title("(b) Separation of groups")
ax[1].set_ylabel("Mean silhouette (higher = better)")
ax[2].plot(ks, ksel.bootstrap_ari, marker="o", color="#009E73")
ax[2].set_ylim(0, 1.05)
ax[2].set_title("(c) Stability on 80% of days")
ax[2].set_ylabel("Agreement (1 = identical)")
for a in ax:
    a.set_xlabel("Number of day types K")
    a.axvline(K_FINAL, color="#999", ls=":", lw=1.5)
    a.text(K_FINAL + 0.08, a.get_ylim()[1] * 0.96, f"K = {K_FINAL}", color="#555", fontsize=9, va="top")
best_k = int(ksel.silhouette.idxmax())
fig.suptitle(f"Choosing the number of day types: {best_k} separates slightly better, "
             f"{K_FINAL} is almost as good and stays stable", x=0.01, ha="left", fontsize=12.5, fontweight="bold", y=1.04)
save(fig, "fig3_choose_k.png")

print(f"Decision rule: highest silhouette is K={best_k} ({ksel.silhouette[best_k]:.3f}). "
      f"K={K_FINAL} has silhouette {ksel.silhouette[K_FINAL]:.3f}, bootstrap ARI {ksel.bootstrap_ari[K_FINAL]:.2f}, "
      f"smallest cluster {ksel.smallest_cluster_days[K_FINAL]} days, cophenetic correlation {coph_corr:.3f}. "
      f"We keep K={K_FINAL} because the extra split is interpretable and stability remains high; "
      f"K={best_k} is reported as a robustness check.")

# %% [markdown]
# ## 6. Final clustering and cluster profiles
#
# Clusters are renumbered C1...CK by **average daily spend** (low to high) so that labels and colours are consistent in
# all figures. Names are assigned by a transparent rule from each cluster's dominant spending group.

# %%
raw_labels = fcluster(Zfull, K_FINAL, criterion="maxclust")
active["raw"] = raw_labels
order = active.groupby("raw").total.mean().sort_values().index
rank = {old: new + 1 for new, old in enumerate(order)}
active["cluster"] = active.raw.map(rank)

prof = active.groupby("cluster").agg(
    days=("total", "size"), mean_spend=("total", "mean"), median_spend=("total", "median"),
    sum_spend=("total", "sum"), n_txn=("n_txn", "mean"),
    share_Essential=("share_Essential", "mean"), share_Social=("share_Social", "mean"),
    share_Irregular=("share_Irregular", "mean"),
)


def name_clusters(p):
    dom = p[["share_Essential", "share_Social", "share_Irregular"]].idxmax(axis=1).str.replace("share_", "")
    names = {}
    for c in p.index:
        names[c] = {"Irregular": "Big-purchase days", "Social": "Leisure & social days"}.get(dom[c])
    ess = [c for c in p.index if dom[c] == "Essential"]
    if len(ess) == 1:
        names[ess[0]] = "Routine essential days"
    elif len(ess) > 1:
        srt = sorted(ess, key=lambda c: p.n_txn[c])
        for c in ess:
            names[c] = "Routine essential days"
        names[srt[0]], names[srt[-1]] = "Light routine days", "Busy errand days"
    for base in set(names.values()):
        same = sorted([c for c in names if names[c] == base], key=lambda c: p.mean_spend[c])
        if len(same) > 1:
            for i, c in enumerate(same):
                names[c] = f"{base} ({'low' if i == 0 else 'high'})" if len(same) == 2 else f"{base} #{i + 1}"
    return names


names = name_clusters(prof)
prof["name"] = pd.Series(names)
prof["pct_of_all_days"] = prof.days / n_days * 100
prof["pct_of_spend"] = prof.sum_spend / prof.sum_spend.sum() * 100
label = {c: f"C{c} {names[c]}" for c in prof.index}
col = {c: CLUSTER_COL[i] for i, c in enumerate(prof.index)}
active["name"] = active.cluster.map(names)

prof.round(2).to_csv(RES / "cluster_profile.csv")
print(prof[["name", "days", "pct_of_all_days", "mean_spend", "median_spend", "n_txn",
            "share_Essential", "share_Social", "share_Irregular", "pct_of_spend"]].round(2).to_string())
print(f"\nNo-spend days: {n_nospend} ({n_nospend / n_days:.1%} of {n_days} calendar days)")

# %% [markdown]
# ### 6a. The full dendrogram: the technique's own, native visualisation
#
# This is the same tree used to choose K in section 5, now shown for all 277 days and coloured by the final
# K = 4 cut. It is truncated to the top 40 merges for readability (277 individual leaf labels would be unreadable);
# this is a standard, cosmetic simplification and does not change the underlying clustering.

# %%
color_map = {c: col[c] for c in prof.index}
fig, ax = plt.subplots(figsize=(13, 4.8))
dendrogram(Zfull, truncate_mode="lastp", p=40,
           link_color_func=cluster_link_color_func(Zfull, active["cluster"].values, color_map),
           no_labels=True, ax=ax)
ax.set_ylabel("Merge distance (Ward)")
handles = [Patch(color=col[c], label=f"{label[c]} (n={int(prof.days[c])})") for c in prof.index]
ax.legend(handles=handles, loc="upper right", fontsize=9)
ax.set_title(f"Cutting the tree at K = {K_FINAL} separates the days into 4 groups "
             f"(cophenetic correlation = {coph_corr:.2f})", loc="left")
save(fig, "fig4_dendrogram_full.png")

# %% [markdown]
# ### 6b. Cluster profiles (RQ1)
# Colour = how far the cluster's average is above/below the overall average of all active days, in standard deviations.
# Numbers = the actual average values.

# %%
Zdf = pd.DataFrame(Z, index=active.index, columns=FEATURES)
Zdf["cluster"] = active.cluster
zmean = Zdf.groupby("cluster")[FEATURES].mean()

annot = pd.DataFrame(index=prof.index, columns=FEATURES, dtype=object)
annot["log_total"] = prof.mean_spend.map(lambda v: f"{v:,.0f} BYN")
annot["n_txn"] = prof.n_txn.map(lambda v: f"{v:.1f}")
for f in ["share_Essential", "share_Social", "share_Irregular"]:
    annot[f] = prof[f].map(lambda v: f"{v:.0%}")

fig, ax = plt.subplots(figsize=(7.6, 0.85 * K_FINAL + 1.8))
im = ax.imshow(zmean.values, cmap="RdBu_r", vmin=-2.5, vmax=2.5, aspect="auto")
ax.set_xticks(range(len(FEATURES)))
ax.set_xticklabels(["Avg daily\nspend", "Transactions\nper day", "Essential\nshare", "Social\nshare", "Irregular\nshare"])
ax.set_yticks(range(K_FINAL))
ax.set_yticklabels([f"{label[c]}\n({int(prof.days[c])} days)" for c in prof.index])
ax.grid(False)
ax.xaxis.tick_top()
for i in range(K_FINAL):
    for j in range(len(FEATURES)):
        v = zmean.values[i, j]
        ax.text(j, i, annot.iloc[i, j], ha="center", va="center", fontsize=12,
                color="white" if abs(v) > 1.5 else "#222", fontweight="bold")
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_label("below average  <->  above average")
ax.set_title("What each day type looks like", loc="left", pad=34)
save(fig, "fig5_cluster_profiles.png")

# %% [markdown]
# ### 6c. How much of the spending does each type account for? (RQ2, first part)

# %%
labels_bar = [label[c] for c in prof.index] + ["No-spend days"]
pct_days = list(prof.pct_of_all_days) + [n_nospend / n_days * 100]
pct_spend = list(prof.pct_of_spend) + [0.0]
colors_bar = [col[c] for c in prof.index] + [NOSPEND_COL]

fig, ax = plt.subplots(figsize=(9.2, 0.7 * len(labels_bar) + 1.6))
y = np.arange(len(labels_bar))
h = 0.38
ax.barh(y - h / 2, pct_days, height=h, color=colors_bar, alpha=0.45, label="% of calendar days")
ax.barh(y + h / 2, pct_spend, height=h, color=colors_bar, label="% of consumption spending")
for i, (dd, s) in enumerate(zip(pct_days, pct_spend)):
    ax.text(dd + 0.6, i - h / 2, f"{dd:.0f}%", va="center", fontsize=9, color="#444")
    ax.text(s + 0.6, i + h / 2, f"{s:.0f}%", va="center", fontsize=9, fontweight="bold")
ax.set_yticks(y)
ax.set_yticklabels(labels_bar)
ax.invert_yaxis()
ax.set_xlabel("Percent")
ax.set_xlim(0, max(max(pct_days), max(pct_spend)) * 1.15)
top = prof.sort_values("pct_of_spend", ascending=False).iloc[0]
ax.set_title(f"{names[top.name]}: {top.pct_of_all_days:.0f}% of days but {top.pct_of_spend:.0f}% of spending",
             loc="left", fontsize=12)
ax.legend(handles=[Patch(color="#999999", alpha=0.45, label="% of calendar days"),
                   Patch(color="#555555", label="% of consumption spending")], loc="lower right")
save(fig, "fig6_days_vs_spend.png")

# %% [markdown]
# ### 6d. When do the day types happen? A year at a glance

# %%
start = calendar[0] - pd.Timedelta(days=calendar[0].dayofweek)      # Monday of first week
n_weeks = (calendar[-1] - start).days // 7 + 1
grid = np.full((7, n_weeks), -1.0)
lab_by_day = active.cluster.to_dict()
for d in calendar:
    w, r = (d - start).days // 7, d.dayofweek
    grid[r, w] = lab_by_day.get(d, 0)

cmap = ListedColormap(["#FFFFFF", NOSPEND_COL] + [col[c] for c in prof.index])
norm = BoundaryNorm(np.arange(-1.5, K_FINAL + 1.5, 1), cmap.N)
fig, ax = plt.subplots(figsize=(15, 3.1))
ax.imshow(grid, cmap=cmap, norm=norm, aspect="equal")
ax.set_xticks(np.arange(-0.5, n_weeks, 1), minor=True)
ax.set_yticks(np.arange(-0.5, 7, 1), minor=True)
ax.grid(which="minor", color="white", lw=1.2)
ax.tick_params(which="minor", length=0)
ax.set_yticks(range(7))
ax.set_yticklabels(WEEKDAYS, fontsize=8)
month_starts = [d for d in calendar if d.day == 1 or d == calendar[0]]
ax.set_xticks([(d - start).days // 7 for d in month_starts])
ax.set_xticklabels([d.strftime("%b") for d in month_starts])
ax.grid(False, which="major")
for sp in ax.spines.values():
    sp.set_visible(False)
handles = [Patch(color=col[c], label=label[c]) for c in prof.index] + [Patch(color=NOSPEND_COL, label="No-spend day")]
ax.legend(handles=handles, ncol=len(handles), loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8.5)
big_c = [c for c in prof.index if names[c].startswith("Big-purchase")]
if big_c:
    bm = active[active.cluster == big_c[0]].index.to_period("M").value_counts()
    ttl = (f"Each square is one day. Big-purchase days fall in {len(bm)} of {calendar.to_period('M').nunique()} months "
           f"(most in {bm.idxmax().strftime('%B')}: {bm.max()} days)")
else:
    ttl = "Each square is one day; colour = day type"
ax.set_title(ttl, loc="left", fontsize=11)
save(fig, "fig7_calendar.png")

# %% [markdown]
# ### 6e. Do day types depend on the weekday or on large income? (RQ2, timing)
#
# We cross-tabulate cluster membership with (i) weekday and (ii) "on or within 2 days after a *large* income day"
# (large = top quartile of daily income; stress-tested below with other thresholds and windows).
# Because some clusters are small, we use a **permutation test** on the chi-square statistic (5,000 shuffles)
# rather than relying on the usual chi-square approximation.

# %%
def chi2_stat(a_codes, b_codes, na, nb):
    ct = np.zeros((na, nb))
    np.add.at(ct, (a_codes, b_codes), 1)
    exp_ = ct.sum(1, keepdims=True) * ct.sum(0, keepdims=True) / ct.sum()
    return float(((ct - exp_) ** 2 / exp_).sum())


def perm_test(a, b, n_perm=N_PERM, seed=SEED):
    a_codes, a_u = pd.factorize(a)
    b_codes, b_u = pd.factorize(b)
    obs = chi2_stat(a_codes, b_codes, len(a_u), len(b_u))
    rng = np.random.default_rng(seed)
    hits = sum(chi2_stat(a_codes, rng.permutation(b_codes), len(a_u), len(b_u)) >= obs for _ in range(n_perm))
    return obs, (hits + 1) / (n_perm + 1)


inc_day = inc.groupby("date_time").amount.sum().reindex(calendar, fill_value=0)
LARGE_INCOME = float(inc_day[inc_day > 0].quantile(LARGE_INCOME_QUANTILE))
big_inc = inc_day >= LARGE_INCOME


def post_income_flag(threshold, window):
    """True on a large-income day and on the `window` days after it."""
    return (inc_day >= threshold).rolling(window + 1, min_periods=1).max().astype(bool)


post_inc = post_income_flag(LARGE_INCOME, INCOME_WINDOW_DAYS)
active["weekday"] = active.index.dayofweek
active["post_income"] = post_inc.reindex(active.index).values

chi_wd, p_wd = perm_test(active.cluster, active.weekday)
chi_pi, p_pi = perm_test(active.cluster, active.post_income)
print(f"Cluster x weekday:      chi2={chi_wd:.1f}, permutation p={p_wd:.3f}")
print(f"Cluster x post-income:  chi2={chi_pi:.1f}, permutation p={p_pi:.3f}")
print(f"Large-income day = daily income >= {LARGE_INCOME:.0f} BYN (top {1 - LARGE_INCOME_QUANTILE:.0%} of income days): "
      f"{int(big_inc.sum())} days; active days in the {INCOME_WINDOW_DAYS}-day window after: {int(active.post_income.sum())} "
      f"({active.post_income.mean():.0%})")

sens_rows = []
for thr in (100, 150, 200, 300):
    for win in (1, 2, 3):
        flag = post_income_flag(thr, win).reindex(active.index).values
        _, p_ = perm_test(active.cluster, flag, n_perm=2000)
        sens_rows.append({"threshold_BYN": thr, "window_days": win, "share_of_days_flagged": flag.mean(), "perm_p": p_})
sens = pd.DataFrame(sens_rows)
sens.round(3).to_csv(RES / "income_timing_sensitivity.csv", index=False)
print("\nSensitivity of the income-timing test (permutation p-values):")
print(sens.pivot(index="threshold_BYN", columns="window_days", values="perm_p").round(2).to_string())

wd_share = pd.crosstab(active.cluster, active.weekday, normalize="index") * 100
pi_share = active.groupby("cluster").post_income.mean() * 100
base = active.post_income.mean() * 100

fig, ax = plt.subplots(1, 2, figsize=(11, 0.62 * K_FINAL + 2.6), gridspec_kw={"width_ratios": [1.5, 1]})
im = ax[0].imshow(wd_share.values, cmap="Blues", vmin=0, vmax=max(40, wd_share.values.max()), aspect="auto")
ax[0].set_xticks(range(7))
ax[0].set_xticklabels(WEEKDAYS)
ax[0].set_yticks(range(K_FINAL))
ax[0].set_yticklabels([label[c] for c in prof.index])
ax[0].grid(False)
for i in range(K_FINAL):
    for j in range(7):
        v = wd_share.values[i, j]
        ax[0].text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=11, color="white" if v > 28 else "#222")
ax[0].set_title(f"(a) % of each day type falling on each weekday\n{'no clear pattern' if p_wd > 0.05 else 'pattern found'} (p = {p_wd:.2f})", loc="left")
ax[1].barh(range(K_FINAL), pi_share.values, color=[col[c] for c in prof.index])
ax[1].axvline(base, color="#333", ls="--", lw=1)
ax[1].text(base + 1, -0.62, f"average of all days: {base:.0f}%", fontsize=10)
ax[1].set_ylim(K_FINAL - 0.5, -0.9)
for i, v in enumerate(pi_share.values):
    ax[1].text(v + 1, i, f"{v:.0f}%", va="center", fontsize=11)
ax[1].set_yticks(range(K_FINAL))
ax[1].set_yticklabels([f"C{c}" for c in prof.index])
ax[1].set_xlim(0, 100)
ax[1].set_xlabel(f"% of the type's days (big income = at least {LARGE_INCOME:.0f} BYN)")
ax[1].set_title(f"(b) % within {INCOME_WINDOW_DAYS} days after a big income\n{'no clear pattern' if p_pi > 0.05 else 'pattern found'} (p = {p_pi:.2f})", loc="left")
verdict = "No clear evidence that day type depends on weekday or income timing" if min(p_wd, p_pi) > 0.05 \
    else "Some evidence that day type depends on weekday and/or income timing"
fig.suptitle(verdict, x=0.01, ha="left", fontsize=13, fontweight="bold", y=1.04)
save(fig, "fig8_timing.png")

# %% [markdown]
# ## 7. Validation and robustness
#
# Do the conclusions survive reasonable changes to the method?
#
# * **Silhouette per day**: are some days badly assigned?
# * **Bootstrap**: stability from section 5.
# * **Other linkage methods**: average and complete linkage, which merge clusters by a different rule than Ward.
#   Single linkage is also reported; it is well known to "chain" long straggly clusters together, so a low agreement
#   with it is expected and is not a sign that Ward is wrong.
# * **Different data decision**: put the loans back into the features.
# * **Different algorithm family entirely**: K-means (K_FINAL clusters), as an external cross-check.

# %%
def ari_vs_method(Z, labels_ref, k, method):
    Lm = linkage(Z, method=method)
    labm = fcluster(Lm, k, criterion="maxclust")
    return float(adjusted_rand_score(labels_ref, labm))


cons_loans = exp.copy()
cons_loans.loc[cons_loans.group == "Loan", "group"] = "Irregular"
daily_L = daily_features(cons_loans, calendar)
act_L = daily_L[daily_L.total > 0]
ZL = StandardScaler().fit_transform(act_L[FEATURES])
LabL = pd.Series(fcluster(linkage(ZL, method=LINKAGE_METHOD), K_FINAL, criterion="maxclust"), index=act_L.index)
common = active.index.intersection(act_L.index)
ari_loans = adjusted_rand_score(active.cluster.loc[common], LabL.loc[common])

from sklearn.cluster import KMeans  # only used here, as an external cross-check
km_labels = KMeans(K_FINAL, n_init=50, random_state=SEED).fit_predict(Z)
ari_kmeans = adjusted_rand_score(active.cluster.values, km_labels)

robust = {
    "80% bootstrap (mean ARI)": float(ksel.bootstrap_ari[K_FINAL]),
    "Average linkage vs Ward": ari_vs_method(Z, active.cluster.values, K_FINAL, "average"),
    "Complete linkage vs Ward": ari_vs_method(Z, active.cluster.values, K_FINAL, "complete"),
    "Single linkage vs Ward (chaining expected)": ari_vs_method(Z, active.cluster.values, K_FINAL, "single"),
    "Loans added back vs excluded": float(ari_loans),
    "K-means (cross-check) vs Ward": float(ari_kmeans),
}
sil = silhouette_samples(Z, active.cluster.values)
print("Mean silhouette:", round(sil.mean(), 3))
print("Share of days with negative silhouette:", f"{(sil < 0).mean():.1%}")
print(json.dumps({k: round(v, 3) for k, v in robust.items()}, indent=2))

fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1], "wspace": 0.8})
ypos = 0
ticks, tick_lab = [], []
for c in prof.index:
    s = np.sort(sil[(active.cluster == c).values])
    ax[0].fill_betweenx(np.arange(ypos, ypos + len(s)), 0, s, color=col[c], alpha=0.9)
    ticks.append(ypos + len(s) / 2)
    tick_lab.append(f"C{c}")
    ypos += len(s) + 8
ax[0].axvline(sil.mean(), color="#333", ls="--", lw=1)
ax[0].text(sil.mean() + 0.01, ypos * 0.02, f"average = {sil.mean():.2f}", fontsize=10)
ax[0].set_yticks(ticks)
ax[0].set_yticklabels(tick_lab)
ax[0].set_xlabel("Silhouette (above 0 = day fits its group)")
ax[0].set_title("(a) How well each day fits its group", loc="left")
ax[0].grid(axis="y", visible=False)
plain = {"80% bootstrap (mean ARI)": "Re-run on random 80% of days",
         "Average linkage vs Ward": "Other merge rule (average)",
         "Complete linkage vs Ward": "Other merge rule (complete)",
         "Single linkage vs Ward (chaining expected)": "Single linkage (expected to differ)",
         "Loans added back vs excluded": "Loans put back into the data",
         "K-means (cross-check) vs Ward": "Other method (k-means)"}
names_r = list(robust)
vals_r = [robust[nm] for nm in names_r]
bar_colors = ["#D55E00" if "chaining" in nm else "#6C8EAD" for nm in names_r]
ax[1].barh(range(len(vals_r)), vals_r, color=bar_colors)
for i, v in enumerate(vals_r):
    ax[1].text(v + 0.015, i, f"{v:.2f}", va="center", fontsize=11, fontweight="bold")
ax[1].set_yticks(range(len(vals_r)))
ax[1].set_yticklabels([plain[nm] for nm in names_r])
ax[1].invert_yaxis()
ax[1].set_xlim(0, 1.1)
ax[1].set_xlabel("Agreement with the main result (1 = identical)")
ax[1].set_title("(b) Do other choices give the same groups?", loc="left")
fig.suptitle("Validation: most days fit their group, and the groups hold up when the data or "
             "method is changed", x=0.01, ha="left", fontsize=12.5, fontweight="bold", y=1.04)
save(fig, "fig9_validation.png")

# %% [markdown]
# ## 8. Save results and print the headline numbers

# %%
out = active[["total", "n_txn", "share_Essential", "share_Social", "share_Irregular", "cluster", "name", "weekday", "post_income"]].copy()
out.index.name = "date"
nos = pd.DataFrame({"total": 0.0, "n_txn": 0, "cluster": 0, "name": "No-spend day"}, index=daily.index[daily.total == 0])
nos.index.name = "date"
pd.concat([out, nos]).sort_index().to_csv(RES / "daily_clusters.csv")

key = {
    "audit": audit,
    "n_calendar_days": n_days, "n_active_days": n_active, "n_nospend_days": n_nospend,
    "linkage_method": LINKAGE_METHOD, "k_final": K_FINAL, "best_k_by_silhouette": best_k,
    "silhouette_k_final": float(ksel.silhouette[K_FINAL]), "cophenetic_correlation": float(coph_corr),
    "robustness_ari": robust,
    "permutation_p_weekday": p_wd, "permutation_p_post_income": p_pi,
    "large_income_threshold_byn": LARGE_INCOME, "income_window_days": INCOME_WINDOW_DAYS,
    "clusters": {int(c): {"name": names[c], "days": int(prof.days[c]), "pct_days": round(prof.pct_of_all_days[c], 1),
                          "pct_spend": round(prof.pct_of_spend[c], 1), "mean_spend": round(prof.mean_spend[c], 1)}
                 for c in prof.index},
}
(RES / "key_results.json").write_text(json.dumps(key, indent=2, default=float))
print(json.dumps(key["clusters"], indent=2))
print("\nSaved: figures/*.png, results/*.csv, results/key_results.json")
