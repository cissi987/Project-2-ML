"""Check every number of report.tex against the results of the two studies.

    cd report
    python report_numbers.py

For each number in the text, the tables and Appendix A, the script recomputes the exact LaTeX snippet from results/spatial/
and results/temporal/ and checks that report.tex contains it. It also checks the qualitative claims (which method is best,
etc.). After a new run, the lines marked UPDATE are exactly what has to change in the report; the new snippet is printed.
Exit code 0 if everything matches, 1 otherwise. Reads aggregate files only (no confidential data). Python 3.8+, pandas.
"""
import json
import os
import re
import sys
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SPATIAL = os.path.join(HERE, "..", "results", "spatial")
TEMPORAL = os.path.join(HERE, "..", "results", "temporal")
TEX = os.path.join(HERE, "report.tex")

tex = re.sub(r"\s+", " ", open(TEX, encoding="utf-8").read())
checks = []  # (section, description, snippet expected in report.tex)
claims = []  # (section, claim, holds)


def number(section, description, snippet):
    """snippet: the LaTeX text expected in the report, or a function returning it (for items that may not exist after a new run)."""
    if callable(snippet):
        try:
            snippet = snippet()
        except (KeyError, IndexError, ValueError) as exc:
            claims.append((section, f"{description}: cannot be computed from the new results ({exc!r}); rewrite this sentence", False))
            return
    checks.append((section, description, re.sub(r"\s+", " ", snippet)))


def claim(section, text, holds):
    """holds: a function returning whether the claim is true for the results."""
    try:
        result = bool(holds())
    except (KeyError, IndexError, ValueError) as exc:
        claims.append((section, f"{text}: cannot be checked on the new results ({exc!r}); rewrite this sentence", False))
        return
    claims.append((section, text, result))


def fmt(x, digits):
    """Round half up, as in the report (Python's format rounds half to even), without a sign on zero."""
    q = Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    text = str(q)
    return text[1:] if text.startswith("-") and q == 0 else text


def r2(x):
    return fmt(x, 2)


def r1(x):
    return fmt(x, 1)


def signed(x, digits):
    """$-0.041$ style (LaTeX minus), no sign for positive numbers."""
    s = fmt(x, digits)
    return f"$-{s[1:]}$" if s.startswith("-") else s


def plus(x, digits):
    """$+0.033$ / $-0.033$ style."""
    s = fmt(x, digits)
    return f"${s}$" if s.startswith("-") else f"$+{s}$"


def interval(lo, hi, digits):
    return f"$[{fmt(lo, digits)}, {fmt(hi, digits)}]$"


def rng(lo, hi, fmt):
    a, b = fmt(lo), fmt(hi)
    return a if a == b else f"{a}--{b}"


WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
def word(n):
    """Number word as written in the report (one ... ten), digits above."""
    return WORDS.get(int(n), str(int(n)))


TEX_NUM = {3e-4: r"3\!\cdot\!10^{-4}", 1e-3: r"10^{-3}", 3e-3: r"3\!\cdot\!10^{-3}", 1e-6: r"10^{-6}", 1e-5: r"10^{-5}", 1e-4: r"10^{-4}"}


def tex_value(v):
    for k, t in TEX_NUM.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and np.isclose(v, k, rtol=1e-6, atol=0):
            return t
    if isinstance(v, float) and float(v).is_integer():
        return str(int(v))
    return str(v)


def tex_set(name, values, chosen):
    items = [(r"\mathbf{" + tex_value(v) + "}") if np.isclose(v, chosen) else tex_value(v) for v in values]
    return "$" + name + r"\in\{" + ",".join(items) + r"\}$"


# =====================================================================================================================
# spatial study
agg = pd.read_csv(os.path.join(SPATIAL, "aggregates.csv"))
main = agg[agg.run == "main split"]
METHODS = ["PDP", "MC dropout", "Deep ensemble"]
FRACTIONS = [0.1, 0.25, 0.5, 1.0]


def a(method, variant, group, fraction, col):
    r = main[(main.method == method) & (main.variant == variant) & (main.group == group) & np.isclose(main.fraction, fraction)]
    if len(r) != 1:
        raise KeyError(f"{method}/{variant}/{group}/{fraction}: {len(r)} rows in aggregates.csv")
    return float(r[col].iloc[0])


# ---- data and split (method_tables/split_summary.csv, subset_sizes.csv)
ss = pd.read_csv(os.path.join(SPATIAL, "method_tables", "split_summary.csv"))


def s(split, group, col):
    return float(ss[(ss.split == split) & (ss.group == group)][col].iloc[0])


def pooled(group):
    """Rows and mean PM2.5 of a group (car / station) over the training, validation and test blocks."""
    t = ss[(ss.split != "all") & (ss.group == group) & (ss.n_rows > 0)]
    return float(t.n_rows.sum()), float((t.n_rows * t.pm25_mean).sum() / t.n_rows.sum())


n_all = int(s("all", "all", "n_rows"))
number("II-C Data", "rows", lambda: (f"it contains {n_all:,}".replace(",", "{,}") + r" \pmtf{} measurements"))
share_st = pooled("station")[0] / n_all
number("II-C Data", "shares", lambda: (f"{fmt(100 * (1 - share_st), 0)}\\% from instrumented cars and {fmt(100 * share_st, 0)}\\% from fixed stations"))
number("II-C Data", "blocks with data", lambda: (f"of which {int(s('all', 'all', 'n_blocks'))} contain measurements; the stations lie in {word(int(ss[(ss.split != 'all') & (ss.group == 'station')].n_blocks.sum()))} of them"))
number("II-C Data", "mean and SD", lambda: (f"(mean {r1(s('all', 'all', 'pm25_mean'))}\\ugm, standard deviation {r1(s('all', 'all', 'pm25_sd'))}\\ugm)"))
number("II-C Data", "station and car means", lambda: (f"higher at the stations ({r1(pooled('station')[1])}\\ugm) than in the car measurements ({r1(pooled('car')[1])}\\ugm)"))
for split, words in [("test", "the test set"), ("val", "the validation set"), ("train", "the training set")]:
    rows = f"{int(s(split, 'all', 'n_rows')):,}".replace(",", "{,}")
    number("II-D Protocol", f"{split} blocks and rows", lambda: (f"{words} ({int(s(split, 'all', 'n_blocks'))} blocks, {rows} rows"))
number("II-D Protocol", "station share of the test rows", lambda: (f"({fmt(100 * s('test', 'station', 'n_rows') / s('test', 'all', 'n_rows'), 0)}\\% of the test rows)"))
sub = pd.read_csv(os.path.join(SPATIAL, "method_tables", "subset_sizes.csv")).groupby("fraction").n_blocks.mean()
number("II-D Protocol", "places per fraction", lambda: ("i.e.\\ " + ", ".join(f"{fmt(v, 0)}" for v in sub.values[:-1]) + f" and {fmt(sub.values[-1], 0)} places"))

# ---- hyperparameters (method_tables/tuning_*.csv, ablation_pdp.csv, ensemble_size.csv)
tp = pd.read_csv(os.path.join(SPATIAL, "method_tables", "tuning_pdp.csv"))
tm = pd.read_csv(os.path.join(SPATIAL, "method_tables", "tuning_mcdropout.csv"))
te = pd.read_csv(os.path.join(SPATIAL, "method_tables", "tuning_ensemble.csv"))
ab = pd.read_csv(os.path.join(SPATIAL, "method_tables", "ablation_pdp.csv")).set_index("variant")
es = pd.read_csv(os.path.join(SPATIAL, "method_tables", "ensemble_size.csv"))
bp, bm, be = tp.iloc[0], tm.iloc[0], te.iloc[0]
number("II-B Hyperparameters", "PDP selection",
       lambda: (f"For PDP, {len(tp)} configurations selected $\\beta={tex_value(float(bp.beta))}$, {word(int(bp.depth))} hidden layers of {int(bp.width)} units, "
       f"dropout {tex_value(float(bp.p_drop))} (as a regularizer) and learning rate ${tex_value(float(bp.lr))}$"))
number("II-B Hyperparameters", "PDP ablation", lambda:
       f"the validation NLL rises from {r2(ab.loc['selected configuration', 'val_nll'])} to {r2(ab.loc['plain NLL (beta = 0)', 'val_nll'])}, "
       f"and without dropout to {r2(ab.loc['no dropout', 'val_nll'])}")
number("II-B Hyperparameters", "MC dropout selection",
       lambda: (f"For MC dropout, {len(tm)} configurations of a smaller space selected {word(int(bm.depth))} layers of {int(bm.width)} units and dropout {tex_value(float(bm.p_drop))}"))
es_raw = es[(es.recalibrated == False) & (es.get("bagging", pd.Series(False, index=es.index)) != True)].set_index("members")  # noqa: E712
number("II-B Hyperparameters", "ensemble size",
       lambda: (f"its validation NLL falls from {r2(es_raw.loc[1, 'val_nll'])} with one member to {r2(es_raw.loc[5, 'val_nll'])} with five"))
claim("IV Limitations", f"the sentence on MC dropout's smaller tuning budget is there exactly when it had fewer trials (MC {len(tm)}, PDP {len(tp)})",
      lambda: (("smaller tuning budget" in tex) == (len(tm) < len(tp))))
claim("II-B Hyperparameters", "'and hardly beyond': 10 members improve the validation NLL by < 0.02 over 5",
      lambda: (es_raw.loc[5, "val_nll"] - es_raw.val_nll.min() < 0.02))

# ---- Table I
rows = []
for fraction, label in [(0.1, "10"), (1.0, "100")]:
    best = {c: min((r2(a(m, "raw", "all", fraction, c)) for m in METHODS), key=float) for c in ["crps", "rmse_mean"]}
    for m, name in zip(METHODS, ["PDP", "MC dropout", "Ensemble"]):
        cells = []
        for c in ["crps", "rmse_mean", "cover95", "ssrat"]:
            v, sd = a(m, "raw", "all", fraction, c), a(m, "raw", "all", fraction, c + "_sd")
            text = r2(v)
            if c in best and r2(v) == best[c]:
                text = r"\textbf{" + text + "}"
            cells.append(text + r"$\pm$" + r2(sd))
        row = f"{name} & " + " & ".join(cells) + r" \\"
        rows.append(row)
        number("Table I", f"{label}% {name}", lambda: (row))

# ---- results text
inc = {m: 100 * (a(m, "raw", "all", 0.1, "crps") / a(m, "raw", "all", 1.0, "crps") - 1) for m in METHODS}
number("III Results", "CRPS increase 34 -> 4 blocks",
       lambda: (f"the CRPS increases by {fmt(inc['MC dropout'], 0)}\\% for MC dropout, {fmt(inc['PDP'], 0)}\\% for PDP and {fmt(inc['Deep ensemble'], 0)}\\% for the ensemble"))
claim("III Results", "ordering MC dropout < PDP < ensemble of the CRPS increase (as written)", lambda: (inc["MC dropout"] <= inc["PDP"] <= inc["Deep ensemble"]))
claim("III Results", "'the ensemble gains the most from additional places'", lambda: (inc["Deep ensemble"] == max(inc.values())))
cov10 = [a(m, "raw", "all", 0.1, "cover95") for m in METHODS]
ss10 = [a(m, "raw", "all", 0.1, "ssrat") for m in METHODS]
number("III Results", "raw coverage at 10%", lambda: (f"cover only {rng(100 * min(cov10), 100 * max(cov10), lambda x: fmt(x, 0))}\\% of the test observations (SSRAT {rng(min(ss10), max(ss10), r2)})"))
number("Ethical risks", "raw coverage at 10%", lambda: (f"the raw 95\\% intervals cover only {rng(100 * min(cov10), 100 * max(cov10), lambda x: fmt(x, 0))}\\% of the observations"))
cov100 = [a(m, "raw", "all", 1.0, "cover95") for m in METHODS]
number("III Results", "raw coverage at 100%", lambda: (f"against {rng(100 * min(cov100), 100 * max(cov100), lambda x: fmt(x, 0))}\\% with all blocks"))
rec = [a(m, "recalibrated", "all", f, "cover95") for m in METHODS for f in FRACTIONS]
number("III Results", "recalibrated coverage", lambda: (f"restores a coverage of {rng(min(rec), max(rec), r2)} at every fraction"))
number("Ethical risks", "recalibrated coverage", lambda: (f"(coverage {rng(min(rec), max(rec), r2)} for every method and fraction)"))
dc = max(abs(a(m, "recalibrated", "all", f, "crps") - a(m, "raw", "all", f, "crps")) for m in METHODS for f in FRACTIONS)
number("III Results", "CRPS change by recalibration", lambda: (f"changing the CRPS by at most {r2(dc)}\\ugm"))
al = [a(m, "raw", "all", f, "mean_alea_sd_log") for m in METHODS for f in FRACTIONS]
ee = [a("Deep ensemble", "raw", "all", f, "mean_epis_sd_log") for f in FRACTIONS]
em = [a("MC dropout", "raw", "all", f, "mean_epis_sd_log") for f in FRACTIONS]
number("III Results", "uncertainty components",
       lambda: (f"({rng(min(al), max(al), r2)} on the log scale) dominates the epistemic one, which stays at {rng(min(ee), max(ee), r2)} for the deep ensemble "
       f"and {rng(min(em), max(em), r2)} for MC dropout"))
number("III Results", "test station and car means", lambda: (f"(mean {r1(a('PDP', 'raw', 'station', 1.0, 'y_mean'))} against {r1(a('PDP', 'raw', 'car', 1.0, 'y_mean'))}\\ugm)"))
b10 = [-a(m, "raw", "station", 0.1, "bias_mean") for m in METHODS]
number("III Results", "station bias at 10%", lambda: (f"by {rng(min(b10), max(b10), r1)}\\ugm{{}} with 10\\% of the blocks"))
number("Ethical risks", "station bias at 10%", lambda: (f"is under-predicted by {rng(min(b10), max(b10), r1)}\\ugm"))
b100 = {m: -a(m, "raw", "station", 1.0, "bias_mean") for m in METHODS}
number("III Results", "station bias at 100%",
       lambda: (f"and by {r1(b100['Deep ensemble'])} (ensemble), {r1(b100['PDP'])} (PDP) and {r1(b100['MC dropout'])}\\ugm{{}} (MC dropout) with all of them"))
claim("III Results", "all methods under-predict the station at every fraction",
      lambda: (all(a(m, "raw", "station", f, "bias_mean") < 0 for m in METHODS for f in FRACTIONS)))
stc = {m: [a(m, "raw", "station", f, "cover95") for f in FRACTIONS] for m in METHODS}
claim("III Results", "with all blocks the ensemble and MC dropout keep 95% at the station (rounded), PDP does not",
      lambda: (all(round(stc[m][3], 2) >= 0.95 for m in ["Deep ensemble", "MC dropout"]) and round(stc["PDP"][3], 2) < 0.95))
fewer = [v for vs in stc.values() for v in vs[:3]]
number("III Results", "station coverage with all blocks (PDP)", lambda: (f"keep a 95\\% coverage at the station (PDP {r2(stc['PDP'][3])})"))
number("III Results", "station coverage with half of the blocks or fewer", lambda: (f"with half of the blocks or fewer {rng(min(fewer), max(fewer), r2)}."))
number("Ethical risks", "lowest station coverage", lambda: (f"with a coverage down to {r2(min(v for vs in stc.values() for v in vs))}"))
es_st = [a("Deep ensemble", "raw", "station", f, "mean_epis_sd_log") for f in FRACTIONS]
es_car = [a("Deep ensemble", "raw", "car", f, "mean_epis_sd_log") for f in FRACTIONS]
number("IV Discussion", "ensemble epistemic SD when blocks are removed", lambda: (f"their epistemic spread stays at {rng(min(ee), max(ee), r2)} when blocks are removed"))
mc_st = [a("MC dropout", "raw", "station", f, "mean_epis_sd_log") for f in FRACTIONS]
mc_car = [a("MC dropout", "raw", "car", f, "mean_epis_sd_log") for f in FRACTIONS]


# ---- comparison of the methods (paired_differences.csv, paired_wins.csv)
pdf = pd.read_csv(os.path.join(SPATIAL, "paired_differences.csv"))


def pdiff(fraction, first, second, metric="crps"):
    r = pdf[np.isclose(pdf.fraction, fraction) & (pdf.metric == metric)
            & (((pdf["first"] == first) & (pdf.second == second)) | ((pdf["first"] == second) & (pdf.second == first)))]
    if len(r) != 1:
        raise KeyError((fraction, first, second))
    r = r.iloc[0]
    sign = 1 if r["first"] == first else -1
    lo, hi = sorted([sign * r.ci_low, sign * r.ci_high])
    return sign * r["diff"], lo, hi


E, P, Mc = "Deep ensemble (raw)", "PDP (raw)", "MC dropout (raw)"
d, lo, hi = pdiff(1.0, E, P)
number("III Results", "ensemble - PDP at 100%", lambda: (f"{signed(d, 3)}\\ugm{{}} against PDP (95\\% block-bootstrap interval {interval(lo, hi, 3)})"))
claim("III Results", "ensemble has the lowest CRPS at 100% (both intervals below 0)", lambda: (hi < 0 and pdiff(1.0, E, Mc)[2] < 0))
d_ep = pdiff(1.0, E, P)[0]
d, lo, hi = pdiff(1.0, E, Mc)
number("III Results", "ensemble - MC dropout at 100%", lambda: (f"and {signed(d, 3)}\\ugm{{}} against MC dropout ({interval(lo, hi, 3)})"))
rel_p = -100 * d_ep / a("PDP", "raw", "all", 1.0, "crps")
rel_m = -100 * d / a("MC dropout", "raw", "all", 1.0, "crps")
number("III Results", "relative size of the differences at 100%", lambda: (f"i.e.\\ {r1(rel_p)} and {r1(rel_m)}\\%: consistent, but small"))
number("IV Discussion", "cost and gain of the ensemble", lambda: (f"This costs five trainings instead of one for a CRPS gain of {r1(rel_p)}\\% over PDP"))
d, lo, hi = pdiff(0.1, P, E)
number("III Results", "PDP - ensemble at 10%", lambda: (f"(PDP minus ensemble {signed(d, 3)}, {interval(lo, hi, 3)};"))
claim("III Results", "'tied' at 10%: the interval of PDP - ensemble contains 0", lambda: (lo <= 0 <= hi))
d, lo, hi = pdiff(0.1, Mc, P)
number("III Results", "MC dropout - PDP at 10%", lambda: (f"MC dropout minus PDP {plus(d, 3)}, {interval(lo, hi, 3)})"))
claim("III Results", "'the three methods are tied' at 10%: every pairwise interval contains 0",
      lambda: (all(pdiff(0.1, x, y)[1] <= 0 <= pdiff(0.1, x, y)[2] for x, y in [(E, P), (E, Mc), (Mc, P)])))
mid = max(abs(pdiff(f, x, y)[0]) for f in [0.25, 0.5] for x, y in [(E, P), (E, Mc), (Mc, P)])
number("III Results", "largest difference at 25-50%", lambda: (f"they differ by at most {r2(mid)}\\ugm"))
w = pd.read_csv(os.path.join(SPATIAL, "paired_wins.csv"))
w = w[(w.metric == "crps") & (w.variant == "recalibrated")]


def wins(fraction, method, versus):
    r = w[np.isclose(w.fraction, fraction) & (w.method == method) & (w.versus == versus)].iloc[0]
    return int(r.wins), int(r.runs)


n1, r_ = wins(1.0, "Deep ensemble", "MC dropout")
n2, _ = wins(1.0, "Deep ensemble", "PDP")
number("III Results", "wins at 100%", lambda: (f"the ensemble beats MC dropout in {n1}/{r_} splits and PDP in {n2}/{r_}"))
number("III Results", "number of other splits", lambda: (f"The {word(r_)} other split strategies show the same crossover"))
number("III Results", "wins at 10 and 25%",
       lambda: (f"PDP beats the ensemble in {wins(0.1, 'PDP', 'Deep ensemble')[0]} and {wins(0.25, 'PDP', 'Deep ensemble')[0]} splits "
       f"and MC dropout in {wins(0.1, 'PDP', 'MC dropout')[0]} and {wins(0.25, 'PDP', 'MC dropout')[0]}"))
oth = agg[(agg.run != "main split") & (agg.group == "all")]

# ---- qualitative claims of the abstract, discussion and summary
crps = {f: {m: a(m, "raw", "all", f, "crps") for m in METHODS} for f in FRACTIONS}
claim("Abstract/IV", "with all places the deep ensemble has the lowest CRPS", lambda: (min(crps[1.0], key=crps[1.0].get) == "Deep ensemble"))
claim("Abstract/IV", "with few places (10%) PDP is as good or better than the ensemble (rounded CRPS)",
      lambda: (round(crps[0.1]["PDP"], 2) <= round(crps[0.1]["Deep ensemble"], 2)))
claim("Abstract/IV", "with few places (10%) MC dropout is as good as PDP (rounded CRPS)",
      lambda: (r2(crps[0.1]["MC dropout"]) == r2(crps[0.1]["PDP"])))
_dm = pdiff(1.0, Mc, P)
number("IV Discussion", "MC dropout - PDP with all blocks", lambda: (f"MC dropout matches PDP at every fraction (with all blocks {plus(_dm[0], 3)}\\ugm, {interval(_dm[1], _dm[2], 3)})"))
claim("IV Discussion", "MC dropout 'matches PDP at every fraction': every interval of MC dropout - PDP contains 0",
      lambda: (all(pdiff(f, Mc, P)[1] <= 0 <= pdiff(f, Mc, P)[2] for f in FRACTIONS)))
ss100 = {m: a(m, "raw", "all", 1.0, "ssrat") for m in METHODS}
number("IV Discussion", "MC dropout SSRAT with all blocks", lambda: (f"is the best calibrated with all blocks (SSRAT {r2(ss100['MC dropout'])})"))
claim("IV Discussion", "MC dropout is the best calibrated with all blocks (SSRAT closest to 1)",
      lambda: (min(ss100, key=lambda m: abs(ss100[m] - 1)) == "MC dropout"))
claim("IV Discussion", "MC dropout's epistemic spread 'shrinks when places are removed' (10% < 100%)",
      lambda: (a("MC dropout", "raw", "all", 0.1, "mean_epis_sd_log") < a("MC dropout", "raw", "all", 1.0, "mean_epis_sd_log")))
claim("Abstract", "'the epistemic uncertainty does not grow when places are removed' (ensemble and MC: 10% at most 0.01 above 100%)",
      lambda: (all(a(m, "raw", "all", 0.1, "mean_epis_sd_log") <= a(m, "raw", "all", 1.0, "mean_epis_sd_log") + 0.01 for m in ["MC dropout", "Deep ensemble"])))

# ---- Appendix A: search spaces and member removal
number("Appendix A", "PDP row",
       lambda: (f"PDP ({len(tp)}) & " + ", ".join([
           tex_set("w", [64, 128, 256, 512], bp.width), tex_set("d", [2, 3, 4], bp.depth), tex_set("p", [0, 0.05, 0.1, 0.2], bp.p_drop),
           tex_set(r"\eta", [3e-4, 1e-3, 3e-3], bp.lr), tex_set(r"\lambda", [1e-6, 1e-5, 1e-4, 1e-3], bp.wd),
           tex_set(r"\beta", [0, 0.25, 0.5, 1], bp.beta)])))
number("Appendix A", "PDP row, variance head, warm-up, batch",
       lambda: (r"var.\ $\in\{$" + ("\\textbf{softplus}, log" if bp.var_param == "softplus" else "softplus, \\textbf{log}") + r"$\}$, warm-up "
       + tex_set("", [0, 5], bp.warmup).replace("$\\in", "$\\in") + ", " + tex_set("B", [256, 512, 1024], bp.batch)))
rank = {1: "the best", 2: "the second best", 3: "the third best"}[int(be.rank_single)]
number("Appendix A", "ensemble row",
       lambda: (f"Deep ensemble ({len(te)}) & the {len(te)} best PDP configurations, each as an ensemble of 5; selected: {rank} single network "
       f"($w={int(be.width)}$, $d={int(be.depth)}$, $p={tex_value(float(be.p_drop))}$, $\\eta={tex_value(float(be.lr))}$, $\\lambda={tex_value(float(be.wd))}$, "
       f"$\\beta={tex_value(float(be.beta))}$, {'log-variance' if be.var_param == 'logvar' else 'softplus'} head, warm-up {int(be.warmup)}, $B={int(be.batch)}$)"))
number("Appendix A", "MC dropout row",
       lambda: (f"MC dropout ({len(tm)}) & " + ", ".join([
           tex_set("w", [64, 128, 256], bm.width), tex_set("d", [2, 3, 4], bm.depth), tex_set("p", [0.05, 0.1, 0.2, 0.3], bm.p_drop),
           tex_set(r"\eta", [3e-4, 1e-3, 3e-3], bm.lr), tex_set(r"\lambda", [1e-5, 1e-4, 1e-3], bm.wd)])))
gaps = []
dropped_main = 0
for file, is_main in [("summary_ensemble.csv", True), ("summary_all_splits_ensemble.csv", False)]:
    t = pd.read_csv(os.path.join(SPATIAL, "method_tables", file))
    if is_main:
        dropped_main = int(t.members_dropped.sum())
    for v in t.member_val_nll_all:
        x = np.array(json.loads(v))
        gaps.append(dict(main=is_main, worst=float(np.max(x - np.median(x))), above=list(x - np.median(x))))
g = pd.DataFrame(gaps)
gm = g[g.main].worst
every = np.concatenate([np.array(v) for v in g.above])
kept, removed = every[every <= 0.3], every[every > 0.3]
number("Appendix A", "member gaps on the main split",
       lambda: (f"the worst member of an ensemble lies a median {r2(gm.median())} (90\\% quantile {r2(gm.quantile(0.9))}) above the median member"))
if len(removed):
    big = f"{fmt(removed.max(), 0)}" if removed.max() >= 10 else r2(removed.max())
    number("Appendix A", "kept and removed members",
           lambda: (f"the kept worst members lie at most {r2(kept.max())} above it, and the {word(len(removed))} removed members {r2(removed.min())} to {big} above it"))
claim("Appendix A", "no member was removed on the main split", lambda: (dropped_main == 0))
claim("Appendix A", "0.3 lies in the gap between kept and removed members", lambda: ((kept.max() < 0.3) and (len(removed) == 0 or removed.min() > 0.3)))

# =====================================================================================================================
# temporal study
bs = pd.read_csv(os.path.join(TEMPORAL, "backtest_summary.csv"))
po = pd.read_csv(os.path.join(TEMPORAL, "backtest_per_origin.csv"))
hz = pd.read_csv(os.path.join(TEMPORAL, "skill_by_horizon.csv"))
NN = ["pdp", "mcdropout", "ensemble"]


def summ(model, variant="w"):
    return bs[(bs.model == model) & (bs.variant == variant)].iloc[0]


day1 = {m: 100 * hz.loc[hz.horizon == 1, m].iloc[0] for m in NN + ["rf"]}
skill = {m: 100 * summ(m).skill_vs_climatology for m in NN + ["rf"]}
for m, name in [("pdp", "PDP"), ("mcdropout", "MC dropout"), ("ensemble", "Ensemble"), ("rf", "Random forest")]:
    r = summ(m)
    sk = signed(100 * r.skill_vs_climatology, 1)
    d1 = r1(day1[m])
    row = (f"{name} & {sk} [{signed(100 * r.skill_ci_lo, 1)}, {signed(100 * r.skill_ci_hi, 1)}] & {d1} & {int(r.wins)}/{int(r.origins)} & "
           f"{fmt(100 * r.coverage90, 0)} ({fmt(100 * r.coverage90_min, 0)}--{fmt(100 * r.coverage90_max, 0)}) \\\\")
    number("Table II", name, lambda: (row))
number("Abstract", "forecast skill", lambda: (f"improve on a climatology by up to {fmt(max(skill[m] for m in NN), 0)}\\% in CRPS"))
clim = po[po.model == "climatology"].pivot(index="origin", columns="variant", values="crps")
type_gain = 1 - clim["raw"] / clim["regional_raw"]
number("III Results", "type climatology vs hour climatology",
       lambda: (f"improves an hour-only climatology by {fmt(100 * type_gain.mean(), 1)}\\% in CRPS ({int((type_gain > 0).sum())} of {len(type_gain)} origins)"))
number("III Results", "neural skill range", lambda: (f"improve on this baseline by a further {rng(min(skill[m] for m in NN), max(skill[m] for m in NN), r1)}\\%"))
claim("III Results", "'the random forest does not' improve on the baseline", lambda: (skill["rf"] <= 0))


def per_origin_diff(model_a, variant_a, model_b, variant_b):
    x = po[(po.model == model_a) & (po.variant == variant_a)].set_index("origin").skill_clim
    y = po[(po.model == model_b) & (po.variant == variant_b)].set_index("origin").skill_clim
    d = 100 * (x - y).dropna()
    from scipy import stats
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), d.mean() - half, d.mean() + half


try:
    d, lo, hi = per_origin_diff("ensemble", "w", "pdp", "w")
    number("III Results", "ensemble minus PDP", lambda: (f"(ensemble minus PDP {signed(d, 1)}\\%, {interval(lo, hi, 1)};"))
    claim("III Results", "'cannot be told apart': the interval contains 0", lambda: (lo <= 0 <= hi))
    d, lo, hi = per_origin_diff("pdp", "oracle_weather", "pdp", "raw")
    number("III Results", "observed weather (PDP)", lambda: (f"does not improve PDP ({signed(d, 1)}\\%, {interval(lo, hi, 1)})"))
except ImportError:
    print("(scipy not installed: the two per-origin intervals of the forecast are not checked)")
number("III Results", "day-1 skill range", lambda: (f"The gain comes from day~1 ({rng(min(day1[m] for m in NN), max(day1[m] for m in NN), lambda x: fmt(x, 0))}\\%)"))
later = hz[hz.horizon >= 2][NN].mean()
number("III Results", "mean skill on days 2-7", lambda: (f"it averages at most {r1(100 * later.max())}\\% on days 2--7"))
cov = po[po.variant == "w"].pivot(index="origin", columns="model", values="cover")
cov.index = pd.to_datetime(cov.index)
early = cov[cov.index <= "2024-05-29"][NN]
number("III Results", "coverage up to 29 May", lambda: (f"cover {rng(100 * early.min().min(), 100 * early.max().max(), lambda x: fmt(x, 0))}\\% of the measurements at every origin up to 29~May"))
last3 = cov["pdp"].iloc[-3:]
number("III Results", "PDP coverage at the last three origins", lambda: (f"but for PDP only {fmt(100 * last3.iloc[0], 0)}, {fmt(100 * last3.iloc[1], 0)} and {fmt(100 * last3.iloc[2], 0)}\\% at the last three"))
number("Ethical risks", "coverage in early June", lambda: (f"covered only {rng(100 * last3.iloc[1:].min(), 100 * last3.iloc[1:].max(), lambda x: fmt(x, 0))}\\% of the measurements"))
bias = po.pivot_table(index="origin", columns=["model", "variant"], values="bias")
bias.index = pd.to_datetime(bias.index)
bp_ = -bias[("pdp", "w")].iloc[-2:]
bc_ = -bias[("climatology", "raw")].iloc[-2:]
number("III Results", "under-prediction at the last two origins",
       lambda: (f"(under-prediction by {rng(bp_.min(), bp_.max(), r1)}\\ugm{{}} at the last two origins, {rng(bc_.min(), bc_.max(), r1)}\\ugm{{}} for the climatology)"))

# ---- Appendix A: forecast searches
tt = {k: pd.read_csv(os.path.join(TEMPORAL, f"tuning_{k}.csv")) for k in ["pdp", "mcdropout", "rf"]}
best_t = json.load(open(os.path.join(TEMPORAL, "best_configs.json")))
b = best_t["pdp"]
number("Appendix A", "forecast PDP row",
       lambda: (f"PDP ({len(tt['pdp'])}) & as in the spatial study with {tex_set('w', [64, 128, 256], b['width'])}; selected $d={b['depth']}$, $p={tex_value(b['p_drop'])}$, "
       f"$\\eta={tex_value(b['lr'])}$, $\\lambda={tex_value(b['wd'])}$, $\\beta={tex_value(b['beta'])}$, {'softplus' if b['var_param'] == 'softplus' else 'log-variance'}, "
       f"warm-up {b['warmup']}, $B={b['batch']}$"))
number("Appendix A", "forecast MC dropout row",
       lambda: (f"MC dropout ({len(tt['mcdropout'])}) & the PDP configuration with {tex_set('p', [0.05, 0.1, 0.2, 0.3], best_t['mcdropout']['p_drop'])}"))
rf = best_t["rf"]
number("Appendix A", "forecast random forest row",
       lambda: (f"Random forest ({len(tt['rf'])}) & trees $\\in\\{{" + ",".join(r"\mathbf{" + str(v) + "}" if v == rf["n_estimators"] else str(v) for v in [100, 200])
       + r"\}$, depth $\in\{" + ",".join(r"\mathbf{" + str(v) + "}" if v == rf["max_depth"] else str(v) for v in [6, 8, 12, 16])
       + r"\}$, min.\ leaf $\in\{" + ",".join(r"\mathbf{" + str(v) + "}" if v == rf["min_samples_leaf"] else str(v) for v in [5, 10, 20, 40])
       + r"\}$, features $\in\{" + ",".join(r"\mathbf{" + str(v) + "}" if np.isclose(v, rf["max_features"]) else str(v) for v in [0.33, 0.5, 0.8])
       + r"\}$, min.\ leaf of the variance forest $\in\{" + ",".join(r"\mathbf{" + str(v) + "}" if v == rf["var_min_leaf"] else str(v) for v in [30, 100]) + r"\}$"))
number("Appendix A", "tuning origin", lambda: (f"the validation days of the first origin, {pd.Timestamp(best_t['_tuning']['origin']).day}~{pd.Timestamp(best_t['_tuning']['origin']).strftime('%B')}"))

# =====================================================================================================================
print(f"Checking {len(checks)} numbers and {len(claims)} claims of {os.path.relpath(TEX)} against results/\n")
n_bad = 0
section = None
for sec, description, snippet in checks:
    if sec != section:
        print(f"[{sec}]")
        section = sec
    ok = snippet in tex
    n_bad += not ok
    print(f"  {'ok    ' if ok else 'UPDATE'} {description}" + ("" if ok else f"\n         new text: {snippet}"))
print("\n[claims]")
for sec, text, holds in claims:
    n_bad += not holds
    print(f"  {'ok    ' if holds else 'REVISE'} ({sec}) {text}")
print("\nTable I rows:\n  " + "\n  ".join(rows))
if n_bad:
    print(f"\n{n_bad} item(s) to update or revise.")
    sys.exit(1)
print("\nEvery number and claim matches the results.")
