"""Phase 0 data audit for the Glassdoor employer-brand case (IQVIA vs. CRO peers).

Run from the repo root:
    .venv/bin/python scripts/phase0_data_audit.py [path/to/glassdoor_reviews_hr.parquet]

Answers, before any modelling:
  A) real volume and date window of the whole parquet
  B) firm-name variants / legacy brands actually present as `firm`
  C) per-firm window, yearly volume and field quality for the five firms
  D) reviews per firm x status cell (current / former) against go/no-go thresholds
  E) text length, language and "no content" texts
  F) sanity check that ICON and PPD are the CROs and not homonyms
"""
import re
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from langdetect import DetectorFactory, detect
from langdetect.lang_detect_exception import LangDetectException

DetectorFactory.seed = 0  # langdetect is stochastic unless seeded

PARQUET = Path(sys.argv[1] if len(sys.argv) > 1 else "../glassdoor_reviews_hr.parquet")
OUT = Path("reports")
OUT.mkdir(exist_ok=True)

TARGET = "IQVIA"
PEERS = ["ICON", "PPD", "Syneos-Health", "Parexel"]
FIRMS = [TARGET] + PEERS
SEED = 42
CAPS = (2000, 1000)      # assignment figure vs. the professor's notebook figure
GREEN, AMBER = 300, 150  # min reviews per analysis cell
COVID_CUT = "2020-03-01"  # pre / post split used for the "before and after 2020" extra

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 110)


def section(title):
    print(f"\n{'=' * 100}\n{title}\n{'=' * 100}")


def status(s):
    s = str(s).lower()
    if s.startswith("current"):
        return "current"
    if s.startswith("former"):
        return "former"
    return "unknown"


def light(n):
    return "GREEN" if n >= GREEN else ("AMBER" if n >= AMBER else "RED")


def capped_sample(df, cap):
    """Same sampling as the professor's example notebook: up to `cap` reviews per firm, fixed seed."""
    return pd.concat(
        [g.sample(n=min(cap, len(g)), random_state=SEED) for _, g in df.groupby("firm")], ignore_index=True
    )


def cells(df, cols):
    return df.pivot_table(index="firm", columns=cols, values="pros", aggfunc="size", fill_value=0).loc[FIRMS]


# ------------------------------------------------------------------ A) whole parquet
section("A. WHOLE PARQUET: volume and date window")
allrows = pq.read_table(PARQUET, columns=["firm", "date_review"]).to_pandas()
allrows["date_review"] = pd.to_datetime(allrows["date_review"])
vc_all = allrows["firm"].value_counts()
print(f"Reviews: {len(allrows):,} | Firms: {len(vc_all):,} | Min reviews per firm: {vc_all.min()}")
print(f"Global window: {allrows['date_review'].min().date()} -> {allrows['date_review'].max().date()}")
del allrows

# ------------------------------------------------------------------ B) firm-name variants
section("B. FIRM NAMES: legacy or absorbed brands present as `firm` in the parquet")
patterns = {
    "IQVIA": r"iqvia|quintiles|\bims\b|ims-health|q2-solutions",
    "ICON": r"^icon\b|icon-plc|\bpra\b|pra-health|accellacare|docs-global|mapi",
    "PPD": r"\bppd\b|pharmaceutical-product|evidera|synexus|thermo",
    "Syneos-Health": r"syneos|inc-research|inventiv|kendle",
    "Parexel": r"parexel|liquent|execupharm",
}
for firm, pat in patterns.items():
    hits = {f: int(n) for f, n in vc_all.items() if re.search(pat, f, re.I)}
    print(f"{firm:14s} -> {hits}")

# ------------------------------------------------------------------ load the five firms
raw = pd.read_parquet(PARQUET, filters=[("firm", "in", FIRMS)])
raw["date_review"] = pd.to_datetime(raw["date_review"])
raw["status"] = raw["current"].map(status)
raw["year"] = raw["date_review"].dt.year
raw["half"] = raw["year"].astype(str) + "-H" + ((raw["date_review"].dt.month > 6) + 1).astype(str)
raw["period"] = (raw["date_review"] >= COVID_CUT).map({False: "1_pre", True: "2_post"})
for col in ["pros", "cons"]:
    raw[col] = raw[col].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()

# ------------------------------------------------------------------ C) window and field quality
section("C. FIVE FIRMS: window, volume over time, field quality")
win = raw.groupby("firm")["date_review"].agg(["min", "max", "count"]).loc[FIRMS]
win["min"], win["max"] = win["min"].dt.date, win["max"].dt.date
print(win)
win.to_csv(OUT / "phase0_window_by_firm.csv")

by_year = cells(raw, "year").T
print("\nReviews per year and firm:")
print(by_year)
by_year.to_csv(OUT / "phase0_reviews_by_year.csv")
print("\nReviews per half-year and firm (to spot drops after corporate events):")
print(cells(raw, "half").T)

print("\n`current` raw values (top 12):")
print(raw["current"].value_counts(dropna=False).head(12))
print("\nDerived status:", raw["status"].value_counts(dropna=False).to_dict())
print("`recommend` (v = yes, o = no opinion, x = no):", raw["recommend"].value_counts(dropna=False).to_dict())
print("`overall_rating`:", raw["overall_rating"].value_counts(dropna=False).sort_index().to_dict())
rec = cells(raw, "recommend")
print("\n`recommend` share per firm (%):")
print((100 * rec.div(rec.sum(axis=1), axis=0)).round(1))

src_cols = ["firm", "date_review", "current", "overall_rating", "recommend", "pros", "cons"]
print("\nNulls per column:", raw[src_cols].isna().sum().to_dict())
print("Empty texts after whitespace cleaning:", {c: int((raw[c] == "").sum()) for c in ["pros", "cons"]})
print(f"Exact duplicate rows: {raw.duplicated(subset=src_cols).sum()} | "
      f"same firm+pros+cons on any date: {raw.duplicated(subset=['firm', 'pros', 'cons']).sum()}")

# ------------------------------------------------------------------ D) go/no-go cells
section(f"D. GO/NO-GO CELLS (GREEN >= {GREEN}, AMBER {AMBER}-{GREEN - 1}, RED < {AMBER})")
full = cells(raw, "status")
full["total"] = full.sum(axis=1)
full["% former"] = (100 * full["former"] / full["total"]).round(1)
print("All reviews, firm x status:")
print(full)

for cap in CAPS:
    s = capped_sample(raw, cap)
    c = cells(s, "status")
    out = c.join(c[["current", "former"]].map(light).add_suffix("_light"))
    print(f"\nNLP sample capped at {cap} per firm (seed {SEED}), total {len(s):,} reviews, firm x status:")
    print(out)
    out.to_csv(OUT / f"phase0_cells_status_cap{cap}.csv")

sample = capped_sample(raw, CAPS[0])
for name, df in (("NLP sample capped at 2000", sample), ("all reviews", raw)):
    c = cells(df, "period")
    print(f"\n{name}, firm x period (cut {COVID_CUT}):")
    print(c.join(c.map(light).add_suffix("_light")))
    print(f"{name}, firm x period x status:")
    print(cells(df, ["period", "status"]))

# ------------------------------------------------------------------ E) text
section("E. TEXT (NLP sample capped at 2000): length, no-content texts, language")
for col in ["pros", "cons"]:
    w = sample[col].str.split().str.len()
    print(f"{col}: words -> median {w.median():.0f}, p90 {w.quantile(.9):.0f}, p99 {w.quantile(.99):.0f}, "
          f"max {w.max()} | >350 words (512-token truncation risk): {(w > 350).sum()}")

# Preliminary sizing only. Glassdoor enforces a minimum length, so "no cons" shows up padded
# ("None none none none none", "No cons that I can think of"). The final rule is validated by hand in phase 2.
CUE = re.compile(
    r"\b(?:none|nothing|n/?a|nil|nope|no cons?|no pros?|no complaints?|no downsides?|no negatives?|no issues?|"
    r"can'?t think|cannot think|not? (?:any|many|much)|so far so good)\b",
    re.I,
)
for col in ["pros", "cons"]:
    words = sample[col].str.split()
    n = words.str.len()
    uniq = words.map(lambda x: len({t.lower().strip(".,!") for t in x}))
    flag = (sample[col].str.contains(CUE) & (n <= 12)) | ((uniq <= 2) & (n >= 4))
    print(f"\n{col}: preliminary 'no content' share {100 * flag.mean():.1f} % | per firm: "
          f"{(100 * flag.groupby(sample['firm']).mean()).round(1).loc[FIRMS].to_dict()}")
    print(f"  mean overall_rating: no content {sample.loc[flag, 'overall_rating'].mean():.2f} "
          f"vs rest {sample.loc[~flag, 'overall_rating'].mean():.2f}")
    print("  examples:", list(sample.loc[flag, col].sample(8, random_state=1)))


def lang(text):
    try:
        return detect(text)
    except LangDetectException:
        return "undetermined"


joined = sample["pros"] + ". " + sample["cons"]
langs = joined.map(lang)
non_en = sample[langs != "en"].assign(lang=langs[langs != "en"])
print(f"\nDetected language (pros + cons): {langs.value_counts().head(8).to_dict()}")
print(f"Flagged as non-English: {len(non_en)} of {len(sample)} ({100 * len(non_en) / len(sample):.2f} %)")
print("Flagged examples (check by eye whether they are false positives):")
for _, r in non_en.head(12).iterrows():
    print(f"  [{r['firm']}|{r['lang']}] PROS: {r['pros'][:70]} || CONS: {r['cons'][:70]}")

# ------------------------------------------------------------------ F) are these the CROs?
section("F. HOMONYM CHECK: clinical vocabulary per firm (all reviews)")
CLIN = re.compile(r"\b(?:clinical|trials?|cras?|sponsors?|monitoring|study|studies|cro|protocol|pharma)\b", re.I)
both = raw["pros"] + " " + raw["cons"]
print((100 * both.str.contains(CLIN).groupby(raw["firm"]).mean()).round(1).loc[FIRMS]
      .rename("% reviews with clinical vocabulary"))
for firm in ["ICON", "PPD"]:
    print(f"\nRandom reviews from {firm}:")
    for _, r in raw[raw["firm"] == firm].sample(5, random_state=SEED).iterrows():
        print(f"  PROS: {r['pros'][:90]} || CONS: {r['cons'][:90]}")

print("\nAudit finished. CSV files written to", OUT.resolve())
