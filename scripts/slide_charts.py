"""Charts for the slide deck, drawn from the tables of the executed notebook.

Run from the repo root:
    .venv/bin/python scripts/slide_charts.py path/to/executed_notebook.ipynb [path/to/glassdoor_reviews_hr.parquet]

Every figure is read from the notebook outputs, so the slides cannot drift from the delivered notebook.
The only exception is the rating by status chart: the notebook shows it as an image, so it is recomputed
from the parquet with the same preparation and checked against the ratings the notebook prints.
Chart text is in Spanish because the slides are in Spanish.
"""
import html
import json
import re
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")

NOTEBOOK = Path(sys.argv[1])
PARQUET = Path(sys.argv[2] if len(sys.argv) > 2 else "../glassdoor_reviews_hr.parquet")
OUT = Path("slides/img")
OUT.mkdir(parents=True, exist_ok=True)

TARGET = "IQVIA"
NAMES = {"Syneos-Health": "Syneos Health"}
# DNR brand palette, light mode (brand/ManualIdentidadMarcaDNR_v2.pdf): midnight blue carries IQVIA and what is
# conclusive in its favour, copper is kept for what needs attention, slate greys carry peers and non-conclusive results.
SURFACE = "#FAFAFA"  # slide background; used for the rings that separate overlapping marks
INK, MUTED, GRID = "#162B43", "#64748B", "#E2E8F0"
NAVY, SLATE, COPPER, GREY, GREY_LIGHT = "#162B43", "#64748B", "#B95319", "#94A3B8", "#CBD5E1"
BASE = 18  # points; each figure is sized so that, at its width on the slide, this is about 25 px

plt.rcParams.update({
    "font.family": ["Inter", "Helvetica Neue", "Arial"], "font.size": BASE, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "xtick.major.size": 0, "ytick.major.size": 0, "savefig.transparent": True, "savefig.dpi": 200,
})


def notebook_tables(path):
    """All HTML tables of the notebook as DataFrames, keyed by (cell index, output index)."""
    nb = json.loads(Path(path).read_text())
    out = {}
    for i, cell in enumerate(nb["cells"]):
        for j, o in enumerate(cell.get("outputs", [])):
            h = "".join(o.get("data", {}).get("text/html", []))
            if "<table" not in h:
                continue
            rows = [[html.unescape(re.sub(r"<[^>]+>", "", c)).strip() for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", r, flags=re.S)]
                    for r in re.findall(r"<tr[^>]*>(.*?)</tr>", h, flags=re.S)]
            out[i, j] = rows
    return nb, out


def table_after(nb, tables, heading, must_have):
    """First table after the markdown heading whose header row contains `must_have`."""
    start = next(i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "markdown" and heading in "".join(c["source"]))
    for (i, j), rows in sorted(tables.items()):
        if i > start and must_have in rows[0]:
            # A row whose only filled cell is the first one is the name of the index, not data
            body = [r for r in rows[1:] if len(r) == len(rows[0]) and r[0] and any(r[1:])]
            df = pd.DataFrame(body, columns=["categoria"] + rows[0][1:]).set_index("categoria")
            return df
    raise LookupError(f"{heading}: no table with column {must_have}")


def num(s):
    return pd.to_numeric(s.str.replace("+", "", regex=False), errors="coerce")


def signed(v):
    """Signed figure with a typographic minus, as on the axis ticks."""
    return f"{v:+.1f}".replace("-", "−")


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("written", OUT / name)


nb, tables = notebook_tables(NOTEBOOK)

# ------------------------------------------------------------------ 1) rating by firm and status
raw = pd.read_parquet(PARQUET, filters=[("firm", "in", [TARGET, "ICON", "PPD", "Syneos-Health", "Parexel"])],
                      columns=["firm", "current", "overall_rating", "pros", "cons"])
for col in ["pros", "cons"]:
    raw[col] = raw[col].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
raw = raw.drop_duplicates(subset=["firm", "pros", "cons"])
raw["status"] = raw["current"].str.lower().str[:7].map({"current": "Actual", "former ": "Antiguo"})
raw["firm"] = raw["firm"].replace(NAMES)
overall = raw.groupby("firm")["overall_rating"].mean()
by_status = raw.pivot_table(index="firm", columns="status", values="overall_rating", aggfunc="mean")

printed = table_after(nb, tables, "### 1.1", "rating medio")["rating medio"].astype(float)
assert (overall.round(2).reindex(printed.index) == printed).all(), "ratings differ from the notebook"

order = overall.sort_values().index
fig, ax = plt.subplots(figsize=(9.6, 5.2))
for y, firm in enumerate(order):
    dark, light = (NAVY, SLATE) if firm == TARGET else (GREY, GREY_LIGHT)
    a, f = by_status.loc[firm, "Actual"], by_status.loc[firm, "Antiguo"]
    ax.plot([f, a], [y, y], color=GREY if firm == TARGET else GRID, lw=5, solid_capstyle="round", zorder=1)
    ax.scatter(f, y, s=260, color=light, edgecolor=SURFACE, linewidth=2, zorder=3)
    ax.scatter(a, y, s=260, color=dark, edgecolor=SURFACE, linewidth=2, zorder=3)
    weight = "bold" if firm == TARGET else "normal"
    ax.text(f - 0.045, y, f"{f:.2f}", ha="right", va="center", color=MUTED, fontweight=weight)
    ax.text(a + 0.045, y, f"{a:.2f}", ha="left", va="center", fontweight=weight)
ax.set_yticks(range(len(order)), [f"{f}   {overall[f]:.2f}" for f in order])
for label, firm in zip(ax.get_yticklabels(), order):
    label.set_fontweight("bold" if firm == TARGET else "normal")
    label.set_color(INK)
top = len(order) - 1
ax.text(by_status.loc[order[-1], "Antiguo"], top + 0.42, "antiguos", ha="center", va="bottom", color=MUTED, fontsize=BASE)
ax.text(by_status.loc[order[-1], "Actual"], top + 0.42, "actuales", ha="center", va="bottom", color=MUTED, fontsize=BASE)
ax.set_xlim(2.85, 4.25)
ax.set_ylim(-0.6, top + 0.95)
ax.set_xticks([3.0, 3.5, 4.0])
ax.grid(axis="x", color=GRID, lw=1)
ax.set_axisbelow(True)
ax.spines["bottom"].set_visible(False)
ax.set_xlabel("Rating medio (1 a 5)", labelpad=10)
save(fig, "rating_by_status.png")

# ------------------------------------------------------------------ 2) gap against peers
gaps = table_after(nb, tables, "### 4.1", "gap")
g = pd.DataFrame({"gap": num(gaps["gap"]), "lo": num(gaps["IC inf."]), "hi": num(gaps["IC sup."]),
                  "ok": gaps["concluyente"] == "True"}).sort_values("gap")
fig, ax = plt.subplots(figsize=(11.6, 6.3))
for y, (cat, r) in enumerate(g.iterrows()):
    color = (NAVY if r["gap"] > 0 else COPPER) if r["ok"] else GREY_LIGHT
    ax.barh(y, r["gap"], height=0.56, color=color, zorder=2)
    ax.plot([r["lo"], r["hi"]], [y, y], color=INK if r["ok"] else MUTED, lw=2, zorder=3)
    if r["ok"]:  # on top of a solid bar a dark line would vanish: that stretch of the interval takes the surface colour
        inside = [r["lo"], r["gap"]] if r["gap"] > 0 else [r["gap"], r["hi"]]
        ax.plot(inside, [y, y], color=SURFACE, lw=2, zorder=4, solid_capstyle="butt")
    side = 1 if r["gap"] > 0 else -1
    edge = r["hi"] if side > 0 else r["lo"]
    ax.text(edge + side * 0.35, y, signed(r["gap"]), ha="left" if side > 0 else "right", va="center",
            fontweight="bold" if r["ok"] else "normal", color=INK if r["ok"] else MUTED)
ax.axvline(0, color=INK, lw=1.5, zorder=5)
ax.set_yticks(range(len(g)), g.index)
for label, ok in zip(ax.get_yticklabels(), g["ok"]):
    label.set_color(INK if ok else MUTED)
    label.set_fontweight("bold" if ok else "normal")
lim = max(abs(g["lo"].min()), g["hi"].max()) + 2.2
ax.set_xlim(-lim, lim)
ax.set_xticks([-5, 0, 5], ["−5", "0", "+5"])
ax.grid(axis="x", color=GRID, lw=1)
ax.set_axisbelow(True)
ax.spines["bottom"].set_visible(False)
ax.text(-lim, len(g) - 0.25, "← IQVIA peor que los peers", ha="left", va="bottom", color=MUTED, fontsize=BASE)
ax.text(lim, len(g) - 0.25, "IQVIA mejor que los peers →", ha="right", va="bottom", color=MUTED, fontsize=BASE)
ax.set_ylim(-0.6, len(g) + 0.25)
ax.set_xlabel("Gap de balance neto, en puntos porcentuales (línea = intervalo de confianza del 95 %)", labelpad=10)
save(fig, "gap_vs_peers.png")

# ------------------------------------------------------------------ 3) current vs. former employees
t51 = table_after(nb, tables, "### 5.1", "% antiguos")
d = pd.DataFrame({"act": num(t51["% actuales"]), "ant": num(t51["% antiguos"]), "dif": num(t51["antiguos − actuales"]),
                  "ok": t51["concluyente"] == "True"})
d = d[(d["act"] > 0) | (d["ant"] > 0)].sort_values("dif")
fig, ax = plt.subplots(figsize=(11.6, 6.0))
for y, (cat, r) in enumerate(d.iterrows()):
    dark, light = (NAVY, SLATE) if r["ok"] else (GREY, GREY_LIGHT)
    ax.plot([r["act"], r["ant"]], [y, y], color=GREY if r["ok"] else GRID, lw=5, solid_capstyle="round", zorder=1)
    ax.scatter(r["ant"], y, s=260, color=light, edgecolor=SURFACE, linewidth=2, zorder=3)
    ax.scatter(r["act"], y, s=260, color=dark, edgecolor=SURFACE, linewidth=2, zorder=3)
    right = max(r["act"], r["ant"])
    ax.text(right + 0.9, y, signed(r["dif"]), ha="left", va="center", fontweight="bold" if r["ok"] else "normal",
            color=INK if r["ok"] else MUTED)
top = len(d) - 1
first = d.iloc[-1]
ax.text(first["act"], top + 0.42, "actuales", ha="center", va="bottom", color=MUTED, fontsize=BASE)
ax.text(first["ant"], top + 0.42, "antiguos", ha="center", va="bottom", color=MUTED, fontsize=BASE)
ax.set_yticks(range(len(d)), d.index)
for label, ok in zip(ax.get_yticklabels(), d["ok"]):
    label.set_color(INK if ok else MUTED)
    label.set_fontweight("bold" if ok else "normal")
ax.set_xlim(0, max(d["act"].max(), d["ant"].max()) + 5)
ax.set_ylim(-0.6, top + 0.95)
ax.set_xticks([0, 10, 20, 30], ["0 %", "10 %", "20 %", "30 %"])
ax.grid(axis="x", color=GRID, lw=1)
ax.set_axisbelow(True)
ax.spines["bottom"].set_visible(False)
ax.set_xlabel("% de reseñas de IQVIA que critican la categoría (a la derecha, cambio en puntos)", labelpad=10)
save(fig, "current_vs_former.png")

# ------------------------------------------------------------------ 4) prioritisation matrix
m = table_after(nb, tables, "### 7.1", "lectura")
p = pd.DataFrame({"x": num(m["% que la critica en IQVIA"]), "y": -num(m["gap frente a peers"]), "lectura": m["lectura"]})
p = p[p["x"] > 0]  # a category nobody criticises in this run has no place on a "weight of the complaint" axis
# Confirmed disadvantage: filled copper square. Exit risk: hollow copper diamond (a warning, not a gap). Strength: navy circle.
STYLE = {"Área de mejora": (COPPER, "s", True), "Riesgo de salida": (COPPER, "D", False), "Fortaleza a explotar": (NAVY, "o", True)}
# Label position per category (dx, dy in points, horizontal alignment), so that names do not collide.
# Labels use the first word of the category: the full names are on the previous slides.
PLACE = {"Compensación y beneficios": (-18, 0, "right"), "Dirección y liderazgo": (18, 14, "left"),
         "Cultura, ambiente y compañeros": (-18, 0, "right"), "Carrera, formación y desarrollo": (18, 0, "left"),
         "Estabilidad, fusiones y rotación": (-18, 0, "right"), "Organización, procesos y herramientas": (18, 0, "left"),
         "Conciliación y carga de trabajo": (18, 0, "left"), "Trabajo, clientes y sector": (0, -32, "center")}
fig, ax = plt.subplots(figsize=(9.4, 5.3))  # placed narrower on the slide than the other charts
ax.axhline(0, color=INK, lw=1.5, zorder=1)
for cat, r in p.iterrows():
    key = next((k for k in STYLE if r["lectura"].startswith(k)), None)
    color, marker, filled = STYLE.get(key, (GREY_LIGHT, "o", True))
    if filled:
        ax.scatter(r["x"], r["y"], s=330, color=color, marker=marker, edgecolor=SURFACE, linewidth=2, zorder=3)
    else:
        ax.scatter(r["x"], r["y"], s=250, facecolor=SURFACE, marker=marker, edgecolor=color, linewidth=4, zorder=3)
    dx, dy, ha = PLACE.get(cat, (16, 0, "left"))
    name = re.split(r",| y ", cat)[0] + (" *" if "precisión baja" in r["lectura"] else "")
    ax.annotate(name, (r["x"], r["y"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                fontsize=BASE, fontweight="bold" if key else "normal", color=INK if key else MUTED)
ymax = max(abs(p["y"].min()), p["y"].max()) + 1.6
ax.set_ylim(-ymax, ymax)
ax.set_xlim(-1, p["x"].max() + 4)
ax.set_xticks([0, 10, 20], ["0 %", "10 %", "20 %"])
ax.set_yticks([-5, 0, 5], ["−5", "0", "+5"])
ax.tick_params(axis="y", colors=MUTED)
ax.grid(color=GRID, lw=1)
ax.set_axisbelow(True)
ax.spines["bottom"].set_visible(False)
ax.text(0.4, ymax - 0.2, "↑ IQVIA peor que los peers", ha="left", va="top", color=MUTED, fontsize=BASE)
ax.text(0.4, -ymax + 0.2, "↓ IQVIA mejor que los peers", ha="left", va="bottom", color=MUTED, fontsize=BASE)
ax.set_xlabel("Peso: % de reseñas de IQVIA que critican la categoría", labelpad=10)
ax.set_ylabel("Desventaja frente a los peers (puntos)", labelpad=10)
save(fig, "priority_matrix.png")

# Figures quoted on the slides, for a last check against the deck
print("\nGaps:\n", g.round(1).to_string())
print("\nCurrent vs former:\n", d.round(1).to_string())
print("\nMatrix:\n", p.to_string())
print("\nRating by status:\n", by_status.round(2).to_string())
