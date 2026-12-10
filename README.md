<p align="center">
  <img src="docs/img/dnr-banner.png" alt="DNR · Employer brand of IQVIA vs. the large CROs. NLP on Glassdoor reviews. David Naranjo Ramírez, Master's in Data Science & AI, Evolve." width="100%">
</p>

# Employer brand of IQVIA vs. the large CROs

**What can IQVIA offer as an employer, and where does it lose against the other large contract research organisations?**
An NLP diagnosis built on Glassdoor reviews: transformer sentiment as a quality check, BERTopic topic modelling on review sentences, and a comparison against four direct competitors with bootstrap confidence intervals.

| | |
|---|---|
| **Author** | David Naranjo Ramírez (DNR) |
| **Programme** | Master's in Data Science & AI, Evolve — NLP case study |
| **Target and peers** | IQVIA vs. ICON, PPD, Syneos Health and Parexel |
| **Data** | 15,261 Glassdoor reviews of the five firms, 27 July 2018 to 16 June 2023; 8,994 in the NLP sample |
| **Stack** | Python, pandas, Hugging Face Transformers (DistilBERT), sentence-transformers, BERTopic (UMAP + HDBSCAN), matplotlib |

> The notebook and the slides are in **Spanish**: they are the academic deliverables of the course. This README summarises the work in English. **[Versión en español → README_es.md](README_es.md)**

## Deliverables

| File | What it is |
|---|---|
| [`employer_brand_iqvia_vs_cros.ipynb`](employer_brand_iqvia_vs_cros.ipynb) | The single executed notebook: data audit, EDA, sentiment quality check, topics and categories, comparison with peers, current vs. former employees, prioritisation, recommendations and conclusions. It opens with how to run it and how to read it. |
| [`slides/marca-empleadora-iqvia-vs-cro.pdf`](slides/marca-empleadora-iqvia-vs-cro.pdf) | The 10-slide presentation, viewable in the browser. |

## Findings

A problem is only a priority for HR if the company is worse than the market, so every result is read against the average of the four peers.

![Net-balance gap of IQVIA against the average of its four peers, by category. Conclusive: career, training and development +6.5; stability +2.3; organisation +1.7; compensation and benefits −6.2. The other five categories are not conclusive.](docs/img/gap_vs_peers.png)

*Bars: gap in net balance (share of reviews praising a category minus share criticising it), IQVIA minus the simple average of its peers, in percentage points. Lines: 95 % bootstrap confidence interval. Categories marked \* scored below 70 % precision in the manual validation.*

1. **A good starting point.** IQVIA has the highest average rating of the five (3.83, with PPD close behind at 3.79) and the highest rating among former employees (3.48). Its rating rose from 3.52 to 3.97 between 2019 and 2022, but so did the peers' (3.31 to 3.78): the sector improved, IQVIA did not pull ahead. Its lead over the peer average is about 0.2 points in most years and only 0.04 in 2021.
2. **One conclusive disadvantage: compensation and benefits (−6.2 points, 95 % CI −9.2 to −3.2).** It is not criticised more than at the peers; it is praised less (21 % of reviews against 27 %).
3. **One clear strength: career, training and development (+6.5 points, 95 % CI 3.7 to 9.3).** Praised more and criticised less (14 % against 18 %).
4. **An exit risk shared by the whole sector: management.** It is the complaint that grows most on exit: 7 % of current employees criticise it against 18 % of former ones, and the peers' former employees reach 20 %. Those who raise it rate the company 2.69 and, among those who state an opinion, 61 % would not recommend it. Compensation is still the complaint former employees cite most (22 %), but it falls on exit rather than growing.

![Share of IQVIA reviews criticising each category, current against former employees.](docs/img/current_vs_former.png)

The advantages in stability and organisation only mean "criticised less": in this run those two categories have no praise topics. Stability is also a complaint that grows on exit, so the notebook files it under exit risk rather than strength.

These lead to three recommendations for HR, each with an owner and an indicator: benchmark pay and time off by country before any general rise, measure the quality of line management in exit interviews and team surveys, and build the employer-brand message on career and learning.

## Method

| Step | What | Why |
|---|---|---|
| 0. Data audit | Real date window, volume per firm and per current/former cell, legacy brands and corporate events checked against SEC filings and press releases | Each firm × status cell (current or former employees) must hold at least 300 reviews; all ten do |
| 1. EDA | Ratings, recommendation, current vs. former employees, yearly trend against peers | Finds whether there is a general reputation problem (there is not) |
| 2. Sentiment | `distilbert-base-uncased-finetuned-sst-2-english` on pros and cons separately | A quality check, since the field already says whether the text is a pro or a con: among texts with content it agrees on 93 % of pros and 85 % of cons (a lexicon, VADER, only on 42 % of cons) |
| 3. Topics | BERTopic on sentences with `all-MiniLM-L6-v2`, one joint model for the five firms, company names masked | A review usually covers several subjects; the default class configuration put 75 % of the pros sentences into a single topic |
| 4. Categories | 43 topics in cons and 45 in pros mapped to nine business categories by a vocabulary rule, then validated by hand | Pros and cons need one shared taxonomy to compute a net balance; precision by category ranges from 61 % to 100 % |
| 5. Comparison | Net balance and gap against peers, current vs. former employees, before and after March 2020 (the last with fewer than 300 pre-2020 reviews per peer, so read as a trend) | Separates sector-wide themes from what is specific to IQVIA |

**Denominator.** Every percentage is the number of the firm's reviews that mention a category divided by *all* of that firm's reviews, including the 10 % whose cons field says there is nothing to criticise. A firm where many people have no complaints should come out with fewer complaints.

**When a difference counts as conclusive.** Three conditions at once: the bootstrap interval (2,000 resamples of whole reviews) excludes zero, the sign holds across five random seeds of the topic model, and it holds under two opposite treatments of the outlier sentences.

## Limitations

- **Glassdoor is not the workforce.** Reviews are self-selected, and 36 % of IQVIA's do not say whether they recommend the company.
- **Not a current picture.** The data ends on 16 June 2023 (13 April 2023 for IQVIA) and only 325 IQVIA reviews in the sample predate March 2020.
- **No country or job title in the file.** Part of the compensation gap is one specific complaint, annual raises, written in Indian English vocabulary ("hike"). Without the reviews that use that vocabulary the gap shrinks from −6.2 to −3.9 points and stays conclusive, but removing them removes the complaint itself, so the data cannot separate a country effect from the complaint.
- **Topic precision.** Three categories fall below 70 % precision in the manual check (about 20 sentences read per category, so each figure carries a margin of roughly ±20 points). They are flagged with \* and never carry a recommendation on their own; where one is used as a supporting clue, the notebook says so.
- **Model instability.** The interval measures sampling error only. The analysis was repeated with five seeds and on two machines; the advantage in job content appears on one of them and is not treated as established.
- **Association, not cause.** People who criticise management rate the company lower; that does not prove that improving management would raise the rating.

## Repository

```
employer_brand_iqvia_vs_cros.ipynb   Executed notebook (Spanish): the full analysis, top to bottom
scripts/phase0_data_audit.py         Data audit run before any modelling
scripts/slide_charts.py              Draws the slide charts from the tables of the executed notebook
reports/                             Audit outputs: date windows, cell sizes, corporate events with sources
slides/                              Slide deck (PDF, Spanish) and its charts
docs/img/                            Images used in this README
assets/brand/                        DNR logo
```

## Reproduce

The reviews are **not** in this repository. The course provided `glassdoor_reviews_hr.parquet`, a filtered merge of two public Kaggle datasets (see Data and credits).

**Google Colab (GPU), as delivered**

1. Open [colab.research.google.com](https://colab.research.google.com), choose *File › Upload notebook* and upload `employer_brand_iqvia_vs_cros.ipynb`.
2. Choose *Runtime › Change runtime type* and select a GPU.
3. Put `glassdoor_reviews_hr.parquet` in the root of your Google Drive ("My Drive"), or upload it with the file panel on the left.
4. Choose *Runtime › Run all*. The first code cell installs BERTopic if it is missing; the second mounts your Drive and asks for permission to read it. No cell needs editing.
5. When it finishes, every section ends with a boxed **"Conclusión para RRHH"**; section 7 holds the prioritisation matrix, the three recommendations, the limitations and the conclusions.

**Locally (CPU is enough)**

```bash
git clone https://github.com/dnarram/cro-employer-brand-nlp.git
cd cro-employer-brand-nlp
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# place glassdoor_reviews_hr.parquet next to the notebook or one folder above it
jupyter nbconvert --to notebook --execute --inplace employer_brand_iqvia_vs_cros.ipynb
python scripts/slide_charts.py employer_brand_iqvia_vs_cros.ipynb path/to/glassdoor_reviews_hr.parquet
```

Slow steps (sentiment and embeddings) are cached in `cache/` and reused on the next run. Topic models depend on hardware and library versions, so a local run gives slightly different topics and figures than the Colab run. The conclusions on compensation, management and career hold on both.

### How to read the notebook

| Section | Question it answers |
|---|---|
| 0 | What data do we really have? Date window, sample, corporate events |
| 1 | Is there a general reputation problem? Ratings, recommendation, trend against peers |
| 2 | Can the text be trusted? Sentiment as a quality check, and the reviews that say "no cons" |
| 3 | What do reviews talk about? Topics, the nine business categories and their manual validation |
| 4 | Where is IQVIA better or worse than its peers? Net balance, gap and its three checks |
| 5 | What do people who left complain about, compared with those who stay and with peers' leavers? |
| 6 | Has the position changed since 2020? What separates those who would not recommend the company? What is inside each key category? |
| 7 | What should HR do first? Matrix, three recommendations, limitations, conclusions |

Three terms recur. **Net balance** of a category: share of reviews praising it minus share criticising it. **Gap**: IQVIA's net balance minus the simple average of its four peers' (negative means IQVIA is worse). **Conclusive**: the difference passes the three checks described under Method; anything else is treated as noise.

## Data and credits

- Gauthier, D. *Glassdoor Job Reviews* and *Glassdoor Job Reviews 2* [datasets]. Kaggle. Merged and filtered by the course instructor for this case study.
- Grootendorst, M. (2022). *BERTopic: Neural topic modeling with a class-based TF-IDF procedure.* arXiv:2203.05794.
- Sanh, V., Debut, L., Chaumond, J. and Wolf, T. (2019). *DistilBERT, a distilled version of BERT.* arXiv:1910.01108.
- Corporate events of the five firms: SEC filings and press releases listed in `reports/phase0_corporate_events.csv`.

## Disclaimer

This is an academic exercise based on public Glassdoor reviews dated 27 July 2018 to 16 June 2023. It reflects what a self-selected group of reviewers wrote in that period, not the current situation of any company, and it is not affiliated with or endorsed by IQVIA, ICON, PPD, Syneos Health, Parexel or Glassdoor. Company names and trademarks belong to their owners.

## Licence

Code: [MIT](LICENSE). The DNR logo and the files under `assets/brand/` are the personal brand of David Naranjo Ramírez and are not covered by the MIT licence; see [NOTICE](NOTICE.md).

---

<p align="center">David Naranjo Ramírez · DNR · Master's in Data Science &amp; AI, Evolve</p>
