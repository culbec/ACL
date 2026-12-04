# Seminar 5 — Plan

Goal: a small ranked retrieval system over CACM. It takes multi-word queries and returns a ranked list of documents. It uses the official CACM queries as information needs and evaluates against the official relevance judgments. The notebook prints every value the docx needs. This includes the processing description, 2 worked examples and P@3 / P@10 / R-precision statistics.

## 1. Data

| File | Source | Content |
|------|--------|---------|
| `data/cacm.tar.gz` | copy of `../seminar-4/data/cacm.tar.gz` | 3,204 docs `CACM-0001.html` … `CACM-3204.html` |
| `data/cacm.query` | `http://www.search-engines-book.com/data/cacm.query` | 64 information needs (644 lines) |
| `data/cacm.rel` | `http://www.search-engines-book.com/data/cacm.rel` | 796 judgments, TREC qrels format |

- The document layout is the same as in seminar 4 (`../seminar-4/docs/plan.md` §1): title, abstract, date, authors, keywords, CR numbers, record line, citation block.
- Query format: `<DOC>\n<DOCNO> 1 </DOCNO>\n … free text … \n</DOC>`. The text is a natural-language need, e.g. *"What articles exist which deal with TSS (Time Sharing System), an operating system for IBM computers?"*. Some needs list author names (query 2: `Prieve, B.` / `Pooch, U.`).
- Qrels format: `<qid> Q0 CACM-<nnnn> 1`. Only relevant pairs are listed. Doc ids are **not** zero-padded (`CACM-950` vs file `CACM-0950.html`, 55 of 796 lines); `parse_qrels` pads them to 4 digits.
- Only **52 of the 64 queries** have at least 1 relevant doc. Relevant docs per query: min 1, median 12, max 51. The other 12 queries cannot be evaluated and are excluded from the statistics. The notebook states this count.

## 2. Repo setup

- Seminar 5 needs its own `seminars/seminar-5/.gitignore`. It does not exist yet, and the repo root has none that covers this folder. Contents: `.venv/`, `__pycache__/`, `.ipynb_checkpoints/`, `data/cacm/`. The tarball, `cacm.query` and `cacm.rel` stay tracked (small).
- Commands for the user, run from `seminars/seminar-5`:
  ```
  uv add ipykernel nltk
  mkdir -p data && cp ../seminar-4/data/cacm.tar.gz data/ && tar xzf data/cacm.tar.gz -C data
  curl -o data/cacm.query http://www.search-engines-book.com/data/cacm.query
  curl -o data/cacm.rel   http://www.search-engines-book.com/data/cacm.rel
  uv run python -m nltk.downloader stopwords
  uv run python src/rr.py          # self-check
  ```
- `nltk` provides the Porter stemmer and the English stop-word list (198 words in nltk 3.10). Nothing else outside the stdlib.
- `main.py` is not used.

## 3. Files

| Path | Role |
|------|------|
| `src/rr.py` | all logic: load docs/queries/qrels, preprocess, index, query processing, ranking, metrics. `__main__` = assert self-check |
| `rr.ipynb` | notebook. Imports `src/rr.py`, runs all queries, prints docx values |
| `docs/plan.md` | this file. §12 Results is filled after the run |

The document cleaning (tag strip, bookkeeping-line removal) is copied from `../seminar-4/src/ir.py`. The seminars are separate uv projects, so no cross-import.

## 4. Preprocessing documents

Per document:
1. Strip `<html>`/`<pre>` tags.
2. Drop bookkeeping lines: citation lines `^\d+\t\d+\t\d+$`, record line `^CA\d{6}`, date line `^(CACM )?\w+ ?,? ?\d{4}$`. Same as seminar 4.
3. Keep title, abstract, **author** and keyword lines. Authors stay because some needs ask for authors (query 2).
4. Lowercase. Tokenize with `[a-z]+`.
5. Drop NLTK English stop words and tokens of length 1 (author initials, stray letters).
6. Porter-stem each token. `compilers`, `compiler`, `compiling` → `compil`.

Seminar 4 used the top 7 corpus words as stop list. That was enough for one-word queries. Natural-language needs contain many function words (`which`, `about`, `would`, `rather`). Those words would add noise to the scores, so a full list is used here.

## 5. Processing the information need → query

The query text goes through the document pipeline (§4 steps 4–6). Then one extra step removes **request boilerplate**. These are words that describe the request, not the topic:

```
INFO_NEED_STOP = {article, paper, interest, want, find, describ, discuss, deal,
                  exist, inform, pleas, relat, concern, look, need, use, work,
                  method, techniqu, problem, also, would, like, etc}
```

- The set is written already stemmed and applied after stemming.
- It applies to queries only. Documents keep these words, so a doc about "information retrieval" can still be found by `retriev`.
- The list is built by reading the 64 needs. The notebook prints the 15 most frequent query terms before and after the filter, so the choice can be checked.
- Duplicate query terms are kept. Their count becomes the query term frequency.

Example (query 1): `What articles exist which deal with TSS (Time Sharing System), an operating system for IBM computers?` → `tss time share system oper system ibm comput`.

## 6. Index

- `index: dict[str, dict[str, int]]`: stemmed term → {doc_id: raw tf}.
- `df(t) = len(index[t])`, `N = 3,204`.
- Doc vector norms are precomputed at build time, see §7.

## 7. Ranking: TF-IDF cosine similarity

Step 1 — term weights (log tf × idf, the same for docs and query):
```
w(t, d) = (1 + log tf(t, d)) * log(N / df(t))     if tf(t, d) > 0, else 0
w(t, q) = (1 + log tf(t, q)) * log(N / df(t))     if tf(t, q) > 0, else 0
```

Step 2 — document score:
```
score(q, d) = Σ_t w(t, q) * w(t, d) / (|q| * |d|)
|d| = sqrt(Σ_t w(t, d)²),  |q| = sqrt(Σ_t w(t, q)²)
```

Step 3 — rank: sort the docs with score > 0 by score descending. Ties are broken by doc id. Query terms that are not in the index are dropped.

Why this function:
- The sum of tf over query terms (the assignment's example) favours long documents and common terms. `system` would outweigh `tss`.
- idf makes rare, topical terms (`tss`, `ibm`) count more than common ones (`system`).
- `log tf` dampens repetition. Cosine normalisation stops long abstracts from beating short title-only docs just by being long.
- Only postings of query terms are touched (term-at-a-time accumulation), so a query reads a few thousand postings at most.

## 8. Evaluation

For each of the 52 judged queries:
- **P@k** = relevant docs in top k / k, for k = 3 and k = 10. Divide by k even if fewer than k docs are returned.
- **R-precision** = P@R, where R = number of relevant docs for the query.
- **Query time**: `time.perf_counter()` around processing + ranking. Mean of 100 runs, in ms.

Aggregates over the 52 queries: min, max and average of P@3, P@10 and R-precision. The notebook also gives the query ids where the min and max occur.

`total matching documents` = docs with score > 0.

## 9. Test data: 2 examples

Picked after the run from the per-query table, not hard-coded in `rr.py`. Set in a notebook cell:

```python
EXAMPLES = [<qid_a>, <qid_b>]
```

Selection rule:
- **A, success**: a high P@10 on a long natural-language need. This shows the boilerplate filter and idf at work.
- **B, failure**: a low P@3 on a need with an obvious cause, such as an author-only need, an acronym, or a vocabulary mismatch. This one feeds the Remarks.

The notebook prints each example in the sample layout: query id, text, original terms, terms after preprocessing, number of relevant docs and their ids, total matches, top 3 and top 10 as `(doc, score, relevant/non-relevant)`, P@3, P@10, R-precision and query time.

## 10. Notebook layout (`rr.ipynb`)

1. Config: paths, `EXAMPLES`. `sys.path` points to `src`.
2. Build the index: time, vocabulary size, docs, queries loaded, judged queries.
3. Query processing: the 15 most frequent query terms before and after `INFO_NEED_STOP`, plus query 1 shown end to end.
4. Run all 52 judged queries: a per-query table of qid, #rel, #matches, P@3, P@10, R-prec and time.
5. Aggregates: min, max and avg for P@3, P@10 and R-precision.
6. The 2 examples in the docx layout.
7. Docx block: the processing text, ranking formulas, examples and aggregates, ready to paste.
8. Interactive cell: `search("free text need")` for the live demo.

Markdown cells: section headings only.

## 11. Self-check (`python src/rr.py`)

Use a toy corpus of 3 docs plus 1 query. Assert:
- stop words, bookkeeping lines and 1-letter tokens are not indexed
- stemming merges `compiler` / `compilers`
- `INFO_NEED_STOP` terms are removed from the query but stay in the docs
- a doc with a rare query term outranks a doc with only a common one (idf)
- scores are in (0, 1] and an unknown-only query returns `[]`
- P@k divides by k, and R-precision uses k = R
- the query and qrels parsers read the real formats (inline 2-line samples)

## 12. Results

- Index build time: 0.48 s (median of 5). 3,204 docs, vocabulary 7,291 stemmed terms.
- 64 queries loaded, 52 judged. Unjudged: 34, 35, 41, 46, 47, 50–56.
- Mean query time: 1.13 ms (range 0.10–3.32 ms).
- `EXAMPLES = [22, 23]`.

| Metric | min (queries) | max (queries) | avg |
|--------|---------------|---------------|-----|
| P@3 | 0.00 (5, 8, 20, 21, 23, 31, 33, 42, 62) | 1.00 (2, 7, 10, 22, 25, 26, 28, 29, 45, 59, 61) | 0.5064 |
| P@10 | 0.00 (23, 33, 62) | 1.00 (29) | 0.3500 |
| R-precision | 0.00 (8, 20, 23, 31, 33, 62) | 1.00 (2, 57, 64) | 0.3521 |

**Example A — query 22** (*hidden-line and hidden-surface algorithms for cylinders, toroids, spheres, and cones…*): terms `hidden line hidden surfac algorithm cylind toroid sphere cone rather special topic comput graphic`, 17 relevant, 2,158 matches. Top 8 all relevant (Hidden-Line / Visible Surface Plotting programs). P@3 = 1.00, P@10 = 0.80, R-precision = 0.59, 2.06 ms. `interest` dropped by the filter; rare `hidden` gets high idf.

**Example B — query 23** (*Distributed computing structures and algorithms*): terms `distribut comput structur algorithm`, 4 relevant, 2,220 matches. Top 10 all non-relevant: CACM-1941 / CACM-1778 *F-Distribution*, CACM-2212 *F-DISTRIBUTION*, CACM-1944 *Student's t-Distribution*. P@3 = P@10 = R-precision = 0.00, 2.21 ms.

The full docx block (processing text, formulas, examples with top 3/top 10) is printed by notebook cell 7.

Remarks:
- 12 of 64 queries have no relevance judgments and are excluded from all statistics.
- Boilerplate filter: avg P@10 0.3500 with it, 0.3404 without. The gain is small because idf already down-weights frequent boilerplate words, but `interest` (17 queries) and `articl` (15) no longer add noise.
- Example B failure: Porter stemming conflates *distributed* (systems) and *distribution* (statistics) into `distribut`. Short algorithm-listing docs about statistical distributions have small norms, so they win the cosine. Only 4 relevant docs, so R-precision is 0.
- Other zero-precision queries share causes: query 62 asks about *PRAM's* (acronym absent from CACM abstracts) and `circuit` pulls graph-circuit algorithms; query 8 (*addressing in networks*) matches *project networks* / activity networks; query 33 has 1 relevant doc.
- Author-only needs work well: query 2 (Prieve / Pooch) gets P@3 = 1.00 and R-precision = 1.00 because author lines are indexed.
- Deviation from §1: qrels ids are not zero-padded; without padding 55 judgments were silently lost.
