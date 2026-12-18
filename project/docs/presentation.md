# RR2 – Presentation support (~10 min, PDF walkthrough)

**Topic.** Concept agreement and disagreement in ensemble members: an ontology-based analysis on UCI Adult.

**How to use.** Present `docs/report/build/report.pdf` and scroll through it in order. Each part says which pages, figures and tables to show, and what to say. The notebooks are not shown. They are mentioned once, as the reproducible source of every number (Appendix A).

**Page jumps.** Figures 6–11 sit after the text, on pp. 11–13. For RQ2 and the checks, read the text page first, then scroll down to the figure. The table gives both pages.

| # | Part | Time | Text | Figures / tables |
|---|------|------|------|------------------|
| 0 | Title, motivation, research questions | 1:00 | Abstract p. 1, §1 p. 3 | – |
| 1 | Data and EDA | 1:30 | §2 pp. 3–4 | Fig. 1 p. 4 |
| 2 | Ontology | 1:00 | §3 pp. 4–5 | Fig. 2, Tab. 1 p. 5 |
| 3 | Method: ensembles and concept vectors | 1:30 | §4 pp. 6–7, §5.1 p. 7 | Eq. 1–2 p. 6, Tab. 2 p. 7, Fig. 3 p. 8 |
| 4 | RQ1: concept agreement | 1:30 | §5.2 pp. 7–8 | Tab. 3 p. 8, Fig. 4 p. 9, Fig. 5 p. 10 |
| 5 | RQ2: concept disagreement | 1:30 | §5.3 pp. 8–9 | Fig. 6–7 p. 11, Fig. 8–9 p. 12 |
| 6 | RQ3, protected attributes, faithfulness | 1:00 | §5.4–5.6 p. 10 | Fig. 10–11 p. 13 |
| 7 | Answers, limitations, close | 1:00 | §6 pp. 10–11 | – |

---

## 0. Title, motivation, research questions (1:00)

**Show.** Title and abstract (p. 1), then §1 (p. 3).

- RR1 reviewed TREPAN Reloaded and the mapping networks of de Sousa Ribeiro and Leite. Both explain a black box through **human-defined concepts** (an ontology), not raw features.
- An ensemble already consists of small classifiers: its members. It votes as one model, but each member may reach its vote through different evidence.
- Map each member's evidence onto ontology concepts. Three questions follow (§1, p. 3):
  - **RQ1 – Agreement.** Do the members rely on the same concepts? Does this change between leaf and top concepts?
  - **RQ2 – Disagreement.** When the votes split, which concepts do the members read differently?
  - **RQ3 – Member types.** Do tree members and logistic-regression (LR) members differ?
- Roadmap: the talk follows the report, from data (§2) and ontology (§3) to method (§4), results (§5) and discussion (§6).

## 1. Data and EDA (1:30)

**Show.** §2.1–2.2 (p. 3), then Fig. 1 and §2.3 (p. 4).

- UCI Adult, official split: 32,561 train and 16,281 test rows. 24% earn >50K. The majority baseline is 0.764 accuracy, so F1 is reported next to accuracy.
- Missing values (`workclass`, `occupation`, `native-country`) are not random: positive rate 0.13 vs 0.25. We keep these rows. One-hot encoding turns a missing value into an all-zero group ("unknown"), with no imputation.
- **Fig. 1a (Cramér's V)** and **Fig. 1b (mutual information)** give the evidence that shapes the ontology:
  - `education` ≡ `education-num` (V = 1): one concept.
  - `relationship` ~ `marital-status` (V = 0.49). `relationship` also encodes `sex` (V = 0.65), so it is a **proxy for a protected attribute**.
  - `capital-gain` and `capital-loss` are zero for 92% / 95% of people and almost independent of everything else.
  - `fnlwgt` is a census sampling weight with no signal. We drop it.
  - The strongest signals for the target (MI): `relationship`, `marital-status`, then capital, education, age and occupation.
- Value-level groups (WhiteCollar, BlueCollar, …) are not homogeneous, so they did not become sub-concepts (end of §2.3).

## 2. Ontology (1:00)

**Show.** Fig. 2 and Table 1 (p. 5).

- **Fig. 2:** `Person` → 5 top concepts → 10 leaf concepts:
  - **Demographics:** Age, Origin, Sex
  - **Family:** MaritalStatus, HouseholdRole
  - **Education:** EducationLevel
  - **Employment:** Sector, Occupation, WorkTime
  - **Finance:** Capital
- **Table 1** gives the reason for each leaf, read from the EDA. Point at two rows:
  - `MaritalStatus` and `HouseholdRole` were kept as two leaves on purpose. The leaf level then shows which of the two correlated features a member uses.
  - `ProtectedAttribute` is a separate view over race, sex and relationship. Every feature keeps exactly one leaf concept.
- Stored as OWL (owlready2, opens in Protégé). Every lookup in the analysis reads the `.owl` file, not a hard-coded mapping.
- Information content (Seco et al.) is reported only. It is not used for weighting.

## 3. Method: ensembles and concept vectors (1:30)

**Show.** §4.1–4.3 with Eq. 1 and Eq. 2 (p. 6), §4.4 and Table 2 (p. 7). Optionally Fig. 3 (p. 8).

- **§4.1 – two ensembles** with 100 members each, trained on the same 104-column matrix:
  - **RF:** depth-5 trees, `max_features=0.3`.
  - **LR:** `BaggingClassifier` of `StandardScaler + LogisticRegression`, `max_features=0.5`. Feature subsampling keeps the LR members from collapsing into one model.
- **§4.2 – per-member contribution** φ(x, f), in class-1 log-odds for both types:
  - Trees (**Eq. 1**): Saabas path decomposition. Each split's change in (Laplace-smoothed) log-odds is credited to the split feature.
  - LR: φ = β · z on the standardised input.
  - Both are exact: they sum to the expected total within 1e-5.
- **§4.3 – concept vector (Eq. 2):** sum |φ| over each concept's features, then normalise to 1. Absolute values, because a concept matters whether it pushes toward >50K or away from it.
- **§4.4 – metrics** per sample over the 100 members:
  - top-concept agreement (share naming the majority's dominant concept)
  - normalised entropy of the dominant concepts
  - mean pairwise Kendall τb over the full concept ranking
  - chance level: each member's vector shuffled.
- **Table 2:** both ensembles perform almost the same. RF: accuracy 0.852, F1 0.625, 62% of samples unanimous. LR: 0.850, 0.629, 51%. The members are equally strong (mean F1 0.58), so differences in agreement do not come from member quality (Fig. 3).

## 4. RQ1 – Concept agreement (1:30)

**Show.** Table 3 (p. 8), Fig. 4 (p. 9), Fig. 5 (p. 10).

- **Table 3: members agree far above chance, and more at the top level.**

  | level | RF | LR | chance |
  |---|---|---|---|
  | top (5 concepts) | 0.83 | 0.79 | 0.25 |
  | leaf (10 concepts) | 0.53 | 0.51 | 0.15 |

- Agreement is partial. At the leaf level about half of the members name a different dominant concept than the majority (Fig. 4, top).
- **Fig. 5 (member × concept heatmap) shows why the top level agrees more.** Members specialise on *either* MaritalStatus *or* HouseholdRole. Both carry the same signal (married, husband/wife).
  - At the leaf level the two groups disagree.
  - At the top level both count as **Family**, the dominant concept in 76–77% of (member, sample) pairs (Fig. 4, bottom).
  - The ontology turns a substitution between correlated features into agreement on one concept. TREPAN Reloaded exploits the same kind of abstraction.
- The dominant concepts (Family, Education, Finance) are the ones the EDA's mutual information predicted (link back to Fig. 1b).

## 5. RQ2 – Concept disagreement (1:30)

**Show.** §5.3 text (pp. 8–9), then Fig. 6 (p. 11), Fig. 8 and Fig. 9 (p. 12). Fig. 7 (p. 11) only if time allows.

- Vote margin = |share voting >50K − share voting ≤50K|. A sample is contested when the margin is below 0.2: 190 samples (RF) and 884 (LR) of 16,281.
- **Fig. 6: split votes come with split concepts.**
  - The margin correlates with top-concept entropy: ρ = −0.63 (RF, top level).
  - For RF, top-concept agreement drops from 0.89 on unanimous samples to 0.51 on contested ones.
- **Fig. 7:** the full ranking barely moves (ρ 0.08–0.20 with Kendall). Members that vote differently still order most concepts alike. They differ in **which concept comes first**.
- **Fig. 8: the two camps on contested samples.**
  - The >50K camp weighs **Finance/Capital** more (+0.15 in both ensembles) and, for RF, **Education** (+0.08). It is coherent (Kendall 0.47).
  - The ≤50K camp weighs **Family**, Demographics and, for RF, **WorkTime** more. It also uses more protected features (−0.06). It is as mixed as the whole ensemble.
- **Fig. 9: case studies.** The four most contested samples are all married. Each pits two cues against each other:
  - a capital loss vs. 10th-grade education
  - a Masters degree vs. 4–15 hours per week
  - a capital gain vs. being a wife

  True labels split 2/2, so these are real borderline cases and neither camp is simply right.

## 6. RQ3, protected attributes, faithfulness (1:00)

**Show.** §5.4–5.6 (p. 10), then Fig. 10 and Fig. 11 (p. 13).

- **§5.4 – RQ3:** trees agree more on the *dominant* concept (+0.05). LR members agree more on the *full ranking* (Kendall +0.07, higher on 83% of samples).
  - A depth-5 path touches at most 5 features, so tree attribution is concentrated and unused concepts tie.
  - LR members spread weight over every concept they see.
  - RF members also specialise more, and their camps split more sharply (up to 0.59 vs 0.20, Fig. 9).
- **§5.5 / Fig. 10 – protected attributes:** 22% (RF) and 30% (LR) of a member's attribution goes to race, sex or relationship, up to 65–68% for single members. Most of it is `relationship`, the proxy for sex. This is reported as a finding; the features were not removed.
- **§5.6 / Fig. 11 – faithfulness:** permute all columns of one concept and measure each member's accuracy drop. The ranking of the drops matches the attribution: median per-member Spearman 0.78 (RF) and 0.90 (LR), positive for every member.
  - The main mismatch is HouseholdRole. Marital-status still carries its signal, so attribution measures *use*, not *irreplaceability*.

## 7. Answers, limitations, close (1:00)

**Show.** §6 (pp. 10–11): the RQ1–RQ3 answers, then the limitations list. Optionally Appendix A for reproducibility.

- **Answers (§6, p. 11):**
  1. **RQ1.** Members rely on the same concepts far above chance, more at the top level. The hierarchy merges near-substitute features into agreement on Family.
  2. **RQ2.** Split votes come with disagreement on the *dominant* concept, not the full ranking: Finance/Education for >50K vs. Family/WorkTime/protected attributes for ≤50K.
  3. **RQ3.** Trees concentrate their attribution and agree on the dominant concept. LR members spread it and agree on the full ranking.
- **Limitations:**
  - Attribution shows use, not reasoning.
  - Absolute shares show how much a concept is used, not in which direction.
  - Saabas credits are not Shapley values.
  - The contested RF set is small (190 samples).
  - One split and one seed.
  - The ontology is hand-built; another grouping would change the top-level results.
- **Reproducibility (Appendix A):** every number and figure comes from the five notebooks in `notebooks/`, run in order 01 → 05.
- Close: "Questions?"

---

## Backup answers

- **Why not SHAP?** Saabas path credits are exact for each tree, cheap, and need only sklearn. They are order-dependent, which is listed as a limitation.
- **Why absolute values?** A concept matters to a member whether it pushes toward >50K or away from it. For direction, use the signed contributions (future work).
- **Why keep protected features?** To measure how much the members rely on them. The share is reported, not hidden.
- **Why depth 5 and `max_features=0.3`?** With depth 4 and the default number of features, many members almost never predicted >50K. The chosen setting makes tree members as strong as LR members (§4.1, p. 6).
