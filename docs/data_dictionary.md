# Data Dictionary — `merged_raw.csv`

Learner Behavior Segmentation project · Data Engineer deliverable (Modules 1 & 3)

## 1. Overview

| Item | Value |
|---|---|
| File | `data/raw/merged_raw.csv` |
| Unit of analysis (grain) | **1 row = 1 learner × 1 course presentation** |
| Key | `code_module` + `code_presentation` + `id_student` (`id_student` alone is **not** unique: 3,538 learners took more than one presentation) |
| Rows | 32,593 enrolments in the underlying data (the raw file contains some extra rows, see §6) |
| Columns | 44 = 15 OULAD original + 16 computed from real OULAD logs (13 aggregates, 3 submission fields) + 13 synthetic |
| Sources | OULAD (Kuzilek et al., 2017), Kaggle mirror `anlgrbz/student-demographics-online-education-dataoulad`, plus synthetic fields generated in Python |
| Reproducibility | Generation seed **42** (`generate_synthetic.py`); data-quality simulation seed **4242** (`inject_dirty.py`). All parameters: `docs/synthetic_params.json` |

**Pipeline (rerun in this order):**

```
python src/profile_oulad.py       # Step 1  profile the 7 OULAD tables          -> docs/data_profile.md
python src/build_base.py          # Step 2  aggregate logs per enrolment        -> data/interim/base_learner.csv
python src/generate_synthetic.py  # Step 3  synthetic fields + validation       -> data/interim/synthetic_clean_truth.csv
python src/inject_dirty.py        # Step 4  simulate data-collection issues     -> data/raw/merged_raw.csv
python src/clean.py               # Step 5  cleaning (Module 3)                 -> data/processed/clean.csv, docs/cleaning_log.md
```

The cleaned file `data/processed/clean.csv` keeps all columns described here and adds 5 flag columns (§7).

**Conventions**

- **Dates** are integers in *days relative to the course start* (day 0 = first day of the module presentation). Negative values = before the course started.
- The VLE (virtual learning environment) of each course opens 8–25 days before day 0; the earliest click of each course is used as its "VLE open" date.
- **Observation window** of an enrolment = the days on which the learner could use the VLE: from `max(date_registration, VLE open)` to `date_unregistration` (if any, capped at the course end) or the course end; minimum 7 days. Per-week rates use this window.
- **Anchoring level** of each synthetic field:
  - **T1**: derived from a real OULAD value plus realistic noise.
  - **T2**: drawn from a distribution whose parameters depend on a real OULAD proxy.
  - **T3**: business assumption, because OULAD has no related signal.
- No synthetic field uses `final_result` as an input (avoids leaking the outcome into the clustering features).
- Three submission fields (`pct_on_time`, `pct_last_minute`, `n_missed_assessments`) are **real** OULAD values, only rounded. They are listed in §3, not among the synthetic fields.

---

## 2. Synthetic fields (13)

Ranges below are the **valid ranges** used for validation (Step 3) and for outlier rules in cleaning (Step 7). Values outside them are invalid.

| Column | Type | Unit | Valid range | Generation logic / business assumption | Level | Real anchor | Empty (NaN) means |
|---|---|---|---|---|---|---|---|
| `days_to_first_activity` | float | days | [0, 600] | Days between enrollment and first activity: real delay `first_activity_date − date_registration` + uniform integer jitter {−1, 0, +1}, floored at 0. 92% of learners register before the VLE opens, so this field mostly reflects how early they registered (Spearman −0.95 between the real delay and `date_registration`). | T1 | first VLE click vs. `date_registration` | No VLE activity in the observation window: never clicked, or clicked only after unregistration (189 enrolments) |
| `days_to_first_activity_since_open` | float | days | [0, 300] | As above, but counted from the start of the observation window, when access was possible: `first_activity_date − window start`, same jitter, floored at 0. Better suited to describing behaviour. Equal to `days_to_first_activity` for learners who registered after the VLE opened. | T1 | first VLE click vs. observation-window start | No VLE activity in the observation window: never clicked, or clicked only after unregistration (189 enrolments) |
| `login_per_week` | float | logins / week | [0, 50] | Every active day has ≥ 1 login. Busy days add extra sessions: `extra ~ NegBinomial(mean = active_days × λ, k = 2)`, `λ = 0.2 + 0.15 × ln(1 + clicks per active day)`. Value = `(active_days + extra) / window_weeks`. 0 if no activity in the window. | T2 | active days and clicks inside the observation window | — (0 = no login) |
| `login_share_morning` | float | share 0–1 | [0, 1] | Share of the learner's logins between 05:00–12:00. A personal preference `p ~ Dirichlet(α by age_band)` is drawn, then the learner's logins are split `~ Multinomial(n_logins, p)`. A learner with only 1 login therefore has a share of 1.0 in one period, as in real logs. α per age band in §5.3. The four shares sum to 1. | T3 | `age_band` (and number of logins) | No login in the window |
| `login_share_afternoon` | float | share 0–1 | [0, 1] | As above, 12:00–17:00. | T3 | same | same |
| `login_share_evening` | float | share 0–1 | [0, 1] | As above, 17:00–22:00. | T3 | same | same |
| `login_share_night` | float | share 0–1 | [0, 1] | As above, 22:00–05:00. | T3 | same | same |
| `dominant_login_period` | category | — | {`morning`, `afternoon`, `evening`, `night`, `none`} | Period with the most logins (ties broken by the personal preference). `none` = no login. | T3 | derived from the four shares | — |
| `video_completion_rate` | float | share 0–1 | [0, 1] | `~ Beta(μκ, (1−μ)κ)`, κ = 10, `μ = 0.25 + 0.60 × r`, where `r` = percentile rank of content clicks per week **within the same course presentation**. Ranking within the course stops modules with more material from getting higher completion automatically. OULAD has no video logs; clicks on learning content (`oucontent`, `resource`, `subpage`, `url`, `page`) are the closest proxy. 0 if no activity in the window. | T2 | content clicks inside the window | — |
| `forum_posts` | int | posts (new threads) | [0, 500] | Most forum visitors only read (90-9-1 participation inequality). P(writer) = `sigmoid(−4.5 + 1.1 × ln(1 + forum active days))`. Writers get `posts ~ NegBinomial(mean = 0.08 × forum days, k = 1)`, non-writers 0. Forum days = 0 ⇒ 0. | T2 | days with forum (`forumng`) clicks inside the window | — |
| `forum_replies` | int | replies | [0, 1000] | As above with mean `0.15 × forum days`. A writer with 0 posts and 0 replies gets 1 reply, because a writer wrote something. | T2 | same | — |
| `avg_days_early_late` | float | days (negative = early) | [−250, 250] | Real mean of `date_submitted − deadline` over TMA/CMA submissions (banked results excluded) + noise `N(0, √(1/12)/√n)`. OULAD stores whole days; a platform logs timestamps, so each submission's true lag lies within ±0.5 day (uniform ⇒ sd √(1/12)), and averaging n submissions shrinks it by √n. **Effectively the real value** (Spearman 0.999). Uses all real submissions, so it is not cut at unregistration. | T1 | `studentAssessment.date_submitted`, `assessments.date` | No TMA/CMA submission |
| `device_type` | category | — | {`desktop`, `mobile`, `tablet`} | Main device, drawn by age band: 0-35 → 55/35/10 %, 35-55 → 65/25/10 %, 55<= → 60/15/25 %. Assumption: younger learners use phones more, older learners use tablets more. | T3 | `age_band` | — |

> Exams are excluded from all submission fields (here and in §3): exam results exist only for modules CCC and DDD, so including them would mark every learner of the other 5 modules as having missed the exam.

---

## 3. Fields computed from real OULAD logs (16)

Real values, not synthetic. Not cut at unregistration: 1,279 enrolments have clicks, and 410 enrolments have TMA/CMA submissions (587), dated after `date_unregistration`. Computed in `build_base.py` from `studentVle` (10.6M rows, streamed) and `studentAssessment`. Learners with no VLE activity have 0 in the click columns and NaN in the date columns.

| Column | Type | Unit | Valid range | Definition | Source tables | Empty means |
|---|---|---|---|---|---|---|
| `total_clicks` | int | clicks | ≥ 0 (observed 0–24,139) | Sum of `sum_click` over the enrolment | studentVle | — |
| `active_days` | int | days | 0–295 (observed 0–286) | Number of **distinct** dates with ≥ 1 click | studentVle | — |
| `first_activity_date` | float | day rel. to start | [−25, course length] | Date of the first click | studentVle | Never clicked |
| `last_activity_date` | float | day rel. to start | [−25, course length] | Date of the last click | studentVle | Never clicked |
| `clicks_first_half` | int | clicks | ≥ 0 | Clicks on dates < `module_presentation_length / 2` | studentVle, courses | — |
| `clicks_second_half` | int | clicks | ≥ 0 | Clicks on dates ≥ half of the course. `first_half + second_half = total_clicks` | studentVle, courses | — |
| `clicks_forum` | int | clicks | ≥ 0 | Clicks on `forumng` sites | studentVle, vle | — |
| `clicks_content` | int | clicks | ≥ 0 | Clicks on `oucontent`, `resource`, `subpage`, `url`, `page` | studentVle, vle | — |
| `clicks_quiz` | int | clicks | ≥ 0 | Clicks on `quiz`, `externalquiz` | studentVle, vle | — |
| `clicks_other` | int | clicks | ≥ 0 | Clicks on the remaining 12 activity types. `forum + content + quiz + other = total_clicks` | studentVle, vle | — |
| `n_submitted` | int | assessments | 0–13 | TMA/CMA submissions in this presentation, banked excluded | studentAssessment, assessments | — |
| `n_due` | int | assessments | 0–13 | TMA/CMA assessments due while enrolled | assessments, studentRegistration | — |
| `avg_score` | float | points | [0, 100] | Mean score of TMA/CMA submissions, banked excluded | studentAssessment | No TMA/CMA submission |
| `pct_on_time` | float | % | [0, 100] | % of TMA/CMA submissions made on or before the deadline (banked excluded), rounded to 0.1 | studentAssessment, assessments | No TMA/CMA submission |
| `pct_last_minute` | float | % | [0, 100] | % of TMA/CMA submissions made on the deadline day or the day before (lag ∈ [−1, 0]), rounded to 0.1. Supports a "last-minute crammer" profile | studentAssessment, assessments | No TMA/CMA submission |
| `n_missed_assessments` | int | assessments | [0, 20] | TMA/CMA assessments due while enrolled (`date_registration ≤ deadline ≤ date_unregistration` or course end) but not submitted. Banked results count as submitted | assessments, studentAssessment, studentRegistration | — |

---

## 4. OULAD original columns (15)

| Column | Type | Unit | Valid values / range | Description | Known issues in the source data |
|---|---|---|---|---|---|
| `code_module` | category | — | AAA, BBB, CCC, DDD, EEE, FFF, GGG | Module (course) code | — |
| `code_presentation` | category | — | 2013B, 2013J, 2014B, 2014J | Presentation = year + start month (B = February, J = October) | — |
| `id_student` | int | — | positive integer | Learner id (anonymised) | Not unique alone |
| `gender` | category | — | M, F | Gender | — |
| `region` | category | — | 13 UK regions: East Anglian Region, East Midlands Region, Ireland, London Region, North Region, North Western Region, Scotland, South East Region, South Region, South West Region, Wales, West Midlands Region, Yorkshire Region | Region of residence | — |
| `highest_education` | category (ordinal) | — | No Formal quals < Lower Than A Level < A Level or Equivalent < HE Qualification < Post Graduate Qualification | Highest education on entry | — |
| `imd_band` | category (ordinal) | % band | 0-10%, 10-20%, …, 90-100% | Index of Multiple Deprivation band of the learner's area (0-10% = most deprived) | The whole 10-20% band is written `10-20` without `%` (3,516 rows); 3.41% missing |
| `age_band` | category (ordinal) | years | 0-35, 35-55, 55<= | Age band | — |
| `num_of_prev_attempts` | int | attempts | 0–6 | Previous attempts at this module | — |
| `studied_credits` | int | credits | 30–655 | Total credits the learner is studying | — |
| `disability` | category | — | N, Y | Declared disability | — |
| `final_result` | category | — | Withdrawn, Fail, Pass, Distinction | Outcome of the presentation. **For profiling / validation only, not a clustering feature.** | — |
| `date_registration` | float | day rel. to start | observed −322 to 167 | Registration date (negative = before the course started) | 0.14% missing |
| `date_unregistration` | float | day rel. to start | observed −365 to 444 | Unregistration date | 69.1% empty = **did not unregister** (structural, not to be imputed). 93 Withdrawn rows have no date; 9 non-Withdrawn rows have one. Some dates fall after the course end |
| `module_presentation_length` | int | days | 234–269 | Length of the presentation | — |

---

## 5. Why the synthetic data is realistic

### 5.1 Design principles

1. **Anchored on real behaviour.** Every T1/T2 field is computed from, or parameterised by, what the same learner actually did in OULAD (§2, column *Real anchor*). Only login time of day and device, which have no OULAD signal, rely on stated assumptions (T3).
2. **Noise around the anchor.** T2 fields are drawn from probability distributions. How far they move from the anchor differs by field: video and forum clearly carry their own variance, `login_per_week` stays close to its anchor (§5.2).
3. **Distributions match the data type.**
   - Counts use NegBinomial, which allows overdispersion: a few very active learners, as seen in the click data.
   - Rates use Beta (bounded 0–1).
   - Shares that sum to 1 use Dirichlet + Multinomial.
4. **Logical constraints hold.**
   - No activity ⇒ no logins, no video, no forum writing.
   - Logins ≥ active days.
   - Login shares sum to 1.
   - Activity-based synthetic fields (both `days_to_first_activity` fields, logins, login shares, video, forum) use only activity inside the observation window, so they stop at unregistration.
   - Exception: `avg_days_early_late` and the real fields of §3 use all real records, including the few dated after unregistration.
5. **No outcome leakage.** `final_result` is never an input.

### 5.2 Validation evidence (`docs/synthetic_checks.md`)

**Hard checks: 22 of 22 pass** (valid ranges, logical constraints, real-derived fields equal to OULAD, same seed gives a byte-identical file).

**Realism criteria: 4 of 13 met.** The targets come from the original project checklist (median ordering, Spearman 0.4–0.8, 90-9-1). For the "days" fields, where lower is better, the ordering is read as decreasing:

| Criterion | Observed | Target | Result |
|---|---|---|---|
| `video_completion_rate`, median W / F / P / D | 0.34 / 0.39 / 0.62 / 0.71 | strictly increasing | MET |
| `login_per_week`, median W / F / P / D | 1.02 / 0.88 / 3.12 / 4.08 | strictly increasing | NOT MET |
| forum posts + replies, median W / F / P / D | 0 / 0 / 0 / 0 | strictly increasing | NOT MET |
| `days_to_first_activity`, median W / F / P / D | 49 / 44 / 45 / 42 | strictly decreasing | NOT MET |
| `days_to_first_activity_since_open`, median W / F / P / D | 3 / 6 / 2 / 1 | strictly decreasing | NOT MET |
| `avg_days_early_late`, median W / F / P / D | 0.61 / 0.37 / −0.87 / −1.99 | strictly decreasing | MET |
| Spearman `video_completion_rate` vs anchor (T2) | 0.590 | 0.4–0.8 | MET |
| Spearman forum posts + replies vs anchor (T2) | 0.521 | 0.4–0.8 | MET |
| Spearman `login_per_week` vs anchor (T2) | 0.954 | 0.4–0.8 | NOT MET |
| Spearman `days_to_first_activity` vs anchor (T1) | 1.000 (rounded) | 0.4–0.8 | NOT MET |
| Spearman `days_to_first_activity_since_open` vs anchor (T1) | 0.962 | 0.4–0.8 | NOT MET |
| Spearman `avg_days_early_late` vs anchor (T1) | 0.999 | 0.4–0.8 | NOT MET |
| Forum visitors who write | 26.8% | about 10% (90-9-1 rule) | NOT MET |

W / F / P / D = Withdrawn / Fail / Pass / Distinction.

**How to read this:**
- **Login.** Every active day counts as at least one login, so the field follows the real active days closely. Withdrawn > Fail also appears in the real anchor (median active days per week 0.70 vs 0.57), because Withdrawn learners have a much shorter observation window (median 6.7 vs 38.9 weeks).
- **Forum.** Medians are 0 because most learners never write. The means do increase (0.50 / 1.17 / 4.85 / 7.86).
- **First activity.** `days_to_first_activity` is highest for Withdrawn learners, but mainly because they registered earlier, so it is not evidence about behaviour. Use `days_to_first_activity_since_open` for that.
- **T1 fields** are real values plus small noise by design, so they cannot meet a 0.4–0.8 target. `avg_days_early_late` meets the ordering criterion only because the real value does.
- **Relationship with the outcome.** It is inherited from the real anchors. It shows that the anchors survived the noise; it is not independent proof of realism. `pct_on_time` is real and is not used as evidence.

Learners with no VLE activity in the window (10.9%) get no logins, no video and no forum writing, matching the real log.

### 5.3 Business assumptions (T3) — stated explicitly

**Login time of day.** Dirichlet α, order morning / afternoon / evening / night:

| age_band | α | Resulting mean shares | Rationale |
|---|---|---|---|
| 0-35 (70%) | 1.5 / 2.0 / 3.0 / 2.5 | 0.17 / 0.22 / 0.33 / 0.28 | Younger distance learners study late in the evening and at night |
| 35-55 (29%) | 2.5 / 1.5 / 3.5 / 1.0 | 0.29 / 0.18 / 0.41 / 0.12 | Working adults study before work and in the evening |
| 55<= (0.7%) | 3.5 / 3.0 / 2.0 / 0.5 | 0.39 / 0.32 / 0.23 / 0.06 | Mostly retired, study during the day |

The Open University is a distance-learning university whose students mostly study part-time alongside work, which motivates evening-heavy patterns for working ages.

**Device.** The probabilities in §2 are an assumption, not taken from OULAD. `device_type` is a descriptive field and is not intended as a clustering feature.

### 5.4 References

- Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics dataset. *Scientific Data*, 4, 170171.
- Nielsen, J. (2006). *Participation Inequality: Encouraging More Users to Contribute* (the 90-9-1 rule). Nielsen Norman Group.
- Guo, P. J., Kim, J., & Rubin, R. (2014). How video production affects student engagement: An empirical study of MOOC videos. *Proceedings of the First ACM Conference on Learning @ Scale*.
- Kizilcec, R. F., Piech, C., & Schneider, E. (2013). Deconstructing disengagement: Analyzing learner subpopulations in massive open online courses. *Proceedings of LAK '13*.

### 5.5 Limitations

- Video completion is simulated from content clicks; OULAD has no video events, so the absolute level (median about 0.5) is an assumption.
- Time-of-day and device patterns are assumptions (T3). They should be replaced with platform logs if available.
- Submission timeliness is essentially real: `avg_days_early_late` is the real mean lag plus sub-day noise, and the other submission fields (§3) are real values. They add no simulated information.
- `login_per_week` is close to a rescaled copy of real active days per week (ρ = 0.95). Using both as clustering features would count the same behaviour twice.
- Forum writing is simulated too often (26.8% of forum visitors, against about 10% in the 90-9-1 rule).

---

## 6. Data quality of the raw file

`merged_raw.csv` simulates data as it arrives from a production platform. Besides the natural OULAD issues listed in §4, it **contains simulated data-collection issues** of the kinds typically found in learning-platform data. They affect synthetic fields and also some columns that come from OULAD, so an issue that is not listed in §4 (*Known issues in the source data*) should not be attributed to OULAD. Details are documented separately for the cleaning step (Module 3).

Use the valid ranges (§2–§4) and the allowed label values (§4, and `dominant_login_period` / `device_type` in §2) as the reference when profiling the data.

---

## 7. Cleaned file `data/processed/clean.csv` (Module 3)

Produced by `src/clean.py` from `merged_raw.csv`. Same grain and key: **32,593 rows** (one per enrolment, duplicates removed) × **49 columns** = the 44 columns of §2–§4 + 5 flags. Every decision and its row count is in `docs/cleaning_log.md`.

### 7.1 Flag columns (5)

| Column | Type | Unit | Valid values | Meaning | Rows = 1 |
|---|---|---|---|---|---|
| `is_bot_like` | int | — | {0, 1} | 1 = `login_per_week` was above 50 (bot-like login). The row is kept because its clicks, scores and result are real; its login and video fields were emptied and then imputed, its `login_share_*` stay empty and `dominant_login_period` = `Unknown` | 163 (0.50%) |
| `first_activity_recomputed` | int | — | {0, 1} | 1 = `days_to_first_activity` and/or `days_to_first_activity_since_open` was missing or out of range and was recomputed from the real dates (`first_activity_date`, observation-window start, `date_registration`) | 598 (1.83%) |
| `login_per_week_imputed` | int | — | {0, 1} | 1 = `login_per_week` is imputed: active days per week × median logins per active day of learners with similar clicks per active day | 1,029 (3.16%) |
| `video_completion_rate_imputed` | int | — | {0, 1} | 1 = `video_completion_rate` is imputed: median of the same course presentation and content-click decile | 1,338 (4.11%) |
| `forum_posts_imputed` | int | — | {0, 1} | 1 = `forum_posts` is imputed: median of the same forum-click decile | 42 (0.13%) |

The flags are for filtering and sensitivity checks, not clustering features. A value set to 0 because the learner had no activity in the window is not counted as imputed (the definitions in §2 give 0 for those learners).

### 7.2 Differences from the raw file

| Column | In `clean.csv` |
|---|---|
| `gender`, `region`, `highest_education`, `imd_band`, `dominant_login_period`, `device_type` | Only the allowed labels of §2 and §4 (`10-20` is written `10-20%`) |
| `imd_band` | Missing → `Unknown` (one extra label) |
| `device_type` | Missing → `Unknown` (one extra label) |
| `dominant_login_period` | `Unknown` for bot-like rows only |
| `login_per_week`, `video_completion_rate`, `forum_posts` | No empty values; all within the valid range |
| `pct_on_time` | Out-of-range values recomputed from OULAD submissions |
| `days_to_first_activity*`, `login_share_*`, `avg_score`, submission fields | Still empty where §2–§3 define empty (no activity in the window, or no submission). These learners are a real group, not to be dropped silently |
| `date_registration`, `date_unregistration` | Unchanged (OULAD values, see §4) |
