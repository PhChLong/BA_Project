# Cleaning log (Module 3)

Produced by `src/clean.py`. Raw: 32,919 rows × 44 columns. Clean: 32,593 rows × 49 columns (44 original + 5 flags). Rows removed: 326 (0.99%), all duplicates; no enrolment is lost.

SHA-256 of `clean.csv` (LF line endings): `eca4ac8ac57a74023316b13f2995441c454b07003881f5050c4683e2446fe5d8`

## Gate 3 checks

| check | detail | result |
|---|---|---|
| one row per enrolment key, none lost | 32,919 -> 32,593 | PASS |
| all labels allowed | 0 not allowed | PASS |
| all values in valid range | 0 outside | PASS |
| empty only where the log gives a reason | all columns | PASS |
| untouched columns equal raw | 28 columns | PASS |
| no login <=> no activity in window |  | PASS |
| login shares sum to 1 |  | PASS |
| days since open <= days since registration | 0 violations | PASS |
| pct_on_time formula reproduces known values | 25,532 / 25,532 | PASS |
| second run gives an identical file | eca4ac8ac57a7402 | PASS |

## Decisions

`affected` = cells, or rows for steps 2 and 3. Counts follow the order of the steps, so from step 3 on they exclude duplicates and can be slightly lower than in the EDA issue list, which was counted on the raw file.

| step | column | affected | decision | reason |
|---|---|---|---|---|
| 1 labels | gender | 639 | strip, ignore case, map synonyms | Same category written in several ways; every variant maps to one allowed label |
| 1 labels | region | 640 | strip, ignore case, map synonyms | Same category written in several ways; every variant maps to one allowed label |
| 1 labels | highest_education | 653 | strip, ignore case, map synonyms | Same category written in several ways; every variant maps to one allowed label |
| 1 labels | imd_band | 4,135 | strip, ignore case, map synonyms | Same category written in several ways; every variant maps to one allowed label (3,549 of these are the OULAD `10-20` band without `%`) |
| 1 labels | dominant_login_period | 566 | strip, ignore case, map synonyms | Same category written in several ways; every variant maps to one allowed label |
| 1 labels | device_type | 598 | strip, ignore case, map synonyms | Same category written in several ways; every variant maps to one allowed label |
| 2 duplicates | (row) | 174 | drop, keep one copy | Identical in all 44 columns |
| 2 duplicates | login_per_week | 152 | merge to one row per key: mean of the two values; 0 if the learner never logged in | Copies differ only in `login_per_week` and no timestamp says which is newer |
| 3 bot-like | login_*, dominant_login_period, video_completion_rate | 163 | keep the row, set `is_bot_like = 1`, empty the login and video fields (login and video imputed in step 6, shares stay empty, period = Unknown) | Rule: more than 50 logins/week. Clear gap: highest other value 22.8, lowest flagged 151.9. 163 of 163 also log in evenly over 24h with video >= 95%. Clicks, scores and result of these learners are real, so the row is not deleted |
| 4 out of range | days_to_first_activity | 41 | outside [0, 600] -> empty, filled in step 5 or 6 | Impossible values (-29 to -2); capping would keep a wrong value at the limit |
| 4 out of range | video_completion_rate | 50 | outside [0, 1] -> empty, filled in step 5 or 6 | Impossible values (1.051 to 1.5903); capping would keep a wrong value at the limit |
| 4 out of range | forum_posts | 45 | outside [0, 500] -> empty, filled in step 5 or 6 | Impossible values (1189 to 4875); capping would keep a wrong value at the limit |
| 4 out of range | pct_on_time | 27 | outside [0, 100] -> empty, filled in step 5 or 6 | Impossible values (105.1 to 150); capping would keep a wrong value at the limit |
| 5 recompute | days_to_first_activity_since_open | 557 | first_activity_date - window start | Both dates are real, at most 1 day from the lost value |
| 5 recompute | days_to_first_activity | 598 | days_to_first_activity_since_open + (window start - date_registration) | Keeps the two fields consistent; covers lost events and negative values |
| 5 recompute | pct_on_time | 27 | recompute from OULAD submissions | Exact value is available; the formula reproduces 25,532 of 25,532 known values |
| 6 impute | login_per_week | 118 | 0 for learners with no activity in the window | Not a guess: the data dictionary defines 0 for them |
| 6 impute | login_per_week | 1,029 | active days/week x median logins per active day (same clicks-per-day decile); flag `login_per_week_imputed` | Depends on the learner's own activity instead of one value for everybody |
| 6 impute | video_completion_rate | 177 | 0 for learners with no activity in the window | Not a guess: the data dictionary defines 0 for them |
| 6 impute | video_completion_rate | 1,338 | median of same course and content-click decile; flag `video_completion_rate_imputed` | Depends on the learner's own activity instead of one value for everybody |
| 6 impute | forum_posts | 3 | 0 for learners with no activity in the window | Not a guess: the data dictionary defines 0 for them |
| 6 impute | forum_posts | 42 | median of same forum-click decile; flag `forum_posts_imputed` | Depends on the learner's own activity instead of one value for everybody |
| 6 impute | imd_band | 1,111 | label `Unknown` | Missing in OULAD; a category must not get a median, and the mode would add a false deprivation level |
| 6 impute | device_type | 1,596 | label `Unknown` | Pure assumption field (T3) with no real signal to impute from |

## Checked and left as they are

| column | affected | decision | reason |
|---|---|---|---|
| date_unregistration | 22,428 | keep empty | Did not unregister |
| date_unregistration | 93 | keep empty | Withdrawn without a date, natural OULAD issue; inventing a date would change the observation window |
| date_unregistration | 9 | keep the date | Not Withdrawn but has a date, natural OULAD issue; no evidence which side is wrong |
| date_registration | 45 | keep empty | Missing in OULAD |
| first/last_activity_date | 3,365 | keep empty | Never clicked |
| days_to_first_activity* | 189 | keep empty | Clicked only after unregistration: no activity in the window, so structural |
| days_to_first_activity*, login_share_* | 3,365 | keep empty | Never clicked |
| avg_score, pct_*, avg_days_early_late | 7,034 | keep empty | No TMA/CMA submission |
| avg_score | 23 | keep empty | Submitted, but OULAD holds no score; a score must not be invented |
| n_submitted > n_due | 695 | keep | Not an error: 691 are Withdrawn; `n_due` counts only deadlines before leaving, `n_submitted` counts all submissions |
| total_clicks / active_days above IQR limit | 2,621 | keep | Real clicks, right-skewed; use log1p / RobustScaler in Module 4 |

## Before / after

| column (before / after) | empty | mean | median | std | min | max |
|---|---|---|---|---|---|---|
| login_per_week | 992 / 0 | 4.14 / 2.68 | 2.04 / 2.02 | 20.89 / 2.59 | 0 / 0 | 401.34 / 22.8 |
| video_completion_rate | 1,312 / 0 | 0.49 / 0.49 | 0.52 / 0.52 | 0.28 / 0.27 | 0 / 0 | 1.5903 / 0.9993 |
| forum_posts | 0 / 0 | 5.32 / 1.04 | 0.00 / 0.00 | 122.91 / 4.12 | 0 / 0 | 4875 / 106 |
| pct_on_time | 7,103 / 7,034 | 68.67 / 68.62 | 80.00 / 80.00 | 33.26 / 33.22 | 0 / 0 | 150 / 100 |
| days_to_first_activity | 4,142 / 3,554 | 58.08 / 58.20 | 45.00 / 45.00 | 47.58 / 47.56 | -29 / 0 | 344 / 344 |
| days_to_first_activity_since_open | 4,142 / 3,554 | 7.66 / 7.66 | 3.00 / 3.00 | 12.03 / 12.03 | 0 / 0 | 261 / 261 |
| avg_score | 7,126 / 7,057 | 72.98 / 72.97 | 76.30 / 76.28 | 16.45 / 16.45 | 0 / 0 | 100 / 100 |
| total_clicks | 0 / 0 | 1215.99 / 1215.14 | 603.00 / 602.00 | 1692.17 / 1692.60 | 0 / 0 | 24139 / 24139 |

Before = raw file including duplicates.

| column | distinct labels before | after | empty before | empty after |
|---|---|---|---|---|
| gender | 8 | 2 | 0 | 0 |
| region | 65 | 13 | 0 | 0 |
| highest_education | 22 | 5 | 0 | 0 |
| imd_band | 19 | 11 | 1,119 | 0 |
| dominant_login_period | 21 | 6 | 0 | 0 |
| device_type | 12 | 4 | 1,605 | 0 |

`Unknown` adds one label to `imd_band`, `device_type` and (bot-like rows only) `dominant_login_period`.

![Before and after](figures/cleaning_before_after.png)

## Imputation quality

5% of the known values of active learners were hidden and imputed again (10 repeats). Lower is better.

| column | MAE, method used | MAE, course median |
|---|---|---|
| login_per_week | 0.702 | 1.778 |
| video_completion_rate | 0.117 | 0.189 |

## Response to the EDA issue list

| issue | EDA suggestion | what was done |
|---|---|---|
| DQ01 | followed | Exact duplicates dropped |
| DQ02 | changed | Copies differ only in `login_per_week` and no timestamp says which is newer, so the mean of both is kept instead of the last copy; 0 if the learner never logged in |
| DQ03 | changed | `Unknown` instead of median: categorical column |
| DQ04 | changed | Kept empty: missing in OULAD, no basis to impute |
| DQ05, 07-09, 11, 13, 16-19, 21-23 | followed | Structural, kept empty |
| DQ06, DQ40, DQ41 | followed | Natural OULAD issues, kept and logged |
| DQ10 | changed | Kept empty: OULAD holds no score for these submissions |
| DQ12, DQ14 | changed | Split in two: learners who clicked only after unregistration are structural (kept empty), the rest recomputed from real dates |
| DQ15, DQ20 | changed | 0 if no activity, otherwise imputed from the learner's own activity instead of the course median |
| DQ24 | changed | `Unknown`: assumption field (T3) |
| DQ25 | changed | Recomputed from real dates instead of imputed |
| DQ26, DQ37 | followed | Same rows: flagged `is_bot_like`, login and video fields emptied, plus `dominant_login_period`, which the EDA view left in |
| DQ27, DQ28 | followed | Emptied, then imputed |
| DQ29 | changed | Recomputed from OULAD submissions instead of imputed |
| DQ30-DQ36 | followed | Labels standardised |
| DQ38 | no action | Not bots: the 3 learners stopped counting at unregistration but have clicks after it, so first-to-last-click weeks understate their rate |
| DQ39 | no action | Not an error, see the `n_submitted > n_due` line above |

## Flags added

| flag | rows | % |
|---|---|---|
| is_bot_like | 163 | 0.50% |
| first_activity_recomputed | 598 | 1.83% |
| login_per_week_imputed | 1,029 | 3.16% |
| video_completion_rate_imputed | 1,338 | 4.11% |
| forum_posts_imputed | 42 | 0.13% |

## Notes for Module 4

- The flags are for filtering and sensitivity checks, not clustering features.
- Rerun the clustering without `is_bot_like = 1` rows to check that they do not drive a cluster.
- Imputed values carry less spread than real ones, so they pull learners slightly towards the centre.
- `days_to_first_activity*`, `login_share_*`, `avg_score` and the submission fields are still empty for learners without activity or submissions. Those learners are a real group (likely at risk): do not drop them silently.
- `pct_submitted = n_submitted / n_due` can exceed 1 and is undefined when `n_due = 0`; prefer `n_missed_assessments`.
