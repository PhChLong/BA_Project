# Step 2 — base_learner.csv checks

Built by `src/build_base.py` in 9.6s. Shape: 32,593 rows × 47 columns.

## Integrity checks

| check | detail | result |
|---|---|---|
| rows == studentInfo rows | 32,593 vs 32,593 | PASS |
| enrolment key unique | 0 duplicates | PASS |
| sum(total_clicks) == sum(sum_click) in studentVle | 39,605,099 vs 39,605,099 | PASS |
| forum+content+quiz+other == total_clicks |  | PASS |
| first_half+second_half == total_clicks |  | PASS |
| active_days <= last-first+1 (learners with activity) |  | PASS |
| no clicks  <=>  first_activity_date is NaN |  | PASS |
| n_missed <= n_due |  | PASS |
| active_days_in_window <= window_days (so <= 7 days/week) |  | PASS |
| in-window activity <= total activity |  | PASS |
| first activity never before window_start |  | PASS |
| pct_on_time in [0,100] |  | PASS |
| overall on-time % (weighted) == raw submission on-time % | 70.48% vs 70.48% | PASS |

## Numeric columns

Clicks/counts are 0 for learners without activity; dates and averages stay empty (NaN) for them.

| column | count | mean | std | min | median | p99 | max | missing_% |
|---|---|---|---|---|---|---|---|---|
| total_clicks | 32593.0 | 1215.1 | 1692.6 | 0.0 | 602.0 | 7785.0 | 24139.0 | 0.0 |
| active_days | 32593.0 | 55.5 | 54.5 | 0.0 | 40.0 | 223.0 | 286.0 | 0.0 |
| window_weeks | 32593.0 | 30.3 | 14.3 | 1.0 | 37.1 | 41.7 | 42.0 | 0.0 |
| active_days_in_window | 32593.0 | 55.3 | 54.6 | 0.0 | 40.0 | 223.0 | 286.0 | 0.0 |
| clicks_in_window | 32593.0 | 1212.1 | 1693.9 | 0.0 | 599.0 | 7785.0 | 24139.0 | 0.0 |
| first_activity_date | 29228.0 | -8.2 | 13.1 | -25.0 | -10.0 | 38.0 | 238.0 | 10.32 |
| last_activity_date | 29228.0 | 177.3 | 90.1 | -25.0 | 228.0 | 269.0 | 269.0 | 10.32 |
| clicks_forum | 32593.0 | 244.6 | 572.0 | 0.0 | 68.0 | 2620.1 | 13154.0 | 0.0 |
| clicks_content | 32593.0 | 501.9 | 779.9 | 0.0 | 207.0 | 3664.6 | 10938.0 | 0.0 |
| clicks_quiz | 32593.0 | 216.2 | 446.7 | 0.0 | 59.0 | 1964.2 | 13032.0 | 0.0 |
| clicks_other | 32593.0 | 252.4 | 365.8 | 0.0 | 133.0 | 1655.2 | 7441.0 | 0.0 |
| active_days_forum | 32593.0 | 25.2 | 37.9 | 0.0 | 9.0 | 179.1 | 274.0 | 0.0 |
| clicks_first_half | 32593.0 | 746.1 | 1024.5 | 0.0 | 402.0 | 4867.2 | 14572.0 | 0.0 |
| clicks_second_half | 32593.0 | 469.0 | 769.2 | 0.0 | 137.0 | 3386.2 | 14338.0 | 0.0 |
| n_submitted | 32593.0 | 5.1 | 4.3 | 0.0 | 5.0 | 13.0 | 13.0 | 0.0 |
| n_due | 32593.0 | 6.7 | 4.3 | 0.0 | 6.0 | 13.0 | 13.0 | 0.0 |
| n_missed | 32593.0 | 1.5 | 2.8 | 0.0 | 0.0 | 12.0 | 13.0 | 0.0 |
| avg_score | 25536.0 | 73.0 | 16.5 | 0.0 | 76.3 | 98.0 | 100.0 | 21.65 |
| avg_submit_lag | 25559.0 | -10.9 | 25.4 | -236.0 | -0.3 | 14.2 | 187.0 | 21.58 |
| pct_on_time | 25559.0 | 68.6 | 33.2 | 0.0 | 80.0 | 100.0 | 100.0 | 21.58 |
| pct_last_minute | 25559.0 | 37.3 | 31.6 | 0.0 | 33.3 | 100.0 | 100.0 | 21.58 |

## Median by final_result (sanity check: behaviour should increase Withdrawn → Distinction)

| final_result | active_days | total_clicks | clicks_forum | clicks_content | pct_on_time | n_missed |
|---|---|---|---|---|---|---|
| Withdrawn | 7.0 | 89.0 | 3.0 | 30.0 | 57.1 | 0.0 |
| Fail | 22.0 | 317.0 | 33.0 | 116.0 | 66.7 | 5.0 |
| Pass | 78.0 | 1343.0 | 181.0 | 507.0 | 83.3 | 0.0 |
| Distinction | 103.0 | 1896.0 | 307.5 | 578.0 | 91.7 | 0.0 |

Share of clicks made in the second half of the course (learners with activity):

| final_result | second_half_share |
|---|---|
| Withdrawn | 0.0 |
| Fail | 0.023 |
| Pass | 0.423 |
| Distinction | 0.43 |

## Decisions taken in this step

- Activity groups: forum = `forumng`; content = `oucontent, resource, subpage, url, page`; quiz = `quiz, externalquiz`; other = remaining 12 types.
- Timeliness, scores and missed counts use **TMA + CMA only**: exam results exist only for modules CCC and DDD.
- Banked submissions (`is_banked = 1`, carried over from a previous attempt, median 55 days *before* the deadline) are excluded from score/timeliness but count as *not missed*.
- An assessment is *due* if `date_registration <= deadline <= cutoff`, cutoff = `date_unregistration` if present, else course end.
- **Observation window** (days the learner could use the VLE): `window_start = max(date_registration, course_vle_open)`, where `course_vle_open` = earliest click date of the course; `window_end = date_unregistration` (if any, capped at course end) else course end. `window_days = window_end − window_start + 1`, floor 7 days (1,906 enrolments hit the floor, mostly learners who withdrew around the start). Per-week rates in Step 3 use `window_weeks` and the `*_in_window` columns, so active days per week can never exceed 7.
- `pct_last_minute` = % of (TMA/CMA, non-banked) submissions made on the deadline day or the day before.
- `clicks_after_unregistration` flags 1,279 enrolments whose real VLE clicks continue after the unregistration date (source-data quirk, kept as is). The activity-based synthetic fields of Step 3 (login, video, forum, first activity) are cut at the unregistration date; click totals and submission fields are real values and are not cut.
- First/second half split at `module_presentation_length / 2` of each course.
