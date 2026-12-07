"""Step 2: aggregate click logs and submissions to 1 row per learner x course presentation.

Input : the 7 OULAD tables
Output: data/interim/base_learner.csv, docs/base_learner_checks.md
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

WORKSPACE = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = WORKSPACE / "data"   # read-only OULAD files
DEFAULT_OUT = WORKSPACE / "data" / "interim" / "base_learner.csv"
DEFAULT_REPORT = WORKSPACE / "docs" / "base_learner_checks.md"

ENROL_KEY = ["code_module", "code_presentation", "id_student"]
COURSE_KEY = ["code_module", "code_presentation"]
CHUNK_SIZE = 1_000_000

VLE_LOG_DTYPES = {
    "code_module": "category",
    "code_presentation": "category",
    "id_student": "int32",
    "id_site": "int32",
    "date": "int16",
    "sum_click": "int32",
}

# Group the 20 VLE activity types into a few behaviour families.
# Each family later anchors one synthetic field (see docs/data_dictionary.md, section 2).
ACTIVITY_GROUPS = {
    "forum": ["forumng"],
    "content": ["oucontent", "resource", "subpage", "url", "page"],
    "quiz": ["quiz", "externalquiz"],
    # everything else -> "other" (homepage, oucollaborate, ouwiki, questionnaire, ...)
}
GROUPS = [*ACTIVITY_GROUPS, "other"]

# Exam results exist only for modules CCC and DDD in OULAD, so exams are excluded
# from timeliness / missed-assessment features (otherwise every learner of the
# other 5 modules would "miss" the exam).
TIMELINESS_TYPES = ["TMA", "CMA"]


# 1. VLE click log -> one row per enrolment
def site_to_group(vle: pd.DataFrame) -> pd.Series:
    """Map id_site -> activity group name."""
    lookup = {t: g for g, types in ACTIVITY_GROUPS.items() for t in types}
    return vle.set_index("id_site")["activity_type"].map(lookup).fillna("other")


def aggregate_vle_daily(path: Path, site_group: pd.Series) -> pd.DataFrame:
    """Stream the log and reduce it to one row per (enrolment, date).

    Reducing to (enrolment, date) inside each chunk shrinks 10.6M rows a lot,
    and keeping `date` lets us count DISTINCT active days correctly afterwards:
    the same (enrolment, date) can appear in two chunks, so we must sum again
    after concatenating instead of adding up per-chunk day counts.
    """
    group_codes = pd.Categorical(site_group.values, categories=GROUPS)
    site_index = pd.Index(site_group.index)

    parts = []
    for chunk in pd.read_csv(path, dtype=VLE_LOG_DTYPES, chunksize=CHUNK_SIZE):
        pos = site_index.get_indexer(chunk["id_site"])
        chunk["group"] = group_codes.take(pos)
        daily = chunk.pivot_table(
            index=[*ENROL_KEY, "date"],
            columns="group",
            values="sum_click",
            aggfunc="sum",
            fill_value=0,
            # observed=True is essential: with categorical keys, observed=False builds the
            # cartesian product module x presentation x (student, date) and creates fake
            # zero-click days for enrolments the learner never had on that date.
            observed=True,
        )
        parts.append(daily)

    daily = pd.concat(parts).groupby(level=[0, 1, 2, 3], observed=True).sum()
    daily = daily.reindex(columns=GROUPS, fill_value=0).astype("int32")
    daily["total"] = daily[GROUPS].sum(axis=1)
    daily = daily[daily["total"] > 0]  # safety net: a "day" exists only if there was a click
    return daily.reset_index()


def vle_features(daily: pd.DataFrame, courses: pd.DataFrame) -> pd.DataFrame:
    """Collapse the (enrolment, date) table to one row per enrolment."""
    daily = daily.merge(courses, on=COURSE_KEY, how="left")
    half = daily["module_presentation_length"] / 2
    daily["first_half"] = np.where(daily["date"] < half, daily["total"], 0)
    daily["second_half"] = np.where(daily["date"] >= half, daily["total"], 0)
    daily["before_start"] = np.where(daily["date"] < 0, daily["total"], 0)
    daily["forum_day"] = (daily["forum"] > 0).astype("int32")

    g = daily.groupby(ENROL_KEY, observed=True)
    out = g.agg(
        total_clicks=("total", "sum"),
        active_days=("date", "nunique"),
        first_activity_date=("date", "min"),
        last_activity_date=("date", "max"),
        clicks_first_half=("first_half", "sum"),
        clicks_second_half=("second_half", "sum"),
        clicks_before_start=("before_start", "sum"),
        active_days_forum=("forum_day", "sum"),
        **{f"clicks_{grp}": (grp, "sum") for grp in GROUPS},
    )
    return out.reset_index()


def add_observation_window(enrol: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """Observation window = days on which the learner COULD be active on the VLE.

    start = max(date_registration, day the course VLE opened)   (VLE opens ~2-4 weeks before day 0)
    end   = date_unregistration if any, else course end; capped at course end
    window_days has a floor of 7 so per-week rates of learners who left almost
    immediately do not explode (2 active days in a 1-day window != 14 days/week).
    """
    course_open = (
        daily.groupby(COURSE_KEY, observed=True)["date"].min().rename("course_vle_open").reset_index()
    )
    course_open[COURSE_KEY] = course_open[COURSE_KEY].astype(str)
    enrol = enrol.merge(course_open, on=COURSE_KEY, how="left")
    length = enrol["module_presentation_length"]
    registered = enrol["date_registration"].fillna(enrol["course_vle_open"])
    enrol["window_start"] = np.maximum(registered, enrol["course_vle_open"])
    enrol["window_end"] = enrol["date_unregistration"].fillna(length).clip(upper=length)
    enrol["window_days"] = (enrol["window_end"] - enrol["window_start"] + 1).clip(lower=7)
    enrol["window_weeks"] = (enrol["window_days"] / 7).round(3)
    return enrol


def window_features(daily: pd.DataFrame, enrol: pd.DataFrame) -> pd.DataFrame:
    """Activity counted only inside each learner's observation window."""
    win = enrol[[*ENROL_KEY, "window_start", "window_end"]]
    d = daily.astype({"code_module": str, "code_presentation": str}).merge(win, on=ENROL_KEY, how="inner")
    inside = (d["date"] >= d["window_start"]) & (d["date"] <= d["window_end"])
    d = d.assign(
        in_day=inside.astype("int32"),
        in_clicks=np.where(inside, d["total"], 0),
        in_content=np.where(inside, d["content"], 0),
        in_forum_day=(inside & (d["forum"] > 0)).astype("int32"),
    )
    return (
        d.groupby(ENROL_KEY)
        .agg(
            active_days_in_window=("in_day", "sum"),
            clicks_in_window=("in_clicks", "sum"),
            clicks_content_in_window=("in_content", "sum"),
            active_days_forum_in_window=("in_forum_day", "sum"),
        )
        .reset_index()
    )


# 2. Submissions -> one row per enrolment
def assessment_features(
    sa: pd.DataFrame, a: pd.DataFrame, enrol: pd.DataFrame
) -> pd.DataFrame:
    """Real submission behaviour on TMA/CMA, banked results excluded."""
    a_t = a[a["assessment_type"].isin(TIMELINESS_TYPES)]

    # submissions actually made in this presentation
    sub = sa.merge(a_t[["id_assessment", *COURSE_KEY, "date", "weight"]], on="id_assessment", how="inner")
    n_banked = sub[sub["is_banked"] == 1].groupby(ENROL_KEY).size().rename("n_banked")
    sub = sub[sub["is_banked"] == 0].copy()
    sub["lag"] = sub["date_submitted"] - sub["date"]          # <0 early, >0 late
    sub["on_time"] = sub["lag"] <= 0
    sub["last_minute"] = sub["lag"].between(-1, 0)          # submitted on the deadline day or the day before
    feats = sub.groupby(ENROL_KEY).agg(
        n_submitted=("id_assessment", "size"),
        avg_score=("score", "mean"),
        avg_submit_lag=("lag", "mean"),
        max_submit_lag=("lag", "max"),
        pct_on_time=("on_time", "mean"),
        pct_last_minute=("last_minute", "mean"),
    )
    feats["pct_on_time"] *= 100
    feats["pct_last_minute"] *= 100

    # assessments that were DUE while the learner was enrolled
    # due if date_registration <= deadline <= cutoff, cutoff = unregistration date (if any) else course end
    due = enrol[[*ENROL_KEY, "date_registration", "date_unregistration", "module_presentation_length"]].merge(
        a_t[[*COURSE_KEY, "id_assessment", "date"]], on=COURSE_KEY, how="inner"
    )
    cutoff = due["date_unregistration"].fillna(due["module_presentation_length"])
    after_reg = due["date_registration"].isna() | (due["date"] >= due["date_registration"])
    due = due[after_reg & (due["date"] <= cutoff)]
    submitted_ids = sa[["id_student", "id_assessment"]].drop_duplicates().assign(done=True)  # banked counts as done
    due = due.merge(submitted_ids, on=["id_student", "id_assessment"], how="left")
    due_feats = due.groupby(ENROL_KEY).agg(
        n_due=("id_assessment", "size"),
        n_missed=("done", lambda s: int(s.isna().sum())),
    )

    return feats.join(n_banked, how="outer").join(due_feats, how="outer").reset_index()


# 3. Assemble + checks
CLICK_COLS = [
    "total_clicks", "active_days", "clicks_first_half", "clicks_second_half",
    "clicks_before_start", *[f"clicks_{g}" for g in GROUPS], "active_days_forum",
    "active_days_in_window", "clicks_in_window", "clicks_content_in_window", "active_days_forum_in_window",
]
COUNT_COLS = ["n_submitted", "n_banked", "n_due", "n_missed"]


def build(data_dir: Path) -> tuple[pd.DataFrame, dict]:
    t0 = time.perf_counter()
    si = pd.read_csv(data_dir / "studentInfo.csv")
    sr = pd.read_csv(data_dir / "studentRegistration.csv")
    courses = pd.read_csv(data_dir / "courses.csv")
    a = pd.read_csv(data_dir / "assessments.csv")
    sa = pd.read_csv(data_dir / "studentAssessment.csv")
    vle = pd.read_csv(data_dir / "vle.csv")

    enrol = si.merge(sr, on=ENROL_KEY, how="left").merge(courses, on=COURSE_KEY, how="left")

    daily = aggregate_vle_daily(data_dir / "studentVle.csv", site_to_group(vle))
    print(f"  VLE log reduced to {len(daily):,} (enrolment, date) rows in {time.perf_counter() - t0:.1f}s")
    vf = vle_features(daily, courses)
    af = assessment_features(sa, a, enrol)
    enrol = add_observation_window(enrol, daily)
    wf = window_features(daily, enrol)

    # Left joins: keep every enrolment, including the ~10% with no clicks at all.
    base = (
        enrol.merge(vf, on=ENROL_KEY, how="left")
        .merge(wf, on=ENROL_KEY, how="left")
        .merge(af, on=ENROL_KEY, how="left")
    )
    # No activity rows = 0 activity (counts). Dates/averages stay NaN: there is no first day / no mean.
    base[CLICK_COLS] = base[CLICK_COLS].fillna(0).astype("int64")
    base[COUNT_COLS] = base[COUNT_COLS].fillna(0).astype("int64")
    base["has_vle_activity"] = base["total_clicks"] > 0

    base["clicks_after_unregistration"] = base["date_unregistration"].notna() & (
        base["last_activity_date"] > base["date_unregistration"]
    )

    stats = {
        "seconds": time.perf_counter() - t0,
        "raw_total_clicks": int(daily["total"].sum()),
    }
    return base, stats


def checks(base: pd.DataFrame, stats: dict, data_dir: Path) -> list[tuple[str, str, bool]]:
    n_info = len(pd.read_csv(data_dir / "studentInfo.csv", usecols=["id_student"]))
    sa = pd.read_csv(data_dir / "studentAssessment.csv")
    a = pd.read_csv(data_dir / "assessments.csv")
    sub = sa.merge(a, on="id_assessment")
    sub = sub[(sub["is_banked"] == 0) & sub["assessment_type"].isin(TIMELINESS_TYPES)]
    raw_on_time = 100 * ((sub["date_submitted"] - sub["date"]) <= 0).mean()
    # pct_on_time is already in %, so weight by n_submitted without multiplying by 100 again.
    weighted_on_time = (base["pct_on_time"] * base["n_submitted"]).sum() / base["n_submitted"].sum()

    has = base[base["has_vle_activity"]]
    res = [
        ("rows == studentInfo rows", f"{len(base):,} vs {n_info:,}", len(base) == n_info),
        ("enrolment key unique", f"{int(base.duplicated(ENROL_KEY).sum())} duplicates",
         not base.duplicated(ENROL_KEY).any()),
        ("sum(total_clicks) == sum(sum_click) in studentVle",
         f"{int(base['total_clicks'].sum()):,} vs {stats['raw_total_clicks']:,}",
         int(base["total_clicks"].sum()) == stats["raw_total_clicks"]),
        ("forum+content+quiz+other == total_clicks", "",
         bool((base[[f"clicks_{g}" for g in GROUPS]].sum(axis=1) == base["total_clicks"]).all())),
        ("first_half+second_half == total_clicks", "",
         bool((base["clicks_first_half"] + base["clicks_second_half"] == base["total_clicks"]).all())),
        ("active_days <= last-first+1 (learners with activity)", "",
         bool((has["active_days"] <= has["last_activity_date"] - has["first_activity_date"] + 1).all())),
        ("no clicks  <=>  first_activity_date is NaN", "",
         bool((base["has_vle_activity"] == base["first_activity_date"].notna()).all())),
        ("n_missed <= n_due", "", bool((base["n_missed"] <= base["n_due"]).all())),
        ("active_days_in_window <= window_days (so <= 7 days/week)", "",
         bool((base["active_days_in_window"] <= base["window_days"]).all())),
        ("in-window activity <= total activity", "",
         bool((base["active_days_in_window"] <= base["active_days"]).all()
              and (base["clicks_in_window"] <= base["total_clicks"]).all())),
        ("first activity never before window_start", "",
         bool((has["first_activity_date"] >= has["window_start"]).all())),
        ("pct_on_time in [0,100]", "", bool(base["pct_on_time"].dropna().between(0, 100).all())),
        ("overall on-time % (weighted) == raw submission on-time %",
         f"{weighted_on_time:.2f}% vs {raw_on_time:.2f}%", abs(weighted_on_time - raw_on_time) < 0.01),
    ]
    return res


def write_report(base: pd.DataFrame, res: list, stats: dict, path: Path) -> None:
    def table(df: pd.DataFrame) -> str:
        head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * df.shape[1]
        body = "\n".join("| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False))
        return head + "\n" + body

    num_cols = [
        "total_clicks", "active_days", "window_weeks", "active_days_in_window", "clicks_in_window",
        "first_activity_date", "last_activity_date",
        "clicks_forum", "clicks_content", "clicks_quiz", "clicks_other", "active_days_forum",
        "clicks_first_half", "clicks_second_half", "n_submitted", "n_due", "n_missed",
        "avg_score", "avg_submit_lag", "pct_on_time", "pct_last_minute",
    ]
    desc = base[num_cols].describe(percentiles=[0.5, 0.99]).T.round(1).reset_index()
    desc.columns = ["column", "count", "mean", "std", "min", "median", "p99", "max"]
    desc["missing_%"] = [round(100 * base[c].isna().mean(), 2) for c in num_cols]

    med = (
        base.groupby("final_result")[["active_days", "total_clicks", "clicks_forum", "clicks_content",
                                      "pct_on_time", "n_missed"]]
        .median()
        .reindex(["Withdrawn", "Fail", "Pass", "Distinction"])
        .round(1)
        .reset_index()
    )
    decline = (
        base[base["has_vle_activity"]]
        .assign(second_half_share=lambda d: d["clicks_second_half"] / d["total_clicks"])
        .groupby("final_result")["second_half_share"].median()
        .reindex(["Withdrawn", "Fail", "Pass", "Distinction"]).round(3).reset_index()
    )

    lines = [
        "# Step 2 — base_learner.csv checks",
        "",
        f"Built by `src/build_base.py` in {stats['seconds']:.1f}s. "
        f"Shape: {base.shape[0]:,} rows × {base.shape[1]} columns.",
        "",
        "## Integrity checks",
        "",
        table(pd.DataFrame([(n, d, "PASS" if ok else "FAIL") for n, d, ok in res],
                           columns=["check", "detail", "result"])),
        "",
        "## Numeric columns",
        "",
        "Clicks/counts are 0 for learners without activity; dates and averages stay empty (NaN) for them.",
        "",
        table(desc),
        "",
        "## Median by final_result (sanity check: behaviour should increase Withdrawn → Distinction)",
        "",
        table(med),
        "",
        "Share of clicks made in the second half of the course (learners with activity):",
        "",
        table(decline),
        "",
        "## Decisions taken in this step",
        "",
        "- Activity groups: forum = `forumng`; content = `oucontent, resource, subpage, url, page`; "
        "quiz = `quiz, externalquiz`; other = remaining 12 types.",
        "- Timeliness, scores and missed counts use **TMA + CMA only**: exam results exist only for "
        "modules CCC and DDD.",
        "- Banked submissions (`is_banked = 1`, carried over from a previous attempt, median 55 days "
        "*before* the deadline) are excluded from score/timeliness but count as *not missed*.",
        "- An assessment is *due* if `date_registration <= deadline <= cutoff`, cutoff = "
        "`date_unregistration` if present, else course end.",
        "- **Observation window** (days the learner could use the VLE): "
        "`window_start = max(date_registration, course_vle_open)`, where `course_vle_open` = earliest click "
        "date of the course; `window_end = date_unregistration` (if any, capped at course end) else course end. "
        "`window_days = window_end − window_start + 1`, floor 7 days "
        f"({int((base['window_end'] - base['window_start'] + 1 < 7).sum()):,} enrolments hit the floor, "
        "mostly learners who withdrew around the start). Per-week rates in Step 3 use `window_weeks` and the "
        "`*_in_window` columns, so active days per week can never exceed 7.",
        "- `pct_last_minute` = % of (TMA/CMA, non-banked) submissions made on the deadline day or the day before.",
        f"- `clicks_after_unregistration` flags {int(base['clicks_after_unregistration'].sum()):,} enrolments whose "
        "real VLE clicks continue after the unregistration date (source-data quirk, kept as is). "
        "The activity-based synthetic fields of Step 3 (login, video, forum, first activity) are cut at the "
        "unregistration date; click totals and submission fields are real values and are not cut.",
        "- First/second half split at `module_presentation_length / 2` of each course.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build learner-level base table (Step 2).")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    print("Building base table...")
    base, stats = build(args.data_dir)
    res = checks(base, stats, args.data_dir)
    for name, detail, ok in res:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    base.to_csv(args.out, index=False)
    write_report(base, res, stats, args.report)
    print(f"Saved {args.out} ({base.shape[0]:,} x {base.shape[1]}) and {args.report}")
    if not all(ok for _, _, ok in res):
        raise SystemExit("Some checks failed - see report.")


if __name__ == "__main__":
    main()
