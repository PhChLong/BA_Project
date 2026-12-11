"""Step 7: clean merged_raw.csv (Module 3).

Input : data/raw/merged_raw.csv, OULAD assessments.csv + studentAssessment.csv (to restore pct_on_time)
Output: data/processed/clean.csv, docs/cleaning_log.md, docs/figures/cleaning_before_after.png

Only the raw file, OULAD and the data dictionary are used. The clean truth and the injection log
are never read here.

Order matters:
    1 labels -> 2 duplicates -> 3 bot-like -> 4 out of range -> 5 recompute -> 6 impute -> 7 checks
Statistics used for imputation are computed only after duplicates and bad values are gone.

Usage
-----
    python src/clean.py
    python src/clean.py --raw <merged_raw.csv> --data-dir <OULAD dir> --out <clean.csv>
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WORKSPACE = Path(__file__).resolve().parent.parent
DEFAULT_RAW = WORKSPACE / "data" / "raw" / "merged_raw.csv"
DEFAULT_OUT = WORKSPACE / "data" / "processed" / "clean.csv"
DEFAULT_REPORT = WORKSPACE / "docs" / "cleaning_log.md"
DEFAULT_FIG = WORKSPACE / "docs" / "figures" / "cleaning_before_after.png"
# In the team repo the OULAD files are in data/; in the private workspace they are in the sibling repo.
_OWN = WORKSPACE / "data"
DEFAULT_DATA_DIR = _OWN if (_OWN / "assessments.csv").exists() else WORKSPACE.parent / "BA_Project" / "data"

COURSE_KEY = ["code_module", "code_presentation"]
ENROL_KEY = [*COURSE_KEY, "id_student"]
SHARES = [f"login_share_{p}" for p in ["morning", "afternoon", "evening", "night"]]
FIRST_ACTIVITY = ["days_to_first_activity", "days_to_first_activity_since_open"]
UNKNOWN = "Unknown"

# Data dictionary, sections 2-4.
VALID_RANGES = {
    "days_to_first_activity": (0, 600),
    "days_to_first_activity_since_open": (0, 300),
    "login_per_week": (0, 50),
    **{c: (0, 1) for c in SHARES},
    "video_completion_rate": (0, 1),
    "forum_posts": (0, 500),
    "forum_replies": (0, 1000),
    "avg_days_early_late": (-250, 250),
    "active_days": (0, 295),
    "n_submitted": (0, 13),
    "n_due": (0, 13),
    "avg_score": (0, 100),
    "pct_on_time": (0, 100),
    "pct_last_minute": (0, 100),
    "n_missed_assessments": (0, 20),
    "num_of_prev_attempts": (0, 6),
    "studied_credits": (30, 655),
    "module_presentation_length": (234, 269),
}
LABELS = {
    "gender": ["M", "F"],
    "region": ["East Anglian Region", "East Midlands Region", "Ireland", "London Region", "North Region",
               "North Western Region", "Scotland", "South East Region", "South Region", "South West Region",
               "Wales", "West Midlands Region", "Yorkshire Region"],
    "highest_education": ["No Formal quals", "Lower Than A Level", "A Level or Equivalent",
                          "HE Qualification", "Post Graduate Qualification"],
    "imd_band": [f"{i}-{i + 10}%" for i in range(0, 100, 10)],
    "dominant_login_period": ["morning", "afternoon", "evening", "night", "none"],
    "device_type": ["desktop", "mobile", "tablet"],
}
SYNONYMS = {
    "gender": {"male": "M", "female": "F"},
    "device_type": {"pc": "desktop", "smartphone": "mobile", "ipad": "tablet"},
    "imd_band": {f"{i}-{i + 10}": f"{i}-{i + 10}%" for i in range(0, 100, 10)},
}
BOT_LOGIN_PER_WEEK = VALID_RANGES["login_per_week"][1]

FLAGS = ["is_bot_like", "first_activity_recomputed", "login_per_week_imputed",
         "video_completion_rate_imputed", "forum_posts_imputed"]
# Columns any step may change; every other column must leave the pipeline exactly as it came in.
CLEANED_COLS = [*LABELS, *FIRST_ACTIVITY, "login_per_week", *SHARES, "video_completion_rate",
                "forum_posts", "pct_on_time"]


def entry(step: str, column: str, n: int, decision: str, reason: str) -> dict:
    return {"step": step, "column": column, "affected": int(n), "decision": decision, "reason": reason}


def active_in_window(df: pd.DataFrame) -> pd.Series:
    """`none` = no login while the learner could use the VLE (data dictionary, section 2)."""
    return df["dominant_login_period"] != "none"


def add_window(df: pd.DataFrame) -> pd.DataFrame:
    """Observation window of the data dictionary (section 1), rebuilt from the raw columns."""
    vle_open = df.groupby(COURSE_KEY)["first_activity_date"].transform("min")
    start = np.maximum(df["date_registration"].fillna(vle_open), vle_open)
    length = df["module_presentation_length"]
    end = df["date_unregistration"].fillna(length).clip(upper=length)
    days = (end - start + 1).clip(lower=7)
    return pd.DataFrame({"start": start, "days": days, "weeks": days / 7})


def decile(s: pd.Series) -> pd.Series:
    return np.ceil(s.rank(pct=True) * 10)


# 1. Labels
def clean_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    df, log = df.copy(), []
    for col, allowed in LABELS.items():
        lookup = {v.lower(): v for v in allowed} | SYNONYMS.get(col, {})
        new = df[col].str.strip().str.lower().map(lookup)
        unmapped = df.loc[df[col].notna() & new.isna(), col].unique()
        if len(unmapped):
            raise ValueError(f"{col}: labels not in the data dictionary: {list(unmapped)}")
        changed = df[col].notna() & (new != df[col])
        log.append(entry("1 labels", col, changed.sum(), "strip, ignore case, map synonyms",
                         "Same category written in several ways; every variant maps to one allowed label"))
        if col == "imd_band":
            natural = changed & (df[col] == "10-20")
            log[-1]["reason"] += f" ({natural.sum():,} of these are the OULAD `10-20` band without `%`)"
        df[col] = new
    return df, log


# 2. Duplicates
def drop_duplicate_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    exact = df.duplicated()
    df = df[~exact].copy()
    log = [entry("2 duplicates", "(row)", exact.sum(), "drop, keep one copy", "Identical in all 44 columns")]

    near = df.duplicated(ENROL_KEY, keep=False)
    differing = [c for c in df.columns if c not in ENROL_KEY
                 and (df[near].groupby(ENROL_KEY)[c].nunique(dropna=False) > 1).any()]
    if set(differing) - {"login_per_week"}:
        raise ValueError(f"near-duplicates differ in unexpected columns: {differing}")
    mean_login = df.groupby(ENROL_KEY)["login_per_week"].transform("mean").round(2)
    df.loc[near, "login_per_week"] = mean_login[near].where(active_in_window(df[near]), 0.0)
    n_before = len(df)
    df = df.drop_duplicates(ENROL_KEY)
    log.append(entry("2 duplicates", "login_per_week", n_before - len(df),
                     "merge to one row per key: mean of the two values; 0 if the learner never logged in",
                     "Copies differ only in `login_per_week` and no timestamp says which is newer"))
    return df.sort_values(ENROL_KEY).reset_index(drop=True), log


# 3. Bot-like logins
def flag_bots(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    df = df.copy()
    bot = df["login_per_week"] > BOT_LOGIN_PER_WEEK
    spread = df.loc[bot, SHARES].max(axis=1) - df.loc[bot, SHARES].min(axis=1)
    confirmed = int(((spread < 0.15) & (df.loc[bot, "video_completion_rate"] >= 0.95)).sum())
    human_max = df.loc[~bot, "login_per_week"].max()
    bot_min = df.loc[bot, "login_per_week"].min()
    df["is_bot_like"] = bot.astype(int)
    df.loc[bot, ["login_per_week", "video_completion_rate", *SHARES]] = np.nan
    df.loc[bot, "dominant_login_period"] = UNKNOWN
    return df, [entry(
        "3 bot-like", "login_*, dominant_login_period, video_completion_rate", bot.sum(),
        "keep the row, set `is_bot_like = 1`, empty the login and video fields (login and video imputed in step 6, "
        "shares stay empty, period = Unknown)",
        f"Rule: more than {BOT_LOGIN_PER_WEEK} logins/week. Clear gap: highest other value {human_max:.1f}, lowest "
        f"flagged {bot_min:.1f}. {confirmed} of {bot.sum()} also log in evenly over 24h with video >= 95%. "
        "Clicks, scores and result of these learners are real, so the row is not deleted")]


# 4. Out of range
def null_out_of_range(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    df, log = df.copy(), []
    for col, (lo, hi) in VALID_RANGES.items():
        bad = df[col].notna() & ~df[col].between(lo, hi)
        if bad.any():
            values = df.loc[bad, col]
            df[col] = df[col].astype(float).mask(bad)
            log.append(entry("4 out of range", col, bad.sum(), f"outside [{lo}, {hi}] -> empty, filled in step 5 or 6",
                             f"Impossible values ({values.min():g} to {values.max():g}); capping would keep "
                             "a wrong value at the limit"))
    return df, log


# 5. Recompute from real data (better than imputing)
def recompute(df: pd.DataFrame, data_dir: Path) -> tuple[pd.DataFrame, list[dict], dict]:
    df, log = df.copy(), []
    active, win = active_in_window(df), add_window(df)

    lost = active & df["days_to_first_activity_since_open"].isna()
    df.loc[lost, "days_to_first_activity_since_open"] = (df["first_activity_date"] - win["start"]).clip(lower=0)[lost]
    log.append(entry("5 recompute", "days_to_first_activity_since_open", lost.sum(),
                     "first_activity_date - window start", "Both dates are real, at most 1 day from the lost value"))
    gap = win["start"] - df["date_registration"]
    lost_reg = active & df["days_to_first_activity"].isna()
    df.loc[lost_reg, "days_to_first_activity"] = (df["days_to_first_activity_since_open"] + gap)[lost_reg]
    log.append(entry("5 recompute", "days_to_first_activity", lost_reg.sum(),
                     "days_to_first_activity_since_open + (window start - date_registration)",
                     "Keeps the two fields consistent; covers lost events and negative values"))
    df["first_activity_recomputed"] = (lost | lost_reg).astype(int)

    # pct_on_time: same definition as the data dictionary (TMA/CMA, banked results excluded)
    a = pd.read_csv(data_dir / "assessments.csv")
    sa = pd.read_csv(data_dir / "studentAssessment.csv")
    a = a[a["assessment_type"].isin(["TMA", "CMA"])]
    sub = sa[sa["is_banked"] == 0].merge(a, on="id_assessment")
    sub["on_time"] = 100.0 * (sub["date_submitted"] <= sub["date"])
    real = sub.groupby(ENROL_KEY)["on_time"].mean().round(1).rename("real").reset_index()
    real = df[ENROL_KEY].merge(real, on=ENROL_KEY, how="left")["real"]
    known = df["pct_on_time"].notna()
    agree = (df.loc[known, "pct_on_time"] - real[known]).abs() < 0.051
    fix = df["pct_on_time"].isna() & (df["n_submitted"] > 0)
    df.loc[fix, "pct_on_time"] = real[fix]
    log.append(entry("5 recompute", "pct_on_time", fix.sum(), "recompute from OULAD submissions",
                     f"Exact value is available; the formula reproduces {agree.sum():,} of {known.sum():,} known values"))
    return df, log, {"pct_on_time_agree": int(agree.sum()), "pct_on_time_known": int(known.sum())}


# 6. Impute
def impute_login(df: pd.DataFrame) -> pd.Series:
    """Active days per week x median logins per active day of learners with similar clicks per active day."""
    win = add_window(df)
    days_per_week = np.minimum(df["active_days"], win["days"]) / win["weeks"]
    band = decile(df["total_clicks"] / df["active_days"].replace(0, np.nan))
    ratio = (df["login_per_week"] / days_per_week).where(active_in_window(df))
    return (band.map(ratio.groupby(band).median()) * days_per_week).round(2)


def impute_video(df: pd.DataFrame) -> pd.Series:
    """Median of the same course and the same decile of content clicks per week."""
    rate = (df["clicks_content"] / add_window(df)["weeks"]).where(active_in_window(df))
    keys = [*(df[c] for c in COURSE_KEY), rate.groupby([df[c] for c in COURSE_KEY]).transform(decile)]
    return df["video_completion_rate"].groupby(keys).transform("median").round(4)


def impute_posts(df: pd.DataFrame) -> pd.Series:
    """Median of learners with a similar number of forum clicks."""
    band = decile(df["clicks_forum"].where(active_in_window(df)))
    return df["forum_posts"].groupby(band).transform("median").round(0)


IMPUTERS = {
    "login_per_week": (impute_login, "active days/week x median logins per active day (same clicks-per-day decile)"),
    "video_completion_rate": (impute_video, "median of same course and content-click decile"),
    "forum_posts": (impute_posts, "median of same forum-click decile"),
}


def impute(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    df, log = df.copy(), []
    active = active_in_window(df)
    for col, (estimate, text) in IMPUTERS.items():
        zero = df[col].isna() & ~active
        df.loc[zero, col] = 0.0
        log.append(entry("6 impute", col, zero.sum(), "0 for learners with no activity in the window",
                         "Not a guess: the data dictionary defines 0 for them"))
        missing = df[col].isna()
        df.loc[missing, col] = estimate(df)[missing]
        df[f"{col}_imputed"] = missing.astype(int)
        log.append(entry("6 impute", col, missing.sum(), f"{text}; flag `{col}_imputed`",
                         "Depends on the learner's own activity instead of one value for everybody"))
    df["forum_posts"] = df["forum_posts"].astype("int64")
    for col, reason in [("imd_band", "Missing in OULAD; a category must not get a median, and the mode would add "
                                     "a false deprivation level"),
                        ("device_type", "Pure assumption field (T3) with no real signal to impute from")]:
        missing = df[col].isna()
        df[col] = df[col].fillna(UNKNOWN)
        log.append(entry("6 impute", col, missing.sum(), f"label `{UNKNOWN}`", reason))
    return df, log


def keep_as_is(df: pd.DataFrame) -> list[dict]:
    withdrawn = df["final_result"] == "Withdrawn"
    inactive = ~active_in_window(df)
    no_sub = df["n_submitted"] == 0
    num = df[["total_clicks", "active_days"]]
    q1, q3 = num.quantile(0.25), num.quantile(0.75)
    iqr_out = (num > q3 + 1.5 * (q3 - q1)).any(axis=1)
    rows = [
        ("date_unregistration", (~withdrawn & df["date_unregistration"].isna()).sum(), "keep empty",
         "Did not unregister"),
        ("date_unregistration", (withdrawn & df["date_unregistration"].isna()).sum(), "keep empty",
         "Withdrawn without a date, natural OULAD issue; inventing a date would change the observation window"),
        ("date_unregistration", (~withdrawn & df["date_unregistration"].notna()).sum(), "keep the date",
         "Not Withdrawn but has a date, natural OULAD issue; no evidence which side is wrong"),
        ("date_registration", df["date_registration"].isna().sum(), "keep empty", "Missing in OULAD"),
        ("first/last_activity_date", df["first_activity_date"].isna().sum(), "keep empty", "Never clicked"),
        ("days_to_first_activity*", (inactive & df["first_activity_date"].notna()).sum(), "keep empty",
         "Clicked only after unregistration: no activity in the window, so structural"),
        ("days_to_first_activity*, login_share_*", (inactive & df["first_activity_date"].isna()).sum(), "keep empty",
         "Never clicked"),
        ("avg_score, pct_*, avg_days_early_late", no_sub.sum(), "keep empty", "No TMA/CMA submission"),
        ("avg_score", (~no_sub & df["avg_score"].isna()).sum(), "keep empty",
         "Submitted, but OULAD holds no score; a score must not be invented"),
        ("n_submitted > n_due", (df["n_submitted"] > df["n_due"]).sum(), "keep",
         f"Not an error: {(withdrawn & (df['n_submitted'] > df['n_due'])).sum()} are Withdrawn; `n_due` counts only "
         "deadlines before leaving, `n_submitted` counts all submissions"),
        ("total_clicks / active_days above IQR limit", iqr_out.sum(), "keep",
         "Real clicks, right-skewed; use log1p / RobustScaler in Module 4"),
    ]
    return [entry("keep", c, n, d, r) for c, n, d, r in rows]


# 7. Checks (Gate 3)
def checks(raw: pd.DataFrame, df: pd.DataFrame, stats: dict) -> list[tuple[str, str, bool]]:
    bot, active = df["is_bot_like"] == 1, active_in_window(df)
    res = [
        ("one row per enrolment key, none lost", f"{len(raw):,} -> {len(df):,}",
         len(df) == len(raw[ENROL_KEY].drop_duplicates()) and not df.duplicated(ENROL_KEY).any()),
    ]
    extra = {"imd_band": [UNKNOWN], "device_type": [UNKNOWN], "dominant_login_period": [UNKNOWN]}
    bad = sum(int((~df[c].isin(v + extra.get(c, []))).sum()) for c, v in LABELS.items())
    res.append(("all labels allowed", f"{bad} not allowed", bad == 0))
    bad = sum(int((df[c].notna() & ~df[c].between(*r)).sum()) for c, r in VALID_RANGES.items())
    res.append(("all values in valid range", f"{bad} outside", bad == 0))

    no_click, no_sub = df["active_days"] == 0, df["n_submitted"] == 0
    expected_empty = {
        **{c: no_click for c in ["first_activity_date", "last_activity_date"]},
        **{c: ~active for c in FIRST_ACTIVITY},
        **{c: ~active | bot for c in SHARES},
        **{c: no_sub for c in ["avg_days_early_late", "pct_on_time", "pct_last_minute"]},
    }
    natural = ["date_registration", "date_unregistration", "avg_score"]
    wrong = [c for c in df.columns if c not in natural
             and not (df[c].isna() == expected_empty.get(c, pd.Series(False, index=df.index))).all()]
    res.append(("empty only where the log gives a reason", ", ".join(wrong) or "all columns", not wrong))

    first = raw.drop_duplicates(ENROL_KEY).sort_values(ENROL_KEY).reset_index(drop=True)
    same = [c for c in raw.columns if c not in CLEANED_COLS]
    changed = [c for c in same if not first[c].equals(df[c])]
    res.append(("untouched columns equal raw", f"{len(same)} columns {changed or ''}".strip(), not changed))
    res.append(("no login <=> no activity in window", "", bool(((df["login_per_week"] == 0) == ~active).all())))
    total = df.loc[active & ~bot, SHARES].sum(axis=1)
    res.append(("login shares sum to 1", "", bool(((total - 1).abs() < 1e-3).all())))
    late = int((df["days_to_first_activity_since_open"] > df["days_to_first_activity"]).sum())
    res.append(("days since open <= days since registration", f"{late} violations", late == 0))
    res.append(("pct_on_time formula reproduces known values",
                f"{stats['pct_on_time_agree']:,} / {stats['pct_on_time_known']:,}",
                stats["pct_on_time_agree"] == stats["pct_on_time_known"]))
    return res


def run(raw: pd.DataFrame, data_dir: Path) -> tuple[pd.DataFrame, list[dict], dict]:
    log: list[dict] = []
    df, part = clean_labels(raw); log += part
    df, part = drop_duplicate_rows(df); log += part
    df, part = flag_bots(df); log += part
    df, part = null_out_of_range(df); log += part
    df, part, stats = recompute(df, data_dir); log += part
    df, part = impute(df); log += part
    log += keep_as_is(df)
    return df[[*raw.columns, *FLAGS]], log, stats


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False, lineterminator="\n").encode("utf-8")


# Report
def holdout(df: pd.DataFrame, repeats: int = 10, share: float = 0.05, seed: int = 7) -> pd.DataFrame:
    """Hide known values of active learners, impute them, compare with the course median."""
    rng, rows = np.random.default_rng(seed), []
    for col in ["login_per_week", "video_completion_rate"]:
        known = df.index[active_in_window(df) & (df[f"{col}_imputed"] == 0)]
        errors = []
        for _ in range(repeats):
            hide = rng.choice(known, size=int(share * len(known)), replace=False)
            d = df.copy()
            d.loc[df[f"{col}_imputed"] == 1, col] = np.nan
            d.loc[hide, col] = np.nan
            simple = d[col].where(active_in_window(d)).groupby([d[c] for c in COURSE_KEY]).transform("median")
            est = IMPUTERS[col][0](d)
            errors.append([(est - df[col])[hide].abs().mean(), (simple - df[col])[hide].abs().mean()])
        used, simple_mae = np.mean(errors, axis=0)
        rows.append((col, f"{used:.3f}", f"{simple_mae:.3f}"))
    return pd.DataFrame(rows, columns=["column", "MAE, method used", "MAE, course median"])


PLOTS = ["login_per_week", "video_completion_rate", "forum_posts", "pct_on_time", "days_to_first_activity",
         "days_to_first_activity_since_open"]


def plot_before_after(raw: pd.DataFrame, df: pd.DataFrame, path: Path) -> None:
    ink, muted, surface = "#0b0b0b", "#52514e", "#fcfcfb"
    before, after = "#eb6834", "#2a78d6"
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), facecolor=surface)
    for ax, col in zip(axes.flat, PLOTS):
        b, a = raw[col].dropna(), df[col].dropna()
        wide = col in ("login_per_week", "forum_posts")       # long tail: log1p axis
        f = np.log1p if wide else (lambda s: s)
        edges = np.linspace(min(f(b).min(), f(a).min()), max(f(b).max(), f(a).max()), 41)
        ax.hist(f(a), bins=edges, color=after, alpha=0.35, label="clean")
        ax.hist(f(a), bins=edges, histtype="step", color=after, linewidth=1.5)
        ax.hist(f(b), bins=edges, histtype="step", color=before, linewidth=1.8, linestyle="--", label="raw")
        ax.set_yscale("log")
        ax.set_title(f"{col}\nmax {b.max():g} -> {a.max():g}, empty {raw[col].isna().sum():,} -> "
                     f"{df[col].isna().sum():,}", fontsize=9, color=ink, loc="left")
        ax.set_xlabel("log1p(value)" if wide else "value", fontsize=8, color=muted)
        ax.set_ylabel("rows (log scale)", fontsize=8, color=muted)
        ax.set_facecolor(surface)
        ax.tick_params(labelsize=8, colors=muted)
        ax.grid(axis="y", color="#e6e5e0", linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper right", ncols=2, frameon=False, fontsize=9)
    fig.suptitle("Distributions before and after cleaning", x=0.01, ha="left", fontsize=12, color=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, facecolor=surface)
    plt.close(fig)


# EDA issue list (notebooks/01_DA_EDA/outputs/dq_issues_for_DE.csv) -> what cleaning did with each issue
DQ_RESPONSE = [
    ("DQ01", "followed", "Exact duplicates dropped"),
    ("DQ02", "changed", "Copies differ only in `login_per_week` and no timestamp says which is newer, so the mean of "
                        "both is kept instead of the last copy; 0 if the learner never logged in"),
    ("DQ03", "changed", "`Unknown` instead of median: categorical column"),
    ("DQ04", "changed", "Kept empty: missing in OULAD, no basis to impute"),
    ("DQ05, 07-09, 11, 13, 16-19, 21-23", "followed", "Structural, kept empty"),
    ("DQ06, DQ40, DQ41", "followed", "Natural OULAD issues, kept and logged"),
    ("DQ10", "changed", "Kept empty: OULAD holds no score for these submissions"),
    ("DQ12, DQ14", "changed", "Split in two: learners who clicked only after unregistration are structural (kept empty), "
                              "the rest recomputed from real dates"),
    ("DQ15, DQ20", "changed", "0 if no activity, otherwise imputed from the learner's own activity instead of the course median"),
    ("DQ24", "changed", "`Unknown`: assumption field (T3)"),
    ("DQ25", "changed", "Recomputed from real dates instead of imputed"),
    ("DQ26, DQ37", "followed", "Same rows: flagged `is_bot_like`, login and video fields emptied, "
                               "plus `dominant_login_period`, which the EDA view left in"),
    ("DQ27, DQ28", "followed", "Emptied, then imputed"),
    ("DQ29", "changed", "Recomputed from OULAD submissions instead of imputed"),
    ("DQ30-DQ36", "followed", "Labels standardised"),
    ("DQ38", "no action", "Not bots: the 3 learners stopped counting at unregistration but have clicks after it, "
                          "so first-to-last-click weeks understate their rate"),
    ("DQ39", "no action", "Not an error, see the `n_submitted > n_due` line above"),
]


def table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * df.shape[1]
    return head + "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False))


def write_report(raw: pd.DataFrame, df: pd.DataFrame, log: list[dict], res: list, sha: str, fig: Path, path: Path) -> None:
    log_df = pd.DataFrame(log)
    log_df["affected"] = log_df["affected"].map("{:,}".format)
    actions, kept = log_df[log_df["step"] != "keep"], log_df[log_df["step"] == "keep"].drop(columns="step")

    rows = []
    for c in [*PLOTS, "avg_score", "total_clicks"]:
        b, a = raw[c], df[c]
        rows.append((c, f"{b.isna().sum():,} / {a.isna().sum():,}", f"{b.mean():.2f} / {a.mean():.2f}",
                     f"{b.median():.2f} / {a.median():.2f}", f"{b.std():.2f} / {a.std():.2f}",
                     f"{b.min():g} / {a.min():g}", f"{b.max():g} / {a.max():g}"))
    desc = pd.DataFrame(rows, columns=["column (before / after)", "empty", "mean", "median", "std", "min", "max"])
    labels = pd.DataFrame(
        [(c, raw[c].nunique(), df[c].nunique(), f"{raw[c].isna().sum():,}", f"{df[c].isna().sum():,}") for c in LABELS],
        columns=["column", "distinct labels before", "after", "empty before", "empty after"])
    flags = pd.DataFrame([(c, f"{df[c].sum():,}", f"{100 * df[c].mean():.2f}%") for c in FLAGS],
                         columns=["flag", "rows", "%"])
    lines = [
        "# Cleaning log (Module 3)", "",
        f"Produced by `src/clean.py`. Raw: {raw.shape[0]:,} rows × {raw.shape[1]} columns. "
        f"Clean: {df.shape[0]:,} rows × {df.shape[1]} columns (44 original + {len(FLAGS)} flags). "
        f"Rows removed: {len(raw) - len(df):,} ({100 * (1 - len(df) / len(raw)):.2f}%), all duplicates; "
        "no enrolment is lost.", "",
        f"SHA-256 of `clean.csv` (LF line endings): `{sha}`", "",
        "## Gate 3 checks", "",
        table(pd.DataFrame([(n, d, "PASS" if ok else "FAIL") for n, d, ok in res], columns=["check", "detail", "result"])), "",
        "## Decisions", "",
        "`affected` = cells, or rows for steps 2 and 3. Counts follow the order of the steps, so from step 3 on they "
        "exclude duplicates and can be slightly lower than in the EDA issue list, which was counted on the raw file.", "",
        table(actions), "",
        "## Checked and left as they are", "", table(kept), "",
        "## Before / after", "", table(desc), "",
        "Before = raw file including duplicates.", "", table(labels), "",
        "`Unknown` adds one label to `imd_band`, `device_type` and (bot-like rows only) `dominant_login_period`.", "",
        f"![Before and after]({fig.relative_to(path.parent).as_posix() if fig.is_relative_to(path.parent) else fig})", "",
        "## Imputation quality", "",
        "5% of the known values of active learners were hidden and imputed again (10 repeats). "
        "Lower is better.", "", table(holdout(df)), "",
        "## Response to the EDA issue list", "",
        table(pd.DataFrame(DQ_RESPONSE, columns=["issue", "EDA suggestion", "what was done"])), "",
        "## Flags added", "", table(flags), "",
        "## Notes for Module 4", "",
        "- The flags are for filtering and sensitivity checks, not clustering features.",
        "- Rerun the clustering without `is_bot_like = 1` rows to check that they do not drive a cluster.",
        "- Imputed values carry less spread than real ones, so they pull learners slightly towards the centre.",
        "- `days_to_first_activity*`, `login_share_*`, `avg_score` and the submission fields are still empty for learners "
        "without activity or submissions. Those learners are a real group (likely at risk): do not drop them silently.",
        "- `pct_submitted = n_submitted / n_due` can exceed 1 and is undefined when `n_due = 0`; prefer `n_missed_assessments`.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean merged_raw.csv (Step 7).")
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--fig", type=Path, default=DEFAULT_FIG)
    args = parser.parse_args()

    raw = pd.read_csv(args.raw)
    df, log, stats = run(raw, args.data_dir)
    res = checks(raw, df, stats)
    data = to_csv_bytes(df)
    again = to_csv_bytes(run(raw, args.data_dir)[0])
    sha = hashlib.sha256(data).hexdigest()
    res.append(("second run gives an identical file", sha[:16], data == again))
    for name, detail, ok in res:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)
    plot_before_after(raw, df, args.fig)
    write_report(raw, df, log, res, sha, args.fig, args.report)
    print(f"Saved {args.out} ({df.shape[0]:,} x {df.shape[1]}) and {args.report}")
    if not all(ok for _, _, ok in res):
        raise SystemExit("Some checks failed - see the report.")


if __name__ == "__main__":
    main()
