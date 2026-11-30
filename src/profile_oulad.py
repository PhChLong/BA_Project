"""Step 1: profile the 7 OULAD tables (shape, missing, keys, data-quality quirks).

Input : data/*.csv (read only; studentVle is streamed in chunks)
Output: docs/data_profile.md
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

WORKSPACE = Path(__file__).resolve().parent.parent  # repo root
DEFAULT_DATA_DIR = WORKSPACE / "data"  # read-only OULAD files
DEFAULT_OUT = WORKSPACE / "docs" / "data_profile.md"

# Composite key of one enrolment = 1 learner x 1 course presentation.
ENROL_KEY = ["code_module", "code_presentation", "id_student"]
COURSE_KEY = ["code_module", "code_presentation"]

SMALL_TABLES = [
    "courses",
    "assessments",
    "vle",
    "studentInfo",
    "studentRegistration",
    "studentAssessment",
]

# Expected primary key of each table (verified below, not assumed).
PRIMARY_KEYS: dict[str, list[str]] = {
    "courses": COURSE_KEY,
    "assessments": ["id_assessment"],
    "vle": ["id_site"],
    "studentInfo": ENROL_KEY,
    "studentRegistration": ENROL_KEY,
    "studentAssessment": ["id_assessment", "id_student"],
    "studentVle": None,  # log table: no natural PK (one row per site/day/click batch)
}

# Compact dtypes for the big log table: category for repeated strings, int32 for ids.
VLE_LOG_DTYPES = {
    "code_module": "category",
    "code_presentation": "category",
    "id_student": "int32",
    "id_site": "int32",
    "date": "int16",
    "sum_click": "int32",
}
CHUNK_SIZE = 1_000_000


# Small helpers
def md_table(df: pd.DataFrame, index: bool = False) -> str:
    """Render a DataFrame as a GitHub Markdown table (no extra dependency)."""
    if index:
        df = df.reset_index()
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *rows])


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:,.2f}" if abs(v) < 1e6 else f"{v:,.0f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def pct(part: int | float, whole: int | float) -> float:
    return round(100 * part / whole, 2) if whole else 0.0


def column_profile(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: dtype, missing count/% and number of distinct values."""
    n = len(df)
    return pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(t) for t in df.dtypes],
            "n_missing": [int(df[c].isna().sum()) for c in df.columns],
            "missing_%": [pct(df[c].isna().sum(), n) for c in df.columns],
            "n_unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
            "example": [_example(df[c]) for c in df.columns],
        }
    )


def _example(s: pd.Series) -> str:
    vals = s.dropna().unique()[:3]
    return ", ".join(str(v) for v in vals)


def key_set(df: pd.DataFrame, cols: list[str]) -> pd.MultiIndex:
    return pd.MultiIndex.from_frame(df[cols].drop_duplicates())


def fk_check(child: pd.DataFrame, parent: pd.DataFrame, cols: list[str]) -> tuple[int, int]:
    """Return (#distinct child keys, #child keys missing from parent)."""
    child_keys = key_set(child, cols)
    parent_keys = key_set(parent, cols)
    return len(child_keys), int((~child_keys.isin(parent_keys)).sum())


# Loading
def load_small_tables(data_dir: Path) -> dict[str, pd.DataFrame]:
    return {name: pd.read_csv(data_dir / f"{name}.csv") for name in SMALL_TABLES}


def profile_student_vle(path: Path) -> dict:
    """Stream studentVle in chunks and collect everything we need in one pass.

    Why chunks: the file is ~450MB / 10.6M rows. Reading it in 1M-row pieces keeps
    memory low and teaches the pattern we reuse in Step 2 (aggregation per learner).
    """
    n_rows = 0
    n_missing = pd.Series(0, index=list(VLE_LOG_DTYPES), dtype="int64")
    clicks_total = 0
    date_min, date_max = None, None
    click_min, click_max = None, None
    # Rows per enrolment are accumulated across chunks, then combined at the end.
    rows_per_enrol: list[pd.Series] = []
    sites: set[int] = set()
    n_exact_dup = 0

    reader = pd.read_csv(path, dtype=VLE_LOG_DTYPES, chunksize=CHUNK_SIZE)
    for chunk in reader:
        n_rows += len(chunk)
        n_missing += chunk.isna().sum()
        clicks_total += int(chunk["sum_click"].sum())
        date_min = min(date_min, chunk["date"].min()) if date_min is not None else chunk["date"].min()
        date_max = max(date_max, chunk["date"].max()) if date_max is not None else chunk["date"].max()
        click_min = min(click_min, chunk["sum_click"].min()) if click_min is not None else chunk["sum_click"].min()
        click_max = max(click_max, chunk["sum_click"].max()) if click_max is not None else chunk["sum_click"].max()
        rows_per_enrol.append(chunk.groupby(ENROL_KEY, observed=True).size())
        sites.update(chunk["id_site"].unique().tolist())
        # Duplicates inside a chunk only (a full-file check would need all rows in memory).
        n_exact_dup += int(chunk.duplicated().sum())

    per_enrol = pd.concat(rows_per_enrol).groupby(level=[0, 1, 2], observed=True).sum()
    return {
        "n_rows": n_rows,
        "n_missing": n_missing,
        "clicks_total": clicks_total,
        "date_range": (int(date_min), int(date_max)),
        "click_range": (int(click_min), int(click_max)),
        "rows_per_enrol": per_enrol,
        "sites": sites,
        "n_exact_dup_within_chunk": n_exact_dup,
    }


# Report sections
def section_overview(t: dict[str, pd.DataFrame], vle_log: dict) -> list[str]:
    si = t["studentInfo"]
    lines = ["## 1. Overview", ""]
    sizes = pd.DataFrame(
        [(name, len(df), df.shape[1]) for name, df in t.items()]
        + [("studentVle", vle_log["n_rows"], len(VLE_LOG_DTYPES))],
        columns=["table", "rows", "columns"],
    )
    lines += [md_table(sizes), ""]
    stats = pd.DataFrame(
        [
            ("Enrolments (learner x course presentation)", len(si)),
            ("Distinct learners (id_student)", si["id_student"].nunique()),
            ("Learners enrolled in >1 presentation", int((si["id_student"].value_counts() > 1).sum())),
            ("Modules (code_module)", si["code_module"].nunique()),
            ("Presentations (code_presentation)", si["code_presentation"].nunique()),
            ("Course presentations (module x presentation)", len(t["courses"])),
            ("VLE sites (id_site)", len(t["vle"])),
            ("Assessments (id_assessment)", len(t["assessments"])),
            ("Total clicks in studentVle", vle_log["clicks_total"]),
        ],
        columns=["metric", "value"],
    )
    lines += [md_table(stats), ""]
    lines += [
        f"- Modules: {', '.join(sorted(si['code_module'].unique()))}",
        f"- Presentations: {', '.join(sorted(si['code_presentation'].unique()))} "
        "(B = February start, J = October start)",
        f"- Course length: {t['courses']['module_presentation_length'].min()}–"
        f"{t['courses']['module_presentation_length'].max()} days",
        "",
    ]
    return lines


def section_columns(t: dict[str, pd.DataFrame], vle_log: dict) -> list[str]:
    lines = ["## 2. Column profile per table", ""]
    for name, df in t.items():
        lines += [f"### {name}  ({len(df):,} rows)", "", md_table(column_profile(df)), ""]
    n = vle_log["n_rows"]
    vle_prof = pd.DataFrame(
        {
            "column": list(VLE_LOG_DTYPES),
            "dtype (as loaded)": list(VLE_LOG_DTYPES.values()),
            "n_missing": vle_log["n_missing"].astype(int).tolist(),
            "missing_%": [pct(m, n) for m in vle_log["n_missing"]],
        }
    )
    lines += [
        f"### studentVle  ({n:,} rows, streamed in chunks of {CHUNK_SIZE:,})",
        "",
        md_table(vle_prof),
        "",
        f"- `date` range: {vle_log['date_range'][0]} → {vle_log['date_range'][1]} "
        "(days relative to course start; negative = activity before the course opened)",
        f"- `sum_click` range: {vle_log['click_range'][0]} → {vle_log['click_range'][1]:,}",
        f"- Distinct `id_site` used: {len(vle_log['sites']):,}",
        "",
    ]
    return lines


def section_keys(t: dict[str, pd.DataFrame], vle_log: dict) -> list[str]:
    lines = ["## 3. Keys and relationships", "", "### 3.1 Primary keys (is the key unique?)", ""]
    rows = []
    for name, cols in PRIMARY_KEYS.items():
        if cols is None:
            rows.append((name, "— (log table, no PK)", "", ""))
            continue
        df = t[name]
        n_dup = int(df.duplicated(cols).sum())
        rows.append((name, " + ".join(cols), n_dup, "OK" if n_dup == 0 else "NOT UNIQUE"))
    lines += [md_table(pd.DataFrame(rows, columns=["table", "candidate key", "duplicate keys", "status"])), ""]

    si, sr, sa, a, v, c = (
        t["studentInfo"], t["studentRegistration"], t["studentAssessment"],
        t["assessments"], t["vle"], t["courses"],
    )
    # studentAssessment has no course columns: get them through assessments.
    sa_course = sa.merge(a[["id_assessment", *COURSE_KEY]], on="id_assessment", how="left")
    vle_keys = vle_log["rows_per_enrol"].index.to_frame(index=False)
    vle_sites = pd.DataFrame({"id_site": sorted(vle_log["sites"])})

    checks = [
        ("studentRegistration → studentInfo", sr, si, ENROL_KEY),
        ("studentInfo → studentRegistration", si, sr, ENROL_KEY),
        ("studentInfo → courses", si, c, COURSE_KEY),
        ("assessments → courses", a, c, COURSE_KEY),
        ("vle → courses", v, c, COURSE_KEY),
        ("studentAssessment → assessments", sa, a, ["id_assessment"]),
        ("studentAssessment (via assessment course) → studentInfo", sa_course, si, ENROL_KEY),
        ("studentVle → studentInfo", vle_keys, si, ENROL_KEY),
        ("studentVle → vle", vle_sites, v, ["id_site"]),
    ]
    rows = []
    for label, child, parent, cols in checks:
        n_keys, n_orphan = fk_check(child, parent, cols)
        rows.append((label, " + ".join(cols), n_keys, n_orphan, "OK" if n_orphan == 0 else "ORPHANS"))
    lines += [
        "### 3.2 Foreign keys (does every child key exist in the parent?)",
        "",
        md_table(pd.DataFrame(rows, columns=["relationship", "key", "distinct child keys", "orphan keys", "status"])),
        "",
    ]

    # Cardinality: why studentVle must be aggregated before joining.
    rpe = vle_log["rows_per_enrol"]
    desc = rpe.describe(percentiles=[0.25, 0.5, 0.75, 0.99])
    n_no_vle = len(si) - int(key_set(si, ENROL_KEY).isin(rpe.index).sum())
    n_no_assess = len(si) - int(key_set(si, ENROL_KEY).isin(key_set(sa_course, ENROL_KEY)).sum())
    lines += [
        "### 3.3 Cardinality",
        "",
        "| relationship | type |",
        "|---|---|",
        "| studentInfo – studentRegistration | 1 : 1 (same enrolment key) |",
        "| courses – studentInfo / assessments / vle | 1 : n |",
        "| studentInfo – studentAssessment | 1 : n (one row per submitted assessment) |",
        "| studentInfo – studentVle | 1 : n (many log rows per enrolment) |",
        "",
        "studentVle rows per enrolment: "
        f"min {int(desc['min'])}, median {int(desc['50%'])}, p99 {int(desc['99%']):,}, max {int(desc['max']):,}.",
        f"Enrolments with **no** VLE activity at all: {n_no_vle:,} ({pct(n_no_vle, len(si))}%).",
        f"Enrolments with **no** submitted assessment: {n_no_assess:,} ({pct(n_no_assess, len(si))}%).",
        "",
        "→ Joining studentVle directly onto studentInfo would multiply each enrolment by hundreds of rows. "
        "The log must be **aggregated to one row per enrolment first** (Step 2), then left-joined so that "
        "learners with zero activity are kept.",
        "",
    ]
    return lines


def section_quirks(t: dict[str, pd.DataFrame], vle_log: dict) -> list[str]:
    si, sr, sa, a = t["studentInfo"], t["studentRegistration"], t["studentAssessment"], t["assessments"]
    enr = si.merge(sr, on=ENROL_KEY, how="left")
    lines = ["## 4. Data-quality findings relevant to later steps", ""]

    # 4.1 target / outcome distribution
    fr = si["final_result"].value_counts()
    lines += [
        "### 4.1 final_result distribution",
        "",
        md_table(pd.DataFrame({"final_result": fr.index, "n": fr.values, "%": [pct(x, len(si)) for x in fr.values]})),
        "",
    ]

    # 4.2 imd_band labels
    imd = si["imd_band"].value_counts(dropna=False).sort_index()
    bad = [str(x) for x in imd.index if isinstance(x, str) and not x.endswith("%")]
    lines += [
        "### 4.2 imd_band labels",
        "",
        md_table(pd.DataFrame({"imd_band": [str(x) for x in imd.index], "n": imd.values})),
        "",
        f"- Labels without `%`: {bad} → inconsistent label, normalise in cleaning.",
        f"- Missing: {int(si['imd_band'].isna().sum()):,} ({pct(si['imd_band'].isna().sum(), len(si))}%).",
        "",
    ]

    # 4.3 date_unregistration is structurally missing
    unreg = pd.crosstab(enr["final_result"], enr["date_unregistration"].isna().map({True: "missing", False: "present"}))
    w_no_date = int(((enr["final_result"] == "Withdrawn") & enr["date_unregistration"].isna()).sum())
    date_not_w = int(((enr["final_result"] != "Withdrawn") & enr["date_unregistration"].notna()).sum())
    lines += [
        "### 4.3 date_unregistration vs final_result",
        "",
        md_table(unreg, index=True),
        "",
        "- Missing here means *the learner did not unregister* (structural missing) → **do not impute**.",
        f"- Withdrawn but no unregistration date: {w_no_date:,} rows (inconsistency in source data).",
        f"- Has an unregistration date but is not Withdrawn: {date_not_w:,} rows.",
        "",
    ]

    # 4.4 registration timing
    reg = sr["date_registration"]
    lines += [
        "### 4.4 date_registration",
        "",
        f"- Range {int(reg.min())} → {int(reg.max())} days relative to course start; "
        f"missing {int(reg.isna().sum())} ({pct(reg.isna().sum(), len(sr))}%).",
        f"- Registered after course start (> 0): {int((reg > 0).sum()):,} enrolments.",
        "",
    ]

    # 4.5 assessments
    a_missing = a.assign(date_missing=a["date"].isna()).groupby("assessment_type")["date_missing"].agg(["size", "sum"])
    a_missing.columns = ["n_assessments", "n_missing_date"]
    sa_a = sa.merge(a[["id_assessment", "assessment_type", "date"]], on="id_assessment", how="left")
    lag = sa_a["date_submitted"] - sa_a["date"]
    lines += [
        "### 4.5 Assessments and submissions",
        "",
        md_table(a_missing, index=True),
        "",
        f"- Missing `assessments.date`: {int(a['date'].isna().sum())} rows, of which "
        f"{int(a.loc[a['assessment_type'] == 'Exam', 'date'].isna().sum())} are Exams → deadline can be set to "
        "the course end (`module_presentation_length`) when computing timeliness.",
        f"- `score` missing: {int(sa['score'].isna().sum())} rows; range {sa['score'].min():.0f}–{sa['score'].max():.0f}.",
        f"- `is_banked` = 1 (result carried over from a previous attempt): {int(sa['is_banked'].sum()):,} rows "
        "→ not real behaviour in this presentation; consider excluding from timeliness.",
        f"- Submission lag (date_submitted − deadline), where deadline known: median {lag.median():.0f} days, "
        f"on time or early {pct((lag <= 0).sum(), lag.notna().sum())}%, "
        f"> 30 days late {int((lag > 30).sum()):,} rows.",
        "",
    ]

    # 4.6 VLE activity types
    at = t["vle"]["activity_type"].value_counts()
    lines += [
        "### 4.6 vle.activity_type (number of sites per type)",
        "",
        md_table(pd.DataFrame({"activity_type": at.index, "n_sites": at.values})),
        "",
        "- Useful proxies for synthetic fields: `forumng` (forum), `oucontent` / `resource` / `subpage` / `url` "
        "(learning content, proxy for video completion), `quiz`.",
        f"- `week_from` / `week_to` missing for {pct(t['vle']['week_from'].isna().sum(), len(t['vle']))}% of sites "
        "→ not reliable, do not depend on them.",
        f"- Exact duplicate rows in studentVle (checked within each chunk): {vle_log['n_exact_dup_within_chunk']:,} "
        "(multiple click batches on the same site/day are logged as separate rows; aggregation handles this).",
        "",
    ]
    return lines


def section_grain() -> list[str]:
    return [
        "## 5. Unit of analysis (grain) — decision",
        "",
        "**1 row = 1 learner × 1 course presentation**, key = `code_module + code_presentation + id_student`.",
        "",
        "- `id_student` alone is not unique: the same learner can take several modules/presentations, "
        "and behaviour differs per course.",
        "- studentInfo already has exactly this grain and matches studentRegistration 1:1, so it is the base table.",
        "- studentVle and studentAssessment are aggregated to this grain before joining (Step 2).",
        "- Synthetic fields are generated at this grain, one value per enrolment.",
        "",
        "## 6. Entity-relationship diagram",
        "",
        "```mermaid",
        "erDiagram",
        "    courses ||--o{ studentInfo : \"code_module, code_presentation\"",
        "    courses ||--o{ assessments : \"code_module, code_presentation\"",
        "    courses ||--o{ vle : \"code_module, code_presentation\"",
        "    studentInfo ||--|| studentRegistration : \"enrolment key\"",
        "    studentInfo ||--o{ studentVle : \"enrolment key\"",
        "    vle ||--o{ studentVle : id_site",
        "    assessments ||--o{ studentAssessment : id_assessment",
        "    studentInfo ||--o{ studentAssessment : \"id_student (+ course via assessment)\"",
        "```",
        "",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile OULAD tables (Step 1).")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    t0 = time.perf_counter()
    tables = load_small_tables(args.data_dir)
    print(f"Loaded 6 small tables in {time.perf_counter() - t0:.1f}s")

    t1 = time.perf_counter()
    vle_log = profile_student_vle(args.data_dir / "studentVle.csv")
    print(f"Streamed studentVle ({vle_log['n_rows']:,} rows) in {time.perf_counter() - t1:.1f}s")

    lines = [
        "# OULAD data profile (Step 1 — Data understanding)",
        "",
        f"Generated by `src/profile_oulad.py` from `{args.data_dir.name}/` "
        "(read-only). Rerun the script to refresh this file.",
        "",
    ]
    lines += section_overview(tables, vle_log)
    lines += section_columns(tables, vle_log)
    lines += section_keys(tables, vle_log)
    lines += section_quirks(tables, vle_log)
    lines += section_grain()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to {args.out}  (total {time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
