"""Step 4: inject controlled data-quality issues into the clean data and log every change.

Input : data/interim/synthetic_clean_truth.csv
Output: data/raw/merged_raw.csv, docs/injection_report.md, private/injection_log.json (answer key)
Touches synthetic fields, pct_on_time and the text format of 4 OULAD label columns; nothing else.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

WORKSPACE = Path(__file__).resolve().parent.parent
DEFAULT_IN = WORKSPACE / "data" / "interim" / "synthetic_clean_truth.csv"
DEFAULT_OUT = WORKSPACE / "data" / "raw" / "merged_raw.csv"
# Row-level answer key, kept apart from data/raw.
DEFAULT_LOG = WORKSPACE / "private" / "injection_log.json"
DEFAULT_REPORT = WORKSPACE / "docs" / "injection_report.md"

SEED = 4242  # separate from the generation seed: changing the dirt never changes the clean data
KEY = ["code_module", "code_presentation", "id_student"]
PERIODS = ["morning", "afternoon", "evening", "night"]

RATES = {
    # 1. bot-like accounts: scripted / shared accounts logging in around the clock
    "bot_like": 0.005,
    # 2. values outside the valid range (calculation bugs, time-zone errors, double counting)
    "out_of_range": 0.005,
    # 3. missing values from lost tracking events.
    #    video is MAR: the mobile player drops tracking events more often than desktop.
    "missing": {
        "video_completion_rate": {"mobile": 0.07, "other": 0.025},
        "login_per_week": 0.03,
        "days_to_first_activity": 0.02,
        "device_type": 0.05,
    },
    # 4. inconsistent categorical labels (several entry systems, manual typing)
    "label_noise": {
        "region": 0.02,
        "gender": 0.02,
        "highest_education": 0.02,
        "imd_band": 0.02,
        "dominant_login_period": 0.02,
        "device_type": 0.02,
    },
    # 5. duplicated records (ETL re-run / double sync); half exact, half near-duplicates
    "duplicate": 0.01,
    "duplicate_near_share": 0.5,
}

# A lost first-activity event leaves both derived fields empty.
MISSING_TOGETHER = {"days_to_first_activity": ["days_to_first_activity_since_open"]}

BOT = {"login_per_week": (150.0, 400.0), "share_alpha": 200.0, "video_completion_rate": (0.97, 1.0)}

# Real OULAD columns whose text formatting may change, and the rule that maps any variant back.
OULAD_LABELS = {
    "region": lambda s: s.str.strip().str.lower(),
    "highest_education": lambda s: s.str.strip().str.lower(),
    "gender": lambda s: s.str.strip().str.lower().str[0],
    "imd_band": lambda s: s.str.strip().str.replace("%", ""),
}

OUT_OF_RANGE_KINDS = {
    "video_completion_rate": lambda rng: round(float(rng.uniform(1.05, 1.6)), 4),   # > 100 %
    "days_to_first_activity": lambda rng: float(-rng.integers(1, 31)),               # before access opened
    "pct_on_time": lambda rng: round(float(rng.uniform(101, 150)), 1),               # > 100 %
    "forum_posts": lambda rng: int(rng.integers(1_000, 5_001)),                      # implausible count
}


def _jsonable(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


def _key(row: pd.Series) -> list:
    return [row["code_module"], row["code_presentation"], int(row["id_student"])]


# Label variants: each function turns a clean label into a realistic messy one
def _case_space(v: str, rng: np.random.Generator) -> str:
    variants = [v.lower(), v.upper(), f" {v}", f"{v} ", v.title() if v.islower() else v.lower()]
    variants = [x for x in variants if x != v] or [f"{v} "]
    return variants[rng.integers(len(variants))]


LABEL_VARIANTS = {
    "region": _case_space,
    "highest_education": _case_space,
    "dominant_login_period": _case_space,
    "gender": lambda v, rng: rng.choice({"M": ["Male", "m", "male"], "F": ["Female", "f", "female"]}[v]),
    "imd_band": lambda v, rng: v.replace("%", ""),
    "device_type": lambda v, rng: rng.choice(
        {"desktop": ["Desktop", "PC", "desktop "], "mobile": ["Mobile", "smartphone", " mobile"],
         "tablet": ["Tablet", "iPad", "TABLET"]}[v]
    ),
}


# Injection steps (fixed order, one random stream)
def inject(clean: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    df = clean.copy()
    n = len(df)
    log: dict[str, list] = {k: [] for k in ["bot_like", "out_of_range", "missing", "label_noise", "duplicate"]}

    # 1. bot-like rows: only learners who have logins (a bot is an account that is used)
    active = np.flatnonzero(df["login_per_week"].to_numpy() > 0)
    bot_idx = rng.choice(active, size=round(RATES["bot_like"] * n), replace=False)
    for i in bot_idx:
        before = {c: df.at[i, c] for c in ["login_per_week", "video_completion_rate", "dominant_login_period",
                                            *[f"login_share_{p}" for p in PERIODS]]}
        shares = rng.dirichlet([BOT["share_alpha"]] * 4)          # ~0.25 each = active 24/7
        df.at[i, "login_per_week"] = round(float(rng.uniform(*BOT["login_per_week"])), 2)
        df.at[i, "video_completion_rate"] = round(float(rng.uniform(*BOT["video_completion_rate"])), 4)
        for p, s in zip(PERIODS, shares):
            df.at[i, f"login_share_{p}"] = round(float(s), 4)
        df.at[i, "dominant_login_period"] = PERIODS[int(np.argmax(shares))]
        log["bot_like"].append({"key": _key(df.loc[i]),
                                "original": {k: _jsonable(v) for k, v in before.items()},
                                "injected": {k: _jsonable(df.at[i, k]) for k in before}})

    # 2. out-of-range values, on rows that are not bots (keeps each issue measurable on its own)
    remaining = np.setdiff1d(np.arange(n), bot_idx)
    oor_idx = rng.choice(remaining, size=round(RATES["out_of_range"] * n), replace=False)
    kinds = list(OUT_OF_RANGE_KINDS)
    for i in oor_idx:
        col = kinds[rng.integers(len(kinds))]
        if pd.isna(df.at[i, col]):          # e.g. no submissions -> pct_on_time is NaN; use video instead
            col = "video_completion_rate"
        original = df.at[i, col]
        df.at[i, col] = OUT_OF_RANGE_KINDS[col](rng)
        log["out_of_range"].append({"key": _key(df.loc[i]), "column": col,
                                    "original": _jsonable(original), "injected": _jsonable(df.at[i, col])})

    protected = np.zeros(n, dtype=bool)
    protected[np.concatenate([bot_idx, oor_idx])] = True

    # 3. missing values (only on cells that had a value, never on bot / out-of-range rows)
    for col, rate in RATES["missing"].items():
        if isinstance(rate, dict):   # MAR: probability depends on device
            p = np.where(clean["device_type"].to_numpy() == "mobile", rate["mobile"], rate["other"])
        else:
            p = np.full(n, rate)
        hit = (rng.random(n) < p) & ~protected & df[col].notna().to_numpy()
        for c in [col, *MISSING_TOGETHER.get(col, [])]:
            for i in np.flatnonzero(hit):
                log["missing"].append({"key": _key(df.loc[i]), "column": c, "original": _jsonable(df.at[i, c])})
            df.loc[hit, c] = np.nan

    # 4. inconsistent labels (any row; label noise is independent of numeric problems)
    for col, rate in RATES["label_noise"].items():
        hit = (rng.random(n) < rate) & df[col].notna().to_numpy()
        if col == "dominant_login_period":
            hit &= (df[col] != "none").to_numpy()
        if col == "imd_band":   # leave the natural OULAD issue ("10-20" without %) exactly as it is
            hit &= (df[col] != "10-20").to_numpy()
        for i in np.flatnonzero(hit):
            original = df.at[i, col]
            df.at[i, col] = str(LABEL_VARIANTS[col](original, rng))
            log["label_noise"].append({"key": _key(df.loc[i]), "column": col,
                                       "original": original, "injected": df.at[i, col]})

    # 5. duplicates of (already dirty) rows; near-duplicates differ in one synthetic value
    dup_src = rng.choice(np.arange(n), size=round(RATES["duplicate"] * n), replace=False)
    dups = df.loc[dup_src].copy()
    near = rng.random(len(dups)) < RATES["duplicate_near_share"]
    for j, (i, is_near) in enumerate(zip(dup_src, near)):
        entry = {"key": _key(df.loc[i]), "kind": "near" if is_near else "exact"}
        if is_near:
            # a later snapshot of the same learner: login count re-computed slightly differently
            col = "login_per_week"
            old = dups.iat[j, dups.columns.get_loc(col)]
            new = old if pd.isna(old) else round(float(old) * float(rng.uniform(0.9, 1.1)) + 0.01, 2)
            dups.iat[j, dups.columns.get_loc(col)] = new
            entry.update({"column": col, "original": _jsonable(old), "injected": _jsonable(new)})
        log["duplicate"].append(entry)

    raw = pd.concat([df, dups], ignore_index=True)
    # 6. shuffle so duplicates are not adjacent / not at the end
    raw = raw.iloc[rng.permutation(len(raw))].reset_index(drop=True)
    return raw, log


# Self-checks + report
def self_checks(clean: pd.DataFrame, raw: pd.DataFrame, log: dict, seed: int) -> list[tuple[str, str, bool]]:
    n_dup = len(log["duplicate"])
    first = raw.drop_duplicates(KEY, keep="first").set_index(KEY).sort_index()
    clean_i = clean.set_index(KEY).sort_index()
    res = [
        ("raw rows == clean rows + duplicates", f"{len(raw):,} = {len(clean):,} + {n_dup}",
         len(raw) == len(clean) + n_dup),
        ("duplicated keys in raw == logged duplicates", f"{int(raw.duplicated(KEY).sum())}",
         int(raw.duplicated(KEY).sum()) == n_dup),
        ("same set of enrolment keys as clean", "", first.index.equals(clean_i.index)),
        ("bot rows have login_per_week >= 150", f"{int((raw['login_per_week'] >= 150).sum())} rows "
         f"(incl. duplicated bots) vs {len(log['bot_like'])} logged",
         int((first["login_per_week"] >= 150).sum()) == len(log["bot_like"])),
    ]
    # missing per column: raw (first occurrence) minus clean must equal what was logged
    for col in [*RATES["missing"], *sum(MISSING_TOGETHER.values(), [])]:
        added = int(first[col].isna().sum() - clean_i[col].isna().sum())
        logged = sum(1 for r in log["missing"] if r["column"] == col)
        res.append((f"new missing in {col} == logged", f"{added} vs {logged}", added == logged))
    # every column that no issue is allowed to touch is identical, in ALL raw rows (duplicates included)
    touched = {"login_per_week", "video_completion_rate", "dominant_login_period",
               *[f"login_share_{p}" for p in PERIODS],
               *RATES["missing"], *sum(MISSING_TOGETHER.values(), []), *RATES["label_noise"], *OUT_OF_RANGE_KINDS}
    src = clean_i.loc[pd.MultiIndex.from_frame(raw[KEY])].reset_index()
    untouched = [c for c in clean.columns if c not in touched]
    same = all(raw[c].equals(src[c]) for c in untouched)
    res.append(("all other columns unchanged in every row",
                f"{len(untouched)} of {clean.shape[1]} columns, incl. final_result, dates, clicks, scores", same))
    # the 4 real label columns: changed cells == logged cells, and only the formatting changed
    for col, norm in OULAD_LABELS.items():
        diff = (first[col] != clean_i[col]) & ~(first[col].isna() & clean_i[col].isna())
        logged = sum(1 for r in log["label_noise"] if r["column"] == col)
        recoverable = norm(raw[col]).equals(norm(src[col]))
        res.append((f"OULAD {col}: changed cells == logged, category recoverable",
                    f"{int(diff.sum())} vs {logged}", int(diff.sum()) == logged and recoverable))
    natural = clean_i["imd_band"] == "10-20"
    kept = int((first["imd_band"][natural] == "10-20").sum())
    res.append(("natural imd_band '10-20' rows untouched", f"{kept:,} of {int(natural.sum()):,}",
                kept == int(natural.sum())))
    diff = (first["pct_on_time"] != clean_i["pct_on_time"]) & clean_i["pct_on_time"].notna()
    logged = sum(1 for r in log["out_of_range"] if r["column"] == "pct_on_time")
    res.append(("real-derived pct_on_time: changed cells == logged", f"{int(diff.sum())} vs {logged}",
                int(diff.sum()) == logged))
    # reproducibility
    h1 = hashlib.sha256(inject(clean, seed)[0].to_csv(index=False).encode()).hexdigest()
    h2 = hashlib.sha256(raw.to_csv(index=False).encode()).hexdigest()
    res.append(("same seed -> identical merged_raw (sha256)", h2[:16], h1 == h2))
    return res


def write_report(clean: pd.DataFrame, raw: pd.DataFrame, log: dict, res: list, seed: int, path: Path) -> None:
    def table(d: pd.DataFrame) -> str:
        head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * d.shape[1]
        body = "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False))
        return head + "\n" + body

    n = len(clean)
    summary = []
    for kind, recs in log.items():
        cols = sorted({r.get("column", "") for r in recs if r.get("column")}) or (
            ["login_per_week", "login_share_*", "dominant_login_period", "video_completion_rate"]
            if kind == "bot_like" else ["(whole row)"])
        rows_hit = len({tuple(r["key"]) for r in recs})
        target = RATES[kind] if not isinstance(RATES[kind], dict) else "per column, see below"
        summary.append((kind, target, len(recs), rows_hit, f"{100 * rows_hit / n:.2f}%", ", ".join(cols)))
    summary_df = pd.DataFrame(summary, columns=["issue", "target rate", "cells/records", "rows", "% rows", "columns"])

    per_col = (pd.DataFrame([(r["column"], k) for k in ["missing", "label_noise", "out_of_range"]
                             for r in log[k]], columns=["column", "issue"])
               .value_counts().rename("n").reset_index().sort_values(["issue", "column"]))

    miss_cols = [*RATES["missing"], *sum(MISSING_TOGETHER.values(), []), "imd_band", "pct_on_time"]
    miss = pd.DataFrame({
        "column": miss_cols,
        "missing_% clean": [round(100 * clean[c].isna().mean(), 2) for c in miss_cols],
        "missing_% raw": [round(100 * raw[c].isna().mean(), 2) for c in miss_cols],
    })
    mob = raw["device_type"].eq("mobile")
    mar_line = (f"MAR check — video missing on mobile rows {100 * raw.loc[mob, 'video_completion_rate'].isna().mean():.1f}% "
                f"vs other rows {100 * raw.loc[~mob & raw['device_type'].notna(), 'video_completion_rate'].isna().mean():.1f}% "
                "→ missingness depends on device (MAR), targets were 7% / 2.5%.")

    lines = [
        "# Step 4 — controlled data-quality issues",
        "",
        f"Generated by `src/inject_dirty.py` with seed {seed} from `synthetic_clean_truth.csv`. "
        f"Clean: {n:,} rows → raw: {len(raw):,} rows.",
        "",
        "## Self-checks",
        "",
        table(pd.DataFrame([(a, b, "PASS" if ok else "FAIL") for a, b, ok in res],
                           columns=["check", "detail", "result"])),
        "",
        "## What was injected",
        "",
        table(summary_df),
        "",
        "Per column:",
        "",
        table(per_col),
        "",
        "## Missing rate before / after",
        "",
        table(miss),
        "",
        mar_line,
        "",
        "## Business rationale",
        "",
        "| issue | simulated real-world cause | expected cleaning action (Step 7) |",
        "|---|---|---|",
        "| bot-like | scripts / shared accounts: 150–400 logins per week spread evenly over 24h, "
        "near-100% video completion (auto-play) | detect with rules (login_per_week, share spread) → drop row |",
        "| out-of-range | calculation bugs, time-zone errors, double counting | compare with valid ranges in "
        "the data dictionary → set to NaN, then impute |",
        "| missing | tracking events lost; video player on mobile loses more events (MAR) | impute "
        "(median by group) or keep NaN, with reason per column |",
        "| inconsistent labels | several entry systems, manual typing | strip, unify case, map synonyms |",
        "| duplicates | ETL re-run / double sync; near-duplicates = later snapshot | deduplicate on the "
        "enrolment key, rule for which copy to keep |",
        "",
        "## Real data affected",
        "",
        "- Text formatting of 4 real OULAD label columns (`region`, `gender`, `highest_education`, `imd_band`): "
        f"{sum(1 for r in log['label_noise'] if r['column'] in OULAD_LABELS):,} cells before duplication. "
        "The category is always recoverable (self-check).",
        "- `pct_on_time` (real-derived): "
        f"{sum(1 for r in log['out_of_range'] if r['column'] == 'pct_on_time')} out-of-range values.",
        "- No other real column was changed.",
        "- Natural OULAD issues are untouched and still present: `imd_band` \"10-20\" without %, "
        "missing `imd_band`, Withdrawn without `date_unregistration`, missing `date_registration`.",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inject controlled data-quality issues (Step 4).")
    parser.add_argument("--clean", type=Path, default=DEFAULT_IN)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    clean = pd.read_csv(args.clean)
    raw, log = inject(clean, args.seed)
    res = self_checks(clean, raw, log, args.seed)
    for name, detail, ok in res:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(args.out, index=False)
    clean_sha = hashlib.sha256(args.clean.read_bytes()).hexdigest()
    args.log.write_text(json.dumps({"seed": args.seed, "clean_file_sha256": clean_sha, "rates": RATES,
                                    "n_rows_clean": len(clean), "n_rows_raw": len(raw), "records": log},
                                   indent=1, ensure_ascii=False), encoding="utf-8")
    write_report(clean, raw, log, res, args.seed, args.report)
    print(f"Saved {args.out} ({len(raw):,} rows), {args.log}, {args.report}")
    if not all(ok for _, _, ok in res):
        raise SystemExit("Some self-checks failed.")


if __name__ == "__main__":
    main()
