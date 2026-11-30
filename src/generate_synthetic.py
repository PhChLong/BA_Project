"""Step 3: generate the synthetic fields from each learner's real behaviour (never from final_result).

Input : data/interim/base_learner.csv
Output: data/interim/synthetic_clean_truth.csv, docs/synthetic_checks.md, docs/synthetic_params.json
Levels T1/T2/T3 are defined in docs/data_dictionary.md, section 1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

WORKSPACE = Path(__file__).resolve().parent.parent
DEFAULT_IN = WORKSPACE / "data" / "interim" / "base_learner.csv"
DEFAULT_OUT = WORKSPACE / "data" / "interim" / "synthetic_clean_truth.csv"
DEFAULT_REPORT = WORKSPACE / "docs" / "synthetic_checks.md"
DEFAULT_PARAMS_OUT = WORKSPACE / "docs" / "synthetic_params.json"

SEED = 42
COURSE_KEY = ["code_module", "code_presentation"]
ENROL_KEY = [*COURSE_KEY, "id_student"]
RESULT_ORDER = ["Withdrawn", "Fail", "Pass", "Distinction"]
PERIODS = ["morning", "afternoon", "evening", "night"]

# Every tunable number lives here, so the data dictionary can quote it.
PARAMS: dict = {
    "first_activity": {
        "level": "T1",
        "jitter_days": [-1, 0, 1],  # uniform integer jitter, result floored at 0
    },
    "login": {
        "level": "T2",
        # extra sessions per active day: lambda = base + slope * log1p(clicks per active day)
        "extra_base": 0.2,
        "extra_slope": 0.15,
        "nb_dispersion": 2.0,  # NegBinomial k; smaller = more overdispersed
    },
    "login_time": {
        "level": "T3",
        "period_hours": {"morning": "05-12", "afternoon": "12-17", "evening": "17-22", "night": "22-05"},
        # Dirichlet concentration per age band, order = morning, afternoon, evening, night
        "dirichlet_alpha": {
            "0-35": [1.5, 2.0, 3.0, 2.5],
            "35-55": [2.5, 1.5, 3.5, 1.0],
            "55<=": [3.5, 3.0, 2.0, 0.5],
        },
    },
    "video": {
        "level": "T2",
        # mean completion = mu_min + mu_range * (within-course percentile rank of content clicks/week)
        "mu_min": 0.25,
        "mu_range": 0.60,
        "kappa": 10.0,  # Beta concentration: alpha = mu*kappa, beta = (1-mu)*kappa
    },
    "forum": {
        "level": "T2",
        # P(learner writes at all) = sigmoid(intercept + slope * log1p(forum active days))
        # Chosen so that Spearman with forum use is >= 0.4 (~0.52). Known limitation: ~27% of forum
        # visitors write, well above the ~10% of the 90-9-1 rule (reported as NOT MET).
        "post_logit_intercept": -4.5,
        "post_logit_slope": 1.1,
        "posts_per_forum_day": 0.08,
        "replies_per_forum_day": 0.15,
        "nb_dispersion": 1.0,
    },
    "timeliness": {
        "level": "T1",
        # OULAD dates are whole days; a real platform logs timestamps, so each submission's true
        # lag lies within +-0.5 day -> uniform(-0.5, 0.5) jitter, sd = sqrt(1/12); averaged over n.
        "per_submission_jitter_sd": float(np.sqrt(1 / 12)),
    },
    "device": {
        "level": "T3",
        "categories": ["desktop", "mobile", "tablet"],
        "probs": {
            "0-35": [0.55, 0.35, 0.10],
            "35-55": [0.65, 0.25, 0.10],
            "55<=": [0.60, 0.15, 0.25],
        },
    },
}

# Valid ranges, reused by validation now and by cleaning in Step 7.
VALID_RANGES = {
    "days_to_first_activity": (0, 600),
    "days_to_first_activity_since_open": (0, 300),
    "login_per_week": (0, 50),
    **{f"login_share_{p}": (0, 1) for p in PERIODS},
    "video_completion_rate": (0, 1),
    "forum_posts": (0, 500),
    "forum_replies": (0, 1000),
    "avg_days_early_late": (-250, 250),
    "pct_on_time": (0, 100),
    "pct_last_minute": (0, 100),
    "n_missed_assessments": (0, 20),
}

# Real OULAD values (rounded / renamed only). Not synthetic.
REAL_DERIVED_COLS = ["pct_on_time", "pct_last_minute", "n_missed_assessments"]

SYNTHETIC_COLS = [
    "days_to_first_activity",
    "days_to_first_activity_since_open",
    "login_per_week",
    *[f"login_share_{p}" for p in PERIODS],
    "dominant_login_period",
    "video_completion_rate",
    "forum_posts",
    "forum_replies",
    "avg_days_early_late",
    "device_type",
]

# Column order of the output file.
GENERATED_COLS = [*SYNTHETIC_COLS[:-1], *REAL_DERIVED_COLS, "device_type"]

# Columns kept from the base table next to the synthetic fields.
BASE_KEEP = [
    *ENROL_KEY, "gender", "region", "highest_education", "imd_band", "age_band",
    "num_of_prev_attempts", "studied_credits", "disability", "final_result",
    "date_registration", "date_unregistration", "module_presentation_length",
    "total_clicks", "active_days", "first_activity_date", "last_activity_date",
    "clicks_first_half", "clicks_second_half", "clicks_forum", "clicks_content", "clicks_quiz",
    "clicks_other", "n_submitted", "n_due", "avg_score",
]


# Helpers
def neg_binomial(rng: np.random.Generator, mean: np.ndarray, k: float) -> np.ndarray:
    """NegBinomial parameterised by mean and dispersion k (variance = mean + mean^2 / k)."""
    mean = np.asarray(mean, dtype=float)
    p = k / (k + mean)  # mean 0 -> p = 1 -> always 0
    return rng.negative_binomial(k, p)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def active_in_window(base: pd.DataFrame) -> np.ndarray:
    return base["active_days_in_window"].to_numpy() > 0


# Generators (called in a FIXED order: they share one random stream)
def gen_first_activity(base: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """T1: days to the first VLE click + 1-day jitter, counted from two starting points:
    registration (the brief's "enrollment") and the day access was possible (window_start).
    Both use the same jitter, so they stay consistent with each other.

    Learners whose only clicks fall AFTER unregistration have no activity in the window, so the
    fields are NaN for them, consistent with 0 logins and 0 video completion."""
    p = PARAMS["first_activity"]
    first = base["first_activity_date"].where(active_in_window(base))
    jitter = rng.choice(p["jitter_days"], size=len(base))
    return pd.DataFrame(
        {
            "days_to_first_activity": (first - base["date_registration"] + jitter).clip(lower=0),
            "days_to_first_activity_since_open": (first - base["window_start"] + jitter).clip(lower=0),
        },
        index=base.index,
    )


def gen_login(base: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray]:
    """T2: every active day has >= 1 login; busy days add NegBinomial extra sessions."""
    p = PARAMS["login"]
    days = base["active_days_in_window"].to_numpy()
    clicks_per_day = np.divide(base["clicks_in_window"].to_numpy(), days,
                               out=np.zeros(len(base)), where=days > 0)
    lam = p["extra_base"] + p["extra_slope"] * np.log1p(clicks_per_day)
    extra = neg_binomial(rng, days * lam, p["nb_dispersion"])
    n_logins = days + extra
    per_week = n_logins / base["window_weeks"].to_numpy()
    return pd.DataFrame({"login_per_week": per_week.round(2)}, index=base.index), n_logins


def gen_login_time(base: pd.DataFrame, n_logins: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    """T3: personal time-of-day preference ~ Dirichlet(alpha by age band),
    then the learner's logins are split across periods ~ Multinomial(n_logins, preference).
    A learner with 1 login therefore has a share of 1.0 in one period (as in real logs)."""
    alpha_map = PARAMS["login_time"]["dirichlet_alpha"]
    alpha = np.vstack(base["age_band"].map(lambda a: alpha_map[a]).to_numpy())
    # Dirichlet with a different alpha per row = normalised independent Gamma draws.
    g = rng.gamma(alpha)
    pref = g / g.sum(axis=1, keepdims=True)
    counts = rng.multinomial(n_logins.astype(np.int64), pref)
    out = pd.DataFrame(index=base.index)
    has = n_logins > 0
    for j, period in enumerate(PERIODS):
        share = np.divide(counts[:, j], n_logins, out=np.full(len(base), np.nan), where=has)
        out[f"login_share_{period}"] = share.round(4)
    # Ties between periods are broken by the underlying preference.
    dominant = np.argmax(counts + pref * 1e-6, axis=1)
    out["dominant_login_period"] = np.where(has, np.array(PERIODS)[dominant], "none")
    return out


def gen_video(base: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """T2: Beta completion whose mean rises with content-click intensity,
    ranked WITHIN each course so content-heavy modules are not favoured."""
    p = PARAMS["video"]
    act = active_in_window(base)
    rate = base["clicks_content_in_window"] / base["window_weeks"]
    rank = rate.where(act).groupby([base[c] for c in COURSE_KEY]).rank(pct=True).to_numpy()
    mu = p["mu_min"] + p["mu_range"] * np.nan_to_num(rank)
    draw = rng.beta(mu * p["kappa"], (1 - mu) * p["kappa"])
    completion = np.where(act, draw, 0.0)
    return pd.DataFrame({"video_completion_rate": completion.round(4)}, index=base.index)


def gen_forum(base: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """T2: most forum visitors only read (90-9-1 rule). Writers are drawn with a probability
    rising with forum active days; their counts are NegBinomial in forum days."""
    p = PARAMS["forum"]
    fd = base["active_days_forum_in_window"].to_numpy()
    p_write = sigmoid(p["post_logit_intercept"] + p["post_logit_slope"] * np.log1p(fd))
    writer = (rng.random(len(base)) < p_write) & (fd > 0)
    posts = neg_binomial(rng, p["posts_per_forum_day"] * fd, p["nb_dispersion"])
    replies = neg_binomial(rng, p["replies_per_forum_day"] * fd, p["nb_dispersion"])
    posts = np.where(writer, posts, 0)
    replies = np.where(writer, replies, 0)
    replies = np.where(writer & (posts + replies == 0), 1, replies)  # a writer wrote something
    return pd.DataFrame({"forum_posts": posts, "forum_replies": replies}, index=base.index)


def gen_timeliness(base: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """T1: avg_days_early_late = real submission timing (TMA/CMA, non-banked) + sub-day noise.
    The other three columns are REAL values, only rounded. All real submissions are used,
    including the few made after unregistration."""
    sd_one = PARAMS["timeliness"]["per_submission_jitter_sd"]
    n = base["n_submitted"].to_numpy()
    sd = np.divide(sd_one, np.sqrt(n), out=np.zeros(len(base)), where=n > 0)
    noise = rng.normal(0.0, 1.0, len(base)) * sd
    lag = base["avg_submit_lag"].to_numpy() + noise
    return pd.DataFrame(
        {
            "avg_days_early_late": np.round(lag, 2),
            "pct_on_time": base["pct_on_time"].round(1),
            "pct_last_minute": base["pct_last_minute"].round(1),
            "n_missed_assessments": base["n_missed"].astype(int),
        },
        index=base.index,
    )


def gen_device(base: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """T3: main device, probabilities by age band."""
    p = PARAMS["device"]
    probs = np.vstack(base["age_band"].map(lambda a: p["probs"][a]).to_numpy())
    u = rng.random(len(base))
    idx = (u[:, None] > probs.cumsum(axis=1)).sum(axis=1)
    return pd.DataFrame({"device_type": np.array(p["categories"])[idx]}, index=base.index)


def generate(base: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    first = gen_first_activity(base, rng)
    login, n_logins = gen_login(base, rng)
    login_time = gen_login_time(base, n_logins, rng)
    video = gen_video(base, rng)
    forum = gen_forum(base, rng)
    timeliness = gen_timeliness(base, rng)
    device = gen_device(base, rng)
    syn = pd.concat([first, login, login_time, video, forum, timeliness, device], axis=1)
    return pd.concat([base[BASE_KEEP], syn[GENERATED_COLS]], axis=1)


# Validation
def validate(df: pd.DataFrame, base: pd.DataFrame, seed: int) -> tuple[list, list, dict]:
    """Return (hard checks, realism criteria, extras for the report)."""
    res: list[tuple[str, str, bool]] = []
    crit: list[tuple[str, str, str, bool, str]] = []   # criterion, observed, target, met, comment
    act = active_in_window(base)

    # 1. valid ranges
    for col, (lo, hi) in VALID_RANGES.items():
        s = df[col].dropna()
        bad = int((~s.between(lo, hi)).sum())
        res.append((f"range {col} in [{lo}, {hi}]", f"min {s.min():.2f}, max {s.max():.2f}", bad == 0))

    # 2. logical constraints
    shares = df[[f"login_share_{p}" for p in PERIODS]]
    lpw_floor = base["active_days_in_window"] / base["window_weeks"]
    fd = base["active_days_forum_in_window"]
    logic = [
        ("no activity in window -> login 0, video 0, no shares",
         int(((~act) & ((df["login_per_week"] > 0) | (df["video_completion_rate"] > 0)
                        | shares.notna().any(axis=1))).sum())),
        ("login_per_week >= active days per week", int((df["login_per_week"] < lpw_floor.round(2) - 0.01).sum())),
        ("login shares sum to 1", int(((shares.sum(axis=1) - 1).abs() > 1e-3)[shares.notna().all(axis=1)].sum())),
        ("forum posts/replies only if forum visited", int(((fd == 0) & ((df["forum_posts"] + df["forum_replies"]) > 0)).sum())),
        ("both days_to_first_activity fields NaN <=> no activity in window",
         int((df["days_to_first_activity"].isna() != ~act).sum()
             + (df["days_to_first_activity_since_open"].isna() != ~act).sum())),
        ("days since open <= days since registration, equal if registered after opening",
         int((df["days_to_first_activity_since_open"] > df["days_to_first_activity"]).sum()
             + (df["days_to_first_activity_since_open"] != df["days_to_first_activity"])[
                 act & (base["date_registration"] >= base["course_vle_open"])].sum())),
        ("real-derived fields == real OULAD values (rounded)",
         int((df["pct_on_time"].sub(base["pct_on_time"]).abs() > 0.051).sum()
             + (df["pct_last_minute"].sub(base["pct_last_minute"]).abs() > 0.051).sum()
             + (df["n_missed_assessments"] != base["n_missed"]).sum())),
    ]
    for name, n_bad in logic:
        res.append((name, f"{n_bad} violations", n_bad == 0))

    # 3. reproducibility: same seed -> identical bytes
    h1 = hashlib.sha256(generate(base, seed).to_csv(index=False).encode()).hexdigest()
    h2 = hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
    res.append(("same seed -> identical output (sha256)", h2[:16], h1 == h2))

    # realism criteria: original checklist targets, not adjusted to the result
    df_ = df.assign(forum_total=df["forum_posts"] + df["forum_replies"])

    # 4. median of each field strictly ordered Withdrawn < Fail < Pass < Distinction
    #    (decreasing for the "days" fields, where lower = better)
    order_specs = [
        ("login_per_week", +1, "Withdrawn > Fail. The real anchor (active days/week) has the same reversal: "
                               "Withdrawn learners have a much shorter observation window."),
        ("video_completion_rate", +1, ""),
        ("forum_total", +1, "Medians are all 0 because most learners never write; the means do increase."),
        ("days_to_first_activity", -1, "Mostly measures how early the learner registered, not behaviour."),
        ("days_to_first_activity_since_open", -1, "Fail learners start later than Withdrawn learners."),
        ("avg_days_early_late", -1, "Almost the real value, so this says nothing about the simulation."),
    ]
    by_result = {}
    for col, sign, note in order_specs:
        med = df_.groupby("final_result")[col].median().reindex(RESULT_ORDER)
        by_result[f"{col} (median)"] = med.round(3)
        met = bool((np.diff(med.to_numpy()) * sign > 0).all())
        direction = "increasing" if sign > 0 else "decreasing"
        crit.append((f"{col}: median strictly {direction} W, F, P, D",
                     " / ".join(f"{v:.2f}" for v in med), "strict order", met, note))
    by_result["forum_total (mean)"] = df_.groupby("final_result")["forum_total"].mean().reindex(RESULT_ORDER).round(3)
    by_result["REAL active days/week (median)"] = (
        lpw_floor.groupby(base["final_result"]).median().reindex(RESULT_ORDER).round(3))
    by_result["REAL pct_on_time (median)"] = df.groupby("final_result")["pct_on_time"].median().reindex(RESULT_ORDER)

    # 5. Spearman with the real anchor in [0.4, 0.8]: related, but not a copy
    lo, hi = 0.4, 0.8
    spearman_specs = [
        ("login_per_week", lpw_floor, "T2",
         "Every active day is at least one login, so the field stays close to its anchor."),
        ("video_completion_rate", base["clicks_content_in_window"] / base["window_weeks"], "T2", ""),
        ("forum_total", fd, "T2", ""),
        ("days_to_first_activity", base["first_activity_date"] - base["date_registration"], "T1",
         "Real value + 1-day jitter."),
        ("days_to_first_activity_since_open", base["first_activity_date"] - base["window_start"], "T1",
         "Real value + 1-day jitter."),
        ("avg_days_early_late", base["avg_submit_lag"], "T1", "Real value + sub-day noise: effectively real."),
    ]
    corr_rows = []
    for col, anchor, level, note in spearman_specs:
        mask = act if level == "T2" else pd.Series(True, index=df.index)
        pair = pd.DataFrame({"x": df_[col], "y": anchor})[mask].dropna()
        rho = pair["x"].corr(pair["y"], method="spearman")
        corr_rows.append((col, level, round(rho, 3), f"[{lo}, {hi}]"))
        crit.append((f"Spearman {col} vs real anchor ({level})", f"{rho:.3f}", f"[{lo}, {hi}]",
                     bool(lo <= rho <= hi), note))

    # 6. 90-9-1: about 10% of forum visitors write
    visitors = fd > 0
    writer_share = 100 * (df_["forum_total"] > 0)[visitors].mean()
    crit.append(("forum writers among forum visitors", f"{writer_share:.1f}%", "about 10% (5-15%)",
                 bool(5 <= writer_share <= 15), "Forum writing is simulated too often compared with 90-9-1."))

    extras = {"by_result": pd.DataFrame(by_result), "corr_rows": corr_rows, "sha256": h2}
    return res, crit, extras


def write_report(df: pd.DataFrame, res: list, crit: list, extras: dict, seed: int, path: Path) -> None:
    def table(d: pd.DataFrame) -> str:
        head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * d.shape[1]
        body = "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False))
        return head + "\n" + body

    n_met = sum(c[3] for c in crit)
    num = [c for c in SYNTHETIC_COLS if pd.api.types.is_numeric_dtype(df[c])]
    desc = df[num].describe(percentiles=[0.5, 0.99]).T.round(3).reset_index()
    desc.columns = ["column", "count", "mean", "std", "min", "median", "p99", "max"]
    desc["missing_%"] = [round(100 * df[c].isna().mean(), 2) for c in num]

    cat = pd.concat(
        [df["dominant_login_period"].value_counts(normalize=True).round(3).rename("share").reset_index()
         .rename(columns={"dominant_login_period": "value"}).assign(column="dominant_login_period"),
         df["device_type"].value_counts(normalize=True).round(3).rename("share").reset_index()
         .rename(columns={"device_type": "value"}).assign(column="device_type")]
    )[["column", "value", "share"]]

    by_age = (df.groupby("age_band")[[f"login_share_{p}" for p in PERIODS]].mean().round(3).reset_index())

    lines = [
        "# Step 3 — synthetic data checks",
        "",
        f"Generated by `src/generate_synthetic.py` with seed {seed}. "
        f"Shape: {df.shape[0]:,} rows × {df.shape[1]} columns ({len(SYNTHETIC_COLS)} synthetic, "
        f"{len(REAL_DERIVED_COLS)} real-derived: {', '.join(REAL_DERIVED_COLS)}). "
        f"sha256: `{extras['sha256'][:16]}…`",
        "",
        f"## Hard checks ({sum(ok for _, _, ok in res)}/{len(res)} pass)",
        "",
        "Ranges, logical constraints and reproducibility. The script fails if any of them fails.",
        "",
        table(pd.DataFrame([(n, d, "PASS" if ok else "FAIL") for n, d, ok in res],
                           columns=["check", "detail", "result"])),
        "",
        f"## Realism criteria ({n_met}/{len(crit)} met)",
        "",
        "Targets come from the original checklist and were not adjusted to the results. "
        "NOT MET items are known limitations, not errors in the file.",
        "",
        table(pd.DataFrame([(n, o, t, "MET" if m else "NOT MET", c) for n, o, t, m, c in crit],
                           columns=["criterion", "observed", "target", "result", "comment"])),
        "",
        "## Synthetic numeric fields",
        "",
        table(desc),
        "",
        "## Categorical fields",
        "",
        table(cat),
        "",
        "## Mean login-time shares by age band (T3 assumption made visible)",
        "",
        table(by_age),
        "",
        "## By final_result",
        "",
        "`final_result` is not an input. The patterns are inherited from the real anchors: they show that "
        "the anchors survived the noise and are not independent proof of realism. Columns marked REAL are "
        "real OULAD values, shown for reference only.",
        "",
        table(extras["by_result"].reset_index().rename(columns={"index": "final_result"})),
        "",
        "## Spearman correlation with the real anchor",
        "",
        "Target: related to the proxy but not a copy of it (0.4–0.8). Only `video_completion_rate` and "
        "the forum fields meet it; `login_per_week` and the T1 fields stay close to the real value.",
        "",
        table(pd.DataFrame(extras["corr_rows"], columns=["field", "level", "spearman", "target"])),
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic behavioural fields (Step 3).")
    parser.add_argument("--base", type=Path, default=DEFAULT_IN)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--params-out", type=Path, default=DEFAULT_PARAMS_OUT)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    base = pd.read_csv(args.base)
    df = generate(base, args.seed)
    res, crit, extras = validate(df, base, args.seed)
    for name, detail, ok in res:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}  {detail}")
    for name, observed, target, met, _ in crit:
        print(f"  [{'MET' if met else 'NOT MET'}] {name}  {observed} (target {target})")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    write_report(df, res, crit, extras, args.seed, args.report)
    args.params_out.write_text(json.dumps({"seed": args.seed, "params": PARAMS, "valid_ranges": VALID_RANGES},
                                          indent=2), encoding="utf-8")
    print(f"Saved {args.out} ({df.shape[0]:,} x {df.shape[1]}), {args.report}, {args.params_out}")
    if not all(ok for _, _, ok in res):
        raise SystemExit("Some hard checks failed.")


if __name__ == "__main__":
    main()
