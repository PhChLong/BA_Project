"""Learner segmentation dashboard (Modules 6, 7).

Run from the repository root:  streamlit run app/dashboard.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from pydantic import ValidationError

ROOT: Path = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  #?: streamlit only adds the app/ folder, so the package `app` is not found

from app.schemas import LearnerActivity  # noqa: E402
from app.service import FADE_RECENCY, FADE_TREND, KEYS, SegmentService, load_learners, row_to_activity  # noqa: E402

REPORTS: Path = ROOT / "monitoring" / "reports"

# ───────────── Colors and labels ─────────────
PERSONA_COLORS: list[str] = ["#257de0", "#f47230", "#00b894", "#f2a600"]  #?: colors belong to the cluster_id and never change with rank
OUTCOME_COLORS: dict[str, str] = {  #?: blue = passed, red = did not pass; darker = more extreme result
    "Distinction": "#1757ac",
    "Pass": "#84b9f3",
    "Fail": "#f4a3a3",
    "Withdrawn": "#c22f31",
}
INK: str = "#191919"
GRID: str = "#e4e4e4"
RISK_LABELS: dict[str, str] = {
    "critical": "🔴 Critical",
    "high": "🟠 High",
    "moderate": "🟡 Moderate",
    "low": "🟢 Low",
}
STATUS_LABELS: dict[str, str] = {
    "ok": "🟢 Stable",
    "investigate": "🟡 Review",
    "recluster": "🔴 Retrain",
    "insufficient_data": "⚪ Not enough data",
}
RULE_LABELS: dict[str, str] = {
    "drift_share": "Share of drifted features",
    "segment_change_points": "Largest segment change (points)",
    "segment_change_warning": "Largest segment change, early warning (points)",
    "silhouette_drop": "Drop in silhouette",
    "max_psi": "Largest PSI",
    "max_centroid_shift": "Largest cluster center shift",
}
FEATURE_LABELS: dict[str, str] = {
    "log_active_days": "Active days",
    "log_clicks_per_day": "Clicks per active day",
    "recency_frac": "Silence before course end",
    "first_activity_delay": "First-activity delay",
    "activity_trend": "Second-half activity",
    "video_completion_rate": "Video completion",
    "log_forum_activity": "Forum activity",
    "n_missed_assessments": "Missed assessments",
    "pct_on_time": "On-time submission",
}


#@ Load the model once for all sessions
@st.cache_resource
def get_service() -> SegmentService:
    return SegmentService()


#@ Learner table with segments; the index stays the same as in clean.csv
@st.cache_data
def get_learners() -> pd.DataFrame:
    learners: pd.DataFrame = load_learners()
    return learners.join(get_service().assign(learners))


#@ Mean percentile (0-100) of each feature per cluster, for the radar chart
@st.cache_data
def get_profile() -> pd.DataFrame:
    learners: pd.DataFrame = get_learners()
    features: pd.DataFrame = get_service().pipeline.named_steps["features"].transform(learners)
    #?: percentiles put features with different units on one scale and are not pulled by outliers
    return features.rank(pct=True).mul(100).groupby(learners["cluster_id"]).mean()


#@ Display name of a persona, always with its cluster number
def persona_label(cluster_id: int) -> str:
    return f"C{cluster_id} · {get_service().personas[cluster_id]['persona_name']}"


#@ Apply the common layout to every chart
def style(figure: go.Figure, height: int) -> go.Figure:
    figure.update_layout(
        height=height,
        margin=dict(l=8, r=24, t=56, b=8),
        font=dict(color=INK),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        bargap=0.35,
        #?: anchored to the container, so a legend that wraps on narrow screens never covers the plot
        legend=dict(orientation="h", yref="container", y=1, yanchor="top", x=0, title=None),
    )
    figure.update_xaxes(gridcolor=GRID, zeroline=False)
    figure.update_yaxes(showgrid=False)
    return figure


#@ Horizontal bars: enrolments per persona
def size_chart(personas: dict[int, dict[str, Any]]) -> go.Figure:
    ids: list[int] = sorted(personas)
    figure: go.Figure = go.Figure(
        go.Bar(
            x=[personas[i]["size"] for i in ids],
            y=[persona_label(i) for i in ids],
            orientation="h",
            marker=dict(color=[PERSONA_COLORS[i] for i in ids], cornerradius=4),
            text=[f"{personas[i]['size']:,} ({personas[i]['size_pct']:.1f}%)" for i in ids],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>%{x:,} enrolments<extra></extra>",
        )
    )
    figure.update_yaxes(autorange="reversed")
    figure.update_xaxes(range=[0, max(p["size"] for p in personas.values()) * 1.25], showticklabels=False, showgrid=False)
    return style(figure, 260)


#@ 100% stacked bars: final results within each persona
def outcome_chart(personas: dict[int, dict[str, Any]]) -> go.Figure:
    ids: list[int] = sorted(personas)
    figure: go.Figure = go.Figure()
    for outcome, color in OUTCOME_COLORS.items():
        values: list[float] = [personas[i]["outcome_pct"][outcome] for i in ids]
        figure.add_bar(
            x=values,
            y=[persona_label(i) for i in ids],
            name=outcome,
            orientation="h",
            marker=dict(color=color, line=dict(color="#ffffff", width=2)),
            text=[f"{value:.0f}%" if value >= 6 else "" for value in values],
            textposition="inside",
            insidetextanchor="middle",
            hovertemplate="%{y}<br>" + outcome + ": %{x:.1f}%<extra></extra>",
        )
    figure.update_layout(barmode="stack", legend_traceorder="normal")
    figure.update_yaxes(autorange="reversed")
    figure.update_xaxes(range=[0, 100], ticksuffix="%")
    return style(figure, 300)


#@ One radar per persona, so the 4 shapes do not overlap
def radar_chart(profile: pd.DataFrame) -> go.Figure:
    ids: list[int] = list(profile.index)
    axes: list[str] = [FEATURE_LABELS[name] for name in profile.columns]
    figure: go.Figure = make_subplots(
        rows=2, cols=2, specs=[[{"type": "polar"}] * 2] * 2, subplot_titles=[persona_label(i) for i in ids], vertical_spacing=0.16, horizontal_spacing=0.24
    )
    for position, cluster_id in enumerate(ids):
        values: list[float] = profile.loc[cluster_id].tolist()
        figure.add_trace(
            go.Scatterpolar(
                r=values + values[:1],  #?: repeat the first point to close the line
                theta=axes + axes[:1],
                fill="toself",
                line=dict(color=PERSONA_COLORS[cluster_id], width=2),
                showlegend=False,
                hovertemplate="%{theta}: percentile %{r:.0f}<extra></extra>",
            ),
            row=position // 2 + 1,
            col=position % 2 + 1,
        )
    figure.update_polars(
        radialaxis=dict(range=[0, 100], tickvals=[25, 50, 75], tickfont=dict(size=9), gridcolor=GRID),
        angularaxis=dict(tickfont=dict(size=10), gridcolor=GRID),
        bgcolor="#ffffff",
    )
    figure.update_annotations(yshift=22, font=dict(size=14))
    style(figure, 820)
    figure.update_layout(margin=dict(l=110, r=100, t=70, b=40))
    return figure


#@ Show an assignment: persona, risk, alert, recommendations
def show_prediction(result: dict[str, Any]) -> None:
    persona: dict[str, Any] = get_service().personas[result["cluster_id"]]
    st.subheader(persona_label(result["cluster_id"]))
    left, middle, right = st.columns(3)
    left.metric("Risk level of the group", RISK_LABELS[result["risk_level"]])
    middle.metric("Failed or withdrawn in the group", f"{persona['fail_withdraw_rate_pct']:.1f}%")
    right.metric(
        "Segment margin",
        f"{result['segment_margin']:.2f}",
        help="0 = on the border between 2 clusters, near 1 = close to the cluster center.",
    )
    if result["fade_alert"]:
        st.warning(
            f"This learner shows signs of stopping: silent for more than {FADE_RECENCY:.0%} of the course, "
            f"or at most {FADE_TREND:.0%} of the clicks in the second half. Contact them soon."
        )
    show_recommendations(result["recommendations"])


#@ Three kinds of recommendation: content, pacing, support
def show_recommendations(recommendations: dict[str, str]) -> None:
    for title, key in (("Content", "content"), ("Pacing", "pacing"), ("Support", "support")):
        st.markdown(f"**{title}:** {recommendations[key]}")


#@ Page 1: overview of the personas
def overview_page() -> None:
    st.title("Learner segments overview")
    personas: dict[int, dict[str, Any]] = get_service().personas
    learners: pd.DataFrame = get_learners()
    at_risk: float = learners["final_result"].isin(["Fail", "Withdrawn"]).mean() * 100
    first, second, third, fourth = st.columns(4)
    first.metric("Enrolments", f"{len(learners):,}", help="1 row = 1 learner in 1 course presentation")
    second.metric("Learners", f"{learners['id_student'].nunique():,}")
    third.metric("Failed or withdrawn", f"{at_risk:.1f}%")
    fourth.metric("Fade alerts (C1)", f"{int(learners['fade_alert'].sum()):,}")

    st.subheader("Size of each persona")
    st.plotly_chart(size_chart(personas), width="stretch")
    st.subheader("Final results by persona")
    st.caption("Final results were not used to train the model, only to check what each group means.")
    st.plotly_chart(outcome_chart(personas), width="stretch")
    st.subheader("Typical behavior")
    st.caption("Mean percentile of the group among all enrolments. 50 = middle. For “Silence before course end”, “First-activity delay” and “Missed assessments”, higher is worse.")
    st.plotly_chart(radar_chart(get_profile()), width="stretch")
    with st.expander("Show the data table"):
        st.dataframe(get_profile().round(1).rename(index=persona_label, columns=FEATURE_LABELS).T)

    st.subheader("Traits and recommendations")
    for cluster_id in sorted(personas):
        persona: dict[str, Any] = personas[cluster_id]
        with st.expander(f"{persona_label(cluster_id)} — risk: {RISK_LABELS[persona['risk_level']]}"):
            st.write(persona["summary"])
            for trait in persona["distinguishing_traits"]:
                st.markdown(f"- {trait}")
            show_recommendations(persona["recommendations"])


#@ Page 2: look up an id_student or enter new activity
def lookup_page() -> None:
    st.title("Segment lookup")
    st.info(
        "The model was trained on activity from whole courses. For learners in the middle of a course, results are only indicative."
    )
    by_id, by_form = st.tabs(["By id_student", "Enter new activity"])
    with by_id:
        lookup_by_id()
    with by_form:
        lookup_by_form()


#@ Find an existing learner; offer a choice if they took several courses
def lookup_by_id() -> None:
    learners: pd.DataFrame = get_learners()
    id_student: int = int(st.number_input("id_student", min_value=1, value=11391, step=1))
    rows: pd.DataFrame = learners[learners["id_student"] == id_student]
    if rows.empty:
        st.error(f"id_student {id_student} not found.")
        return
    index: int = st.selectbox(
        "Course",
        rows.index,
        format_func=lambda i: f"{rows.at[i, 'code_module']} · {rows.at[i, 'code_presentation']} · {rows.at[i, 'final_result']}",
    )
    activity: dict[str, Any] = row_to_activity(rows.loc[index])
    show_prediction(get_service().predict_one(activity))
    with st.expander("Activity of this learner"):
        st.dataframe(pd.DataFrame([activity]).astype(object).fillna("–").astype(str).T.rename(columns={0: "value"}))


#@ Manual form, with the same validation rules as the API
def lookup_by_form() -> None:
    with st.form("activity"):
        left, right = st.columns(2)
        active_days: int = left.number_input("Active days", 0, 400, 40)
        total_clicks: int = left.number_input("Total clicks", 0, 100_000, 900)
        clicks_second_half: int = left.number_input("Clicks in the second half", 0, 100_000, 220)
        length: int = left.number_input("Course length (days)", 1, 400, 268)
        last_day: int = left.number_input("Day of last activity (from course start)", -60, 400, 250)
        first_delay: int = left.number_input("Days to first activity (from site opening)", 0, 600, 4)
        video: float = right.slider("Video completion rate", 0.0, 1.0, 0.45)
        posts: int = right.number_input("Forum posts", 0, 500, 0)
        replies: int = right.number_input("Forum replies", 0, 500, 0)
        missed: int = right.number_input("Missed assessments", 0, 50, 0)
        has_submission: bool = right.checkbox("Submitted at least one assessment", value=True)
        on_time: float = right.slider("% submitted on time", 0.0, 100.0, 80.0)
        submitted: bool = st.form_submit_button("Show segment", type="primary")
    if not submitted:
        return
    try:
        activity: LearnerActivity = LearnerActivity(
            active_days=active_days,
            total_clicks=total_clicks,
            #?: both dates are meaningless without any active day
            last_activity_date=last_day if active_days > 0 else None,
            module_presentation_length=length,
            days_to_first_activity_since_open=first_delay if active_days > 0 else None,
            clicks_second_half=clicks_second_half,
            video_completion_rate=video,
            forum_posts=posts,
            forum_replies=replies,
            n_missed_assessments=missed,
            pct_on_time=on_time if has_submission else None,
        )
    except ValidationError as error:
        for issue in error.errors():
            st.error(issue["msg"].removeprefix("Value error, "))
        return
    show_prediction(get_service().predict_one(activity.model_dump()))


#@ Horizontal bars: PSI per feature, with the threshold line
def psi_chart(features: pd.DataFrame, threshold: float) -> go.Figure:
    ordered: pd.DataFrame = features.sort_values("psi")
    figure: go.Figure = go.Figure(
        go.Bar(
            x=ordered["psi"],
            y=[FEATURE_LABELS[name] for name in ordered["feature"]],
            orientation="h",
            marker=dict(color=["#c22f31" if drifted else "#84b9f3" for drifted in ordered["drifted"]], cornerradius=4),
            text=[f"{value:.3f}" + (" ⚠ drift" if drifted else "") for value, drifted in zip(ordered["psi"], ordered["drifted"])],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>PSI %{x:.3f}<extra></extra>",
        )
    )
    figure.add_vline(x=threshold, line=dict(color="#666666", width=1, dash="dash"), annotation_text=f"threshold {threshold}")
    figure.update_xaxes(range=[0, max(ordered["psi"].max() * 1.25, threshold * 1.4)], title="PSI")
    return style(figure, 380)


#@ Lines: share of each segment by cohort
def share_chart(shares: list[dict[str, Any]]) -> go.Figure:
    cohorts: list[str] = [row["cohort"] for row in shares]
    figure: go.Figure = go.Figure()
    for cluster_id, color in enumerate(PERSONA_COLORS):
        values: list[float] = [row["shares"][cluster_id] for row in shares]
        figure.add_scatter(
            x=cohorts,
            y=values,
            name=persona_label(cluster_id),
            mode="lines+markers",
            line=dict(color=color, width=2),
            marker=dict(size=8),
            hovertemplate="%{y:.1f}%",
        )
    figure.update_layout(hovermode="x unified")
    style(figure, 380)
    figure.update_yaxes(showgrid=True, gridcolor=GRID, ticksuffix="%", rangemode="tozero")
    figure.update_xaxes(showgrid=False, type="category")
    return figure


#@ Page 3: monitoring results written by run_monitoring.py
def monitoring_page() -> None:
    st.title("Monitoring")
    reports: dict[str, dict[str, Any]] = {}
    for name in ("cohort_2014J", "synthetic_drift", "control", "api_log"):
        path: Path = REPORTS / f"{name}.json"
        if path.exists():
            reports[name] = json.loads(path.read_text(encoding="utf-8"))
    if not reports:
        st.error("No report yet. Run `python -m monitoring.run_monitoring` first.")
        return
    name: str = st.selectbox("Batch", list(reports), format_func=lambda key: reports[key]["title"])
    report: dict[str, Any] = reports[name]
    first, second, third = st.columns(3)
    first.metric("Conclusion", STATUS_LABELS[report["status"]])
    second.metric("Enrolments in the batch", f"{report['n_current']:,}")
    if report["status"] == "insufficient_data":
        st.info("The batch is too small for a conclusion.")
        return
    third.metric("Silhouette (reference → batch)", f"{report['silhouette_reference']} → {report['silhouette_current']}")

    st.subheader("Re-clustering rules")
    triggers: pd.DataFrame = pd.DataFrame(report["triggers"])
    st.dataframe(
        pd.DataFrame(
            {
                "Rule": triggers["rule"].map(RULE_LABELS),
                "Value": triggers["value"],
                "Threshold": triggers["threshold"],
                "Action if exceeded": triggers["action"].map(STATUS_LABELS),
                "Status": triggers["fired"].map({True: "⚠ Exceeded", False: "OK"}),
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.subheader("Data drift by feature")
    threshold: float = float(triggers.set_index("rule").at["max_psi", "threshold"])
    st.plotly_chart(psi_chart(pd.DataFrame(report["features"]), threshold), width="stretch")
    st.subheader("Segment sizes and cluster centers")
    clusters: pd.DataFrame = pd.DataFrame(report["clusters"])
    st.dataframe(
        pd.DataFrame(
            {
                "Persona": clusters["cluster_id"].map(persona_label),
                "Reference (%)": clusters["reference_pct"],
                "Batch (%)": clusters["current_pct"],
                "Change (points)": clusters["change_points"],
                "Center shift": clusters["centroid_shift"],
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.subheader("Segment shares by cohort")
    st.plotly_chart(share_chart(json.loads((REPORTS / "cohort_shares.json").read_text(encoding="utf-8"))), width="stretch")


#@ Declare the pages and run the selected one
def main() -> None:
    st.set_page_config(page_title="Learner Segmentation", page_icon="🎓", layout="wide")
    st.navigation(
        [
            st.Page(overview_page, title="Overview", icon="📊", default=True),
            st.Page(lookup_page, title="Lookup", icon="🔎"),
            st.Page(monitoring_page, title="Monitoring", icon="📈"),
        ]
    ).run()


if __name__ == "__main__":  #?: `streamlit run` also runs the file as __main__
    main()
