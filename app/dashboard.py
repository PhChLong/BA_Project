"""Dashboard phân khúc learner (Module 6, 7).

Chạy từ thư mục gốc repo:  streamlit run app/dashboard.py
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
    sys.path.insert(0, str(ROOT))  #?: streamlit chỉ thêm thư mục app/, chưa thấy package `app`

from app.schemas import LearnerActivity  # noqa: E402
from app.service import FADE_RECENCY, FADE_TREND, KEYS, SegmentService, load_learners, row_to_activity  # noqa: E402

REPORTS: Path = ROOT / "monitoring" / "reports"

# ───────────── Màu và nhãn ─────────────
PERSONA_COLORS: list[str] = ["#257de0", "#f47230", "#00b894", "#f2a600"]  #?: màu gắn với cluster_id, không đổi theo thứ hạng
OUTCOME_COLORS: dict[str, str] = {  #?: xanh = qua môn, đỏ = không qua; đậm hơn = kết quả cực hơn
    "Distinction": "#1757ac",
    "Pass": "#84b9f3",
    "Fail": "#f4a3a3",
    "Withdrawn": "#c22f31",
}
INK: str = "#191919"
GRID: str = "#e4e4e4"
RISK_LABELS: dict[str, str] = {
    "critical": "🔴 Rất cao",
    "high": "🟠 Cao",
    "moderate": "🟡 Trung bình",
    "low": "🟢 Thấp",
}
STATUS_LABELS: dict[str, str] = {
    "ok": "🟢 Ổn định",
    "investigate": "🟡 Cần xem lại",
    "recluster": "🔴 Cần train lại",
    "insufficient_data": "⚪ Chưa đủ dữ liệu",
}
RULE_LABELS: dict[str, str] = {
    "drift_share": "Tỷ lệ feature bị drift",
    "segment_change_points": "Cụm đổi kích thước nhiều nhất (điểm %)",
    "segment_change_warning": "Cụm đổi kích thước: mức cảnh báo sớm (điểm %)",
    "silhouette_drop": "Silhouette giảm",
    "max_psi": "PSI lớn nhất",
    "max_centroid_shift": "Tâm cụm dịch nhiều nhất",
}
FEATURE_LABELS: dict[str, str] = {
    "log_active_days": "Số ngày active",
    "log_clicks_per_day": "Click mỗi ngày active",
    "recency_frac": "Im lặng cuối khóa",
    "first_activity_delay": "Bắt đầu muộn",
    "activity_trend": "Hoạt động nửa sau",
    "video_completion_rate": "Xem hết video",
    "log_forum_activity": "Tham gia forum",
    "n_missed_assessments": "Bài bỏ lỡ",
    "pct_on_time": "Nộp đúng hạn",
}


#@ Load model một lần cho mọi phiên
@st.cache_resource
def get_service() -> SegmentService:
    return SegmentService()


#@ Bảng learner kèm segment; index giữ nguyên theo clean.csv
@st.cache_data
def get_learners() -> pd.DataFrame:
    learners: pd.DataFrame = load_learners()
    return learners.join(get_service().assign(learners))


#@ Percentile trung bình (0-100) của từng feature theo cụm, dùng cho radar
@st.cache_data
def get_profile() -> pd.DataFrame:
    learners: pd.DataFrame = get_learners()
    features: pd.DataFrame = get_service().pipeline.named_steps["features"].transform(learners)
    #?: percentile đưa các feature khác đơn vị về cùng thang và không bị outlier kéo
    return features.rank(pct=True).mul(100).groupby(learners["cluster_id"]).mean()


#@ Tên hiển thị của persona, luôn kèm số cụm
def persona_label(cluster_id: int) -> str:
    return f"C{cluster_id} · {get_service().personas[cluster_id]['persona_name']}"


#@ Áp layout chung cho mọi biểu đồ
def style(figure: go.Figure, height: int) -> go.Figure:
    figure.update_layout(
        height=height,
        margin=dict(l=8, r=24, t=40, b=8),
        font=dict(color=INK),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        bargap=0.35,
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title=None),
    )
    figure.update_xaxes(gridcolor=GRID, zeroline=False)
    figure.update_yaxes(showgrid=False)
    return figure


#@ Thanh ngang: số learner mỗi persona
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
            hovertemplate="%{y}<br>%{x:,} learner<extra></extra>",
        )
    )
    figure.update_yaxes(autorange="reversed")
    figure.update_xaxes(range=[0, max(p["size"] for p in personas.values()) * 1.25], showticklabels=False, showgrid=False)
    return style(figure, 260)


#@ Thanh xếp chồng 100%: kết quả học tập trong từng persona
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


#@ Radar tách riêng từng persona, để 4 hình không đè lên nhau
def radar_chart(profile: pd.DataFrame) -> go.Figure:
    ids: list[int] = list(profile.index)
    axes: list[str] = [FEATURE_LABELS[name] for name in profile.columns]
    figure: go.Figure = make_subplots(
        rows=2, cols=2, specs=[[{"type": "polar"}] * 2] * 2, subplot_titles=[persona_label(i) for i in ids], vertical_spacing=0.16
    )
    for position, cluster_id in enumerate(ids):
        values: list[float] = profile.loc[cluster_id].tolist()
        figure.add_trace(
            go.Scatterpolar(
                r=values + values[:1],  #?: lặp lại điểm đầu để khép kín đường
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
    figure.update_layout(margin=dict(l=80, r=80, t=70, b=40))
    return figure


#@ Hiện kết quả gán segment: persona, rủi ro, cảnh báo, khuyến nghị
def show_prediction(result: dict[str, Any]) -> None:
    persona: dict[str, Any] = get_service().personas[result["cluster_id"]]
    st.subheader(persona_label(result["cluster_id"]))
    st.caption(persona["persona_name_vi"])
    left, middle, right = st.columns(3)
    left.metric("Mức rủi ro của nhóm", RISK_LABELS[result["risk_level"]])
    middle.metric("Fail + Withdrawn trong nhóm", f"{persona['fail_withdraw_rate_pct']:.1f}%")
    right.metric(
        "Độ rõ của segment",
        f"{result['segment_margin']:.2f}",
        help="0 = nằm ngay ranh giới giữa 2 cụm, gần 1 = nằm sát tâm cụm.",
    )
    if result["fade_alert"]:
        st.warning(
            f"Learner này có dấu hiệu ngừng hoạt động: im lặng hơn {FADE_RECENCY:.0%} thời lượng khóa, "
            f"hoặc không quá {FADE_TREND:.0%} số click nằm ở nửa sau. Nên liên hệ sớm."
        )
    show_recommendations(result["recommendations"])


#@ Ba nhóm khuyến nghị: nội dung, nhịp độ, hỗ trợ
def show_recommendations(recommendations: dict[str, str]) -> None:
    for title, key in (("Nội dung", "content"), ("Nhịp độ", "pacing"), ("Hỗ trợ", "support")):
        st.markdown(f"**{title}:** {recommendations[key]}")


#@ Trang 1: tổng quan các persona
def overview_page() -> None:
    st.title("Tổng quan phân khúc learner")
    personas: dict[int, dict[str, Any]] = get_service().personas
    learners: pd.DataFrame = get_learners()
    at_risk: float = learners["final_result"].isin(["Fail", "Withdrawn"]).mean() * 100
    first, second, third, fourth = st.columns(4)
    first.metric("Lượt học", f"{len(learners):,}", help="1 dòng = 1 learner trong 1 course presentation")
    second.metric("Learner", f"{learners['id_student'].nunique():,}")
    third.metric("Fail + Withdrawn", f"{at_risk:.1f}%")
    fourth.metric("Cảnh báo ngừng hoạt động (C1)", f"{int(learners['fade_alert'].sum()):,}")

    st.subheader("Kích thước từng persona")
    st.plotly_chart(size_chart(personas), width="stretch")
    st.subheader("Kết quả học tập theo persona")
    st.caption("Kết quả không được dùng để train model, chỉ dùng để kiểm tra ý nghĩa của từng nhóm.")
    st.plotly_chart(outcome_chart(personas), width="stretch")
    st.subheader("Hành vi đặc trưng")
    st.caption("Percentile trung bình của nhóm so với toàn bộ learner. 50 = mức giữa. Trục “Im lặng”, “Bắt đầu muộn”, “Bài bỏ lỡ” càng cao càng xấu.")
    st.plotly_chart(radar_chart(get_profile()), width="stretch")
    with st.expander("Xem bảng số liệu"):
        st.dataframe(get_profile().round(1).rename(index=persona_label, columns=FEATURE_LABELS).T)

    st.subheader("Đặc điểm và khuyến nghị")
    for cluster_id in sorted(personas):
        persona: dict[str, Any] = personas[cluster_id]
        with st.expander(f"{persona_label(cluster_id)} — rủi ro {RISK_LABELS[persona['risk_level']]}"):
            st.write(persona["summary"])
            for trait in persona["distinguishing_traits"]:
                st.markdown(f"- {trait}")
            show_recommendations(persona["recommendations"])


#@ Trang 2: tra cứu theo id_student hoặc nhập hoạt động mới
def lookup_page() -> None:
    st.title("Tra cứu segment")
    st.info(
        "Model được train trên hoạt động của cả khóa. Với learner đang học dở, kết quả chỉ mang tính tham khảo."
    )
    by_id, by_form = st.tabs(["Theo id_student", "Nhập hoạt động mới"])
    with by_id:
        lookup_by_id()
    with by_form:
        lookup_by_form()


#@ Tìm learner có sẵn; nếu học nhiều khóa thì cho chọn khóa
def lookup_by_id() -> None:
    learners: pd.DataFrame = get_learners()
    id_student: int = int(st.number_input("id_student", min_value=1, value=11391, step=1))
    rows: pd.DataFrame = learners[learners["id_student"] == id_student]
    if rows.empty:
        st.error(f"Không tìm thấy id_student {id_student}.")
        return
    index: int = st.selectbox(
        "Khóa học",
        rows.index,
        format_func=lambda i: f"{rows.at[i, 'code_module']} · {rows.at[i, 'code_presentation']} · {rows.at[i, 'final_result']}",
    )
    activity: dict[str, Any] = row_to_activity(rows.loc[index])
    show_prediction(get_service().predict_one(activity))
    with st.expander("Hoạt động của learner"):
        st.dataframe(pd.DataFrame([activity]).astype(object).fillna("–").astype(str).T.rename(columns={0: "giá trị"}))


#@ Form nhập tay, dùng chung luật validate với API
def lookup_by_form() -> None:
    with st.form("activity"):
        left, right = st.columns(2)
        active_days: int = left.number_input("Số ngày active", 0, 400, 40)
        total_clicks: int = left.number_input("Tổng số click", 0, 100_000, 900)
        clicks_second_half: int = left.number_input("Click ở nửa sau khóa", 0, 100_000, 220)
        length: int = left.number_input("Độ dài khóa (ngày)", 1, 400, 268)
        last_day: int = left.number_input("Ngày hoạt động cuối (tính từ khai giảng)", -60, 400, 250)
        first_delay: int = left.number_input("Số ngày đến hoạt động đầu tiên (từ khi mở lớp)", 0, 600, 4)
        video: float = right.slider("Tỷ lệ xem hết video", 0.0, 1.0, 0.45)
        posts: int = right.number_input("Bài đăng forum", 0, 500, 0)
        replies: int = right.number_input("Trả lời forum", 0, 500, 0)
        missed: int = right.number_input("Số bài bỏ lỡ", 0, 50, 0)
        has_submission: bool = right.checkbox("Đã nộp ít nhất 1 bài", value=True)
        on_time: float = right.slider("% bài nộp đúng hạn", 0.0, 100.0, 80.0)
        submitted: bool = st.form_submit_button("Xem segment", type="primary")
    if not submitted:
        return
    try:
        activity: LearnerActivity = LearnerActivity(
            active_days=active_days,
            total_clicks=total_clicks,
            #?: chưa active ngày nào thì hai mốc ngày không có nghĩa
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


#@ Thanh ngang PSI từng feature kèm vạch ngưỡng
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
    figure.add_vline(x=threshold, line=dict(color="#666666", width=1, dash="dash"), annotation_text=f"ngưỡng {threshold}")
    figure.update_xaxes(range=[0, max(ordered["psi"].max() * 1.25, threshold * 1.4)], title="PSI")
    return style(figure, 380)


#@ Đường: tỷ lệ từng segment qua các đợt học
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


#@ Trang 3: kết quả monitoring do run_monitoring.py tạo ra
def monitoring_page() -> None:
    st.title("Monitoring")
    reports: dict[str, dict[str, Any]] = {}
    for name in ("cohort_2014J", "synthetic_drift", "control", "api_log"):
        path: Path = REPORTS / f"{name}.json"
        if path.exists():
            reports[name] = json.loads(path.read_text(encoding="utf-8"))
    if not reports:
        st.error("Chưa có báo cáo. Chạy `python -m monitoring.run_monitoring` trước.")
        return
    name: str = st.selectbox("Batch cần xem", list(reports), format_func=lambda key: reports[key]["title"])
    report: dict[str, Any] = reports[name]
    first, second, third = st.columns(3)
    first.metric("Kết luận", STATUS_LABELS[report["status"]])
    second.metric("Learner trong batch", f"{report['n_current']:,}")
    if report["status"] == "insufficient_data":
        st.info("Batch quá nhỏ để kết luận.")
        return
    third.metric("Silhouette (reference → batch)", f"{report['silhouette_reference']} → {report['silhouette_current']}")

    st.subheader("Luật re-clustering")
    triggers: pd.DataFrame = pd.DataFrame(report["triggers"])
    st.dataframe(
        pd.DataFrame(
            {
                "Luật": triggers["rule"].map(RULE_LABELS),
                "Giá trị": triggers["value"],
                "Ngưỡng": triggers["threshold"],
                "Khi vượt": triggers["action"].map(STATUS_LABELS),
                "Trạng thái": triggers["fired"].map({True: "⚠ Vượt ngưỡng", False: "Đạt"}),
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.subheader("Data drift theo feature")
    threshold: float = float(triggers.set_index("rule").at["max_psi", "threshold"])
    st.plotly_chart(psi_chart(pd.DataFrame(report["features"]), threshold), width="stretch")
    st.subheader("Kích thước và tâm cụm")
    clusters: pd.DataFrame = pd.DataFrame(report["clusters"])
    st.dataframe(
        pd.DataFrame(
            {
                "Persona": clusters["cluster_id"].map(persona_label),
                "Reference (%)": clusters["reference_pct"],
                "Batch (%)": clusters["current_pct"],
                "Thay đổi (điểm %)": clusters["change_points"],
                "Dịch tâm cụm": clusters["centroid_shift"],
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.subheader("Tỷ lệ segment qua các đợt học")
    st.plotly_chart(share_chart(json.loads((REPORTS / "cohort_shares.json").read_text(encoding="utf-8"))), width="stretch")


#@ Khai báo các trang và chạy trang đang chọn
def main() -> None:
    st.set_page_config(page_title="Learner Segmentation", page_icon="🎓", layout="wide")
    st.navigation(
        [
            st.Page(overview_page, title="Tổng quan", icon="📊", default=True),
            st.Page(lookup_page, title="Tra cứu", icon="🔎"),
            st.Page(monitoring_page, title="Monitoring", icon="📈"),
        ]
    ).run()


if __name__ == "__main__":  #?: `streamlit run` cũng chạy file dưới tên __main__
    main()
