"""Dashboard điều tra giao dịch và trình diễn hệ thống phát hiện gian lận."""

import csv
from datetime import datetime, timezone
from html import escape
from io import StringIO
import json
import os
from pathlib import Path
import re
import smtplib
import sys
from time import monotonic
from typing import Any

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pandas as pd
import joblib
import plotly.graph_objects as go
import redis
import requests
import streamlit as st
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from app.alert_email import send_alert_email

from app.monitoring import MIN_FRAUD, MIN_SCORED, PSI_REVIEW, observation_windows, recall_has_dropped, score_psi
from app.review_store import DECISIONS, LATEST_REVIEW, ReviewConflict, initialize_reviews, record_review
from scripts.ecommerce_checkout import (
    CHECKOUT_CATEGORICAL, CHECKOUT_MODEL_NAMES, CHECKOUT_SOURCE, checkout_comparison_scores, utc_timestamp,
)
from scripts.fraud_explain import ExplanationUnavailable, explain_score, load_explainer, model_paths
from scripts.fraud_features import ECOMMERCE_INPUTS, features
from scripts.paysim_upload import MAX_UPLOAD_ROWS, SAMPLE_CSV, parse_csv, upload_batch_id

st.set_page_config(page_title="Giám sát giao dịch", layout="wide", initial_sidebar_state="auto")
st.markdown("<style>" + Path(__file__).with_name("dashboard.css").read_text(encoding="utf-8") + "</style>",
            unsafe_allow_html=True)

DB_URL = os.getenv("DATABASE_URL", "postgresql://fraud_user:fraud_pass@postgres:5432/fraud_db")
MLFLOW_URL = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000").rstrip("/")
API_URL = os.getenv("FASTAPI_URL", "http://fastapi:8000").rstrip("/")
API_KEY = os.getenv("FRAUD_API_KEY", "")
REPORT_DIR = Path(os.getenv("FRAUD_REPORT_DIR", "data/experiments"))
MODEL_DIR = Path(os.getenv("FRAUD_MODEL_DIR", str(REPORT_DIR)))
TIME_ZONE = "Asia/Ho_Chi_Minh"
SOURCES = {"paysim": "PaySim", "ecommerce": "Fraud Ecommerce", CHECKOUT_SOURCE: "Ecommerce Checkout",
           "synthetic": "Dữ liệu tự sinh", "external": "Mở rộng: IEEE-CIS & SynSEPA",
           "multisource": "Tổng hợp đa nguồn (4 tập)",
           "api": "API", "unknown": "Chưa xác định"}
STREAM_SOURCES = ("paysim", "ecommerce", CHECKOUT_SOURCE, "synthetic", "api")
EVALUATION_SOURCES = [CHECKOUT_SOURCE, "paysim", "ecommerce", "multisource", "external", "synthetic"]
NAV_GROUPS = [
    ("Vận hành", ["Tổng quan", "Giao dịch", "Duyệt cảnh báo", "Kiểm tra từ CSV"]),
    ("Đánh giá & Trình diễn", ["Kết quả mô hình", "Theo dõi mô hình", "Trình diễn"]),
]
PAGE_SLUGS = {
    "Tổng quan": "tong-quan",
    "Giao dịch": "giao-dich",
    "Duyệt cảnh báo": "duyet-canh-bao",
    "Kiểm tra từ CSV": "kiem-tra-csv",
    "Kết quả mô hình": "ket-qua-mo-hinh",
    "Theo dõi mô hình": "theo-doi-mo-hinh",
    "Trình diễn": "trinh-dien",
}
SLUG_TO_PAGE = {slug: title for title, slug in PAGE_SLUGS.items()}
REVIEW_TEMPLATES = [
    "Dấu hiệu rút cạn hoặc chiếm đoạt tài khoản",
    "Thiết bị / địa chỉ giao hàng bất thường",
    "Khách xác nhận giao dịch hợp lệ",
    "Giao dịch lặp lại nhưng đúng chủ tài khoản",
]
METRIC_HINTS = {
    "Precision": "Trong 100 cảnh báo hệ thống phát ra, có bao nhiêu ca là gian lận thật (cao hơn = ít báo nhầm).",
    "Recall": "Trong 100 ca gian lận thật, hệ thống bắt được bao nhiêu ca (cao hơn = ít bỏ sót).",
    "F1": "Trung bình điều hòa giữa Precision và Recall — cân bằng giữa bắt đủ và ít báo nhầm.",
    "Average Precision": "Chất lượng xếp hạng xác suất gian lận trên mọi ngưỡng (gần 1 là tốt).",
    "LogLoss": "Độ chính xác của xác suất dự báo (càng thấp xác suất càng sát thực tế).",
    "ROC-AUC": "Khả năng phân biệt ca gian lận với ca bình thường (gần 1 là tốt).",
    "PSI": "Độ lệch phân bố điểm giữa hai khoảng thời gian (< 0,10 ổn định; >= 0,25 gợi ý xem lại mô hình).",
}
CHART_PALETTE = {
    "primary": "#1e3a5f",
    "secondary": "#64748b",
    "muted": "#94a3b8",
    "teal": "#0f766e",
    "alert": "#b91c1c",
    "blue": "#2563eb",
}
BASELINE_LABELS = {
    "checkpoint_original": "Random Forest (checkpoint gốc)",
    "new_lightgbm": "LightGBM đơn lẻ",
}
BACKBONE_LABELS = {
    "generative_eb_causal": "Empirical-Bayes nhân quả",
    "generative_eb_stateless": "Empirical-Bayes phi trạng thái",
    "lightgbm_highbin": "LightGBM High-Bin (511 bin)",
    "xgboost_hist": "XGBoost Hist (512 bin)",
    "catboost_sym": "CatBoost đối xứng (depth 6)",
    "catboost_lossguide": "CatBoost Lossguide (31 lá)",
    "random_forest_v3": "Random Forest V3 (Laplace)",
    "neural_plr_resnet": "PLR-ResNet-GLU (DL thuần NumPy)",
}
TYPES = {"TRANSFER": "Chuyển khoản", "CASH_OUT": "Rút tiền", "CASH_IN": "Nạp tiền",
         "PAYMENT": "Thanh toán", "DEBIT": "Ghi nợ", "ECOMMERCE": "Mua hàng trực tuyến"}
REASONS = {"model": "Mô hình chấm điểm", "rule": "Luật giao dịch", "blacklist": "Sổ đen",
           "unknown": "Chưa phân loại", "none": "—"}
METHODS = {"full_drain_rule": "Luật rút hết số dư", "device_reuse_rule": "Luật tái sử dụng thiết bị",
           "random_forest": "Random Forest", "xgboost": "XGBoost", "autoencoder": "Autoencoder",
           "isolation_forest": "Isolation Forest", "logistic_regression": "Logistic Regression",
           "random_forest_amount_type": "Random Forest chỉ dùng số tiền và loại", "balance_rule": "Luật số dư"}
PAGE_SIZE = 25
FEATURE_LABELS = {"amount": "Số tiền", "type": "Loại giao dịch", "oldbalanceOrg": "Số dư trước của bên gửi",
                  "oldbalanceDest": "Số dư trước của bên nhận", "newbalanceOrig": "Số dư sau của bên gửi",
                  "newbalanceDest": "Số dư sau của bên nhận", "drain_ratio": "Tỷ lệ tiền gửi trên số dư ban đầu",
                  "origin_gap": "Thay đổi số dư bên gửi", "destination_gap": "Thay đổi số dư bên nhận",
                  "account_age_seconds": "Tuổi tài khoản lúc mua", "device_previous_purchases": "Lượt mua trước trên thiết bị",
                  "traffic_source": "Nguồn truy cập", "browser": "Trình duyệt"}


@st.cache_resource
def engine():
    return create_engine(DB_URL, pool_pre_ping=True, pool_recycle=300, connect_args={"connect_timeout": 4})


def query(sql, **params):
    with engine().connect() as connection:
        return pd.read_sql_query(text(sql), connection, params=params)


@st.cache_data(ttl=60, show_spinner=False)
def available_fields():
    return frozenset(query(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_schema = 'shop' AND table_name = 'transactions'"
    )["column_name"])


def source_column():
    return "COALESCE(t.dataset_source, 'unknown')" if "dataset_source" in available_fields() else "'unknown'::text"


def optional_column(name, kind):
    return f"t.{name}" if name in available_fields() else f"NULL::{kind}"


def reason_column():
    model = optional_column("model_fraud_flag", "integer")
    return (
        "CASE WHEN t.is_fraud_detected <> 1 THEN 'none' "
        "WHEN t.blacklist_flag = 1 THEN 'blacklist' "
        f"WHEN {model} = 1 THEN 'model' "
        "WHEN t.rule_fraud_flag = 1 THEN 'rule' ELSE 'unknown' END"
    )


def select_transactions(extra="", joins=""):
    return (
        'SELECT t.id, t.ingested_at, t."nameOrig" AS sender, t."nameDest" AS recipient, '
        't.type, t.amount, t.is_fraud_detected AS alert, t."isFraud" AS label, '
        f"{source_column()} AS source, {reason_column()} AS reason, "
        f"{optional_column('model_score', 'double precision')} AS score, "
        f"{optional_column('autoencoder_score', 'double precision')} AS ae_score, "
        f"{optional_column('model_version', 'text')} AS version, "
        f"{optional_column('replay_id', 'text')} AS replay_id, "
        't."oldbalanceOrg", t."oldbalanceDest", t."newbalanceOrig", t."newbalanceDest", '
        f"{optional_column('account_age_seconds', 'double precision')} AS account_age_seconds, "
        f"{optional_column('device_previous_purchases', 'bigint')} AS device_previous_purchases, "
        f"{optional_column('traffic_source', 'text')} AS traffic_source, "
        f"{optional_column('browser', 'text')} AS browser, "
        f"{optional_column('checkout_transaction_id', 'text')} AS checkout_transaction_id, "
        f"{optional_column('shipping_distance_km', 'double precision')} AS shipping_distance_km, "
        f"{optional_column('avs_match', 'double precision')} AS avs_match, "
        f"{optional_column('cvv_result', 'double precision')} AS cvv_result, "
        f"{optional_column('three_ds_flag', 'double precision')} AS three_ds_flag {extra} FROM shop.transactions t {joins}"
    )


def source_filter(source):
    return f"{source_column()} = :source" if source else "TRUE"


@st.cache_data(ttl=7, show_spinner=False)
def overview_data(source, minutes):
    clause = source_filter(source)
    groups = query(
        f"SELECT {source_column()} AS source, count(*) AS total, "
        "count(*) FILTER (WHERE t.is_fraud_detected = 1) AS alerts, max(t.ingested_at) AS latest "
        f"FROM shop.transactions t WHERE {clause} GROUP BY 1 ORDER BY total DESC", source=source,
    )
    latest = None if groups.empty else groups["latest"].max()
    if latest is None or bool(pd.isna(latest)):
        return groups, pd.DataFrame(), pd.DataFrame()
    latest_ts = pd.Timestamp(str(latest))
    trend = query(
        "SELECT date_trunc('hour',t.ingested_at) + "
        "floor(extract(minute from t.ingested_at)/5)*interval '5 minutes' AS bucket, "
        f"count(*) AS total FROM shop.transactions t WHERE {clause} "
        "AND t.ingested_at > :start AND t.ingested_at <= :latest GROUP BY 1 ORDER BY 1",
        source=source, start=latest_ts - pd.Timedelta(minutes=minutes), latest=latest_ts,
    )
    recent = query(f"{select_transactions()} WHERE t.is_fraud_detected = 1 AND {clause} "
                   "ORDER BY t.ingested_at DESC, t.id DESC LIMIT 6", source=source)
    return groups, trend, recent


def masked(account):
    if pd.isna(account):
        return "—"
    value = str(account)
    return value if len(value) <= 5 else value[:5] + "…"


def local_time(value, fmt="%d/%m %H:%M"):
    if pd.isna(value):
        return "—"
    return pd.to_datetime(value, utc=True).tz_convert(TIME_ZONE).strftime(fmt)


def integer(value):
    return f"{int(value):,}".replace(",", ".")


def decimal(value, places=2):
    return f"{value:,.{places}f}".translate(str.maketrans({",": ".", ".": ","}))


def metric_score(value, places=6):
    return "—" if pd.isna(value) else decimal(float(value), places)


def percent(value):
    return metric_score(value * 100, 2) + "%" if not pd.isna(value) else "—"


def source_label(source):
    return SOURCES.get(source, SOURCES["unknown"])


def scoring_model(source):
    return "LightGBM" if source == CHECKOUT_SOURCE else "Random Forest"


def source_picker(key, on_change=None):
    source = st.selectbox("Nguồn dữ liệu", ["all", *STREAM_SOURCES], key=key, on_change=on_change,
                          format_func=lambda value: "Tất cả nguồn" if value == "all" else source_label(value))
    return None if source == "all" else source


def header(title, description):
    st.markdown(f'<div class="page-heading"><h1>{escape(title)}</h1><p>{escape(description)}</p></div>',
                unsafe_allow_html=True)


def section(title, description=""):
    desc_html = f"<p>{escape(description)}</p>" if description else ""
    st.markdown(f'<div class="surface-heading"><h2>{escape(title)}</h2>{desc_html}</div>',
                unsafe_allow_html=True)


def metric_grid(cards):
    items = []
    for card in cards:
        label, value, note, style = card[:4]
        hint = card[4] if len(card) > 4 else ""
        if not hint:
            for key, text_hint in METRIC_HINTS.items():
                if key.lower() in label.lower():
                    hint = text_hint
                    break
        title_attr = f' title="{escape(hint)}"' if hint else ""
        items.append(
            f'<div class="metric-box {style}"{title_attr}><span>{escape(label)}</span>'
            f'<strong>{escape(value)}</strong><small>{escape(note)}</small></div>'
        )
    st.markdown('<div class="metric-grid">' + "".join(items) + "</div>", unsafe_allow_html=True)


def set_page(target_page, **extra_state):
    st.session_state["dashboard_page"] = target_page
    if extra_state:
        st.session_state.update(extra_state)
    slug = PAGE_SLUGS.get(target_page)
    if slug:
        st.query_params["page"] = slug


@st.cache_data(ttl=15, show_spinner=False)
def service_health_status():
    status = {"PostgreSQL": False, "FastAPI": False, "Redis": False, "Qwen": False}
    try:
        with engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        status["PostgreSQL"] = True
    except Exception:
        pass
    try:
        r = requests.get(f"{API_URL}/health/json", timeout=1)
        status["FastAPI"] = r.status_code == 200
    except requests.RequestException:
        pass
    host = os.getenv("REDIS_HOST")
    if host:
        try:
            with redis.Redis(host=host, port=int(os.getenv("REDIS_PORT", "6379")),
                             password=os.getenv("REDIS_PASSWORD") or None,
                             socket_connect_timeout=1, socket_timeout=1) as client:
                status["Redis"] = bool(client.ping())
        except redis.RedisError:
            pass
    try:
        ollama_host = os.getenv("OLLAMA_URL", "http://ollama:11434").rstrip("/")
        r = requests.get(f"{ollama_host}/api/tags", timeout=1)
        status["Qwen"] = r.status_code == 200
    except requests.RequestException:
        pass
    return status


def kv_grid(items):
    cells = []
    for item in items:
        label, value = item[0], item[1]
        cls = item[2] if len(item) > 2 else ""
        cls_attr = f' class="{cls}"' if cls else ""
        cells.append(f'<div class="kv-item"><span>{escape(label)}</span><strong{cls_attr}>{escape(str(value))}</strong></div>')
    st.markdown('<div class="kv-grid">' + "".join(cells) + "</div>", unsafe_allow_html=True)


def render_chart(fig, height=270, margin=None, **layout_kwargs):
    base_margin = {"l": 16, "r": 24, "t": 20, "b": 28}
    if margin:
        base_margin.update(margin)
    fig.update_layout(
        height=height,
        margin=base_margin,
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"color": "#4b5563", "size": 12},
        separators=",.",
        **layout_kwargs,
    )
    fig.update_xaxes(gridcolor="#eef1f5", zerolinecolor="#cbd5e1", fixedrange=True)
    fig.update_yaxes(gridcolor="#eef1f5", zerolinecolor="#cbd5e1", fixedrange=True)
    st.plotly_chart(fig, theme=None, use_container_width=True,
                    config={"displayModeBar": False, "displaylogo": False})


def go_to_transactions(source=None, alerts=False):
    set_page(
        "Giao dịch",
        transaction_source=source or "all",
        transaction_scope="Có cảnh báo" if alerts else "Tất cả",
        transaction_search="",
        transaction_page=0,
        transaction_types=[],
        transaction_reasons=[],
        transaction_order="Mới nhất",
    )


def open_transaction(source, transaction_id):
    go_to_transactions(source)
    st.session_state["transaction_search"] = f"#{transaction_id}"


def go_to_reviews(source=None, transaction_id=None):
    set_page(
        "Duyệt cảnh báo",
        review_source=source or "all",
        review_status="all" if transaction_id else "pending",
        review_search=str(transaction_id) if transaction_id else "",
        review_page=0,
    )


def overview_chart(trend, latest, minutes):
    end = latest.floor("5min")
    buckets = pd.date_range(end=end, periods=minutes // 5 + 1, freq="5min")
    counts = trend.set_index("bucket")["total"].reindex(buckets, fill_value=0)
    labels = buckets.tz_localize("UTC").tz_convert(TIME_ZONE).strftime("%H:%M")
    figure = go.Figure(go.Scatter(
        x=labels, y=counts, mode="lines+markers",
        line={"color": CHART_PALETTE["primary"], "width": 2},
        marker={"size": 4, "color": CHART_PALETTE["primary"]},
        fill="tozeroy", fillcolor="rgba(30,58,95,.07)",
        hovertemplate="%{x} · %{y:,} giao dịch<extra></extra>",
    ))
    render_chart(
        figure, height=244, margin={"l": 40, "r": 14, "t": 10, "b": 26},
        xaxis={"nticks": 7, "showgrid": False},
        yaxis={"rangemode": "tozero", "automargin": True},
    )


def alert_table(rows):
    if rows.empty:
        st.info("Chưa có cảnh báo trong nguồn đã chọn.")
        return
    lines = []
    for row in rows.itertuples():
        lines.append(
            f"<tr><td>{local_time(row.ingested_at)}</td><td>{escape(source_label(row.source))}</td>"
            f"<td>{escape(TYPES.get(row.type, str(row.type)))}</td><td>{escape(masked(row.sender))}</td>"
            f'<td class="amount">{decimal(row.amount)}</td><td><span class="reason-tag {row.reason}">'
            f"{escape(REASONS[row.reason])}</span></td></tr>"
        )
    headings = ("Thời gian", "Nguồn", "Loại giao dịch", "Tài khoản gửi", "Số tiền", "Lý do cảnh báo")
    st.markdown('<div class="data-table"><table><thead><tr>' +
                "".join(f'<th scope="col">{name}</th>' for name in headings) +
                "</tr></thead><tbody>" + "".join(lines) + "</tbody></table></div>", unsafe_allow_html=True)


@st.fragment(run_every=10)
def live_overview(source, minutes):
    try:
        groups, trend, recent = overview_data(source, minutes)
    except SQLAlchemyError:
        st.info("Đang chờ dữ liệu từ PostgreSQL. Bảng tổng quan sẽ thử lại sau 10 giây.")
        st.button("Xem kết quả mô hình đã lưu", on_click=st.session_state.update,
                  args=({"dashboard_page": "Kết quả mô hình"},))
        return
    total = groups["total"].sum()
    alerts = groups["alerts"].sum()
    latest = groups["latest"].max() if not groups.empty else pd.NaT
    metric_grid([
        ("Giao dịch đã xử lý", integer(total), "Tích lũy theo nguồn", ""),
        ("Cảnh báo đã phát", integer(alerts), "Giao dịch hệ thống gắn cờ", "alert"),
        ("Tỷ lệ cảnh báo", percent(alerts / total) if total else "—", "Cảnh báo / giao dịch", "accent"),
        ("Giao dịch gần nhất", local_time(latest, "%H:%M:%S"),
         local_time(latest, "%d/%m/%Y") + " · GMT+7" if total else "Chờ dữ liệu", ""),
    ])
    traffic, distribution = st.columns([2.15, 1], gap="medium")
    with traffic:
        with st.container(border=True):
            section("Lưu lượng giao dịch", f"{minutes} phút đến giao dịch gần nhất · mỗi điểm là 5 phút")
            if trend.empty:
                st.info("Chưa có dữ liệu để vẽ lưu lượng.")
            else:
                overview_chart(trend, latest, minutes)
    with distribution:
        with st.container(border=True):
            section("Cảnh báo theo nguồn", "Số cảnh báo tích lũy")
            if groups.empty:
                st.info("Chờ giao dịch đầu tiên.")
            else:
                groups = groups.sort_values("alerts", ascending=False)
                blocks = []
                for row in groups.to_dict("records"):
                    row_alerts = row["alerts"]
                    share = row_alerts / alerts * 100 if alerts else 0
                    blocks.append(f'<div class="source-row"><div class="source-label"><span>{escape(source_label(row["source"]))}'
                                  f'</span><span>{integer(row_alerts)}</span></div><div class="source-meter">'
                                  f'<i style="width:{share:.1f}%"></i></div></div>')
                st.markdown('<div class="source-list">' + "".join(blocks) + "</div>", unsafe_allow_html=True)
    with st.container(border=True):
        section("Cảnh báo gần đây", "Số tiền theo đơn vị gốc của từng nguồn.")
        alert_table(recent)


def overview():
    header("Tổng quan giao dịch", "Theo dõi lưu lượng đã xử lý và danh sách cảnh báo theo từng nguồn dữ liệu.")
    c1, c2, c3, c4 = st.columns([1.4, 1.1, 1.0, 0.9], vertical_alignment="bottom")
    with c1:
        source = source_picker("overview_source")
    minutes = c2.selectbox("Khoảng biểu đồ", [60, 180, 720],
                           format_func=lambda value: {60: "1 giờ", 180: "3 giờ", 720: "12 giờ"}[value])
    c3.button("Duyệt cảnh báo", type="primary", on_click=go_to_reviews,
              kwargs={"source": source}, use_container_width=True)
    c4.button("Tra cứu GD", on_click=go_to_transactions, kwargs={"source": source},
              use_container_width=True)
    live_overview(source, minutes)
    with st.expander("Phân tích nhanh theo loại giao dịch, khung giờ và tài khoản"):
        mode = st.selectbox("Chỉ số phân tích", ["Chọn chỉ số", "Cảnh báo theo loại", "Cảnh báo theo giờ",
                                                "Lý do cảnh báo", "Phân vị số tiền", "Tài khoản xuất hiện nhiều"])
        if mode != "Chọn chỉ số":
            advanced_analysis(mode, source)


def advanced_analysis(mode, source):
    where = source_filter(source)
    queries = {
        "Cảnh báo theo loại": f"SELECT type AS nhóm, count(*) AS cảnh_báo FROM shop.transactions t "
                              f"WHERE {where} AND is_fraud_detected = 1 GROUP BY 1 ORDER BY 2 DESC",
        "Cảnh báo theo giờ": "SELECT extract(hour from (t.ingested_at AT TIME ZONE 'UTC') "
                             f"AT TIME ZONE 'Asia/Ho_Chi_Minh')::int AS giờ, count(*) AS cảnh_báo FROM shop.transactions t "
                             f"WHERE {where} AND is_fraud_detected = 1 GROUP BY 1 ORDER BY 1",
        "Lý do cảnh báo": f"SELECT {reason_column()} AS nhóm, count(*) AS cảnh_báo FROM shop.transactions t "
                          f"WHERE {where} AND is_fraud_detected = 1 GROUP BY 1 ORDER BY 2 DESC",
        "Phân vị số tiền": f"SELECT {source_column()} AS nguồn, is_fraud_detected AS cảnh_báo, "
                           "percentile_cont(0.5) WITHIN GROUP (ORDER BY amount) AS trung_vị, "
                           "percentile_cont(0.95) WITHIN GROUP (ORDER BY amount) AS p95 "
                           f"FROM shop.transactions t WHERE {where} GROUP BY 1,2",
        "Tài khoản xuất hiện nhiều": 'SELECT "nameOrig" AS tài_khoản, count(*) AS cảnh_báo '
                                     f"FROM shop.transactions t WHERE {where} AND is_fraud_detected = 1 "
                                     "GROUP BY 1 ORDER BY 2 DESC LIMIT 10",
    }
    rows = query(queries[mode], source=source)
    if "nhóm" in rows:
        labels = TYPES if mode == "Cảnh báo theo loại" else REASONS
        rows["nhóm"] = rows["nhóm"].map(lambda value: labels.get(str(value), str(value)))
    if "tài_khoản" in rows:
        rows["tài_khoản"] = rows["tài_khoản"].map(masked)
    if "nguồn" in rows:
        rows["nguồn"] = rows["nguồn"].map(source_label)
    if rows.empty:
        st.info("Chưa có dữ liệu cho chỉ số này.")
    else:
        st.dataframe(rows.rename(columns=lambda label: label.replace("_", " ").capitalize()),
                     hide_index=True, use_container_width=True)


def reset_page():
    st.session_state["transaction_page"] = 0


def page_delta(step):
    st.session_state["transaction_page"] = max(0, st.session_state.get("transaction_page", 0) + step)


@st.cache_data(ttl=8, show_spinner=False)
def transaction_page(source, scope, search, kinds, reasons, order, page):
    params = {"source": source, "limit": PAGE_SIZE, "offset": page * PAGE_SIZE}
    filters = [source_filter(source)]
    if scope != "Tất cả":
        params["alert"] = 1 if scope == "Có cảnh báo" else 0
        filters.append("t.is_fraud_detected = :alert")
    if search.startswith("#"):
        exact_id = search[1:]
        if exact_id.isascii() and exact_id.isdecimal() and int(exact_id) < 2**63:
            filters.append("t.id = :exact_id")
            params["exact_id"] = int(exact_id)
        else:
            filters.append("FALSE")
    elif search:
        params["search"] = search.lower()
        params["exact_id"] = search.removeprefix("#")
        filters.append(f'(t.id::text = :exact_id OR strpos(lower(t."nameOrig"), :search) > 0 OR strpos(lower(t."nameDest"), :search) > 0 '
                       f"OR strpos(lower({optional_column('replay_id', 'text')}), :search) > 0)")
    if kinds:
        filters.append("t.type = ANY(:types)")
        params["types"] = list(kinds)
    if reasons:
        filters.append(f"{reason_column()} = ANY(:reasons)")
        params["reasons"] = list(reasons)
    where = " AND ".join(filters)
    sort = {"Mới nhất": "t.ingested_at DESC", "Cũ nhất": "t.ingested_at ASC",
            "Số tiền cao nhất": "t.amount DESC", "Số tiền thấp nhất": "t.amount ASC",
            "Step tăng dần": "t.step ASC"}[order]
    total = int(query(f"SELECT count(*) AS total FROM shop.transactions t WHERE {where}", **params).iloc[0]["total"])
    rows = query(f"{select_transactions()} WHERE {where} ORDER BY {sort}, t.id DESC LIMIT :limit OFFSET :offset",
                 **params)
    return total, rows


@st.cache_resource(show_spinner=False, max_entries=12)
def cached_explainer(path, version, modified):
    return load_explainer(path, version)


def explanation_evidence(row):
    if pd.isna(row.score):
        raise ExplanationUnavailable("Giao dịch này chưa có điểm Random Forest để giải thích.")
    for path in model_paths(MODEL_DIR, row.source, row.version):
        if path.is_file() and (loaded := cached_explainer(path, row.version, path.stat().st_mtime_ns)):
            break
    else:
        raise ExplanationUnavailable("Chưa có tệp Random Forest đúng phiên bản đã chấm giao dịch này.")
    bundle, explainer = loaded
    baseline, effects = explain_score(bundle, explainer, row, row.score)
    return baseline, effects, bundle["thresholds"]["random_forest"]


def render_explanation(row, key):
    if pd.isna(row.score):
        st.caption("Giao dịch này chưa có điểm Random Forest để giải thích.")
        return
    if not st.checkbox("Hiện giải thích điểm Random Forest (SHAP)", key=f"shap-{key}-{row.id}"):
        return
    try:
        baseline, effects, threshold = explanation_evidence(row)
    except ExplanationUnavailable as exc:
        st.info(str(exc))
        return
    st.caption(f"Điểm nền {percent(baseline)} · Điểm giao dịch {percent(row.score)} · "
               f"Ngưỡng cảnh báo {percent(threshold)}")
    labels = [FEATURE_LABELS.get(name, name) for name, _ in reversed(effects)]
    values = [effect * 100 for _, effect in reversed(effects)]
    chart = go.Figure(go.Bar(x=values, y=labels, orientation="h",
                            marker_color=[CHART_PALETTE["alert"] if value > 0 else CHART_PALETTE["primary"] for value in values],
                            hovertemplate="%{y}<br>%{x:+.2f} điểm phần trăm<extra></extra>"))
    render_chart(
        chart, height=68 + len(values) * 34, margin={"l": 8, "r": 20, "t": 6, "b": 40},
        xaxis_title="Đóng góp vào điểm giao dịch (điểm phần trăm)",
        yaxis={"automargin": True}, showlegend=False,
    )
    st.caption("Thanh sang phải làm tăng điểm, thanh sang trái làm giảm điểm. Tổng đóng góp cộng điểm nền cho ra điểm giao dịch.")


def case_facts(row):
    method = scoring_model(row.source) if row.reason == "model" else REASONS[row.reason]
    status = (f"Hệ thống đã phát cảnh báo cho giao dịch này theo {method}."
              if row.alert else "Hệ thống chưa phát cảnh báo cho giao dịch này.")
    facts = {"trạng thái và lý do": status,
             "thông tin giao dịch": f"{source_label(row.source)} · {TYPES.get(row.type, row.type)} · số tiền {decimal(row.amount)} theo đơn vị gốc.",
             "kiểm tra trước khi kết luận": "Đối chiếu số tiền và thông tin giao dịch với chứng từ, rồi ghi bằng chứng trong hồ sơ duyệt.",
             "thiếu thông tin": "Hồ sơ hiện chưa đủ bằng chứng để trả lời câu hỏi này."}
    if pd.notna(row.score):
        facts["điểm mô hình"] = f"Điểm {scoring_model(row.source)} của giao dịch là {percent(row.score)}."
    if row.source == CHECKOUT_SOURCE:
        return facts
    try:
        baseline, effects, threshold = explanation_evidence(row)
    except ExplanationUnavailable as exc:
        facts["tình trạng SHAP"] = str(exc)
        return facts
    comparison = "đạt hoặc vượt" if row.score >= threshold else "thấp hơn"
    facts["điểm mô hình"] = f"Điểm Random Forest {percent(row.score)} {comparison} ngưỡng {percent(threshold)}."
    facts["điểm nền"] = f"Điểm nền của mô hình là {percent(baseline)}."
    positive = [(name, value) for name, value in effects if value > 0]
    if positive:
        name, value = max(positive, key=lambda item: item[1])
        facts["yếu tố tăng mạnh nhất"] = (f"{FEATURE_LABELS.get(name, name)} làm tăng điểm nhiều nhất, "
                                        f"đóng góp {decimal(value * 100)} điểm phần trăm.")
    for name, value in effects:
        label = str(FEATURE_LABELS.get(name, name))
        facts[f"SHAP {label}"] = f"Đóng góp SHAP của {label.lower()} là {decimal(value * 100)} điểm phần trăm."
    return facts


def ask_qwen(question, facts):
    prompt = ("Chọn từ một đến ba khóa bằng chứng trả lời trực tiếp câu hỏi. "
              "Hỏi vì sao cảnh báo: chọn trạng thái và lý do, điểm mô hình. "
              "Hỏi yếu tố đẩy điểm lên cao nhất: chọn yếu tố tăng mạnh nhất hoặc tình trạng SHAP. "
              "Nếu thiếu bằng chứng, chọn thiếu thông tin.")
    schema = {"type": "object", "properties": {"keys": {"type": "array", "minItems": 1, "maxItems": 3,
              "items": {"type": "string", "enum": list(facts)}}}, "required": ["keys"]}
    payload = {"model": "qwen2.5:3b", "stream": False, "format": schema,
               "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 220},
               "messages": [{"role": "system", "content": prompt},
                            {"role": "user", "content": question + "\n" + json.dumps(facts, ensure_ascii=False)}]}
    host = os.getenv("OLLAMA_URL", "http://ollama:11434").rstrip("/")
    response = requests.post(f"{host}/api/chat", json=payload, timeout=(4, 180))
    response.raise_for_status()
    keys = json.loads(response.json()["message"]["content"])["keys"]
    if not isinstance(keys, list) or not 1 <= len(keys) <= 3:
        raise ValueError("Invalid evidence selection")
    required = {
        "Vì sao giao dịch có trạng thái này?": ["trạng thái và lý do", "điểm mô hình"],
        "Yếu tố nào đẩy điểm lên cao nhất?": ["yếu tố tăng mạnh nhất", "tình trạng SHAP"],
        "Tôi nên kiểm tra gì trước khi kết luận?": ["kiểm tra trước khi kết luận"],
    }.get(question, [])
    ordered = list(dict.fromkeys([key for key in required if key in facts] + keys))
    return " ".join(facts[key] for key in ordered[:3])


def review_assistant(row, key):
    questions = ["Vì sao giao dịch có trạng thái này?", "Yếu tố nào đẩy điểm lên cao nhất?",
                 "Tôi nên kiểm tra gì trước khi kết luận?", "Tự nhập câu hỏi"]
    with st.expander("Hỏi trợ lý AI về giao dịch"):
        question = st.selectbox("Bạn muốn tìm hiểu gì?", questions, key=f"ask-{key}-{row.id}")
        if question == "Tự nhập câu hỏi":
            question = st.text_input("Câu hỏi về hồ sơ này", max_chars=350,
                                     key=f"ask-text-{key}-{row.id}").strip()
        identity = (int(row.id), str(row.version), question)
        if st.button("Giải thích bằng Qwen", disabled=not question, key=f"explain-{key}-{row.id}"):
            st.session_state.pop("qwen_answer", None)
            with st.spinner("Qwen đang đọc bằng chứng của giao dịch…"):
                facts = case_facts(row)
                try:
                    st.session_state["qwen_answer"] = identity, ask_qwen(question, facts)
                except (requests.RequestException, KeyError, TypeError, ValueError):
                    st.warning("Qwen chưa trả lời được. Nếu vừa khởi động demo, hãy chờ tải mô hình rồi thử lại.")
                    st.caption("Bằng chứng đã đọc từ hồ sơ")
                    st.json(facts)
        saved = st.session_state.get("qwen_answer")
        if saved and saved[0] == identity:
            st.caption("Diễn giải của Qwen · đối chiếu với điểm và biểu đồ SHAP trước khi lưu kết luận.")
            st.markdown(f'<p style="white-space:pre-wrap">{escape(saved[1])}</p>', unsafe_allow_html=True)


@st.cache_resource(max_entries=1, show_spinner=False)
def load_challenger(path, modified):
    return joblib.load(path)


def ecommerce_challenger():
    path = MODEL_DIR / "ecommerce_xgboost.joblib"
    return load_challenger(path, path.stat().st_mtime_ns) if path.is_file() else None


def related_transactions(row, key):
    with st.expander("Giao dịch liên quan"):
        if not st.checkbox("Tra lịch sử tài khoản gửi hoặc nhận", key=f"related-{key}-{row.id}"):
            return
        # Ecommerce uses a shared destination label and its synthetic balance fields are not identities.
        accounts = [value for value in (row.sender, row.recipient)
                    if isinstance(value, str) and value and value != "ECOMMERCE"]
        if not accounts:
            st.info("Hồ sơ chưa có mã tài khoản để đối chiếu.")
            return
        rows = query(f'''
            SELECT t.id, t.ingested_at, t.type, t.amount, t.is_fraud_detected AS alert
            FROM shop.transactions t
            WHERE {source_column()} = :source AND (t.ingested_at, t.id) < (:at, :id)
              AND (t."nameOrig" = ANY(:accounts) OR t."nameDest" = ANY(:accounts))
            ORDER BY t.ingested_at DESC, t.id DESC LIMIT 10
        ''', source=row.source, at=row.ingested_at.to_pydatetime(), id=int(row.id), accounts=accounts)
        if rows.empty:
            st.info("Chưa có giao dịch trước đó của tài khoản này trong cùng nguồn.")
            return
        view = pd.DataFrame({"Mã GD": rows.id, "Thời gian": rows.ingested_at.map(local_time),
                             "Loại": rows.type.map(lambda value: TYPES.get(str(value), str(value))),
                             "Số tiền": rows.amount.map(decimal), "Cảnh báo": rows.alert.map({0: "Không", 1: "Có"})})
        selected = case_picker(view, "Chọn giao dịch liên quan", key=f"related-table-{key}-{row.id}")
        if selected is not None:
            st.button("Mở hồ sơ liên quan", on_click=open_transaction, args=(row.source, selected))


def transaction_details(row, show_label=True, key="transaction"):
    with st.container(border=True):
        section(f"Hồ sơ giao dịch #{int(row.id)}", f"{source_label(row.source)} · {local_time(row.ingested_at)} GMT+7")
        method = scoring_model(row.source) if row.reason == "model" else REASONS[row.reason]
        fields = [
            ("Số tiền", decimal(row.amount), ""),
            ("Trạng thái", "Có cảnh báo" if row.alert == 1 else "Không cảnh báo", "is-alert" if row.alert == 1 else ""),
            (f"Điểm {scoring_model(row.source)}", percent(row.score), ""),
            ("Tài khoản gửi", masked(row.sender), "mono"),
            ("Tài khoản nhận", masked(row.recipient), "mono"),
            ("Lý do cảnh báo", method, ""),
        ]
        if show_label:
            label = {1: "Gian lận", 0: "Bình thường"}.get(row.label, "Chưa có nhãn")
            if row.source in {"api", "unknown"} or pd.isna(row.replay_id):
                label = "Chưa có nhãn xác minh"
            fields.append(("Nhãn tập dữ liệu", label, ""))
        if row.source == CHECKOUT_SOURCE:
            fields.append(("Khoảng cách giao hàng", f"{metric_score(row.shipping_distance_km, 2)} km", ""))
            for label_name, value, options in (
                ("AVS", row.avs_match, {0: "Không khớp", 1: "Khớp"}),
                ("CVV", row.cvv_result, {0: "Không đạt", 1: "Đạt"}),
                ("3D Secure", row.three_ds_flag, {0: "Không dùng", 1: "Có dùng"}),
            ):
                fields.append((label_name, options.get(value, "—"), ""))
        else:
            fields.append(("Sai số Autoencoder", metric_score(row.ae_score), ""))
        kv_grid(fields)
        with st.expander("Thông tin kỹ thuật (phiên bản mô hình & mã lượt phát)"):
            tech = [
                ("Phiên bản mô hình", str(row.version) if pd.notna(row.version) else "—", "mono"),
                ("Mã lượt phát", str(row.replay_id) if pd.notna(row.replay_id) else "—", "mono"),
            ]
            if row.source == CHECKOUT_SOURCE and pd.notna(row.checkout_transaction_id):
                tech.append(("Mã giao dịch nguồn", str(row.checkout_transaction_id), "mono"))
            kv_grid(tech)
        if row.reason == "rule":
            st.caption("Luật cảnh báo: thiết bị đã xuất hiện ở lượt mua trước." if row.source == "ecommerce" else
                       "Luật cảnh báo: giao dịch chuyển khoản hoặc rút tiền làm cạn số dư ban đầu.")
        if row.source != CHECKOUT_SOURCE:
            render_explanation(row, key)
        if row.source == "ecommerce" and (candidate := ecommerce_challenger()):
            if row[list(ECOMMERCE_INPUTS)].notna().all():
                matrix = candidate["preprocessing"].transform(features(row.to_frame().T.infer_objects(), "ecommerce"))
                value = candidate["model"].predict_proba(matrix)[0, 1]
                st.caption(f"Điểm XGBoost đối chiếu · {percent(value)} · tính khi mở hồ sơ.")
        review_assistant(row, key)
        related_transactions(row, key)
        if show_label and row.alert == 1:
            st.button("Chuyển sang duyệt cảnh báo này", type="primary", on_click=go_to_reviews, args=(row.source, int(row.id)))


def case_picker(view, label, first=False, key="case_table", height=360):
    st.caption("Nhấp trực tiếp vào một dòng trong bảng để mở hồ sơ.")
    event = st.dataframe(
        view,
        hide_index=True,
        use_container_width=True,
        height=min(height, 38 + len(view) * 35),
        on_select="rerun",
        selection_mode="single-row",
        key=key,
    )
    selection = event.get("selection") if isinstance(event, dict) else None
    selected_rows = selection.get("rows", []) if isinstance(selection, dict) else []
    ids = view["Mã GD"].tolist()
    if selected_rows:
        idx = selected_rows[0]
        if 0 <= idx < len(ids):
            return ids[idx]
    if (first or len(ids) == 1) and ids:
        return ids[0]
    return None


def download_page(view, name, page):
    def safe_cell(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value

    output = StringIO()
    writer = csv.writer(output)
    writer.writerow(view.columns)
    writer.writerows([safe_cell(value) for value in row] for row in view.itertuples(index=False, name=None))
    st.download_button("Tải CSV trang này", output.getvalue().encode("utf-8-sig"),
                       file_name=f"{name}-trang-{page + 1}.csv", mime="text/csv", use_container_width=True)


def transactions():
    header("Giao dịch", "Tra cứu theo mã giao dịch, tài khoản gửi, tài khoản nhận hoặc mã lượt phát.")
    a, b, c = st.columns([1.1, 1, 1.6])
    with a:
        source = source_picker("transaction_source", on_change=reset_page)
    scope = b.selectbox("Trạng thái", ["Tất cả", "Có cảnh báo", "Không có cảnh báo"],
                        key="transaction_scope", on_change=reset_page)
    value = c.text_input("Tìm giao dịch", placeholder="Ví dụ: #284259, C123 hoặc paysim-pre-02",
                         max_chars=64, key="transaction_search", on_change=reset_page)
    search = value.strip()
    with st.expander("Bộ lọc nâng cao"):
        left, middle, right = st.columns(3)
        kinds = left.multiselect("Loại giao dịch", list(TYPES), key="transaction_types",
                                 format_func=lambda v: TYPES.get(v, str(v)), on_change=reset_page)
        reasons = middle.multiselect("Lý do cảnh báo", ["model", "rule", "blacklist", "unknown"],
                                     format_func=lambda v: REASONS.get(v, str(v)), key="transaction_reasons", on_change=reset_page)
        order = right.selectbox("Sắp xếp", ["Mới nhất", "Cũ nhất", "Số tiền cao nhất", "Số tiền thấp nhất",
                                          "Step tăng dần"], key="transaction_order", on_change=reset_page)
    if source or scope != "Tất cả" or search or kinds or reasons or order != "Mới nhất":
        st.button("Xóa bộ lọc giao dịch", on_click=go_to_transactions)
    page = st.session_state.get("transaction_page", 0)
    total, rows = transaction_page(source, scope, search, tuple(kinds), tuple(reasons), order, page)
    if rows.empty:
        st.info("Không tìm thấy giao dịch. Thử đổi nguồn, trạng thái hoặc từ khóa.")
        return
    with st.container(border=True):
        section("Danh sách giao dịch", f"{integer(page * PAGE_SIZE + 1)}–{integer(page * PAGE_SIZE + len(rows))}"
                f" trên {integer(total)} kết quả.")
        view = pd.DataFrame({"Mã GD": rows.id,
                             "Trạng thái": rows.alert.map(lambda x: "Có cảnh báo" if x == 1 else "Không cảnh báo"),
                             "Nguồn": rows.source.map(source_label), "Loại": rows.type.map(lambda x: TYPES.get(str(x), str(x))),
                             "Số tiền": rows.amount.map(decimal), "Thời gian": rows.ingested_at.map(local_time),
                             "Tài khoản gửi": rows.sender.map(masked),
                             "Lý do cảnh báo": rows.reason.map(REASONS)})
        selected = case_picker(view, "Mở hồ sơ giao dịch", first=source == "api", key=f"tx-table-{page}")
        previous, next_, refresh, export = st.columns([1, 1, 1, 1.4])
        previous.button("Trang trước", disabled=page <= 0, on_click=page_delta, args=(-1,), use_container_width=True)
        next_.button("Trang sau", disabled=(page + 1) * PAGE_SIZE >= total, on_click=page_delta, args=(1,), use_container_width=True)
        refresh.button("Làm mới", on_click=transaction_page.clear, use_container_width=True)
        with export:
            download_page(view, "giao-dich", page)
    if selected is not None:
        transaction_details(rows.loc[rows.id == selected].iloc[0])


@st.cache_resource(show_spinner=False)
def review_schema():
    initialize_reviews(engine())
    return True


def reset_review_page():
    st.session_state["review_page"] = 0


def review_page_delta(step):
    st.session_state["review_page"] += step


def review_queue():
    header("Duyệt cảnh báo", "Chọn một cảnh báo, xem lý do và lưu kết luận của bạn.")
    review_schema()
    if warning := st.session_state.pop("review_warning", None):
        st.warning(warning)
    if last_review := st.session_state.get("last_review"):
        transaction_id, source, decision = last_review
        message, action = st.columns([2, 1])
        message.success(f"Đã lưu giao dịch #{transaction_id} · {DECISIONS[decision]}.")
        action.button("Mở hồ sơ vừa lưu", on_click=go_to_reviews, args=(source, transaction_id))
    left, middle, right = st.columns(3)
    with left:
        source = source_picker("review_source", on_change=reset_review_page)
    status = middle.selectbox("Kết luận duyệt", [*DECISIONS, "all"], key="review_status",
                              format_func=lambda value: DECISIONS.get(value, "Tất cả"), on_change=reset_review_page)
    search = right.text_input("Mã giao dịch", placeholder="Ví dụ 284259", max_chars=20,
                              key="review_search", on_change=reset_review_page).strip().removeprefix("#")
    if search and (not search.isascii() or not search.isdecimal() or int(search) >= 2**63):
        st.warning("Nhập mã giao dịch gồm chữ số, ví dụ 284259.")
        st.button("Về cảnh báo đang chờ", on_click=go_to_reviews)
        return
    filters, order_col, refresh = st.columns([2, 2, 1], vertical_alignment="bottom")
    distribution = filters.empty()
    order = order_col.selectbox("Thứ tự duyệt", ["Mới nhất", "Điểm mô hình cao nhất"] if source else ["Mới nhất"],
                                help="Chọn một nguồn dữ liệu để xếp theo điểm.", on_change=reset_review_page)
    refresh.button("Làm mới hàng đợi", on_click=reset_review_page)
    current = "COALESCE(r.decision, 'pending')"
    visible = f"t.is_fraud_detected = 1 AND {source_filter(source)}"
    common = f"FROM shop.transactions t {LATEST_REVIEW} WHERE {visible}"
    totals = query(f"SELECT {current} AS decision, count(*) AS total {common} GROUP BY 1", source=source)
    counts = totals.set_index("decision")["total"].to_dict()
    pill_styles = {"pending": "pending", "fraud": "fraud", "false_positive": "fp"}
    pills = "".join(
        f'<span class="stat-pill {pill_styles.get(key, "")}">{escape(label)} <b>{integer(counts.get(key, 0))}</b></span>'
        for key, label in DECISIONS.items()
    )
    distribution.markdown(f'<div class="pill-strip">{pills}</div>', unsafe_allow_html=True)
    where = visible + (f" AND {current} = :status" if status != "all" else "")
    if search:
        where += " AND t.id = :transaction_id"
    params = {"source": source, "status": status, "transaction_id": int(search) if search else None}
    total = int(query(f"SELECT count(*) AS total FROM shop.transactions t {LATEST_REVIEW} WHERE {where}",
                      **params).iloc[0]["total"])
    page = min(st.session_state.get("review_page", 0), max(0, (total - 1) // PAGE_SIZE))
    st.session_state["review_page"] = page
    sorter = "score DESC NULLS LAST, " if order != "Mới nhất" else ""
    select = select_transactions(f", {current} AS decision, r.id AS review_id, r.note", LATEST_REVIEW)
    rows = query(f"{select} WHERE {where} ORDER BY {sorter}t.ingested_at DESC, t.id DESC LIMIT :limit OFFSET :offset",
                 limit=PAGE_SIZE, offset=PAGE_SIZE * page, **params)
    if rows.empty:
        st.info("Chưa có cảnh báo khớp với lựa chọn hiện tại.")
        if source or search or status != "all":
            st.button("Xem mọi cảnh báo", on_click=st.session_state.update,
                      kwargs=dict(review_source="all", review_search="", review_status="all", review_page=0))
        return
    queue_col, detail_col = st.columns([1.05, 1], gap="medium")
    with queue_col:
        with st.container(border=True):
            section("Danh sách cần xem", f"{integer(page * PAGE_SIZE + 1)}–{integer(page * PAGE_SIZE + len(rows))} "
                    f"trên {integer(total)} kết quả.")
            view = pd.DataFrame({"Mã GD": rows.id, "Nguồn": rows.source.map(source_label),
                                 "Kết luận duyệt": rows.decision.map(DECISIONS), "Lý do": rows.reason.map(REASONS),
                                 "Điểm": rows.score.map(percent), "Thời gian": rows.ingested_at.map(local_time)})
            selected = case_picker(view, "Mở hồ sơ cảnh báo", first=True, key=f"review-table-{page}", height=460)
            previous, next_, export = st.columns([1, 1, 1.4])
            previous.button("Trang trước", disabled=page == 0, on_click=review_page_delta, args=(-1,), use_container_width=True)
            next_.button("Trang sau", disabled=(page + 1) * PAGE_SIZE >= total, on_click=review_page_delta, args=(1,), use_container_width=True)
            with export:
                download_page(view, "canh-bao", page)
    with detail_col:
        if selected is None:
            st.info("Chọn một dòng bên trái để xem chi tiết và duyệt.")
            return
        row = rows.loc[rows.id == selected].iloc[0]
        review_form(row)
        transaction_details(row, show_label=False, key="review")


def review_form(row):
    transaction_id = int(row.id)
    history = query("""
        SELECT decision, note, recorded_at, reviewed_by FROM shop.alert_review_events
        WHERE transaction_id = :id ORDER BY id DESC
    """, id=transaction_id)
    with st.container(border=True):
        section(f"Duyệt giao dịch #{transaction_id}", f"Trạng thái hiện tại · {DECISIONS[row.decision]}")
        revision = int(row.review_id) if pd.notna(row.review_id) else None
        form_key = f"review-{transaction_id}-{revision}"
        note_key = f"{form_key}-note"
        render_review_fields(row, form_key, note_key, revision)
        if all(os.getenv(key) for key in ("FRAUD_SMTP_HOST", "FRAUD_SMTP_FROM", "FRAUD_SMTP_TO")):
            if st.button("Gửi cảnh báo qua email", key=f"email-{transaction_id}"):
                try:
                    send_alert_email(transaction_id, source_label(row.source), REASONS[row.reason])
                except (OSError, smtplib.SMTPException, ValueError, KeyError):
                    st.error("Chưa gửi được email. Kiểm tra cấu hình SMTP.")
                else:
                    st.success("Đã gửi cảnh báo đến hộp thư đã cấu hình.")
        with st.expander(f"Lịch sử duyệt ({integer(len(history))})", expanded=not history.empty):
            if history.empty:
                st.caption("Chưa có kết luận được lưu.")
            else:
                display = pd.DataFrame({"Thời gian GMT+7": history.recorded_at.map(local_time),
                                        "Người duyệt": history.reviewed_by.fillna("Chưa ghi nhận"),
                                        "Kết luận": history.decision.map(DECISIONS), "Ghi chú": history.note})
                st.table(display)


def apply_review_template(note_key, template_key):
    chosen = st.session_state.get(template_key)
    if chosen:
        st.session_state[note_key] = chosen


def render_review_fields(row, form_key, note_key, revision):
    transaction_id = int(row.id)
    reviewer_col, tpl_col = st.columns([1, 1.35])
    reviewer_col.text_input("Người duyệt", value=st.session_state.get("reviewer_name", "Chuyên viên duyệt"),
                            max_chars=60, key="reviewer_name")
    template_key = f"{form_key}-tpl"
    tpl_col.selectbox("Mẫu lý do nhanh", REVIEW_TEMPLATES, index=None, placeholder="Chọn nhanh lý do có sẵn...",
                      key=template_key, on_change=apply_review_template, args=(note_key, template_key))
    st.text_area("Ghi chú / Bằng chứng (bắt buộc)",
                 placeholder="Nhập lý do kết luận hoặc chọn mẫu gợi ý ở trên.",
                 max_chars=500, height=78, key=note_key)
    if row.decision == "pending":
        c_fraud, c_fp = st.columns(2)
        c_fraud.button("Xác nhận gian lận", type="primary", key=f"{form_key}-btn-fraud",
                       use_container_width=True, on_click=submit_review,
                       args=(transaction_id, row.source, revision, "fraud", note_key))
        c_fp.button("Cảnh báo nhầm", key=f"{form_key}-btn-fp",
                    use_container_width=True, on_click=submit_review,
                    args=(transaction_id, row.source, revision, "false_positive", note_key))
    else:
        c_fraud, c_fp, c_reopen = st.columns(3)
        c_fraud.button("Gian lận", key=f"{form_key}-btn-fraud", use_container_width=True,
                       on_click=submit_review, args=(transaction_id, row.source, revision, "fraud", note_key))
        c_fp.button("Báo nhầm", key=f"{form_key}-btn-fp", use_container_width=True,
                    on_click=submit_review, args=(transaction_id, row.source, revision, "false_positive", note_key))
        c_reopen.button("Mở lại", key=f"{form_key}-btn-reopen", use_container_width=True,
                        on_click=submit_review, args=(transaction_id, row.source, revision, "pending", note_key))


def submit_review(transaction_id, source, revision, decision, note_key):
    reviewer = (st.session_state.get("reviewer_name") or "Chuyên viên duyệt").strip()
    try:
        record_review(engine(), transaction_id, revision, decision, st.session_state.get(note_key, ""), reviewer)
    except (ValueError, ReviewConflict) as exc:
        st.session_state["review_warning"] = str(exc)
    except SQLAlchemyError:
        st.session_state["review_warning"] = "Chưa lưu được kết luận. Kiểm tra lại hồ sơ rồi thử lưu lại."
    else:
        st.session_state["last_review"] = (transaction_id, source, decision)


@st.cache_data(ttl=60, show_spinner=False)
def evaluation(source):
    try:
        exp = requests.get(f"{MLFLOW_URL}/api/2.0/mlflow/experiments/get-by-name",
                           params={"experiment_name": f"fraud-streaming-{source}"}, timeout=3)
        exp.raise_for_status()
        runs = requests.post(f"{MLFLOW_URL}/api/2.0/mlflow/runs/search",
                             json={"experiment_ids": [exp.json()["experiment"]["experiment_id"]],
                                   "max_results": 1, "order_by": ["start_time DESC"],
                                   "filter": "attributes.status = 'FINISHED'"}, timeout=3)
        runs.raise_for_status()
        run = next(iter(runs.json().get("runs", [])), None)
        if run:
            return {item["key"]: item["value"] for item in run["data"].get("metrics", [])}
    except (requests.RequestException, ValueError, KeyError):
        pass
    return {}


def load_report(name):
    try:
        return json.loads((REPORT_DIR / f"{name}.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}


def synthetic_results():
    report = load_report("synthetic-pre-01")
    phases = [p for p in (report.get(f"phase_{index}") for index in (1, 2)) if isinstance(p, dict)]
    if len(phases) < 2:
        st.info("Chưa có báo cáo lượt phát dữ liệu tự sinh.")
        return
    with st.container(border=True):
        section("Random Forest PaySim trên dữ liệu tự sinh hai pha",
                "Kiểm thử thực tế khi hành vi gian lận dịch chuyển từ rút gần cạn số dư (Pha 1) sang rút một phần (Pha 2).")
        recalls = [phase["tp"] / phase["labeled_fraud"] if phase["labeled_fraud"] else 0.0 for phase in phases]
        display = pd.DataFrame([
            {"Pha": f"Pha {index}", "Giao dịch": integer(phase["processed"]),
             "Ca phát hiện / ca gian lận": f"{integer(phase['tp'])} / {integer(phase['labeled_fraud'])}",
             "Báo nhầm (FP)": integer(phase.get("fp", 0)),
             "Bỏ sót (FN)": integer(phase["fn"]),
             "Recall": percent(recalls[index - 1])}
            for index, phase in enumerate(phases, 1)
        ])
        st.dataframe(display, hide_index=True, use_container_width=True, height=110)
        fig = go.Figure(go.Bar(
            x=["Pha 1 (Rút gần cạn)", "Pha 2 (Rút một phần)"],
            y=[r * 100 for r in recalls],
            text=[percent(r) for r in recalls], textposition="outside",
            marker_color=[CHART_PALETTE["primary"], CHART_PALETTE["alert"]], width=0.38,
        ))
        render_chart(fig, height=250, margin={"l": 20, "r": 20, "t": 24, "b": 20},
                     yaxis={"title": "Recall (%)", "range": [0, 38]})
        st.caption("Ở pha 2, kẻ gian để lại 5%–100% số dư nên cả mô hình chính thức lẫn cấu hình cũ đều sụt Recall về 0%. "
                   f"Mã lượt phát: {report['replay_id']}.")


@st.cache_data(ttl=15, show_spinner=False)
def model_observations(source, version, hours):
    return observation_windows(query, source, version, hours)


def reviewed_outcomes():
    review_schema()
    source = source_picker("outcome_source")
    rows = query(f"""
        SELECT (r.recorded_at AT TIME ZONE 'Asia/Ho_Chi_Minh')::date AS day,
               count(*) FILTER (WHERE r.decision = 'fraud') AS fraud,
               count(*) FILTER (WHERE r.decision = 'false_positive') AS false_positive
        FROM shop.transactions t {LATEST_REVIEW}
        WHERE {source_filter(source)} AND r.decision IN ('fraud', 'false_positive')
          AND r.recorded_at >= now() - interval '7 days'
        GROUP BY 1 ORDER BY 1 DESC
    """, source=source)
    with st.container(border=True):
        section("Kết quả người dùng đã duyệt", "Kết luận mới nhất của từng cảnh báo trong 7 ngày gần đây.")
        st.caption("Tỷ lệ xác nhận chỉ tính trên các cảnh báo đã được người dùng kết luận.")
        if rows.empty:
            st.info("Chưa có kết quả duyệt trong thời gian này.")
            return
        display = pd.DataFrame({"Ngày (GMT+7)": pd.to_datetime(rows.day).dt.strftime("%d/%m/%Y"),
                                "Xác nhận gian lận": rows.fraud, "Cảnh báo nhầm": rows.false_positive,
                                "Tỷ lệ xác nhận": (rows.fraud / (rows.fraud + rows.false_positive)).map(percent)})
        st.dataframe(display, hide_index=True, use_container_width=True)


def monitor_models():
    header("Theo dõi mô hình", "So sánh điểm và khả năng phát hiện giữa hai khoảng thời gian liền nhau.")
    with st.expander("Giải thích nhanh chỉ số PSI & Recall"):
        st.markdown(
            f"- **PSI**: {METRIC_HINTS['PSI']}\n"
            f"- **Recall**: {METRIC_HINTS['Recall']}"
        )
    mode = st.radio("Dữ liệu theo dõi", ["Giao dịch đã xử lý", "Kết quả người duyệt", "Thử nghiệm tự sinh hai pha"],
                    horizontal=True)
    if mode == "Kết quả người duyệt":
        reviewed_outcomes()
        return
    if mode == "Thử nghiệm tự sinh hai pha":
        synthetic_results()
        report = load_report("synthetic-pre-01")
        if "phase_1" in report and "phase_2" in report:
            phases = [report[key] for key in ("phase_1", "phase_2")]
            recall = [phase["tp"] / phase["labeled_fraud"] if phase["labeled_fraud"] else 0 for phase in phases]
            if recall_has_dropped(phases[0]["tp"], phases[0]["labeled_fraud"],
                                  phases[1]["tp"], phases[1]["labeled_fraud"]):
                st.warning(f"Recall giảm từ {percent(recall[0])} xuống {percent(recall[1])}. "
                           "Ưu tiên kiểm tra mẫu gian lận pha 2 trước khi huấn luyện ứng viên mới.")
        return
    if not {"dataset_source", "replay_id", "model_version", "model_fraud_flag", "model_score"} <= available_fields():
        st.info("Cần giao dịch đã được mô hình chấm để theo dõi.")
        return
    source_col, version_col, time_col = st.columns([1, 1.3, 1])
    source = source_col.selectbox("Nguồn dữ liệu", ["paysim", "ecommerce", CHECKOUT_SOURCE, "synthetic", "api"], format_func=source_label)
    versions = query("""
        SELECT model_version FROM shop.transactions WHERE dataset_source = :source AND model_score IS NOT NULL
        AND model_version IS NOT NULL GROUP BY model_version ORDER BY max(ingested_at) DESC
    """, source=source)["model_version"].tolist()
    if not versions:
        st.info("Nguồn này chưa có giao dịch được chấm bằng mô hình.")
        return
    model_name = scoring_model(source)
    version = version_col.selectbox(f"Phiên bản {model_name}", versions, format_func=lambda value: value[:12])
    hours = time_col.selectbox("Độ dài mỗi khoảng", [1, 6, 24, 72, 168], index=2, format_func=lambda value: f"{value} giờ")
    latest, windows = model_observations(source, version, hours)
    if latest is None or bool(pd.isna(latest)):
        st.info("Chưa có điểm hợp lệ trong hai khoảng đã chọn.")
        return
    previous, recent = windows
    st.caption(f"Mốc cuối là {local_time(latest, '%d/%m/%Y %H:%M')} (GMT+7), theo lần hệ thống nhận giao dịch. "
               "Hai khoảng dùng cùng nguồn và phiên bản mô hình.")
    records = []
    for name, row in zip(("Khoảng trước", "Khoảng gần nhất"), windows):
        fraud = int(row["labeled_fraud"])
        records.append({"Khoảng quan sát": name, "Đã chấm điểm": integer(row["scored"]),
                        "Tỷ lệ mô hình gắn cờ": percent(row["flagged"] / row["scored"]) if row["scored"] else "—",
                        "Ca bắt được / ca có nhãn gian lận": f"{integer(row['hits'])} / {integer(fraud)}" if fraud else "—",
                        "Recall": percent(row["hits"] / fraud) if fraud else "—"})
    st.dataframe(pd.DataFrame(records), hide_index=True, use_container_width=True, height=108)
    st.caption(f"Recall tính trên giao dịch phát lại đã có nhãn gian lận và được {model_name} chấm. "
               "Giao dịch API theo dõi phân bố điểm, vì chưa có nhãn đối chứng toàn bộ luồng.")
    psi = score_psi(previous["histogram"], recent["histogram"])
    recall_warning = recall_has_dropped(*(int(row[field]) for row in windows for field in ("hits", "labeled_fraud")))
    if recall_warning:
        st.warning("Recall giảm đủ lớn để kiểm tra lại mô hình. Hãy xem các ca bỏ sót trong khoảng gần nhất.")
    if psi is None:
        st.info(f"Cần ít nhất {MIN_SCORED} giao dịch được chấm ở mỗi khoảng để so sánh phân bố điểm.")
    else:
        with st.container(border=True):
            section(f"Điểm {model_name} thay đổi ra sao", f"PSI {decimal(psi, 3)} · ngưỡng gợi ý xem lại {decimal(PSI_REVIEW)}")
            if psi >= PSI_REVIEW:
                st.warning("Phân bố điểm đã thay đổi. Đối chiếu dữ liệu và kết quả duyệt trước khi quyết định huấn luyện lại.")
            chart = go.Figure()
            bins = [f"{index * 10}–{(index + 1) * 10}" for index in range(10)]
            for label, row, color in zip(("Khoảng trước", "Khoảng gần nhất"), windows, (CHART_PALETTE["muted"], CHART_PALETTE["primary"])):
                chart.add_bar(name=label, x=bins, y=[count / row["scored"] for count in row["histogram"]], marker_color=color)
            render_chart(chart, height=270, margin={"l": 50, "r": 12, "t": 20, "b": 48},
                         xaxis_title=f"Điểm {model_name} trên thang 100",
                         yaxis={"tickformat": ".0%", "title": "Tỷ lệ giao dịch"},
                         legend={"orientation": "h", "y": 1.12})
    if min(previous["labeled_fraud"], recent["labeled_fraud"]) < MIN_FRAUD:
        st.caption(f"Cảnh báo giảm recall cần ít nhất {MIN_FRAUD} ca có nhãn gian lận trong mỗi khoảng.")


def ecommerce_history_results():
    candidate = ecommerce_challenger()
    if candidate:
        with st.container(border=True):
            section("XGBoost và Random Forest khi giới hạn lượt duyệt",
                    f"Xếp hạng riêng từng ngày trên {integer(candidate['test_size'])} giao dịch kiểm thử theo thời gian.")
            budget = st.selectbox("Số hồ sơ tối đa mỗi ngày", [10, 20, 50, 100], index=1)
            records = []
            for name, result in candidate["metrics"].items():
                counts = result["daily"][budget]
                records.append({"Mô hình": name, "Đã duyệt": counts["reviewed"], "Bắt đúng": counts["caught"],
                                "Tỷ lệ đúng khi duyệt": percent(counts["caught"] / counts["reviewed"]),
                                "Tỷ lệ phát hiện": percent(counts["caught"] / candidate["frauds"]),
                                "Average Precision": metric_score(result["ap"], 4)})
            st.table(pd.DataFrame(records).set_index("Mô hình"))
    report = load_report("ecommerce_history")
    if not report:
        return
    labels = {
        "catboost_base": "CatBoost với đặc trưng gốc",
        "catboost_history": "CatBoost bổ sung lịch sử thiết bị và IP",
    }
    budget = report["daily_review_budget"]
    with st.container(border=True):
        section("Thử nghiệm CatBoost", "So sánh ngoại tuyến trên cùng tập test và cùng ngân sách duyệt cảnh báo.")
        display = pd.DataFrame([
            {"Phương pháp": labels[name], "F1": percent(values["f1"]),
             "Average Precision": metric_score(values["average_precision"], 4),
             f"Precision top {budget}/ngày": percent(values["review_precision"]),
             "Ca đúng / đã duyệt": f"{integer(values['review_true_positives'])} / {integer(values['reviewed'])}"}
            for name, values in report["metrics"].items()
        ])
        st.dataframe(display, hide_index=True, use_container_width=True, height=108)
        st.caption(f"Mỗi ngày trong tập test, mô phỏng duyệt tối đa {budget} giao dịch có điểm cao nhất. "
                   "Các đặc trưng lịch sử chỉ dùng giao dịch có thời điểm sớm hơn.")


def ecommerce_leakage_results():
    report = load_report("ecommerce_paper_benchmark")
    splits = report.get("splits", {})
    if not {"chronological", "stratified_random"} <= splits.keys():
        return
    labels = {"decision_tree": "Decision Tree", "random_forest": "Random Forest", "lightgbm": "LightGBM"}
    rows = []
    for key, label in labels.items():
        rand_m = splits["stratified_random"].get("metrics", {}).get(key, {})
        chr_m = splits["chronological"].get("metrics", {}).get(key, {})
        if rand_m and chr_m:
            r05, c05 = rand_m.get("at_0_5", {}), chr_m.get("at_0_5", {})
            rows.append({
                "Mô hình": label,
                "AP (Chia ngẫu nhiên)": metric_score(rand_m.get("average_precision"), 4),
                "F1 @0,5 (Ngẫu nhiên)": percent(r05.get("f1")),
                "Precision @0,5 (Ngẫu nhiên)": percent(r05.get("precision")),
                "AP (Chia theo thời gian)": metric_score(chr_m.get("average_precision"), 4),
                "F1 @0,5 (Thời gian)": percent(c05.get("f1")),
                "_ap_rand": float(rand_m.get("average_precision") or 0),
                "_ap_chr": float(chr_m.get("average_precision") or 0),
            })
    if not rows:
        return
    with st.container(border=True):
        section("Bằng chứng rò rỉ dữ liệu khi trộn ngẫu nhiên so với chia theo thời gian",
                "Cùng tập Fraud_Data.csv (151.112 giao dịch, tỷ lệ 80/20): trộn ngẫu nhiên làm AP tăng ảo gần 5 lần.")
        df_disp = pd.DataFrame(rows)
        st.dataframe(df_disp.drop(columns=["_ap_rand", "_ap_chr"]), hide_index=True,
                     use_container_width=True, height=35 * (1 + len(df_disp)) + 3)
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Chia ngẫu nhiên 80/20 (rò rỉ)", x=df_disp["Mô hình"],
                             y=df_disp["_ap_rand"], marker_color=CHART_PALETTE["alert"],
                             text=[f"{v:.4f}" for v in df_disp["_ap_rand"]], textposition="outside"))
        fig.add_trace(go.Bar(name="Chia theo thời gian 80/20 (chuẩn)", x=df_disp["Mô hình"],
                             y=df_disp["_ap_chr"], marker_color=CHART_PALETTE["primary"],
                             text=[f"{v:.4f}" for v in df_disp["_ap_chr"]], textposition="outside"))
        render_chart(fig, height=280, margin={"l": 20, "r": 20, "t": 26, "b": 20},
                     barmode="group", yaxis={"title": "Average Precision (AP)", "range": [0, 0.82]},
                     legend={"orientation": "h", "y": 1.14})


def paysim_extended_results():
    """Render PaySim 600k shifted benchmark, CatBoost feature importance, and multi-seed stability."""
    f600 = load_report("paysim-ceiling-v1/fresh_600k_replay/fresh_600k_model_comparison")
    pcb = load_report("paysim_catboost_benchmark")
    ev = load_report("paysim-fraud-architecture-v1/event_models")

    tab_shift, tab_imp = st.tabs(["Kiểm chứng dịch chuyển 600.000 GD (4 FP/10k)", "Đặc trưng CatBoost & Ổn định đa hạt giống"])
    with tab_shift:
        if not f600.get("sets"):
            st.info("Chưa có tệp báo cáo fresh_600k_model_comparison.json.")
        else:
            model_labels = {
                "original_random_forest": "RF gốc (5 biến triển khai)",
                "lightgbm_event_only": "LightGBM (12 biến tiền GD)",
                "likelihood_expanded": "Likelihood trần mở rộng",
            }
            set_labels = {
                "original_fresh": "original_fresh (200k)",
                "expanded_fresh": "expanded_fresh (200k)",
                "stress_unseen": "stress_unseen (200k)",
            }
            rows = []
            for sk, slbl in set_labels.items():
                sdata = f600["sets"].get(sk, {})
                for mk, mlbl in model_labels.items():
                    md = sdata.get("models", {}).get(mk, {})
                    mb = md.get("at_matched_false_positives_diagnostic", {})
                    sv = md.get("at_saved_threshold", {})
                    if mb:
                        rows.append({
                            "Tập mô phỏng": slbl, "Mô hình": mlbl,
                            "AP": metric_score(md.get("average_precision"), 4),
                            "TP (ngưỡng lưu)": integer(sv.get("tp", 0)),
                            "FP (ngưỡng lưu)": integer(sv.get("fp", 0)),
                            "TP @4 FP/10k": integer(mb.get("tp", 0)),
                            "Recall @4 FP/10k": percent(mb.get("recall")),
                            "F1 @4 FP/10k": percent(mb.get("f1")),
                        })
            agg = f600.get("aggregate", {})
            for mk, mlbl in model_labels.items():
                mb = agg.get(mk, {}).get("at_matched_false_positives_diagnostic", {})
                sv = agg.get(mk, {}).get("at_saved_threshold", {})
                if mb:
                    p_v, r_v = mb.get("precision", 0), mb.get("recall", 0)
                    f1_v = (2 * p_v * r_v / (p_v + r_v)) if (p_v + r_v) else 0
                    rows.append({
                        "Tập mô phỏng": "TỔNG 600.000 GD (237 FP)", "Mô hình": mlbl,
                        "AP": "—", "TP (ngưỡng lưu)": integer(sv.get("tp", 0)),
                        "FP (ngưỡng lưu)": integer(sv.get("fp", 0)),
                        "TP @4 FP/10k": integer(mb.get("tp", 0)),
                        "Recall @4 FP/10k": percent(r_v), "F1 @4 FP/10k": percent(f1_v),
                    })
            with st.container(border=True):
                section("Đối chứng 600.000 giao dịch mô phỏng dịch chuyển (ngân sách 4 FP / 10.000 hợp lệ)",
                        "LightGBM 12 biến bắt 552 ca (+70,9% so với 323 ca của RF gốc) và tiệm cận trần lý thuyết (564 ca).")
                st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True, height=35 * (1 + len(rows)) + 4)
                agg_names, agg_tps = [], []
                for mk, mlbl in model_labels.items():
                    tp_val = agg.get(mk, {}).get("at_matched_false_positives_diagnostic", {}).get("tp")
                    if tp_val is not None:
                        agg_names.append(mlbl)
                        agg_tps.append(tp_val)
                if agg_names:
                    fig = go.Figure(go.Bar(x=agg_names, y=agg_tps, text=[integer(v) for v in agg_tps],
                                           textposition="outside",
                                           marker_color=[CHART_PALETTE["muted"], CHART_PALETTE["primary"], CHART_PALETTE["teal"]],
                                           width=0.42))
                    render_chart(fig, height=260, margin={"l": 20, "r": 20, "t": 24, "b": 20},
                                 yaxis={"title": "Tổng ca bắt đúng (TP @237 FP)", "range": [0, max(agg_tps) * 1.18]})

    with tab_imp:
        col_a, col_b = st.columns(2)
        with col_a:
            imp = pcb.get("catboost_feature_importance", {})
            if imp:
                with st.container(border=True):
                    section("Tầm quan trọng đặc trưng CatBoost (PaySim)",
                            "Biến tỷ lệ rút drain_ratio chiếm tới 67,41% trọng số quyết định.")
                    items = sorted(imp.items(), key=lambda x: x[1], reverse=True)
                    fig = go.Figure(go.Bar(
                        y=[FEATURE_LABELS.get(k, k) for k, _ in items],
                        x=[v for _, v in items], orientation="h",
                        text=[f"{v:.2f}%" for _, v in items], textposition="outside",
                        marker_color=CHART_PALETTE["primary"],
                    ))
                    render_chart(fig, height=260, margin={"l": 10, "r": 48, "t": 12, "b": 20},
                                 yaxis={"autorange": "reversed"},
                                 xaxis={"title": "Tỷ trọng (%)", "range": [0, 82]})
        with col_b:
            models_ev = ev.get("models", {})
            if models_ev:
                with st.container(border=True):
                    section("Ổn định đa hạt giống kiểm thử (event_models.json)",
                            f"Train seeds {ev.get('synthetic_train_seeds')} · Test seeds {ev.get('test_seeds')}.")
                    ev_rows = []
                    for mkey, mlbl in [("incumbent", "RF gốc (Incumbent)"), ("lightgbm_round_1", "LightGBM Round 1"),
                                       ("lightgbm_round_2", "LightGBM Round 2")]:
                        pol = (models_ev.get(mkey) or {}).get("1")
                        if not isinstance(pol, dict):
                            continue
                        sets = pol.get("sets", {})
                        ev_rows.append({
                            "Mô hình": mlbl,
                            "pay_test (TP/FP)": f"{sets.get('pay_test', {}).get('tp', 0)} / {sets.get('pay_test', {}).get('fp', 0)}",
                            "syn_test (seed 93704)": f"{sets.get('syn_test', {}).get('tp', 0)} TP (AP {metric_score(sets.get('syn_test', {}).get('ap'), 3)})",
                            "unseen (seed 93705)": f"{sets.get('unseen_test', {}).get('tp', 0)} TP (AP {metric_score(sets.get('unseen_test', {}).get('ap'), 3)})",
                            "orig_20k (seed 42)": f"{sets.get('original_20k', {}).get('tp', 0)} TP (AP {metric_score(sets.get('original_20k', {}).get('ap'), 3)})",
                        })
                    st.dataframe(pd.DataFrame(ev_rows), hide_index=True, use_container_width=True, height=160)


@st.cache_resource(max_entries=1, show_spinner=False)
def checkout_bundle(path, mtime_ns, size):
    return joblib.load(path)


@st.cache_resource(max_entries=1, show_spinner=False)
def champion_bundle(path, mtime_ns, size):
    return joblib.load(path)


def load_checkout_champion():
    path = MODEL_DIR / "checkout-pure-champion-v1" / "checkout_pure_champion.joblib"
    try:
        info = path.stat()
        return champion_bundle(path, info.st_mtime_ns, info.st_size)
    except (OSError, ImportError, ValueError):
        return None


def score_checkout_champion(row_dict, champ):
    """Run live 8-Backbone Champion inference gracefully; returns (score, flag, comp_dict, error_msg)."""
    if champ is None:
        return None, None, None, "Chưa tìm thấy tệp gói checkout_pure_champion.joblib."
    try:
        from scripts.checkout_pure_champion import score_checkout_pure
        scores, flags, comp = score_checkout_pure(pd.DataFrame([row_dict]), champ, workers=1)
        return float(scores[0]), bool(flags[0]), {k: float(v[0]) for k, v in comp.items()}, None
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        return None, None, None, f"Môi trường chạy hiện tại chưa đủ thư viện cho 8-Backbone ({type(exc).__name__})."


def checkout_manual_input(bundle):
    defaults = bundle.get("examples", {}).get("normal", {})
    moment = utc_timestamp(defaults["transaction_time"]) if defaults else datetime.now(timezone.utc)
    with st.form("checkout-prediction"):
        a, b, c = st.columns(3)
        values: dict[str, Any] = {
            "amount": a.number_input("Số tiền", min_value=0.0, value=float(defaults.get("amount") or 0), step=0.01),
            "account_age_days": b.number_input("Tuổi tài khoản (ngày)", min_value=0, value=int(defaults.get("account_age_days") or 0)),
            "total_transactions_user": c.number_input("Tổng số giao dịch của tài khoản", min_value=0,
                                                       value=int(defaults.get("total_transactions_user") or 0)),
            "shipping_distance_km": a.number_input("Khoảng cách giao hàng (km)", min_value=0.0,
                                                   value=float(defaults.get("shipping_distance_km") or 0), step=0.01),
            "avg_amount_user": b.number_input("Số tiền giao dịch trung bình", min_value=0.0,
                                               value=float(defaults.get("avg_amount_user") or 0), step=0.01),
        }
        day = c.date_input("Ngày giao dịch (UTC)", value=moment.date())
        time = c.time_input("Giờ giao dịch (UTC)", value=moment.time(), step=60)
        values["transaction_time"] = datetime.combine(day, time, tzinfo=timezone.utc).isoformat()

        categories = ("Quốc gia giao dịch", "Quốc gia phát hành thẻ", "Kênh giao dịch", "Danh mục người bán")
        for column, key, label, options in zip(st.columns(4), CHECKOUT_CATEGORICAL, categories, bundle["categories"]):
            index = options.index(defaults[key]) if key in defaults and defaults[key] in options else 0
            values[key] = column.selectbox(label, options, index=index,
                                           format_func=lambda value: value if value is not None else "Chưa rõ")
        for column, (key, label) in zip(st.columns(4), (
            ("promo_used", "Có dùng khuyến mãi"), ("avs_match", "AVS khớp"),
            ("cvv_result", "CVV đạt"), ("three_ds_flag", "Có dùng 3D Secure"),
        )):
            values[key] = int(column.checkbox(label, value=bool(defaults.get(key))))
        return values if st.form_submit_button("Chấm điểm tất cả mô hình (3 cơ sở + Champion 8-Backbone)", type="primary") else None


def checkout_demo(bundle, champ=None):
    examples = bundle.get("examples", {})
    mode = st.radio("Nguồn giao dịch thử", ["Mẫu kiểm thử", "Nhập giao dịch"] if examples else ["Nhập giao dịch"],
                    horizontal=True)
    if mode == "Mẫu kiểm thử":
        labels = {"fraud": "Giao dịch gian lận", "normal": "Giao dịch bình thường", "disagreement": "Các mô hình bất đồng"}
        sample = st.selectbox("Chọn mẫu", list(examples), format_func=lambda v: labels.get(v, str(v)))
        row = examples[sample]
        label = "Gian lận" if row["is_fraud"] else "Bình thường"
        st.caption(f"Mã giao dịch {row['transaction_id']} · Nhãn dataset {label} · Số tiền {decimal(row['amount'], 2)}")
    else:
        row = checkout_manual_input(bundle)
        if row is None:
            return
    try:
        scores = checkout_comparison_scores(bundle, pd.DataFrame([row]))
    except (ImportError, ValueError, RuntimeError):
        st.error("Không chấm được giao dịch. Kiểm tra dữ liệu đầu vào và môi trường chạy mô hình Checkout.")
        return

    c_score, c_flag, c_comp, c_err = score_checkout_champion(row, champ)
    cols = st.columns(4)
    for column, (key, label) in zip(cols[:3], CHECKOUT_MODEL_NAMES.items()):
        score = float(scores[key][0])
        column.metric(label, percent(score))
        column.caption(f"Ngưỡng cảnh báo: {percent(bundle['threshold'])}")
        column.write("**Có cảnh báo**" if score >= bundle["threshold"] else "Không có cảnh báo")
    if c_score is not None and champ is not None:
        cols[3].metric("Champion 8-Backbone", percent(c_score))
        cols[3].caption(f"Ngưỡng cảnh báo: {percent(champ['threshold'])}")
        cols[3].write("**Có cảnh báo**" if c_flag else "Không có cảnh báo")
    else:
        cols[3].metric("Champion 8-Backbone", "—")
        cols[3].caption(c_err)

    if c_comp and champ is not None:
        meta = champ.get("meta", {})
        w_raw = meta.get("weights", [])
        w_tot = sum(w_raw) or 1.0
        weights = {k: float(w) / w_tot for k, w in zip(meta.get("backbone_order", []), w_raw)} or meta.get("backbones", {})
        ordered = sorted(c_comp.items(), key=lambda item: weights.get(item[0], 0), reverse=True)
        names = [f"{BACKBONE_LABELS.get(k, k)} ({weights.get(k, 0) * 100:.1f}%)" for k, _ in ordered]
        vals = [v * 100 for _, v in ordered]
        fig = go.Figure(go.Bar(
            y=names, x=vals, orientation="h",
            text=[f"{v:.2f}%" for v in vals], textposition="outside",
            marker_color=[CHART_PALETTE["alert"] if v >= champ["threshold"] * 100 else CHART_PALETTE["primary"] for v in vals],
        ))
        fig.add_vline(x=champ["threshold"] * 100, line_dash="dash", line_color="#111827",
                      annotation_text=f"Ngưỡng {champ['threshold'] * 100:.1f}%")
        render_chart(fig, height=290, margin={"l": 10, "r": 55, "t": 24, "b": 24},
                     yaxis={"autorange": "reversed"},
                     xaxis={"title": "Xác suất gian lận từng nhánh Backbone (%)", "range": [0, 114]})


def checkout_results():
    path = MODEL_DIR / "checkout.joblib"
    bundle = {}
    try:
        info = path.stat()
        bundle = checkout_bundle(path, info.st_mtime_ns, info.st_size)
    except FileNotFoundError:
        pass
    except (OSError, ImportError, ValueError):
        st.warning("Không mở được gói mô hình Ecommerce Checkout.")

    champ = load_checkout_champion()
    report = bundle.get("evaluation") or load_report("checkout_metrics")
    champ_report = load_report("checkout-pure-champion-v1/checkout_pure_champion_report")
    ens_report = load_report("checkout-ensemble-v1/checkout_ensemble_report")
    wf_report = load_report("checkout-ensemble-v1/checkout_ensemble_guardrail_report")

    metrics = report.get("metrics", {})
    chrono = champ_report.get("chronological_test_comparison", {})
    best_champ = chrono.get("pure_champion_at_max_f1_val_threshold", {})
    best_op = best_champ.get("operating_point", {})
    lgb_m = metrics.get("lightgbm", {})

    if best_op or lgb_m:
        metric_grid([
            ("Champion 8-Backbone F1", percent(best_op.get("f1")),
             f"AP {metric_score(best_champ.get('average_precision'), 5)} · {integer(best_op.get('tp', 0))} TP / {integer(best_op.get('fp', 0))} FP", "accent"),
            ("LightGBM (luồng Spark) F1", percent(lgb_m.get("f1")),
             f"{integer(lgb_m.get('tp', 0))} TP / {integer(lgb_m.get('fp', 0))} FP @ ngưỡng 0,50", ""),
            ("Hiệu chuẩn LogLoss", metric_score(best_champ.get("log_loss"), 5),
             "Giảm từ 0,03144 (RF cũ) xuống 0,02596", ""),
            ("ROC-AUC (8-Backbone)", metric_score(best_champ.get("roc_auc"), 5),
             "Tập test 59.939 GD (1.309 gian lận)", ""),
        ])

    tab_try, tab_champ, tab_ens, tab_hold = st.tabs([
        "Chấm thử trực tiếp (Cơ sở + 8-Backbone)",
        "Tiến trình mô hình & 8 nhánh Backbone",
        "MLP Soup, lát 3DS & Walk-Forward",
        "Kiểm chứng độc lập 2 tập 60.000 GD",
    ])

    with tab_try:
        with st.container(border=True):
            section("Chấm thử một giao dịch Checkout",
                    "Chấm đồng thời 3 mô hình cơ sở (Decision Tree, Random Forest, LightGBM) và tổ hợp Champion 8-Backbone (kèm điểm từng nhánh).")
            if set(bundle.get("comparison_models", {})) == {"decision_tree", "random_forest"}:
                checkout_demo(bundle, champ)
            else:
                st.info("Hãy huấn luyện gói Checkout có đủ ba mô hình để chấm thử trên dashboard.")

    with tab_champ:
        if chrono:
            evo_order = [
                ("legacy_decision_tree", "Decision Tree (0,50)"),
                ("legacy_random_forest_plus_spark_rule", "Random Forest cũ (0,50)"),
                ("legacy_lightgbm", "LightGBM (luồng Spark, 0,50)"),
                ("prior_ensemble_60_40_reproduced", "Ensemble 60/40 (tái lập)"),
                ("prior_6backbone_champion", "Champion 6-Backbone cũ"),
                ("pure_champion_at_guardrail_val_threshold", "Champion 8-Backbone (Guardrail)"),
                ("pure_champion_at_strict_34fp_val_threshold", "Champion 8-Backbone (Strict)"),
                ("pure_champion_at_max_f1_val_threshold", "Champion 8-Backbone (Max-F1)"),
            ]
            evo_rows = []
            for key, lbl in evo_order:
                item = chrono.get(key)
                if not item:
                    continue
                op = item.get("operating_point", {})
                mp = item.get("matched_false_positives", {})
                evo_rows.append({
                    "Thế hệ mô hình": lbl,
                    "AP": metric_score(item.get("average_precision"), 5),
                    "ROC-AUC": metric_score(item.get("roc_auc"), 5),
                    "LogLoss": metric_score(item.get("log_loss"), 5),
                    "Precision": percent(op.get("precision")),
                    "Recall": percent(op.get("recall")),
                    "F1": percent(op.get("f1")),
                    "TP / FP": f"{integer(op.get('tp', 0))} / {integer(op.get('fp', 0))}",
                    "TP @47 FP": integer(mp.get("47_fp", {}).get("tp", 0)) if mp.get("47_fp") else "—",
                })
            with st.container(border=True):
                section("Tiến trình nâng cao hiệu năng trên Ecommerce Checkout (59.939 GD test)",
                        "Champion 8-Backbone tăng +3,14 đpt F1, bắt thêm 47 ca đúng và giảm 21 báo nhầm so với LightGBM đơn lẻ.")
                st.dataframe(pd.DataFrame(evo_rows), hide_index=True, use_container_width=True,
                             height=35 * (1 + len(evo_rows)) + 4)

            weights = champ_report.get("meta_ensemble", {}).get("backbones", {})
            bb_rows = []
            for bk, w in sorted(weights.items(), key=lambda x: x[1], reverse=True):
                item = chrono.get(f"backbone_{bk}", {})
                op = item.get("operating_point", {})
                bb_rows.append({
                    "Nhánh Backbone": BACKBONE_LABELS.get(bk, bk),
                    "Trọng số": percent(w),
                    "AP": metric_score(item.get("average_precision"), 5),
                    "ROC-AUC": metric_score(item.get("roc_auc"), 5),
                    "LogLoss": metric_score(item.get("log_loss"), 5),
                    "F1": percent(op.get("f1")),
                    "_ll": float(item.get("log_loss") or 0),
                })
            with st.container(border=True):
                section("8 mô hình thành phần & Hiệu chuẩn xác suất (LogLoss)",
                        "Bao gồm Empirical-Bayes nhân quả, 4 họ GBDT, Random Forest V3 và mạng học sâu PLR-ResNet-GLU thuần NumPy.")
                df_bb = pd.DataFrame(bb_rows)
                st.dataframe(df_bb.drop(columns=["_ll"]), hide_index=True, use_container_width=True,
                             height=35 * (1 + len(df_bb)) + 4)
                ll_pairs = [
                    ("RF cũ", chrono.get("legacy_random_forest_plus_spark_rule", {}).get("log_loss")),
                    ("Decision Tree", chrono.get("legacy_decision_tree", {}).get("log_loss")),
                    ("LightGBM Spark", chrono.get("legacy_lightgbm", {}).get("log_loss")),
                    ("Ensemble 60/40", chrono.get("prior_ensemble_60_40_reproduced", {}).get("log_loss")),
                    ("PLR-ResNet-GLU", chrono.get("backbone_neural_plr_resnet", {}).get("log_loss")),
                    ("Champion 8-Backbone", best_champ.get("log_loss")),
                    ("Empirical-Bayes nhân quả", chrono.get("backbone_generative_eb_causal", {}).get("log_loss")),
                ]
                ll_pairs = [(k, v) for k, v in ll_pairs if v is not None]
                if ll_pairs:
                    bar_colors = [CHART_PALETTE["muted"], CHART_PALETTE["secondary"], "#64748b",
                                  "#475569", "#334155", CHART_PALETTE["primary"], CHART_PALETTE["teal"]]
                    fig = go.Figure(go.Bar(
                        y=[k for k, _ in ll_pairs], x=[v for _, v in ll_pairs], orientation="h",
                        text=[f"{v:.5f}" for _, v in ll_pairs], textposition="outside",
                        marker_color=bar_colors[:len(ll_pairs)],
                    ))
                    render_chart(fig, height=265, margin={"l": 10, "r": 62, "t": 14, "b": 24},
                                 yaxis={"autorange": "reversed"},
                                 xaxis={"title": "LogLoss (thấp hơn = hiệu chuẩn tốt hơn)", "range": [0.022, 0.034]})
        elif metrics:
            with st.container(border=True):
                section("Benchmark 3 mô hình cơ sở Ecommerce Checkout")
                st.dataframe(pd.DataFrame([
                    {"Mô hình": label, "Precision": percent(metrics[key]["precision"]),
                     "Recall": percent(metrics[key]["recall"]), "F1": percent(metrics[key]["f1"]),
                     "Bắt đúng": metrics[key]["tp"], "Báo nhầm": metrics[key]["fp"], "Bỏ sót": metrics[key]["fn"]}
                    for key, label in CHECKOUT_MODEL_NAMES.items() if key in metrics
                ]), hide_index=True, use_container_width=True)

    with tab_ens:
        ens_models = ens_report.get("models", {})
        if ens_models:
            e_labels = {
                "neural_single": "MLP đơn lẻ (1 mạng)",
                "neural_uniform_soup": "MLP Uniform Soup (4 seed)",
                "neural_greedy_soup": "MLP Greedy Soup (4 seed)",
                "neural_probability_ensemble": "MLP Probability Ensemble",
                "lightgbm_comparable": "LightGBM (hiệu chỉnh Val)",
                "random_forest": "Random Forest (hiệu chỉnh Val)",
                "lightgbm_rich": "LightGBM đặc trưng giàu",
                "catboost": "CatBoost đặc trưng giàu",
                "uniform_tree_ensemble": "Tổ hợp cây đều",
                "weighted_score_ensemble": "Tổ hợp cây có trọng số",
                "logistic_stacking": "Logistic Stacking (meta)",
            }
            e_rows = []
            for mk, mlbl in e_labels.items():
                md = ens_models.get(mk, {}).get("test", {})
                op = md.get("at_operating_cutoff", {})
                mfp = md.get("matched_fp_diagnostic", {})
                if op:
                    e_rows.append({
                        "Cấu hình mô hình": mlbl,
                        "AP": metric_score(md.get("test_average_precision"), 5),
                        "ROC-AUC": metric_score(md.get("test_roc_auc"), 5),
                        "Precision": percent(op.get("precision")),
                        "Recall": percent(op.get("recall")),
                        "F1": percent(op.get("f1")),
                        "TP @69 FP": integer(mfp.get("tp", 0)),
                    })
            with st.container(border=True):
                section("Đối chứng 11 cấu hình (MLP Soup 4 seed vs GBDT & Stacking)",
                        f"MLP Soup tinh chỉnh trên 4 seed {ens_report.get('soup', {}).get('fine_tune_seeds', [])} "
                        "(AP 0,761–0,766), thấp hơn họ cây (~0,854) và PLR-ResNet-GLU (0,86161).")
                st.dataframe(pd.DataFrame(e_rows), hide_index=True, use_container_width=True,
                             height=35 * (1 + len(e_rows)) + 4)

        wf = wf_report.get("walk_forward", {})
        if wf:
            wf_rows = []
            for fk, flbl in [("earlier", "Lát sớm (T6–T7/2024, 29.969 GD)"), ("middle", "Lát giữa (T8/2024, 29.970 GD)")]:
                fm = wf.get(fk, {}).get("models", {})
                lgb_t = fm.get("lightgbm", {}).get("test", {})
                ens_t = fm.get("ensemble", {}).get("test", {})
                if lgb_t and ens_t:
                    wf_rows.append({
                        "Lát thời gian": flbl,
                        "LightGBM F1": percent(lgb_t.get("f1")),
                        "LightGBM (TP/FP)": f"{lgb_t.get('tp', 0)} / {lgb_t.get('fp', 0)}",
                        "Ensemble 60/40 F1": percent(ens_t.get("f1")),
                        "Ensemble (TP/FP)": f"{ens_t.get('tp', 0)} / {ens_t.get('fp', 0)}",
                        "Chênh lệch F1": f"+{(ens_t.get('f1', 0) - lgb_t.get('f1', 0)) * 100:.2f} đpt",
                        "_lgb": lgb_t.get("f1", 0) * 100, "_ens": ens_t.get("f1", 0) * 100,
                    })
            if best_op and lgb_m:
                wf_rows.append({
                    "Lát thời gian": "Holdout cuối (T9/2024+, 59.939 GD)",
                    "LightGBM F1": percent(lgb_m.get("f1")),
                    "LightGBM (TP/FP)": f"{lgb_m.get('tp', 0)} / {lgb_m.get('fp', 0)}",
                    "Ensemble 60/40 F1": percent(chrono.get("prior_ensemble_60_40_reproduced", {}).get("operating_point", {}).get("f1")),
                    "Ensemble (TP/FP)": "957 / 49 (8-BB: 974 / 48)",
                    "Chênh lệch F1": f"+{(best_op.get('f1', 0) - lgb_m.get('f1', 0)) * 100:.2f} đpt (8-BB)",
                    "_lgb": lgb_m.get("f1", 0) * 100,
                    "_ens": chrono.get("prior_ensemble_60_40_reproduced", {}).get("operating_point", {}).get("f1", 0) * 100,
                })
            with st.container(border=True):
                section("Độ ổn định theo 3 lát thời gian Walk-Forward (ngân sách 8 FP / 10.000 hợp lệ)",
                        "Mỗi lát huấn luyện lại toàn bộ mô hình chỉ dùng dữ liệu cũ hơn cửa sổ test tương ứng.")
                df_wf = pd.DataFrame(wf_rows)
                st.dataframe(df_wf.drop(columns=["_lgb", "_ens"]), hide_index=True, use_container_width=True, height=150)

    with tab_hold:
        holds = champ_report.get("fresh_synthetic_holdouts", {})
        if not holds:
            st.info("Chưa có dữ liệu kiểm chứng 2 tập sinh mới 60.000 dòng.")
        else:
            h_models = [
                ("legacy_rf", "Random Forest cũ"),
                ("prior_ensemble_60_40", "Ensemble 60/40"),
                ("prior_6backbone_champion", "Champion 6-Backbone"),
                ("pure_champion_8backbone", "Champion 8-Backbone"),
            ]
            h_rows = []
            for hk, hlbl in [("fresh_synthetic_iid_60k", "IID 60k (seed 99001)"),
                             ("fresh_synthetic_boundary_shift_60k", "Dịch chuyển biên 60k (seed 99002)")]:
                hd = holds.get(hk, {})
                for mk, mlbl in h_models:
                    md = hd.get(mk, {})
                    mb = md.get("matched_budget", {})
                    if mb:
                        h_rows.append({
                            "Tập kiểm chứng độc lập": hlbl, "Thế hệ mô hình": mlbl,
                            "AP": metric_score(md.get("ap"), 5),
                            "Precision (@46 FP)": percent(mb.get("precision")),
                            "Recall (@46 FP)": percent(mb.get("recall")),
                            "F1 (@46 FP)": percent(mb.get("f1")),
                            "TP / FN": f"{integer(mb.get('tp', 0))} / {integer(mb.get('fn', 0))}",
                        })
            with st.container(border=True):
                section("Kiểm chứng ngoại tuyến trên hai tập sinh tổng hợp mới 60.000 dòng (ngân sách 46 FP)",
                        "Champion 8-Backbone đạt AP cao nhất trên cả IID (0,89203) lẫn Dịch chuyển biên (0,90747).")
                st.dataframe(pd.DataFrame(h_rows), hide_index=True, use_container_width=True,
                             height=35 * (1 + len(h_rows)) + 4)


def external_benchmark_results():
    """Render IEEE-CIS/Vesta (590k) and SynSEPA (1.84M) offline validation benchmarks."""
    ie_pr = load_report("ieee_cis_precision_recall_target")
    ie_hist = load_report("ieee_cis_card_history_target")
    sepa = load_report("transfer_history/benchmark")

    tab_ie, tab_sepa = st.tabs(["IEEE-CIS / Vesta (590.540 GD)", "SynSEPA (1.839.560 GD)"])
    with tab_ie:
        exps = ie_pr.get("experiments", {})
        hexps = ie_hist.get("experiments", {})
        if not exps:
            st.info("Chưa có tệp báo cáo IEEE-CIS/Vesta.")
        else:
            rows = []
            for key, lbl in [("basic", "LightGBM cơ bản (4 biến)"),
                             ("payment_device", "LightGBM thanh toán & thiết bị (18 biến)"),
                             ("vesta_extended", "LightGBM Vesta đầy đủ (433 biến)")]:
                item = exps.get(key, {})
                t = item.get("test", {})
                f1_m = t.get("at_validation_f1_threshold", {})
                if f1_m:
                    rows.append({
                        "Cấu hình IEEE-CIS": lbl, "Số biến": item.get("feature_count"),
                        "AP (Test)": metric_score(t.get("average_precision"), 4),
                        "Precision": percent(f1_m.get("precision")), "Recall": percent(f1_m.get("recall")),
                        "F1": percent(f1_m.get("f1")),
                        "TP / FP / FN": f"{integer(f1_m.get('tp', 0))} / {integer(f1_m.get('fp', 0))} / {integer(f1_m.get('fn', 0))}",
                        "_ap": float(t.get("average_precision") or 0), "_f1": float(f1_m.get("f1") or 0) * 100,
                    })
            ch = hexps.get("vesta_plus_card_history", {})
            if ch:
                f1_m = ch.get("test_at_validation_f1_threshold", {})
                rows.append({
                    "Cấu hình IEEE-CIS": "LightGBM Vesta + 10 biến lịch sử thẻ", "Số biến": ch.get("feature_count"),
                    "AP (Test)": metric_score(ch.get("test_average_precision"), 4),
                    "Precision": percent(f1_m.get("precision")), "Recall": percent(f1_m.get("recall")),
                    "F1": percent(f1_m.get("f1")),
                    "TP / FP / FN": f"{integer(f1_m.get('tp', 0))} / {integer(f1_m.get('fp', 0))} / {integer(f1_m.get('fn', 0))}",
                    "_ap": float(ch.get("test_average_precision") or 0), "_f1": float(f1_m.get("f1") or 0) * 100,
                })
            ref_h = hexps.get("vesta_reference", {})
            for diag_key, dlbl in [
                ("test_at_validation_fpr_threshold", "Vesta 433 biến @khóa FPR 0,17%"),
                ("test_diagnostic_target_precision", "Vesta 433 biến @ép Precision ≥ 96,4%"),
                ("test_diagnostic_target_recall", "Vesta 433 biến @ép Recall ≥ 96,6%"),
            ]:
                dm = ref_h.get(diag_key, {})
                if dm:
                    rows.append({
                        "Cấu hình IEEE-CIS": dlbl, "Số biến": 433,
                        "AP (Test)": metric_score(ref_h.get("test_average_precision"), 4),
                        "Precision": percent(dm.get("precision")), "Recall": percent(dm.get("recall")),
                        "F1": percent(dm.get("f1")),
                        "TP / FP / FN": f"{integer(dm.get('tp', 0))} / {integer(dm.get('fp', 0))} / {integer(dm.get('fn', 0))}",
                        "_ap": None, "_f1": None,
                    })
            with st.container(border=True):
                section("Đối chứng độ giàu đặc trưng trên IEEE-CIS / Vesta (Test 88.581 GD, 3.083 gian lận)",
                        "Độ giàu đặc trưng (4 → 433 biến) quyết định trần hiệu năng (AP 0,1279 → 0,5255) và cho thấy không thể đạt đồng thời Precision ≥ 96,4% và Recall ≥ 96,6%.")
                df_ie = pd.DataFrame(rows)
                st.dataframe(df_ie.drop(columns=["_ap", "_f1"]), hide_index=True, use_container_width=True,
                             height=35 * (1 + len(df_ie)) + 4)
                df_plot = df_ie[df_ie["_ap"].notna()]
                if not df_plot.empty:
                    fig = go.Figure()
                    fig.add_trace(go.Bar(name="AP (%)", x=df_plot["Cấu hình IEEE-CIS"], y=df_plot["_ap"] * 100,
                                         marker_color=CHART_PALETTE["primary"], text=[f"{v*100:.1f}%" for v in df_plot["_ap"]], textposition="outside"))
                    fig.add_trace(go.Bar(name="F1 (%)", x=df_plot["Cấu hình IEEE-CIS"], y=df_plot["_f1"],
                                         marker_color=CHART_PALETTE["teal"], text=[f"{v:.1f}%" for v in df_plot["_f1"]], textposition="outside"))
                    render_chart(fig, height=280, margin={"l": 20, "r": 20, "t": 26, "b": 20},
                                 barmode="group", yaxis={"title": "Phần trăm (%)", "range": [0, 68]},
                                 legend={"orientation": "h", "y": 1.14})

    with tab_sepa:
        sm = sepa.get("metrics", {})
        if not sm:
            st.info("Chưa có tệp báo cáo SynSEPA.")
        else:
            s_rows = []
            for mk, mlbl in [("event", "CatBoost sự kiện (3 biến)"), ("event_plus_history", "CatBoost + lịch sử chuyển khoản (6 biến)")]:
                md = sm.get(mk, {})
                val_m = md.get("validation", {})
                tst = md.get("synsepa_test", {})
                tst_m = tst.get("validation_threshold", {})
                if val_m:
                    s_rows.append({
                        "Cấu hình SynSEPA": f"{mlbl} — Validation (T9–T10)",
                        "Precision": percent(val_m.get("precision")), "Recall": percent(val_m.get("recall")),
                        "F1": percent(val_m.get("f1")), "AP": "—",
                        "TP / FP / FN": f"{integer(val_m.get('tp', 0))} / {integer(val_m.get('fp', 0))} / {integer(val_m.get('fn', 0))}",
                    })
                if tst_m:
                    s_rows.append({
                        "Cấu hình SynSEPA": f"{mlbl} — Test (T11–T12)",
                        "Precision": percent(tst_m.get("precision")), "Recall": percent(tst_m.get("recall")),
                        "F1": percent(tst_m.get("f1")), "AP": metric_score(tst.get("average_precision"), 4),
                        "TP / FP / FN": f"{integer(tst_m.get('tp', 0))} / {integer(tst_m.get('fp', 0))} / {integer(tst_m.get('fn', 0))}",
                    })
            with st.container(border=True):
                section("Kiểm chứng chuyển khoản SynSEPA (1.839.560 GD; Test 308.145 GD, 2.934 gian lận)",
                        "Trên Validation, biến lịch sử tăng Recall gấp đôi (19,35% → 39,74%), nhưng trên Test Recall tụt về < 1% do 2.880/2.934 ca thuộc 3 thủ đoạn lừa đảo xã hội hoàn toàn mới (CEO, impersonation, invoice — bắt 0 ca).")
                st.dataframe(pd.DataFrame(s_rows), hide_index=True, use_container_width=True, height=185)


def multisource_results():
    """Render Baseline vs 60/40 Ensemble across all 4 datasets at matched 8/25/50 FP per 10k legit."""
    report = load_report("multisource-ensemble-v1/multisource_summary")
    datasets = report.get("datasets", {})
    if not datasets:
        st.info("Chưa có tệp báo cáo multisource_summary.json.")
        return
    budget = st.radio("Ngân sách cảnh báo nhầm cố định (FP / 10.000 giao dịch hợp lệ)",
                      ["8", "25", "50"], horizontal=True, format_func=lambda b: f"{b} FP / 10.000 hợp lệ")
    ds_labels = {
        "checkout": "Ecommerce Checkout (59.939 GD; 1.309 fraud)",
        "paysim": "PaySim tiền giao dịch (43.550 GD; 1.600 fraud)",
        "fraud_ecommerce": "Fraud Ecommerce (22.667 GD; 1.034 fraud)",
        "ieee_vesta": "IEEE-CIS / Vesta (88.581 GD; 3.083 fraud)",
    }
    rows = []
    for dk, dlbl in ds_labels.items():
        dd = datasets.get(dk, {})
        bd = dd.get("same_fp_budgets", {}).get(budget, {})
        if not bd:
            continue
        base_tp = bd.get("baseline", 0)
        fix_tp = bd.get("fixed_ensemble", 0)
        tun_tp = bd.get("tuned_ensemble", 0)
        diff = fix_tp - base_tp
        rows.append({
            "Bộ dữ liệu": dlbl,
            "Mô hình cơ sở": BASELINE_LABELS.get(dd.get("baseline"), dd.get("baseline", "—")),
            "Số FP cố định": integer(bd.get("fp", 0)),
            "Baseline (TP)": integer(base_tp),
            "Tổ hợp cố định 60/40 (TP)": integer(fix_tp),
            "Tổ hợp tinh chỉnh (TP)": integer(tun_tp),
            "Chênh lệch (60/40 − Base)": f"{'+' if diff > 0 else ''}{diff}",
            "_base": base_tp, "_fix": fix_tp, "_tun": tun_tp,
            "_short": dk.replace("_", " ").title(),
        })
    with st.container(border=True):
        section("Đối chứng Baseline vs Tổ hợp xuyên suốt cả 4 bộ dữ liệu chuẩn (không dùng luật / blacklist)",
                "Kết quả chứng minh không tồn tại một công thức tổ hợp duy nhất thắng trên mọi miền: tổ hợp vượt mạnh trên Checkout, hòa bão hòa trên PaySim, nhưng thua LightGBM đơn lẻ trên IEEE-CIS.")
        df_ms = pd.DataFrame(rows)
        st.dataframe(df_ms.drop(columns=["_base", "_fix", "_tun", "_short"]), hide_index=True,
                     use_container_width=True, height=35 * (1 + len(df_ms)) + 4)
        max_y = max(df_ms[["_base", "_fix", "_tun"]].max().max(), 10)
        fig = go.Figure()
        fig.add_trace(go.Bar(name="Mô hình cơ sở (Baseline)", x=df_ms["_short"], y=df_ms["_base"],
                             marker_color=CHART_PALETTE["muted"], text=[integer(v) for v in df_ms["_base"]], textposition="outside"))
        fig.add_trace(go.Bar(name="Tổ hợp cố định 60/40", x=df_ms["_short"], y=df_ms["_fix"],
                             marker_color=CHART_PALETTE["primary"], text=[integer(v) for v in df_ms["_fix"]], textposition="outside"))
        fig.add_trace(go.Bar(name="Tổ hợp tinh chỉnh", x=df_ms["_short"], y=df_ms["_tun"],
                             marker_color=CHART_PALETTE["teal"], text=[integer(v) for v in df_ms["_tun"]], textposition="outside"))
        render_chart(fig, height=300, margin={"l": 20, "r": 20, "t": 30, "b": 20},
                     barmode="group", yaxis={"title": f"Số ca gian lận bắt đúng (TP @{budget} FP/10k)", "range": [0, max_y * 1.22]},
                     legend={"orientation": "h", "y": 1.14})


def render_shap_sandbox(source):
    """Interactive single-transaction scoring + verified TreeSHAP explanation for PaySim / Fraud Ecommerce."""
    from scripts.fraud_features import scores as compute_scores

    path = MODEL_DIR / f"{source}.joblib"
    if not path.is_file():
        st.info(f"Chưa tìm thấy tệp gói {source}.joblib.")
        return
    bundle = load_challenger(path, path.stat().st_mtime_ns)
    with st.container(border=True):
        section(f"Chấm thử trực tiếp & Giải thích TreeSHAP ({source_label(source)})",
                "Chấm đồng thời Random Forest + Autoencoder (kèm XGBoost đối chiếu nếu có) và phân rã đóng góp từng đặc trưng bằng TreeSHAP (sai số < 10⁻⁶).")
        if source == "paysim":
            presets = {
                "drain": ("Mẫu gian lận rút cạn tài khoản (TRANSFER 181.000)",
                          {"type": "TRANSFER", "amount": 181000.0, "oldbalanceOrg": 181000.0, "oldbalanceDest": 0.0}),
                "partial": ("Mẫu rút một phần số dư (CASH_OUT 45.000 / 250.000)",
                            {"type": "CASH_OUT", "amount": 45000.0, "oldbalanceOrg": 250000.0, "oldbalanceDest": 120000.0}),
                "normal": ("Mẫu chuyển khoản hợp lệ nhỏ (TRANSFER 3.500 / 92.000)",
                           {"type": "TRANSFER", "amount": 3500.0, "oldbalanceOrg": 92000.0, "oldbalanceDest": 48000.0}),
                "custom": ("Tự nhập thông số giao dịch", None),
            }
            choice = st.selectbox("Chọn kịch bản kiểm thử PaySim", list(presets), format_func=lambda k: presets[k][0], key="ps_shap_preset")
            preset_row = presets[choice][1]
            if preset_row is not None:
                row: dict[str, Any] = dict(preset_row)
            else:
                c1, c2, c3, c4 = st.columns(4)
                row = {
                    "type": c1.selectbox("Loại giao dịch", ["TRANSFER", "CASH_OUT"], format_func=lambda v: TYPES.get(v, str(v))),
                    "amount": c2.number_input("Số tiền", min_value=0.0, value=181000.0, step=1000.0),
                    "oldbalanceOrg": c3.number_input("Số dư trước bên gửi", min_value=0.0, value=181000.0, step=1000.0),
                    "oldbalanceDest": c4.number_input("Số dư trước bên nhận", min_value=0.0, value=0.0, step=1000.0),
                }
            rule_hit = (row["type"] in ("TRANSFER", "CASH_OUT") and float(row["oldbalanceOrg"]) > 0
                        and abs(float(row["amount"]) - float(row["oldbalanceOrg"])) < 0.005)
        else:
            presets = {
                "reuse": ("Mẫu gian lận: thiết bị tái sử dụng & mua ngay sau đăng ký (1 giây)",
                          {"amount": 58.0, "account_age_seconds": 1.0, "device_previous_purchases": 3,
                           "traffic_source": "Ads", "browser": "Chrome"}),
                "normal": ("Mẫu hợp lệ: tài khoản 45 ngày, thiết bị mới lần đầu",
                           {"amount": 34.0, "account_age_seconds": 3888000.0, "device_previous_purchases": 0,
                            "traffic_source": "SEO", "browser": "Safari"}),
                "custom": ("Tự nhập thông số giao dịch", None),
            }
            choice = st.selectbox("Chọn kịch bản kiểm thử Fraud Ecommerce", list(presets), format_func=lambda k: presets[k][0], key="ec_shap_preset")
            preset_row = presets[choice][1]
            if preset_row is not None:
                row = dict(preset_row)
            else:
                c1, c2, c3, c4, c5 = st.columns(5)
                row = {
                    "amount": c1.number_input("Giá trị đơn ($)", min_value=1.0, value=58.0, step=1.0),
                    "account_age_seconds": c2.number_input("Tuổi TK (giây)", min_value=0.0, value=1.0, step=60.0),
                    "device_previous_purchases": c3.number_input("Lượt mua trước trên TB", min_value=0, value=2, step=1),
                    "traffic_source": c4.selectbox("Nguồn truy cập", ["Ads", "SEO", "Direct"]),
                    "browser": c5.selectbox("Trình duyệt", ["Chrome", "Safari", "FireFox", "IE", "Opera"]),
                }
            rule_hit = int(row["device_previous_purchases"]) > 0

        pred = compute_scores(bundle, pd.DataFrame([row]))
        rf_score = float(pred["random_forest"][0])
        ae_score = float(pred["autoencoder"][0])
        rf_th = float(bundle["thresholds"]["random_forest"])
        ae_th = float(bundle["thresholds"]["autoencoder"])

        cols = st.columns(4 if source == "ecommerce" else 3)
        cols[0].metric("Điểm Random Forest", percent(rf_score))
        cols[0].caption(f"Ngưỡng cảnh báo: {percent(rf_th)}")
        cols[0].write("**Có cảnh báo**" if rf_score >= rf_th else "Không có cảnh báo")

        cols[1].metric("Sai số tái tạo Autoencoder", metric_score(ae_score, 6))
        cols[1].caption(f"Ngưỡng đối chiếu: {metric_score(ae_th, 6)}")
        cols[1].write("Vượt ngưỡng MSE" if ae_score >= ae_th else "Trong vùng bình thường")

        cols[2].metric("Luật nghiệp vụ dự phòng (Lớp 2)", "Bật cờ" if rule_hit else "Không bật")
        cols[2].caption("Rút cạn số dư" if source == "paysim" else "Thiết bị lặp lại (> 0)")

        if source == "ecommerce" and (cand := ecommerce_challenger()):
            xgb_mat = cand["preprocessing"].transform(features(pd.DataFrame([row]), "ecommerce"))
            xgb_s = float(cand["model"].predict_proba(xgb_mat)[0, 1])
            cols[3].metric("Điểm XGBoost đối chiếu", percent(xgb_s))
            cols[3].caption("Mô hình đối chứng ngoại tuyến")

        loaded = cached_explainer(path, bundle["version"], path.stat().st_mtime_ns)
        if loaded is not None:
            _, explainer = loaded
            try:
                baseline, effects = explain_score(bundle, explainer, row, rf_score)
                st.caption(f"**Giải thích TreeSHAP (phiên bản `{bundle['version'][:12]}`)** · Điểm nền kỳ vọng: {percent(baseline)} "
                           f"· Tổng `φ₀ + ∑φⱼ` = {percent(baseline + sum(v for _, v in effects))} (khớp điểm RF < 10⁻⁶).")
                labels = [FEATURE_LABELS.get(name, name) for name, _ in reversed(effects)]
                values = [effect * 100 for _, effect in reversed(effects)]
                chart = go.Figure(go.Bar(
                    x=values, y=labels, orientation="h",
                    text=[f"{v:+.2f} đpt" for v in values], textposition="outside",
                    marker_color=[CHART_PALETTE["alert"] if v > 0 else CHART_PALETTE["primary"] for v in values],
                ))
                vmin, vmax = min(values + [0]), max(values + [0])
                span = max(vmax - vmin, 10)
                render_chart(chart, height=80 + len(values) * 36, margin={"l": 10, "r": 65, "t": 10, "b": 36},
                             xaxis={"title": "Đóng góp TreeSHAP vào điểm rủi ro (điểm phần trăm)",
                                    "range": [vmin - span * 0.22, vmax + span * 0.25]},
                             yaxis={"automargin": True}, showlegend=False)
            except ExplanationUnavailable as exc:
                st.info(str(exc))


def model_results():
    header("Kết quả mô hình", "Đối chứng đầy đủ tất cả các mô hình ML/DL và bộ dữ liệu đã thực nghiệm, kèm chấm thử trực tiếp.")
    selector, guide_col = st.columns([1.4, 1.6], vertical_alignment="bottom")
    source = selector.selectbox("Tập đánh giá", EVALUATION_SOURCES,
                                format_func=source_label, key="evaluation_source")
    with guide_col:
        with st.expander("Giải thích nhanh các chỉ số đánh giá"):
            st.markdown(
                "\n".join(f"- **{name}**: {desc}" for name, desc in METRIC_HINTS.items() if name != "PSI")
            )
    if source == CHECKOUT_SOURCE:
        checkout_results()
        return
    if source == "synthetic":
        synthetic_results()
        return
    if source == "external":
        external_benchmark_results()
        return
    if source == "multisource":
        multisource_results()
        return
    comparison = load_report(f"{source}_comparison")
    report = load_report(f"{source}_metrics")
    live = evaluation(source)
    record = report.get("metrics", {}).get("random_forest", {})
    if live and not record:
        record = {key.split(".", 1)[1]: value for key, value in live.items() if key.startswith("random_forest.")}
    if not record:
        st.info("Chưa có kết quả Random Forest cho nguồn này.")
        if source == "ecommerce":
            ecommerce_history_results()
        return
    high_recall = report.get("random_forest_high_recall") if source == "ecommerce" else None
    if high_recall:
        mode = st.radio("Chế độ đánh giá Random Forest", ["Mặc định", "Ưu tiên phát hiện"], horizontal=True,
                        help="Lựa chọn này chỉ áp dụng cho kết quả trên tập test Ecommerce.")
        if mode == "Ưu tiên phát hiện":
            default = record
            record = {**default, **high_recall}
            st.caption(f"Đặt mục tiêu recall 80% trên tập validation. Trên tập test, bắt thêm "
                       f"{integer(record['tp'] - default['tp'])} ca gian lận và có thêm "
                       f"{integer(record['fp'] - default['fp'])} cảnh báo nhầm so với mặc định.")
        st.caption(f"Ngưỡng cảnh báo Random Forest trên tập test: {metric_score(record['threshold'], 5)}.")
    metric_grid([
        ("F1 Random Forest", percent(record.get("f1")), "Kết hợp Precision và Recall", "accent"),
        ("Precision", percent(record.get("precision")), "Cảnh báo đúng / cảnh báo", ""),
        ("Recall", percent(record.get("recall")), "Ca bắt được / ca gian lận", ""),
        ("Average Precision", metric_score(record.get("average_precision")), "Chất lượng xếp hạng PR", ""),
    ])

    methods = dict((comparison or report).get("metrics", {}))
    if high_recall:
        methods["random_forest"] = record
    if not methods and live:
        methods = {
            name: {key: live[f"{name}.{key}"] for key in ("precision", "recall", "f1", "average_precision")
                   if f"{name}.{key}" in live}
            for name in METHODS if f"{name}.f1" in live
        }
    if source == "paysim":
        pcb_test = load_report("paysim_catboost_benchmark").get("metrics", {}).get("catboost", {}).get("test")
        if pcb_test:
            methods["catboost_pre"] = pcb_test
        tabm_rep = load_report("paysim-fraud-architecture-v1/tabm_event")
        tabm_test = tabm_rep.get("policies", {}).get("1", {}).get("sets", {}).get("pay_test")
        if tabm_test:
            methods["tabm_dl"] = {**tabm_test, "average_precision": tabm_rep.get("ap", {}).get("pay_test")}

    ext_labels = {
        **METHODS,
        "catboost_pre": "CatBoost (tiền giao dịch, ngoại tuyến)",
        "tabm_dl": "TabM (DL bảng 8 nhánh, 12 biến tiền GD)",
    }
    ordered = sorted(methods.items(), key=lambda item: item[1].get("f1", 0), reverse=True)

    with st.container(border=True):
        section("So sánh toàn bộ các phương pháp", "Cùng tập test theo thời gian, giữ cố định ngưỡng chọn trên validation.")
        if ordered:
            display = pd.DataFrame(
                [{"Phương pháp": ext_labels.get(name, name), "Precision": percent(values.get("precision")),
                  "Recall": percent(values.get("recall")), "F1": percent(values.get("f1")),
                  "Average Precision": metric_score(values.get("average_precision"))}
                 for name, values in ordered]
            )
            st.dataframe(display, hide_index=True, use_container_width=True, height=min(380, 37 + len(display) * 35))
            fig = go.Figure(go.Bar(
                y=[ext_labels.get(name, name) for name, _ in ordered],
                x=[float(values.get("f1") or 0) * 100 for _, values in ordered],
                orientation="h",
                text=[percent(values.get("f1")) for _, values in ordered], textposition="outside",
                marker_color=CHART_PALETTE["primary"],
            ))
            render_chart(fig, height=max(230, 34 * len(ordered) + 36), margin={"l": 10, "r": 55, "t": 10, "b": 24},
                         yaxis={"autorange": "reversed"},
                         xaxis={"title": "F1-score (%)", "range": [0, 114]})

    with st.container(border=True):
        section("Ma trận nhầm lẫn Random Forest (triển khai trên luồng Spark)", "Số đếm 4 ô trên tập test")
        rows = [(name, record.get(key)) for name, key in
                [("Bắt đúng (TP)", "tp"), ("Cảnh báo nhầm (FP)", "fp"), ("Bỏ sót (FN)", "fn"), ("Bình thường đúng (TN)", "tn")]]
        for column, (name, value) in zip(st.columns(4), rows):
            column.metric(name, integer(value) if value is not None else "—")
        sample = (comparison or report).get("counts", {}).get("test")
        if sample:
            st.caption(f"Tập test có {integer(sample['transactions'])} giao dịch và {integer(sample['fraud'])} ca gian lận.")
        if (comparison or report).get("feature_profile") == "paysim_pre":
            st.caption("PaySim sử dụng loại, số tiền và số dư có sẵn trước giao dịch (không dùng số dư sau hạch toán).")

    if source == "paysim":
        render_shap_sandbox("paysim")
        paysim_extended_results()
    elif source == "ecommerce":
        render_shap_sandbox("ecommerce")
        tab_hist, tab_leak = st.tabs(["CatBoost & Ngân sách duyệt theo ngày", "Bằng chứng rò rỉ khi trộn thời gian"])
        with tab_hist:
            ecommerce_history_results()
        with tab_leak:
            ecommerce_leakage_results()


def api_call(path, action=False, payload=None):
    try:
        if action:
            headers = {"X-API-Key": API_KEY} if API_KEY else {}
            response = requests.post(f"{API_URL}/{path}", headers=headers, json=payload, timeout=(3, 22))
        else:
            response = requests.get(f"{API_URL}/{path}", timeout=3)
        response.raise_for_status()
        return response.json()
    except requests.HTTPError as exc:
        if exc.response.status_code == 401:
            st.warning("API Key không hợp lệ.")
        elif exc.response.status_code == 429:
            st.warning("Dịch vụ đang nhận nhiều yêu cầu. Thử lại sau.")
        else:
            st.warning("Dịch vụ API đang tạm thời gián đoạn.")
    except (requests.RequestException, ValueError):
        st.warning("Chưa kết nối được dịch vụ API.")
    return {}


@st.fragment(run_every=3)
def upload_results(batch_id, expected):
    started = st.session_state.get("upload_started", 0)
    results = st.session_state["upload_results"]
    if results is None or (len(results) < expected and monotonic() - started < 120):
        try:
            results = query(f"""
                SELECT t.id, t.replay_sequence AS file_row, t.type, t.amount, t."isFraud" AS supplied_label,
                       t.is_fraud_detected AS alert, {reason_column()} AS reason,
                       {optional_column('model_score', 'double precision')} AS score
                FROM shop.transactions t WHERE t.replay_id = :batch
                ORDER BY t.replay_sequence
            """, batch=batch_id)
            st.session_state["upload_results"] = results
        except SQLAlchemyError:
            st.info("Đang chờ PostgreSQL để đọc tiến độ.")
            return
    st.caption(f"Mã lô {batch_id}")
    st.progress(min(len(results) / expected, 1.0), text=f"Đã lưu {integer(len(results))}/{integer(expected)} giao dịch")
    if len(results) == expected:
        st.success("Kiểm tra xong lô giao dịch.")
    elif monotonic() - started >= 120:
        st.warning("Lô chưa đủ kết quả. Bạn có thể gửi lại cùng file hoặc tiếp tục kiểm tra tiến độ.")
        if st.button("Kiểm tra lại tiến độ"):
            st.session_state["upload_started"] = monotonic()
            st.rerun()
    if results.empty:
        return
    st.caption(f"{integer(int(results.alert.sum()))} cảnh báo · "
               f"{integer(int(results.score.notna().sum()))}/{integer(len(results))} giao dịch có điểm Random Forest")
    if results.score.isna().any():
        st.caption("Dòng có điểm trống được xử lý theo luật dự phòng.")
    display = pd.DataFrame({"STT trong CSV": results.file_row, "Mã GD": results.id,
                            "Loại": results.type, "Số tiền": results.amount,
                            "Nhãn nộp kèm": results.supplied_label.map({0: "Bình thường", 1: "Gian lận"}).fillna("—"),
                            "Cảnh báo": results.alert.map({0: "Không", 1: "Có"}),
                            "Điểm Random Forest": results.score.map(percent),
                            "Lý do": results.reason.map(REASONS)})
    st.download_button("Tải CSV kết quả", display.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"ket-qua-{batch_id}.csv", mime="text/csv")
    if st.checkbox("Chỉ hiện giao dịch có cảnh báo", key=f"upload-alerts-{batch_id}"):
        display = display.loc[display["Cảnh báo"] == "Có"]
    if display.empty:
        st.info("Chưa có giao dịch cảnh báo trong lô này.")
        return
    pages = (len(display) + PAGE_SIZE - 1) // PAGE_SIZE
    page = st.selectbox("Trang kết quả", list(range(1, pages + 1)), key=f"upload-page-{batch_id}")
    selected = case_picker(display.iloc[(page - 1) * PAGE_SIZE:page * PAGE_SIZE], "Chọn mã giao dịch đã kiểm tra",
                           key=f"upload-table-{batch_id}-{page}")
    if selected is not None and st.button("Mở hồ sơ đã chọn", on_click=open_transaction, args=("paysim", int(selected))):
        st.rerun()


def check_upload():
    header("Kiểm tra giao dịch từ CSV", "Tải lên tệp giao dịch chuyển khoản / rút tiền theo định dạng PaySim để chấm điểm qua Kafka và Spark.")
    left, right = st.columns([1.8, 1], gap="medium")
    with left:
        uploaded = st.file_uploader("Chọn tệp CSV giao dịch", type=["csv"],
                                    help=f"UTF-8, tối đa {MAX_UPLOAD_ROWS} dòng và 1 MB. Cột isFraud là tùy chọn.")
    with right:
        with st.container(border=True):
            section("Tệp mẫu", f"Tối đa {MAX_UPLOAD_ROWS} dòng / 1 MB · cột isFraud tùy chọn.")
            st.download_button("Tải file mẫu PaySim", SAMPLE_CSV.encode("utf-8"), file_name="giao-dich-paysim.csv",
                               mime="text/csv", use_container_width=True)
    if uploaded is None:
        return
    try:
        rows, errors = parse_csv(uploaded.getvalue())
    except ValueError as exc:
        st.error(str(exc))
        return
    if errors:
        st.error(f"File có {integer(len(errors))} dòng lỗi. Sửa và tải lại file để gửi toàn bộ lô.")
        st.table(pd.DataFrame([{"Dòng CSV": row_no, "Lỗi": err} for row_no, err in errors[:20]]))
        return
    st.success(f"File hợp lệ · {integer(len(rows))} giao dịch")
    with st.expander("Xem trước tối đa 10 giao dịch"):
        st.table(pd.DataFrame([{"Loại": TYPES[row["type"]], "Số tiền": decimal(row["amount"]),
                                "Gửi": masked(row["nameOrig"]), "Nhận": masked(row["nameDest"])} for row in rows[:10]]))
    batch_id = upload_batch_id(rows)
    if st.button("Kiểm tra giao dịch", type="primary"):
        st.session_state.update(upload_batch=batch_id, upload_started=monotonic(), upload_results=None)
        with st.spinner("Đang gửi lô giao dịch đến Kafka…"):
            accepted = api_call("transaction-batches", action=True, payload={"rows": rows})
        if accepted.get("batch_id") == batch_id and accepted.get("accepted") == len(rows):
            st.caption("Kafka đã nhận lô. Gửi lại cùng nội dung sẽ dùng chung mã lô.")
        else:
            st.warning("Chưa xác nhận Kafka nhận đủ lô. Bạn có thể bấm Kiểm tra giao dịch để gửi lại an toàn.")
    if st.session_state.get("upload_batch") == batch_id:
        upload_results(batch_id, len(rows))


@st.cache_data(ttl=10, show_spinner=False)
def blacklist_count():
    host = os.getenv("REDIS_HOST")
    if not host:
        return None
    try:
        with redis.Redis(host=host, port=int(os.getenv("REDIS_PORT", "6379")),
                         password=os.getenv("REDIS_PASSWORD") or None,
                         socket_connect_timeout=2, socket_timeout=2) as client:
            return client.scard("fraud:blacklist")
    except redis.RedisError:
        return None


@st.fragment(run_every=3)
def demo_delivery():
    if not (tracking := st.session_state.get("demo_tracking")):
        return
    tracking_id, started = tracking
    found = st.session_state.get("demo_result")
    if found is None and monotonic() - started < 120:
        try:
            stored = query("SELECT id, is_fraud_detected AS alert FROM shop.transactions "
                           "WHERE delivery_id = :tracking_id", tracking_id=tracking_id)
            if not stored.empty:
                found = int(stored.iloc[0].id), bool(stored.iloc[0].alert)
                st.session_state["demo_result"] = found
        except SQLAlchemyError:
            st.caption("Đang chờ kết nối PostgreSQL để đối chiếu mẫu.")
    st.caption(f"Mã theo dõi Kafka · {tracking_id[:12]}")
    if found:
        transaction_id, alert = found
        st.success(f"Đã xử lý #{transaction_id} · " + ("Có cảnh báo" if alert else "Không có cảnh báo"))
        if st.button("Mở hồ sơ vừa gửi", on_click=go_to_reviews if alert else open_transaction,
                     args=("api", transaction_id), use_container_width=True):
            st.rerun()
    elif monotonic() - started >= 120:
        st.warning("Kafka đã nhận mẫu. Sau 2 phút vẫn chưa thấy kết quả trong PostgreSQL.")
        if st.button("Kiểm tra lại mẫu này"):
            st.session_state["demo_tracking"] = tracking_id, monotonic()
            st.rerun()
    else:
        st.info("Kafka đã nhận mẫu · Đang chờ Spark xử lý.")


def demo():
    header("Trình diễn hệ thống", "Gửi giao dịch thử qua FastAPI → Kafka → Spark → PostgreSQL và kiểm chứng quy trình duyệt.")
    left, right = st.columns([1.08, 1], gap="medium")
    with left:
        with st.container(border=True):
            section("Gửi giao dịch mẫu", "Mô phỏng một lệnh chuyển toàn bộ số dư để kích hoạt cảnh báo thời gian thực.")
            if st.button("Gửi giao dịch mẫu vào Kafka", type="primary", use_container_width=True):
                outcome = api_call("demo-transaction", action=True)
                token = outcome.get("tracking_id", "")
                if re.fullmatch(r"[0-9a-f]{64}", token):
                    st.session_state.update(demo_tracking=(token, monotonic()), demo_result=None)
            demo_delivery()
            b1, b2 = st.columns(2)
            b1.button("Cảnh báo API đang chờ", use_container_width=True, on_click=go_to_reviews, kwargs={"source": "api"})
            b2.button("Tất cả giao dịch API", use_container_width=True, on_click=go_to_transactions, kwargs={"source": "api"})
        with st.container(border=True):
            section("Điều khiển lượt phát lại (Redis)", "Tạm dừng hoặc tiếp tục luồng producer đang phát dữ liệu.")
            a, b = st.columns(2)
            pause = a.button("Tạm dừng", use_container_width=True)
            resume = b.button("Tiếp tục", use_container_width=True)
            if pause:
                api_call("producer/pause", action=True)
            if resume:
                api_call("producer/resume", action=True)
            state = api_call("producer/status")
            status = state.get("status")
            labels = {"running": "Đang phát giao dịch", "paused": "Đã tạm dừng",
                      "idle": "Đang chờ lượt phát lại mới"}
            if status in labels:
                st.markdown(f'<span class="run-state {status}">{labels[status]}</span>', unsafe_allow_html=True)
                if status == "paused" and not state.get("active_replays"):
                    st.caption("Lượt phát mới sẽ chờ nút Tiếp tục.")
            listed = blacklist_count()
            if listed is not None:
                st.caption(f"Sổ đen Redis hiện có {integer(listed)} tài khoản.")
    with right:
        with st.container(border=True):
            section("Kịch bản trình diễn nhanh")
            st.markdown(
                "1. Bấm **Gửi giao dịch mẫu vào Kafka** và chờ trạng thái **Đã xử lý**.\n"
                "2. Mở hồ sơ vừa gửi để xem điểm mô hình, lý do cảnh báo và biểu đồ SHAP.\n"
                "3. Ghi nhận kết luận duyệt (Gian lận / Cảnh báo nhầm) để lưu vào PostgreSQL."
            )
            c1, c2 = st.columns(2)
            c1.button("Chấm thử Checkout 8-Backbone", type="primary", on_click=st.session_state.update,
                      args=({"dashboard_page": "Kết quả mô hình", "evaluation_source": CHECKOUT_SOURCE},),
                      use_container_width=True)
            c2.button("Xem theo dõi mô hình", on_click=st.session_state.update,
                      args=({"dashboard_page": "Theo dõi mô hình"},), use_container_width=True)
        proof = load_report("lakehouse_verification")
        if {"transactions", "alerts"} <= proof.keys():
            with st.container(border=True):
                section("Kiểm chứng ghi kép Lakehouse",
                        f"Đối chiếu PostgreSQL ↔ Delta Lake · Lượt phát {proof.get('replay_id', 'chưa ghi nhận')}")
                kv_grid([
                    ("Giao dịch khớp", integer(proof["transactions"]), ""),
                    ("Cảnh báo khớp", integer(proof["alerts"]), ""),
                    ("Trạng thái", "Khớp 100%", ""),
                ])


if "dashboard_page" not in st.session_state:
    q_page = st.query_params.get("page")
    if q_page in SLUG_TO_PAGE:
        st.session_state["dashboard_page"] = SLUG_TO_PAGE[q_page]
    elif st.query_params.get("view") == "checkout":
        st.session_state.update(dashboard_page="Kết quả mô hình", evaluation_source=CHECKOUT_SOURCE)
    else:
        st.session_state["dashboard_page"] = "Tổng quan"

page = st.session_state["dashboard_page"]
if PAGE_SLUGS.get(page) and st.query_params.get("page") != PAGE_SLUGS[page]:
    st.query_params["page"] = PAGE_SLUGS[page]

with st.sidebar:
    st.markdown(
        '<div class="side-brand">'
        '<span class="side-brand-code">FRAUD OPS</span>'
        '<b>Giám sát giao dịch</b>'
        '<small>Hệ thống phát hiện gian lận</small>'
        '</div>',
        unsafe_allow_html=True,
    )
    for group_title, items in NAV_GROUPS:
        st.markdown(f'<div class="nav-group-label">{escape(group_title)}</div>', unsafe_allow_html=True)
        for item in items:
            if st.button(
                item,
                key=f"nav_{item}",
                type="primary" if page == item else "secondary",
                use_container_width=True,
            ):
                set_page(item)
                st.rerun()
    svc = service_health_status()
    dots = "".join(
        f'<span class="sys-dot {"up" if ok else "down"}">{escape(name)}</span>'
        for name, ok in svc.items()
    )
    st.markdown(
        '<div class="sys-status">'
        '<div class="sys-status-title">Trạng thái dịch vụ</div>'
        f'<div class="sys-status-grid">{dots}</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="side-meta"><strong>Đồ án tốt nghiệp</strong><span>Phạm Công Nguyên</span></div>',
                unsafe_allow_html=True)

try:
    {"Tổng quan": overview, "Giao dịch": transactions, "Kiểm tra từ CSV": check_upload, "Duyệt cảnh báo": review_queue,
     "Kết quả mô hình": model_results, "Theo dõi mô hình": monitor_models, "Trình diễn": demo}[page]()
except SQLAlchemyError:
    st.warning("Chưa đọc được dữ liệu từ PostgreSQL. Nếu vừa khởi động bản demo, hãy chờ dịch vụ sẵn sàng rồi thử lại.")
    retry, reports = st.columns(2)
    retry.button("Thử kết nối lại", use_container_width=True)
    reports.button("Xem kết quả mô hình", on_click=st.session_state.update,
                   args=({"dashboard_page": "Kết quả mô hình"},), use_container_width=True)
