# app.py
"""
Smart Meter Explorer — Tabbed View Dashboard with minimized sidebar, tables under charts, plus Timeline, Fraud Detection, Anomaly Detection, Smart Prediction, and a combined Dashboard tab.
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sqlalchemy
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression

st.set_page_config(layout="wide", page_title="Smart Meter Explorer", page_icon="⚡")

MOCK_FILE = "mock_smart_meter.parquet"
MOCK_N_METERS = 300
MOCK_START = "2023-01-01"
MOCK_END = "2025-01-01"
MOCK_FREQ = "H"

@st.cache_data
def generate_mock_data(n_meters=MOCK_N_METERS, start=MOCK_START, end=MOCK_END, freq=MOCK_FREQ, seed=42):
    np.random.seed(seed)
    idx = pd.date_range(start=start, end=end, freq=freq, inclusive='left')
    meters = [f"MT-{i:05d}" for i in range(1, n_meters+1)]
    frames = []
    for m in meters:
        base = np.random.uniform(0.05, 2.0)
        daily_amp = np.random.uniform(0.5, 3.0)
        seasonal_amp = np.random.uniform(0.0, 1.2)
        noise = np.random.normal(0, 0.05, size=len(idx))
        energy = base + daily_amp * np.clip(np.sin(2 * np.pi * (np.arange(len(idx)) % 24) / 24), 0, None) + seasonal_amp * np.sin(2 * np.pi * np.arange(len(idx)) / (24 * 365)) + noise
        energy = np.clip(energy, 0, None)
        dfm = pd.DataFrame({"meter_serial_number": m, "date_time": idx, "active_energy_kwh": energy})
        dfm["cum_active_kwh"] = dfm["active_energy_kwh"].cumsum()
        frames.append(dfm)
    df = pd.concat(frames, ignore_index=True)
    df["year"] = df["date_time"].dt.year
    df["month"] = df["date_time"].dt.to_period("M").dt.to_timestamp()
    df["day"] = df["date_time"].dt.date
    df["hour"] = df["date_time"].dt.hour
    return df

def save_df(df, path=MOCK_FILE):
    df.to_parquet(path, index=False)

@st.cache_data
def load_persisted_mock(path=MOCK_FILE):
    if not os.path.exists(path):
        return None
    df = pd.read_parquet(path)
    df["date_time"] = pd.to_datetime(df["date_time"])
    df["year"] = df["date_time"].dt.year
    df["month"] = df["date_time"].dt.to_period("M").dt.to_timestamp()
    df["day"] = df["date_time"].dt.date
    df["hour"] = df["date_time"].dt.hour
    return df

@st.cache_data
def load_from_db(conn_str, table_name="current_reading", limit=500000):
    engine = sqlalchemy.create_engine(conn_str)
    q = f"SELECT meter_serial_number, date_time, active_energy_kwh, cum_active_kwh FROM {table_name} LIMIT {limit}"
    df = pd.read_sql(q, engine)
    df["date_time"] = pd.to_datetime(df["date_time"])
    df["year"] = df["date_time"].dt.year
    df["month"] = df["date_time"].dt.to_period("M").dt.to_timestamp()
    df["day"] = df["date_time"].dt.date
    df["hour"] = df["date_time"].dt.hour
    return df

# Minimal sidebar content
st.sidebar.markdown("<style>[data-testid=stSidebar]{min-width: 150px; max-width: 200px;}</style>", unsafe_allow_html=True)
st.sidebar.header("Data Source")
source = st.sidebar.radio("Select data source", ["Mock Data (default)", "Database"], index=0)

if source.startswith("Mock"):
    df_mock = load_persisted_mock(MOCK_FILE)
    if df_mock is None:
        df = generate_mock_data()
        save_df(df, MOCK_FILE)
    else:
        df = df_mock
else:
    conn_str = st.sidebar.text_input("DB connection string", "postgresql://user:password@localhost:5432/mydb")
    table_name = st.sidebar.text_input("Table Name", "current_reading")
    if st.sidebar.button("Load from DB"):
        df = load_from_db(conn_str, table_name)
    else:
        st.stop()

def aggregate(df_in, level):
    rule = {"Hourly":"H","Daily":"D","Monthly":"M","Quarterly":"Q","Yearly":"Y"}[level]
    return df_in.set_index("date_time").resample(rule).agg(
        active_energy_kwh=("active_energy_kwh","sum"),
        meter_count=("meter_serial_number","nunique")
    ).reset_index()

def chart_with_table(df_table, table_cols, chart_func):
    st.plotly_chart(chart_func(), use_container_width=True)
    st.dataframe(df_table[table_cols], height=300)

# --- Dashboard tab ---
dashboard_tab, yearly_tab, monthly_tab, daily_tab, hourly_tab, timeline_tab, fraud_tab, anomaly_tab, prediction_tab = st.tabs([
    "Dashboard","Yearly","Monthly","Daily","Hourly","Timeline","Fraud Detection","Anomaly Detection","Smart Prediction"
])

# Yearly
with yearly_tab:
    yearly = aggregate(df, "Yearly")
    yearly["year"] = yearly["date_time"].dt.year
    def chart_year():
        return px.line(yearly, x="year", y="active_energy_kwh", markers=True,
                       labels={"year":"Year", "active_energy_kwh":"Total energy (kWh)"},
                       title="Yearly Energy Consumption (kWh)")
    chart_with_table(yearly, ["year","active_energy_kwh","meter_count"], chart_year)

# Monthly
with monthly_tab:
    monthly = aggregate(df, "Monthly")
    monthly["month_label"] = monthly["date_time"].dt.strftime("%Y-%m")
    def chart_month():
        return px.line(monthly, x="date_time", y="active_energy_kwh", markers=True,
                       labels={"date_time":"Month", "active_energy_kwh":"Total energy (kWh)"},
                       title="Monthly Energy Consumption (kWh)")
    chart_with_table(monthly, ["month_label","active_energy_kwh","meter_count"], chart_month)

# Daily
with daily_tab:
    daily = aggregate(df, "Daily")
    daily["date"] = daily["date_time"].dt.date
    def chart_daily():
        return px.line(daily, x="date_time", y="active_energy_kwh", markers=True,
                       labels={"date_time":"Date", "active_energy_kwh":"Total energy (kWh)"},
                       title="Daily Energy Consumption (kWh)")
    chart_with_table(daily, ["date","active_energy_kwh","meter_count"], chart_daily)

# Hourly
with hourly_tab:
    hourly_avg = df.copy()
    hourly_avg["hour"] = hourly_avg["date_time"].dt.hour
    hourly_stats = hourly_avg.groupby("hour")["active_energy_kwh"].agg(avg_kwh="mean", median_kwh="median").reset_index()
    def chart_hourly():
        return px.line(hourly_stats, x="hour", y="avg_kwh", markers=True,
                       labels={"hour":"Hour of day", "avg_kwh":"Average kWh"},
                       title="Average Hourly Consumption")
    chart_with_table(hourly_stats, ["hour","avg_kwh","median_kwh"], chart_hourly)

# Timeline
with timeline_tab:
    timeline = aggregate(df, "Daily")
    fig = px.line(timeline, x="date_time", y="active_energy_kwh", title="Timeline of Daily Consumption")
    st.plotly_chart(fig, use_container_width=True)

# Fraud Detection (clustering)
with fraud_tab:
    sample = df.groupby("meter_serial_number").agg(total_kwh=("active_energy_kwh","sum")).reset_index()
    kmeans = KMeans(n_clusters=3, random_state=42).fit(sample[["total_kwh"]])
    sample["cluster"] = kmeans.labels_
    fig = px.scatter(sample, x="meter_serial_number", y="total_kwh", color="cluster", title="Fraud Detection Clusters")
    st.plotly_chart(fig, use_container_width=True)

# Anomaly Detection
with anomaly_tab:
    daily_total = aggregate(df, "Daily")
    iso = IsolationForest(contamination=0.01, random_state=42)
    daily_total["anomaly"] = iso.fit_predict(daily_total[["active_energy_kwh"]])
    fig = px.scatter(daily_total, x="date_time", y="active_energy_kwh", color=daily_total["anomaly"].astype(str), title="Anomaly Detection")
    st.plotly_chart(fig, use_container_width=True)

# Smart Prediction
with prediction_tab:
    daily_total = aggregate(df, "Daily")
    daily_total["day_num"] = np.arange(len(daily_total))
    model = LinearRegression()
    model.fit(daily_total[["day_num"]], daily_total["active_energy_kwh"])
    future_days = pd.DataFrame({"day_num": np.arange(len(daily_total), len(daily_total)+30)})
    future_pred = model.predict(future_days)
    forecast_df = pd.DataFrame({"date_time": pd.date_range(daily_total["date_time"].max() + pd.Timedelta(days=1), periods=30), "predicted_kwh": future_pred})
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=daily_total["date_time"], y=daily_total["active_energy_kwh"], mode="lines", name="Historical"))
    fig.add_trace(go.Scatter(x=forecast_df["date_time"], y=forecast_df["predicted_kwh"], mode="lines", name="Forecast"))
    fig.update_layout(title="Smart Prediction - Next 30 Days Consumption")
    st.plotly_chart(fig, use_container_width=True)

# Dashboard - show all charts
with dashboard_tab:
    st.subheader("Yearly Consumption")
    st.plotly_chart(px.line(yearly, x="year", y="active_energy_kwh", markers=True), use_container_width=True)
    st.subheader("Monthly Consumption")
    st.plotly_chart(px.line(monthly, x="date_time", y="active_energy_kwh", markers=True), use_container_width=True)
    st.subheader("Daily Consumption")
    st.plotly_chart(px.line(daily, x="date_time", y="active_energy_kwh", markers=True), use_container_width=True)
    st.subheader("Hourly Consumption")
    st.plotly_chart(px.line(hourly_stats, x="hour", y="avg_kwh", markers=True), use_container_width=True)
