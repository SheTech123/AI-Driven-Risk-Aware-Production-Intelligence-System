import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
from datetime import datetime, timedelta

st.set_page_config(page_title="PROTORQ | Production Intelligence", page_icon="⚙️", layout="wide")

DB_PATH = "protorq.db"

def get_conn():
    return sqlite3.connect(DB_PATH, check_same_thread=False)

def init_db():
    con = get_conn()
    cur = con.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS machines (
            machine_id TEXT PRIMARY KEY,
            machine_name TEXT,
            category TEXT,
            age_years INTEGER,
            operating_hours REAL,
            last_maintenance_days INTEGER,
            vibration REAL,
            temperature REAL,
            status TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS jobs (
            job_id TEXT PRIMARY KEY,
            job_name TEXT,
            required_category TEXT,
            duration_hours REAL,
            deadline_days INTEGER,
            revenue REAL,
            status TEXT
        )
    """)
    cur.execute("SELECT COUNT(*) FROM machines")
    if cur.fetchone()[0] == 0:
        machines = [
            ("M-001", "Hydraulic Drill A", "Drill", 4, 1850, 28, 4.2, 68, "Available"),
            ("M-002", "Hydraulic Drill B", "Drill", 7, 3200, 75, 7.8, 89, "Available"),
            ("M-003", "Mini Excavator", "Excavator", 3, 1200, 18, 3.1, 61, "Available"),
            ("M-004", "Crawler Excavator", "Excavator", 6, 2700, 52, 6.4, 82, "Maintenance"),
            ("M-005", "Air Compressor", "Compressor", 2, 900, 12, 2.7, 55, "Available"),
            ("M-006", "Concrete Mixer", "Mixer", 5, 2100, 40, 5.2, 74, "Available"),
        ]
        cur.executemany("INSERT INTO machines VALUES (?,?,?,?,?,?,?,?,?)", machines)
    cur.execute("SELECT COUNT(*) FROM jobs")
    if cur.fetchone()[0] == 0:
        jobs = [
            ("J-101", "Road drilling work", "Drill", 8, 3, 18000, "Pending"),
            ("J-102", "Foundation excavation", "Excavator", 10, 5, 24000, "Pending"),
            ("J-103", "Site air supply", "Compressor", 6, 2, 9000, "Pending"),
            ("J-104", "Concrete mixing", "Mixer", 5, 4, 7500, "Pending"),
        ]
        cur.executemany("INSERT INTO jobs VALUES (?,?,?,?,?,?,?)", jobs)
    con.commit()
    con.close()

def load_data(table):
    con = get_conn()
    df = pd.read_sql_query(f"SELECT * FROM {table}", con)
    con.close()
    return df

def score_machine(row):
    # Transparent demo scoring. Replace thresholds with validated company data.
    age_factor = min(float(row["age_years"]) / 10, 1) * 20
    hours_factor = min(float(row["operating_hours"]) / 5000, 1) * 20
    maintenance_factor = min(float(row["last_maintenance_days"]) / 90, 1) * 25
    vibration_factor = min(max((float(row["vibration"]) - 2) / 8, 0), 1) * 20
    temp_factor = min(max((float(row["temperature"]) - 50) / 60, 0), 1) * 15
    risk = round(age_factor + hours_factor + maintenance_factor + vibration_factor + temp_factor, 1)
    health = round(max(0, 100 - risk), 1)
    reasons = []
    if row["age_years"] >= 6:
        reasons.append("Machine age is relatively high.")
    if row["operating_hours"] >= 2500:
        reasons.append("Operating hours are high.")
    if row["last_maintenance_days"] >= 45:
        reasons.append("It has been a long time since maintenance.")
    if row["vibration"] >= 6:
        reasons.append("Vibration reading is elevated.")
    if row["temperature"] >= 80:
        reasons.append("Operating temperature is elevated.")
    if not reasons:
        reasons.append("No major warning is triggered by the current demo thresholds.")
    if risk >= 65:
        level = "High"
    elif risk >= 40:
        level = "Medium"
    else:
        level = "Low"
    recommendations = []
    if row["last_maintenance_days"] >= 45:
        recommendations.append("Schedule preventive maintenance soon.")
    if row["vibration"] >= 6:
        recommendations.append("Inspect bearings, alignment and vibration source.")
    if row["temperature"] >= 80:
        recommendations.append("Check cooling, lubrication and ventilation.")
    if row["operating_hours"] >= 2500:
        recommendations.append("Increase inspection frequency due to high usage.")
    if not recommendations:
        recommendations.append("Continue routine inspection and record operating data.")
    return pd.Series([risk, health, level, " ".join(reasons), " ".join(recommendations)])

def enrich_machines(df):
    if df.empty:
        return df
    extra = df.apply(score_machine, axis=1)
    extra.columns = ["risk_score", "health_score", "risk_level", "explanation", "recommendation"]
    return pd.concat([df.reset_index(drop=True), extra.reset_index(drop=True)], axis=1)

init_db()
st.title("⚙️ PROTORQ")
st.caption("AI-Driven Risk-Aware Production Intelligence System")
st.info("Prototype notice: the sample machine readings and scoring rules are illustrative demo data. They are not live sensor readings or a validated failure-prediction model.")

machines = load_data("machines")
jobs = load_data("jobs")
analysis = enrich_machines(machines)

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Select module", ["Overview", "Worker Dashboard", "Owner Dashboard", "Risk Analysis", "Machine & Job Data", "Methodology"])
    st.divider()
    st.caption("PROTORQ • Phase 2 prototype")

if page == "Overview":
    st.subheader("System Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Machines", len(machines))
    c2.metric("Available Machines", int((machines["status"] == "Available").sum()))
    c3.metric("High-Risk Machines", int((analysis["risk_level"] == "High").sum()))
    c4.metric("Pending Jobs", int((jobs["status"] == "Pending").sum()))
    st.markdown("### Machine health snapshot")
    st.dataframe(analysis[["machine_id", "machine_name", "status", "health_score", "risk_score", "risk_level"]], use_container_width=True, hide_index=True)
    st.markdown("### Pending jobs")
    st.dataframe(jobs, use_container_width=True, hide_index=True)

elif page == "Worker Dashboard":
    st.subheader("Worker Dashboard")
    st.write("Check machine availability, view maintenance suggestions and report a machine issue.")
    st.dataframe(analysis[["machine_id", "machine_name", "category", "status", "health_score", "risk_level", "recommendation"]], use_container_width=True, hide_index=True)
    with st.form("issue_form"):
        st.markdown("#### Report a machine issue")
        machine_id = st.selectbox("Machine", machines["machine_id"].tolist())
        issue = st.text_area("Describe the issue")
        submitted = st.form_submit_button("Submit issue")
        if submitted:
            if issue.strip():
                st.success(f"Issue recorded in this session for {machine_id}: {issue}")
            else:
                st.warning("Please enter the issue description.")

elif page == "Owner Dashboard":
    st.subheader("Owner Dashboard")
    total_revenue = float(jobs["revenue"].sum()) if not jobs.empty else 0
    high_risk = analysis[analysis["risk_level"] == "High"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Pending Job Revenue", f"₹{total_revenue:,.0f}")
    c2.metric("High-Risk Machines", len(high_risk))
    c3.metric("Machines Needing Attention", int((analysis["risk_level"] != "Low").sum()))
    st.markdown("#### Revenue-at-risk illustration")
    risk_share = (high_risk.shape[0] / max(len(analysis), 1))
    estimated_at_risk = total_revenue * risk_share
    st.metric("Illustrative revenue exposed to high-risk machines", f"₹{estimated_at_risk:,.0f}")
    st.caption("This is a simple demonstration estimate, not an accounting forecast. It assumes job revenue is evenly distributed across machines.")
    st.markdown("#### Suggested owner actions")
    if len(high_risk):
        st.warning("Review high-risk machines before assigning deadline-critical jobs.")
    else:
        st.success("No machine currently crosses the demo high-risk threshold.")
    st.write("Compare preventive maintenance cost, downtime and job revenue using actual company records before making financial decisions.")

elif page == "Risk Analysis":
    st.subheader("Machine Risk & Explainability")
    st.write("Risk score estimates relative maintenance concern using transparent demo rules. Health score is the inverse of the risk score.")
    selected = st.selectbox("Choose machine", analysis["machine_id"].tolist())
    row = analysis[analysis["machine_id"] == selected].iloc[0]
    a, b, c = st.columns(3)
    a.metric("Health Score", f'{row["health_score"]}/100')
    b.metric("Risk Score", f'{row["risk_score"]}/100')
    c.metric("Risk Level", row["risk_level"])
    st.progress(float(row["health_score"]) / 100)
    st.markdown("#### Why this score?")
    st.write(row["explanation"])
    st.markdown("#### Recommended maintenance actions")
    st.write(row["recommendation"])
    st.markdown("#### Input readings")
    st.dataframe(pd.DataFrame({"Parameter": ["Age (years)", "Operating hours", "Days since maintenance", "Vibration", "Temperature"], "Value": [row["age_years"], row["operating_hours"], row["last_maintenance_days"], row["vibration"], row["temperature"]]}), use_container_width=True, hide_index=True)
    st.caption("The score is rule-based and intended for prototype demonstration. It must not be described as a trained or validated AI failure probability.")

elif page == "Machine & Job Data":
    st.subheader("Machine & Job Data")
    tab1, tab2, tab3 = st.tabs(["Machines", "Jobs", "Add Machine"])
    with tab1:
        st.dataframe(machines, use_container_width=True, hide_index=True)
        st.download_button("Download machine data CSV", machines.to_csv(index=False), "protorq_machines.csv", "text/csv")
    with tab2:
        st.dataframe(jobs, use_container_width=True, hide_index=True)
        st.download_button("Download job data CSV", jobs.to_csv(index=False), "protorq_jobs.csv", "text/csv")
    with tab3:
        with st.form("add_machine_form"):
            new_id = st.text_input("Machine ID")
            new_name = st.text_input("Machine name")
            new_category = st.selectbox("Category", ["Drill", "Excavator", "Compressor", "Mixer", "Other"])
            age = st.number_input("Age (years)", min_value=0, max_value=50, value=1)
            hours = st.number_input("Operating hours", min_value=0, value=100)
            maint = st.number_input("Days since maintenance", min_value=0, value=10)
            vib = st.number_input("Vibration reading", min_value=0.0, value=3.0)
            temp = st.number_input("Temperature", min_value=0.0, value=60.0)
            status = st.selectbox("Status", ["Available", "In Use", "Maintenance"])
            save = st.form_submit_button("Save machine")
            if save:
                if not new_id.strip() or not new_name.strip():
                    st.error("Machine ID and machine name are required.")
                else:
                    try:
                        con = get_conn()
                        con.execute("INSERT INTO machines VALUES (?,?,?,?,?,?,?,?,?)", (new_id.strip(), new_name.strip(), new_category, int(age), float(hours), int(maint), float(vib), float(temp), status))
                        con.commit()
                        con.close()
                        st.success("Machine added. Refresh the page to see the updated list.")
                    except sqlite3.IntegrityError:
                        st.error("This Machine ID already exists.")

elif page == "Methodology":
    st.subheader("System Methodology")
    st.markdown("""
    **Prototype workflow**
    1. Machine and job data are stored in a local SQLite database.
    2. A transparent rule-based risk score is calculated from age, operating hours, maintenance interval, vibration and temperature.
    3. A health score is calculated as 100 minus the risk score.
    4. The system explains which input conditions triggered warnings and provides maintenance suggestions.
    5. The owner view provides a simple illustrative revenue-at-risk estimate.

    **Important development note:** this version demonstrates the dashboard and explainability workflow. It does not yet include a validated machine-failure ML model, live IoT sensors, or a verified OR-Tools optimization schedule. Those should be added and tested using real or properly prepared project datasets.
    """)
    st.markdown("#### Technologies")
    st.write("Python • Streamlit • Pandas • NumPy • SQLite")
    st.markdown("#### Future work")
    st.write("Train and validate a failure prediction model, integrate Google OR-Tools CP-SAT scheduling, connect sensor feeds, and benchmark predictive maintenance against reactive maintenance.")

st.divider()
st.caption("PROTORQ academic prototype • Use validated operational data before real-world deployment.")
