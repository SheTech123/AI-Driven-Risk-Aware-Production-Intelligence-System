import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from datetime import date, timedelta
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import sqlite3
from pathlib import Path

try:
    from ortools.sat.python import cp_model
    ORTOOLS_AVAILABLE = True
except Exception:
    ORTOOLS_AVAILABLE = False

st.set_page_config(page_title="PROTORQ | Risk-aware production intelligence", page_icon="⚙️", layout="wide")
DB = Path("protorq.db")

# ---------- Demo data and persistence ----------
def connect():
    return sqlite3.connect(DB, check_same_thread=False)

def init_db():
    with connect() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS machines (
            machine_id TEXT PRIMARY KEY, machine_type TEXT, age_years REAL,
            operating_hours REAL, last_maintenance_days INTEGER,
            health_score REAL, hourly_rate REAL, status TEXT)""")
        con.execute("""CREATE TABLE IF NOT EXISTS jobs (
            job_id TEXT PRIMARY KEY, job_name TEXT, required_type TEXT,
            duration_hours REAL, deadline_days INTEGER, revenue REAL, priority INTEGER)""")
        con.execute("""CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT, machine_id TEXT, issue TEXT,
            severity TEXT, report_date TEXT)""")
        count = con.execute("SELECT COUNT(*) FROM machines").fetchone()[0]
        if count == 0:
            machines = [
                ("DR-001","Drilling",4,1200,45,82,850,"Available"),
                ("DR-002","Drilling",7,2100,110,54,900,"Available"),
                ("EX-001","Excavator",3,900,25,91,1200,"Available"),
                ("CR-001","Crane",8,2600,150,43,1500,"Maintenance"),
                ("CP-001","Compressor",2,650,30,95,500,"Available"),
                ("DR-003","Drilling",5,1700,80,68,880,"Available"),
            ]
            con.executemany("INSERT INTO machines VALUES (?,?,?,?,?,?,?,?)", machines)
            jobs = [
                ("JOB-01","Site A foundation","Drilling",18,3,24000,3),
                ("JOB-02","Road expansion","Excavator",12,5,18000,2),
                ("JOB-03","Bridge support","Crane",10,4,30000,3),
                ("JOB-04","Air supply contract","Compressor",20,7,15000,1),
                ("JOB-05","Site B borewell","Drilling",16,8,21000,2),
            ]
            con.executemany("INSERT INTO jobs VALUES (?,?,?,?,?,?,?)", jobs)

def read_table(table):
    with connect() as con:
        return pd.read_sql_query(f"SELECT * FROM {table}", con)

def save_machine(row):
    with connect() as con:
        con.execute("""INSERT OR REPLACE INTO machines VALUES (?,?,?,?,?,?,?,?)""",
                    tuple(row[k] for k in ["machine_id","machine_type","age_years","operating_hours","last_maintenance_days","health_score","hourly_rate","status"]))

def save_job(row):
    with connect() as con:
        con.execute("INSERT OR REPLACE INTO jobs VALUES (?,?,?,?,?,?,?)",
                    tuple(row[k] for k in ["job_id","job_name","required_type","duration_hours","deadline_days","revenue","priority"]))

def save_report(machine_id, issue, severity):
    with connect() as con:
        con.execute("INSERT INTO reports(machine_id,issue,severity,report_date) VALUES (?,?,?,?)",
                    (machine_id, issue, severity, date.today().isoformat()))

init_db()

# ---------- Risk model ----------
def build_training_data(n=1800, seed=17):
    rng=np.random.default_rng(seed)
    age=rng.uniform(0,15,n)
    hours=rng.uniform(100,5000,n)
    maint=rng.integers(1,240,n)
    health=np.clip(100 - age*1.5 - maint*.12 + rng.normal(0,9,n), 5,100)
    temp=rng.normal(72 + age*.45 + maint*.025, 9,n)
    vibration=np.clip(rng.normal(2 + age*.12 + maint*.008, .8,n),.1,9)
    logit=-5 + age*.18 + hours/1800 + maint*.018 + (100-health)*.045 + (temp-70)*.025 + vibration*.22
    p=1/(1+np.exp(-logit))
    y=rng.binomial(1,p)
    X=pd.DataFrame({"age_years":age,"operating_hours":hours,"last_maintenance_days":maint,
                    "health_score":health,"temperature_c":temp,"vibration_mm_s":vibration})
    return X,y

@st.cache_resource
def train_model():
    X,y=build_training_data()
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    model=RandomForestClassifier(n_estimators=180,max_depth=8,class_weight="balanced",random_state=42)
    model.fit(Xtr,ytr)
    return model, accuracy_score(yte,model.predict(Xte))

def assess(machines, model, weights):
    df=machines.copy()
    # Phase-2 demo sensor readings are simulated; replace with actual logged sensor values when available.
    df["temperature_c"]=72 + df["age_years"]*.45 + df["last_maintenance_days"]*.025
    df["vibration_mm_s"]=2 + df["age_years"]*.12 + df["last_maintenance_days"]*.008
    features=["age_years","operating_hours","last_maintenance_days","health_score","temperature_c","vibration_mm_s"]
    df["failure_probability"]=model.predict_proba(df[features])[:,1]
    df["age_factor"]=np.clip(df.age_years/15,0,1)
    df["maintenance_factor"]=np.clip(df.last_maintenance_days/240,0,1)
    df["health_factor"]=1-np.clip(df.health_score/100,0,1)
    df["usage_factor"]=np.clip(df.operating_hours/5000,0,1)
    wsum=sum(weights.values())
    df["risk_score"]=100*sum(df[k]*v for k,v in weights.items())/wsum
    df["risk_level"]=pd.cut(df.risk_score,[-1,34,64,100],labels=["Low","Medium","High"]).astype(str)
    def reason(r):
        vals={"Low health":r.health_factor*weights["health_factor"],
              "Long time since maintenance":r.maintenance_factor*weights["maintenance_factor"],
              "High operating hours":r.usage_factor*weights["usage_factor"],
              "Machine age":r.age_factor*weights["age_factor"]}
        top=max(vals,key=vals.get)
        return f"{top} is the largest weighted risk contributor"
    df["explanation"]=df.apply(reason,axis=1)
    df["recommendation"]=np.where(df.risk_score>=65,"Inspect soon; consider preventive maintenance",
                           np.where(df.risk_score>=35,"Monitor and plan maintenance","Continue normal monitoring"))
    return df

# ---------- Scheduling ----------
def schedule_jobs(jobs, risk_df, maintenance_limit=2):
    machines=risk_df[risk_df.status!="Maintenance"].copy()
    if machines.empty or jobs.empty:
        return pd.DataFrame(columns=["job_id","job_name","machine_id","start_day","finish_day","risk_score","revenue"])
    # Use CP-SAT to assign compatible jobs to machines and a start day (integer day horizon).
    if ORTOOLS_AVAILABLE:
        model=cp_model.CpModel()
        horizon=max(14, int(jobs.deadline_days.max()+3))
        assignments={}
        starts={}
        intervals={}
        for _,j in jobs.iterrows():
            compatible=machines[machines.machine_type==j.required_type]
            if compatible.empty:
                continue
            for _,m in compatible.iterrows():
                key=(j.job_id,m.machine_id)
                assignments[key]=model.NewBoolVar(f"a_{j.job_id}_{m.machine_id}")
                starts[key]=model.NewIntVar(0,horizon,f"s_{j.job_id}_{m.machine_id}")
                intervals[key]=model.NewOptionalIntervalVar(starts[key],max(1,int(np.ceil(j.duration_hours/8))),
                    starts[key]+max(1,int(np.ceil(j.duration_hours/8))),assignments[key],f"i_{j.job_id}_{m.machine_id}")
            model.Add(sum(assignments[(j.job_id,m.machine_id)] for _,m in compatible.iterrows())==1)
        # Each machine can perform only one job at a time.
        for _,m in machines.iterrows():
            ints=[intervals[(j.job_id,m.machine_id)] for _,j in jobs.iterrows() if (j.job_id,m.machine_id) in intervals]
            if ints: model.AddNoOverlap(ints)
        # Objective: reward revenue, penalize risk and late completion.
        terms=[]
        for _,j in jobs.iterrows():
            compatible=machines[machines.machine_type==j.required_type]
            for _,m in compatible.iterrows():
                key=(j.job_id,m.machine_id)
                if key not in assignments: continue
                duration=max(1,int(np.ceil(j.duration_hours/8)))
                late=model.NewIntVar(0,horizon,f"late_{j.job_id}_{m.machine_id}")
                model.Add(late>=starts[key]+duration-int(j.deadline_days))
                risk=float(risk_df.loc[risk_df.machine_id==m.machine_id,"risk_score"].iloc[0])
                terms.append(assignments[key]*int(j.revenue/100) - assignments[key]*int(risk*3) - late*120)
        if terms:
            model.Maximize(sum(terms))
            solver=cp_model.CpSolver(); solver.parameters.max_time_in_seconds=3
            status=solver.Solve(model)
            if status in (cp_model.OPTIMAL,cp_model.FEASIBLE):
                rows=[]
                for _,j in jobs.iterrows():
                    for _,m in machines.iterrows():
                        key=(j.job_id,m.machine_id)
                        if key in assignments and solver.Value(assignments[key]):
                            stday=solver.Value(starts[key]); dur=max(1,int(np.ceil(j.duration_hours/8)))
                            risk=float(risk_df.loc[risk_df.machine_id==m.machine_id,"risk_score"].iloc[0])
                            rows.append([j.job_id,j.job_name,m.machine_id,stday,stday+dur,risk,j.revenue])
                if rows: return pd.DataFrame(rows,columns=["job_id","job_name","machine_id","start_day","finish_day","risk_score","revenue"])
    # Transparent fallback: greedy compatible assignment if OR-Tools isn't installed.
    rows=[]; machine_free={m.machine_id:0 for _,m in machines.iterrows()}
    for _,j in jobs.sort_values(["priority","deadline_days"],ascending=[False,True]).iterrows():
        compatible=machines[machines.machine_type==j.required_type].copy()
        if compatible.empty: continue
        compatible["risk_score"]=compatible.machine_id.map(risk_df.set_index("machine_id").risk_score)
        compatible["free"]=compatible.machine_id.map(machine_free)
        pick=compatible.sort_values(["free","risk_score"]).iloc[0]
        start=int(pick.free); dur=max(1,int(np.ceil(j.duration_hours/8)))
        rows.append([j.job_id,j.job_name,pick.machine_id,start,start+dur,pick.risk_score,j.revenue])
        machine_free[pick.machine_id]=start+dur
    return pd.DataFrame(rows,columns=["job_id","job_name","machine_id","start_day","finish_day","risk_score","revenue"])

# ---------- Sidebar / page ----------
model, model_accuracy=train_model()
machines=read_table("machines")
jobs=read_table("jobs")
st.sidebar.title("⚙️ PROTORQ")
page=st.sidebar.radio("Open module",["Overview","Worker dashboard","Owner dashboard","Risk analysis & scheduling","Data management","About / methodology"])
st.sidebar.caption("Phase-2 academic prototype • Synthetic demo data")
weights={"age_factor":st.sidebar.slider("Age weight",0,10,2),
         "maintenance_factor":st.sidebar.slider("Maintenance gap weight",0,10,4),
         "health_factor":st.sidebar.slider("Health weight",0,10,3),
         "usage_factor":st.sidebar.slider("Usage weight",0,10,1)}
if sum(weights.values())==0: weights["health_factor"]=1
risk=assess(machines,model,weights)
schedule=schedule_jobs(jobs,risk)

def kpis():
    a,b,c,d=st.columns(4)
    a.metric("Total machines",len(machines))
    b.metric("Available",int((machines.status=="Available").sum()))
    c.metric("High-risk machines",int((risk.risk_level=="High").sum()))
    d.metric("Jobs in schedule",len(schedule))

if page=="Overview":
    st.title("PROTORQ")
    st.subheader("AI-driven, risk-aware production intelligence")
    st.write("A dual-layer prototype connecting machine failure-risk assessment, explainable recommendations, job scheduling and owner-level financial views.")
    kpis()
    l,r=st.columns(2)
    with l:
        st.plotly_chart(px.bar(risk,x="machine_id",y="risk_score",color="risk_level",title="Machine risk score",range_y=[0,100]),use_container_width=True)
    with r:
        st.plotly_chart(px.pie(machines,names="status",title="Machine availability"),use_container_width=True)
    st.info("Demo data and sensor values are simulated. Replace them with validated industry data before making operational decisions.")
elif page=="Worker dashboard":
    st.title("Worker dashboard")
    kpis()
    st.subheader("Machine availability and maintenance")
    st.dataframe(risk[["machine_id","machine_type","status","health_score","risk_score","risk_level","recommendation"]],use_container_width=True,hide_index=True)
    st.subheader("Maintenance chart")
    st.plotly_chart(px.bar(risk,x="machine_id",y="last_maintenance_days",color="risk_level",
                           title="Days since last maintenance"),use_container_width=True)
    st.subheader("Report a machine issue")
    with st.form("issue_form"):
        mid=st.selectbox("Machine",machines.machine_id.tolist())
        issue=st.text_input("Describe the issue")
        severity=st.selectbox("Severity",["Low","Medium","High"])
        submitted=st.form_submit_button("Submit issue report")
        if submitted:
            if issue.strip():
                save_report(mid,issue.strip(),severity); st.success("Issue report saved.")
            else: st.warning("Please enter an issue description.")
    st.subheader("Current issue reports")
    reports=read_table("reports")
    st.dataframe(reports,use_container_width=True,hide_index=True)
elif page=="Owner dashboard":
    st.title("Owner dashboard")
    kpis()
    total_revenue=float(jobs.revenue.sum())
    maintenance_cost=float((risk.risk_score/100*machines.hourly_rate*8).sum())
    expected_risk_loss=float((risk.failure_probability*machines.hourly_rate*24).sum())
    c1,c2,c3=st.columns(3)
    c1.metric("Potential job revenue",f"₹{total_revenue:,.0f}")
    c2.metric("Indicative maintenance budget",f"₹{maintenance_cost:,.0f}")
    c3.metric("Estimated revenue-at-risk",f"₹{expected_risk_loss:,.0f}")
    st.caption("Illustrative estimates based on demo assumptions, not actual accounting or guaranteed savings.")
    st.subheader("Strategy simulation")
    strategy=st.select_slider("Owner strategy",options=["Revenue priority","Balanced","Maintenance priority"],value="Balanced")
    maintenance_factor={"Revenue priority":0.7,"Balanced":1.0,"Maintenance priority":1.35}[strategy]
    risk_reduction={"Revenue priority":0.05,"Balanced":0.15,"Maintenance priority":0.28}[strategy]
    sim_cost=maintenance_cost*maintenance_factor
    sim_risk=expected_risk_loss*(1-risk_reduction)
    x,y=st.columns(2)
    x.metric("Simulated maintenance spend",f"₹{sim_cost:,.0f}")
    y.metric("Simulated revenue-at-risk",f"₹{sim_risk:,.0f}",delta=f"{sim_risk-expected_risk_loss:,.0f}",delta_color="inverse")
    st.plotly_chart(px.bar(pd.DataFrame({"Scenario":["Current estimate","Selected policy"],"Maintenance spend":[maintenance_cost,sim_cost],"Revenue at risk":[expected_risk_loss,sim_risk]}).melt("Scenario"),x="Scenario",y="value",color="variable",barmode="group",title="Policy comparison"),use_container_width=True)
    st.subheader("Schedule preview")
    st.dataframe(schedule,use_container_width=True,hide_index=True)
elif page=="Risk analysis & scheduling":
    st.title("Predictive risk and smart scheduling")
    st.metric("Model validation accuracy on synthetic holdout",f"{model_accuracy:.1%}")
    st.caption("This score measures a model trained and tested on generated demo data; it is not evidence of real-world predictive accuracy.")
    st.subheader("Explainable machine risk")
    st.dataframe(risk[["machine_id","failure_probability","risk_score","risk_level","explanation","recommendation"]],use_container_width=True,hide_index=True)
    st.plotly_chart(px.bar(risk,x="machine_id",y="failure_probability",color="risk_level",range_y=[0,1],title="Predicted failure probability (demo model)"),use_container_width=True)
    st.subheader("OR-Tools schedule")
    if ORTOOLS_AVAILABLE: st.success("OR-Tools CP-SAT is available and used when a feasible assignment is found.")
    else: st.warning("OR-Tools is not installed. Showing transparent greedy fallback. Install requirements to enable CP-SAT.")
    st.dataframe(schedule,use_container_width=True,hide_index=True)
    if not schedule.empty:
        st.plotly_chart(px.timeline(schedule,x_start="start_day",x_end="finish_day",y="machine_id",color="job_name",title="Job schedule (day units)"),use_container_width=True)
elif page=="Data management":
    st.title("Data management")
    st.subheader("Add / update machine")
    with st.form("machine_form"):
        c1,c2,c3=st.columns(3)
        mid=c1.text_input("Machine ID (e.g. DR-004)")
        mtype=c2.selectbox("Machine type",["Drilling","Excavator","Crane","Compressor","Other"])
        status=c3.selectbox("Status",["Available","Maintenance","Rented"])
        age=c1.number_input("Age (years)",0.0,50.0,1.0)
        hours=c2.number_input("Operating hours",0.0,100000.0,100.0)
        maint=c3.number_input("Days since maintenance",0,2000,30)
        health=c1.slider("Health score",0,100,90)
        rate=c2.number_input("Rental rate per hour (₹)",0,1000000,500)
        ok=st.form_submit_button("Save machine")
        if ok:
            if mid.strip():
                save_machine({"machine_id":mid.strip(),"machine_type":mtype,"age_years":age,"operating_hours":hours,
                              "last_maintenance_days":int(maint),"health_score":health,"hourly_rate":rate,"status":status})
                st.success("Machine saved. Refresh the page to recalculate risk.")
            else: st.error("Machine ID is required.")
    st.subheader("Add job / rental request")
    with st.form("job_form"):
        jid=st.text_input("Job ID (e.g. JOB-06)")
        jname=st.text_input("Job / customer name")
        req=st.selectbox("Required machine type",["Drilling","Excavator","Crane","Compressor","Other"])
        dur=st.number_input("Required hours",1,10000,8)
        deadline=st.number_input("Deadline (days)",1,365,5)
        revenue=st.number_input("Expected revenue (₹)",0,100000000,10000)
        priority=st.select_slider("Priority",options=[1,2,3],value=2)
        ok2=st.form_submit_button("Save job")
        if ok2:
            if jid.strip() and jname.strip():
                save_job({"job_id":jid.strip(),"job_name":jname.strip(),"required_type":req,"duration_hours":dur,
                          "deadline_days":deadline,"revenue":revenue,"priority":priority})
                st.success("Job saved. Refresh the page to update schedule.")
            else: st.error("Job ID and job name are required.")
    st.subheader("Current machines")
    st.dataframe(read_table("machines"),use_container_width=True,hide_index=True)
    st.subheader("Current jobs")
    st.dataframe(read_table("jobs"),use_container_width=True,hide_index=True)
    st.download_button("Download machine data CSV",machines.to_csv(index=False).encode("utf-8"),"machines.csv","text/csv")
    st.download_button("Download job data CSV",jobs.to_csv(index=False).encode("utf-8"),"jobs.csv","text/csv")
elif page=="About / methodology":
    st.title("About PROTORQ")
    st.markdown("""
    **Problem:** Reactive maintenance causes unexpected downtime. Static scheduling does not react to machine condition, and decisions often lack explanations or financial context.

    **Prototype pipeline**
    1. Ingest machine, maintenance and job data from SQLite.
    2. Train a Random Forest classifier on generated sample data to demonstrate failure-probability prediction.
    3. Calculate a weighted risk score and show the largest weighted contributor.
    4. Assign compatible jobs while considering risk, revenue and deadlines. OR-Tools CP-SAT is used when installed.
    5. Present tactical worker and strategic owner dashboards.

    **Important academic limitations**
    - The sample dataset and sensor readings are synthetic.
    - The model must be retrained and validated with labelled historical failures before industrial use.
    - The current explanation is a transparent weighted-factor explanation, not SHAP/LIME.
    - Financial figures are illustrative estimates, not audited profit/loss calculations.
    - This is a Phase-2 academic prototype, not a certified safety or maintenance system.
    """)
