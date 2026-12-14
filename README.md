# PROTORQ — Risk-Aware Production Intelligence

A runnable Phase-2 academic prototype for a machinery rental / production environment.

## Features
- Worker dashboard: machine availability, maintenance indicators, issue reporting.
- Owner dashboard: revenue-at-risk estimate and maintenance-policy simulation.
- Predictive failure probability using a Random Forest demonstration model.
- Explainable weighted risk score and maintenance recommendations.
- Job scheduling with Google OR-Tools CP-SAT when installed.
- SQLite storage for machines, jobs and issue reports.
- CSV export.

## Run locally
Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (usually http://localhost:8501).

## Demo login
No login is configured in this academic prototype. Do not expose it publicly with real business data.

## Important limitations
The initial machine/job records and generated sensor readings are demo data. The failure model is trained on synthetic labels to demonstrate the pipeline; its displayed accuracy is not real-world model performance. Replace the demo data with approved historical machine data and actual failure labels before drawing operational conclusions. Financial outputs are illustrative, not audited accounting results.

## Suggested next steps
1. Replace sample machine and job data with anonymized project data.
2. Add real maintenance and failure-history labels.
3. Validate model with a time-based holdout and report precision, recall, F1 and ROC-AUC.
4. Review scheduling constraints with the project supervisor.
5. Add user authentication and role-based permissions before deployment.
