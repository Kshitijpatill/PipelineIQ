# PipelineIQ: Master Implementation Roadmap & Phase Checklist

> **Project Title:** PipelineIQ: Adaptive, Explainable, and Cost-Aware CI/CD Pipeline Failure Prediction  
> **Core Stack:** Python, XGBoost, Scikit-learn, SHAP, FastAPI, React.js, PostgreSQL, GitHub Actions, Docker  
> **Research Objectives:** Pre-Build Isolation (Zero Data Leakage), Chronological Validation, Explainable AI (SHAP), Concept Drift Adaptation, and Cost-Aware Pipeline Gating.

---

## Phase 1: Data Rigor, Leak-Free Core Model & Phase 1 API (30–50% Review Milestone)
**Goal:** Establish a leak-free, chronologically validated ML prediction engine and expose cost-aware risk gating via FastAPI Swagger UI (`/docs`), keeping UI and SHAP features held back for Phase 2.

### 1.1 Repository & Codebase Hygiene
- [ ] Move Phase 2 assets (`static/index.html`, `reports/shap_*.png`) to a local backup directory outside the active repo.
- [ ] Remove duplicate package files (`api/init.py`, `src/init.py`), retaining standard `__init__.py` files.
- [ ] Ensure `data/builds.csv` uses real historical CI records rather than synthetic data during demos.

### 1.2 Gap 1 - Strict Pre-Build Feature Isolation (`src/preprocess.py`, `src/ingest_travis_logs.py`)
- [ ] Strip all post-build and in-flight execution leakage features (`exit_code`, `error_count`, `warning_count`, `log_line_count`, `build_duration`).
- [ ] Retain strictly pre-commit metadata (`author_id`, `branch`, `language`, `files_changed`, `lines_added`, `lines_deleted`, `commit_msg_length`, `hour_of_commit`, `day_of_week`, `prior_failure_rate`).
- [ ] Engineer pre-commit domain signals (`is_weekend`, `is_late_night`, `lines_change_ratio`, `large_diff`, `is_short_message`, `branch_risk`).
- [ ] Preserve `timestamp` in `src/ingest_travis_logs.py` for downstream chronological splitting.

### 1.3 Gap 3 - Time-Aware Chronological Evaluation (`src/train.py`, `src/evaluate.py`)
- [ ] Replace randomized `train_test_split` with a strict chronological 80/20 split (train on earliest 80% of builds, test on latest 20%).
- [ ] Handle class imbalance via `scale_pos_weight` in XGBoost and `class_weight="balanced"` in Logistic Regression / Random Forest baselines.
- [ ] Tune XGBoost hyperparameters with Optuna (`TPESampler`) and optimize decision thresholds using $F_2$-score.
- [ ] Export updated artifacts (`models/best_model.pkl`, `models/scaler.pkl`, `models/feature_names.pkl`, `models/model_comparison.csv`, `models/model_meta.json`).

### 1.4 Exploratory Data Analysis (`notebooks/EDA.ipynb`)
- [ ] Visualize pass vs. fail class imbalance in `data/target.csv`.
- [ ] Plot failure rates across branches (`hotfix`, `feature`, `release`, `main`) and commit hours.
- [ ] Generate feature correlation heatmaps and missing-value audit summaries.

### 1.5 Gap 4 - Cost-Aware Decision Gating API (`api/schema.py`, `api/main.py`)
- [ ] Disable HTML serving (`GET /`) and post-build log parsing (`POST /predict-log`).
- [ ] Implement 3-tier cost-aware gating in `POST /predict`:
  - `LOW` ($P < 0.30$): `FAST_TRACK` - Run lightweight build / skip redundant checks.
  - `MEDIUM` ($0.30 \le P < 0.70$): `STANDARD_RUN` - Execute full CI test suite.
  - `HIGH` ($P \ge 0.70$): `BLOCK_AND_ALERT` - Flag PR and require developer verification.
- [ ] Verify live demo flow via `uvicorn api.main:app --reload` at `/docs` and `/model-info`.

---

## Phase 2: Explainable AI (XAI) & Real-Time DevOps Integration (50–75% Milestone)
**Goal:** Eliminate "black-box" warnings using SHAP feature attributions and integrate PipelineIQ directly into live GitHub Pull Requests.

### 2.1 Gap 2 - Explainable Risk Analysis (`src/evaluate.py`, `api/main.py`)
- [ ] Re-enable `shap.TreeExplainer` inside FastAPI `lifespan` startup.
- [ ] Return top contributing risk factors (`feature`, `shap_impact`, `human_readable_reason`) in `POST /predict` responses.
- [ ] Regenerate global `reports/shap_summary.png` and local `reports/shap_waterfall.png` on the leak-free chronological model.

### 2.2 Real-Time GitHub Webhook & CI/CD Integration
- [ ] Create `POST /webhook/github` endpoint to receive `pull_request` and `push` webhook payloads.
- [ ] Extract real-time commit metadata via GitHub REST API (changed files count, additions/deletions, dependency file touches like `requirements.txt` / `package.json`, author historical failure rate).
- [ ] Post automated risk-assessment comments directly on GitHub Pull Requests with failure probability, gating tier, and SHAP breakdown.
- [ ] Add optional Slack incoming webhook alerts for `HIGH` risk triggers.

### 2.3 Lightweight Pre-Build Static / DevSecOps Signals
- [ ] Detect high-risk file patterns pre-build (dependency manifests, Dockerfile/CI YAML edits, test deletion ratio) and feed them as features into the model.

---

## Phase 3: Adaptive Learning, Concept Drift & Full-Stack Dashboard (75–90% Milestone)
**Goal:** Transform PipelineIQ from a static predictor into a self-monitoring, adaptive MLOps system with a full React + PostgreSQL stack.

### 3.1 PostgreSQL Persistence Layer
- [ ] Replace stateless inference with PostgreSQL tables (`builds`, `predictions`, `model_versions`, `drift_logs`).
- [ ] Log every pre-build prediction alongside its subsequent actual CI/CD build outcome (`workflow_run` webhook).

### 3.2 Gap 3 (Extended) - Concept Drift Detection & Adaptive Retraining
- [ ] Implement sliding-window performance monitoring (rolling $F_1$-score and ROC-AUC over the latest $N$ completed builds).
- [ ] Trigger automatic drift alerts and scheduled/threshold-based model retraining when rolling $F_1$ drops below baseline tolerance.
- [ ] Validate retrained candidate models against holdout windows before promoting to `models/best_model.pkl`.

### 3.3 React.js Intelligence Dashboard
- [ ] Build/upgrade the frontend dashboard (migrating `static/index.html` into a modular React.js application).
- [ ] Display live risk gauge, SHAP waterfall/bar factor breakdowns, historical pass/fail trends, cost/minutes saved estimator, and drift health status.

---

## Phase 4: Experimental Benchmarking, Containerization & Research Paper (90–100% Final Defense)
**Goal:** Containerize the full stack, finalize academic experiments, and submit the research manuscript.

### 4.1 Containerization & Cloud Deployment
- [ ] Write `Dockerfile` and `docker-compose.yml` orchestrating FastAPI backend, React frontend, and PostgreSQL database.
- [ ] Deploy containerized demo instance to Cloud Run / AWS / Render for live final defense demonstration.

### 4.2 Experimental Evaluation & Ablation Studies (For Research Paper)
- [ ] **RQ1 (Accuracy):** Compare Logistic Regression, Random Forest, and Tuned XGBoost under strict pre-build isolation.
- [ ] **RQ2 (Feature Ablation):** Benchmark History-Only vs. Code-Churn-Only vs. Combined Pre-Build Features.
- [ ] **RQ3 (Temporal Realism):** Quantify metric inflation in random 80/20 splits vs. chronological time-based splits.
- [ ] **RQ4 (Concept Drift):** Demonstrate rolling $F_1$ recovery with adaptive retraining vs. a static un-updated model.
- [ ] **RQ5 (Cost-Aware Gating):** Calculate compute minutes saved vs. missed-failure rate across threshold configurations.

### 4.3 Final Submission Deliverables
- [ ] Finalize IEEE/Springer-formatted research manuscript with architecture diagrams and experimental tables.
- [ ] Complete final project thesis report, clean `README.md`, and final viva presentation deck.