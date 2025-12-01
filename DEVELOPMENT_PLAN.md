# F1 Predictor V2 - Development Plan

## Goal
Refactor the existing script-based prediction model into a modular, robust, and scalable machine learning pipeline. The goal is to improve prediction accuracy by automating data fetching, engineering advanced features, and optimizing the model architecture.

## Phase 1: Modularization & Architecture (Foundational)
**Objective:** Move away from copy-pasted scripts (`prediction1.py`, etc.) to a structured Python package.
- [ ] **Directory Setup:** Create `f1_predictor_v2` with `src/`, `data/`, and `notebooks/` folders.
- [ ] **Data Loader Module:** Create `src/data_loader.py` to handle `fastf1` session loading and caching.
- [ ] **Preprocessing Module:** Create `src/preprocessing.py` to handle data cleaning, merging, and hardcoded data management (initially).
- [ ] **Model Trainer:** Create a reusable `train.py` script that accepts configuration (race ID, year) instead of being hardcoded.

## Phase 2: Data Pipeline Enhancements
**Objective:** Remove manual data entry and hardcoded dictionaries.
- [ ] **Automated Qualifying Data:** Fetch qualifying results dynamically using `fastf1` where possible, or create a standardized JSON/CSV schema for manual entry if "future" data is required.
- [ ] **Driver Mapping:** Centralize driver name/code mappings into a configuration file.
- [ ] **Historical Expansion:** Update the data loader to fetch multiple years of data for a specific track, not just the previous year.

## Phase 3: Advanced Feature Engineering
**Objective:** Add "F1 Domain Knowledge" to the model.
- [ ] **Rolling Averages:** Implement "Driver Form" (avg finish position in last 3 races).
- [ ] **Track Characteristics:** Create a dataset of track attributes (High/Low Downforce, Street vs. Circuit) to help the model generalize.
- [ ] **Team Performance:** Automate the calculation of team strength based on recent constructor points.
- [ ] **Weather & Tires:** (If data available) Integrate tire compound choices and more granular weather metrics.

## Phase 4: Model Optimization
**Objective:** Improve the ML model's performance.
- [ ] **Hyperparameter Tuning:** Implement `GridSearchCV` or `Optuna` to find better parameters than manual `learning_rate=0.7`.
- [ ] **Target Variable Refinement:** Experiment with predicting "Gap to Leader" or "Percent of Pole Time" instead of raw "Lap Time" to normalize against year-to-year car changes.
- [ ] **Evaluation:** Create a robust evaluation script that calculates MAE across multiple races, not just one.

## Phase 5: Interface
- [ ] **CLI:** Create a simple command-line interface to run predictions: `python main.py --race "Monaco" --year 2025`.
