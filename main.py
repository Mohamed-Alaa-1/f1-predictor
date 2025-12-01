import pandas as pd
import argparse
import os
import fastf1
from sklearn.model_selection import train_test_split
from src.data_loader import load_race_data, extract_lap_data, load_qualifying_data, load_qualifying_session_from_api, get_practice_pace, get_track_overtaking_stats
from src.preprocessing import prepare_race_features, impute_missing_features
from src.model import F1RacePredictor
from src.config import DATA_DIR

def get_historical_track_data(target_race_name, current_year):
    """
    Finds previous years' race IDs for the same track/event.
    """
    # Simple lookup or search logic. 
    # For Qatar (Lusail), we know it happened in 2021 and 2023.
    # We can search the schedule.
    historical_sessions = []
    
    print(f"Searching for historical data for '{target_race_name}'...")
    
    # Look back 4 years
    for year in range(current_year - 1, current_year - 5, -1):
        try:
            schedule = fastf1.get_event_schedule(year)
            # Match by EventName or Location
            # Qatar usually "Qatar Grand Prix"
            match = schedule[schedule['EventName'].str.contains(target_race_name, case=False, na=False)]
            
            if not match.empty:
                race_id = match.iloc[0]['RoundNumber']
                print(f"Found match: {year} Round {race_id}")
                
                session = load_race_data(year, race_id, "R")
                if session:
                    # Get Quali for this year too
                    quali_df = load_qualifying_session_from_api(year, race_id)
                    
                    # Get Practice
                    practice_df = get_practice_pace(year, race_id, "FP2")
                    
                    # Get Laps
                    laps = extract_lap_data(session)
                    
                    if not laps.empty and not quali_df.empty:
                        historical_sessions.append({
                            "year": year,
                            "laps": laps,
                            "quali": quali_df,
                            "practice": practice_df
                        })
        except Exception as e:
            print(f"Skipping {year}: {e}")
            
    return historical_sessions

def run_prediction(predict_year=2024, predict_race_id=23, event_name="Qatar", use_api_quali=True, rain_prob=0.0):
    print(f"--- F1 Predictor V4 (Track Specific & Clean Laps) ---")
    print(f"Predicting:  Year {predict_year} Race {predict_race_id} ({event_name})")
    print(f"Weather:     Rain Probability {rain_prob*100}%")
    
    # 1. Load Historical Training Data (SAME TRACK ONLY)
    historical_data = get_historical_track_data(event_name, predict_year)
    
    if not historical_data:
        print("No historical data found for this track. Cannot train model.")
        return

    # 2. Prepare Training Set
    # We combine all historical years into one big training set
    X_train_list = []
    y_train_list = []
    
    # We need one 'Reference' set of laps to calculate sector times for the PREDICTION
    # We'll use the most recent historical year
    reference_laps = historical_data[0]["laps"]
    track_stats = {} # Optional: calculate overtaking stats from all years
    
    # Weather (User input)
    weather_data = {"rain_probability": rain_prob, "temperature": 25}

    for data in historical_data:
        print(f"Processing training year {data['year']}...")
        
        # Features
        # Note: We removed 'RecentForm' (recent_results_df=None)
        merged = prepare_race_features(
            data['quali'], data['laps'], None, 
            data['practice'], track_stats, weather_data
        )
        
        # Target
        y_full = data['laps'].groupby("Driver")["LapTime (s)"].mean()
        
        valid = merged[merged["Driver"].isin(y_full.index)].copy()
        y = y_full.reindex(valid["Driver"])
        
        feature_cols = [
            "QualifyingTime (s)", "RainProbability", "Temperature", "TeamPerformanceScore", 
            "AveragePositionChange", "TotalSectorTime (s)", 
            "PracticePace (s)", "TyreCode", "IsWetRace"
        ]
        
        X = valid[feature_cols]
        
        X_train_list.append(X)
        y_train_list.append(y)
        
    X_train_combined = pd.concat(X_train_list)
    y_train_combined = pd.concat(y_train_list)
    
    X_train_imputed = impute_missing_features(X_train_combined)
    
    print(f"Training model on {len(X_train_imputed)} samples from {len(historical_data)} historical races...")
    predictor = F1RacePredictor(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=37)
    predictor.train(X_train_imputed, y_train_combined)

    # 3. Prepare Prediction Features
    print("Preparing prediction features...")
    qualifying_df = pd.DataFrame()
    
    if use_api_quali:
        print(f"Fetching qualifying results ({predict_year} R{predict_race_id})...")
        qualifying_df = load_qualifying_session_from_api(predict_year, predict_race_id)
    
    if qualifying_df.empty:
        csv_path = os.path.join(DATA_DIR, "2025_qualifying.csv")
        if os.path.exists(csv_path):
             qualifying_df = load_qualifying_data(csv_path)
        else:
             print("No qualifying data available.")
             return
             
    # Prediction Practice Pace
    predict_practice_df = get_practice_pace(predict_year, predict_race_id, "FP2")

    merged_data = prepare_race_features(
        qualifying_df, reference_laps, None, 
        predict_practice_df, track_stats, weather_data
    )
    
    X_predict_df = merged_data[feature_cols]
    X_predict = impute_missing_features(X_predict_df)
    
    # 4. Predict
    print("Predicting results...")
    final_predictions = predictor.predict(X_predict)
    merged_data["PredictedRaceTime (s)"] = final_predictions
    
    # 5. Display Results
    results = merged_data.sort_values("PredictedRaceTime (s)").reset_index(drop=True)
    
    print(f"\n🏁 Predicted Results: {predict_year} {event_name} GP 🏁")
    print(results[["Driver", "PredictedRaceTime (s)", "PracticePace (s)", "QualifyingTime (s)"]].head(10))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=2025, help="Prediction year")
    parser.add_argument("--race", type=int, default=23, help="Prediction race ID")
    parser.add_argument("--event", type=str, default="Qatar", help="Event Name (e.g. 'Qatar', 'Monaco')")
    parser.add_argument("--rain", type=float, default=0.0, help="Rain probability (0.0 to 1.0)")
    args = parser.parse_args()
    
    run_prediction(args.year, args.race, args.event, use_api_quali=True, rain_prob=args.rain)