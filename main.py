import pandas as pd
import argparse
from sklearn.model_selection import train_test_split
from src.data_loader import load_race_data, extract_lap_data
from src.preprocessing import prepare_race_features, impute_missing_features
from src.model import F1RacePredictor

# Example "Current" Data (Monaco 2025 Quali) - In a real app, this comes from an API or user input
QUALIFYING_2025_DATA = {
    "Driver": ["VER", "NOR", "PIA", "RUS", "SAI", "ALB", "LEC", "OCO",
               "HAM", "STR", "GAS", "ALO", "HUL"],
    "QualifyingTime (s)": [  
        70.669, 69.954, 70.129, None, 71.362, 71.213, 70.063, 70.942,
        70.382, 72.563, 71.994, 70.924, 71.596
    ]
}

def run_prediction(year=2024, race_id=8):
    print(f"Loading historical data for Year {year}, Race {race_id}...")
    
    # 1. Load Historical Data
    session = load_race_data(year, race_id, "R")
    if not session:
        print("Failed to load session.")
        return

    laps_2024 = extract_lap_data(session)
    if laps_2024.empty:
        print("No lap data found.")
        return

    # 2. Prepare Current Data
    print("Preparing features...")
    qualifying_df = pd.DataFrame(QUALIFYING_2025_DATA)
    
    # Weather (Mock)
    weather_data = {"rain_probability": 0.0, "temperature": 22}
    
    merged_data = prepare_race_features(qualifying_df, laps_2024, weather_data)
    
    # Filter only valid drivers (those present in historical data for training target)
    # In a real scenario, we train on ALL historical data, not just the matching drivers.
    # But to replicate prediction8 logic where we need a target 'y' from 2024:
    valid_drivers = merged_data["Driver"].isin(laps_2024["Driver"].unique())
    trainable_data = merged_data[valid_drivers].copy()
    
    # Define Features
    feature_cols = [
        "QualifyingTime", "RainProbability", "Temperature", "TeamPerformanceScore", 
        "CleanAirRacePace (s)", "AveragePositionChange", "TotalSectorTime (s)"
    ]
    
    # Target: Average Lap Time from 2024
    # Note: This target definition implies we are predicting 2024 lap times using 2025 quali data + 2024 sector times.
    # This is the logic from prediction8.py. It's a bit circular/proxy-based but we will stick to it for the refactor.
    y = laps_2024.groupby("Driver")["LapTime (s)"].mean().reindex(trainable_data["Driver"])
    
    X = trainable_data[feature_cols]
    
    # Impute
    X_imputed = impute_missing_features(X)
    
    # 3. Train Model
    print("Training model...")
    X_train, X_test, y_train, y_test = train_test_split(X_imputed, y, test_size=0.3, random_state=37)
    
    predictor = F1RacePredictor(n_estimators=100, learning_rate=0.7, max_depth=3, random_state=37)
    predictor.train(X_train, y_train)
    
    # Evaluate
    y_pred_test = predictor.predict(X_test)
    mae = predictor.evaluate(y_test, y_pred_test)
    print(f"Model MAE on Test Set: {mae:.3f} seconds")
    
    # 4. Predict 2025 Result
    print("Predicting 2025 results...")
    # We predict on the full set (even if some drivers weren't in 2024, we'd need to handle that, 
    # but for now we used 'trainable_data' which is the intersection. 
    # To predict for everyone, we need to impute missing sector times for new drivers).

    # For this refactor, let's predict on the same set we prepared
    final_predictions = predictor.predict(X_imputed)
    trainable_data["PredictedRaceTime (s)"] = final_predictions
    
    # 5. Display Results
    results = trainable_data.sort_values("PredictedRaceTime (s)").reset_index(drop=True)
    
    print("\n🏁 Predicted 2025 Monaco GP Top 3 🏁")
    if len(results) >= 3:
        print(f"🥇 {results.iloc[0]['Driver']} - {results.iloc[0]['PredictedRaceTime (s)']:.3f}s")
        print(f"🥈 {results.iloc[1]['Driver']} - {results.iloc[1]['PredictedRaceTime (s)']:.3f}s")
        print(f"🥉 {results.iloc[2]['Driver']} - {results.iloc[2]['PredictedRaceTime (s)']:.3f}s")
    else:
        print(results[["Driver", "PredictedRaceTime (s)ால்"]])

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=2024, help="Historical data year")
    parser.add_argument("--race", type=int, default=8, help="Race ID (default 8 for Monaco)")
    args = parser.parse_args()
    
    run_prediction(args.year, args.race)
