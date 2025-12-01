import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer

def add_rolling_average_feature(qualifying_df, recent_results_df):
    """
    Calculates the average finishing position from recent results and adds it to qualifying_df.
    """
    if recent_results_df.empty:
        qualifying_df["RecentForm"] = 10.0 # Default average position
        return qualifying_df
        
    # Calculate mean position per driver
    avg_positions = recent_results_df.groupby("Driver")["Position"].mean().reset_index()
    avg_positions.rename(columns={"Position": "RecentForm"}, inplace=True)
    
    # Merge into qualifying data
    qualifying_df = qualifying_df.merge(avg_positions, on="Driver", how="left")
    
    # Fill NaN for drivers who didn't race recently
    qualifying_df["RecentForm"] = qualifying_df["RecentForm"].fillna(10.0)
    
    return qualifying_df

def calculate_team_performance(qualifying_df, recent_results_df):
    """
    Calculates Team Performance based on recent points scored.
    """
    if recent_results_df is None or recent_results_df.empty or "Points" not in recent_results_df.columns:
        qualifying_df["TeamPerformanceScore"] = 0.5
        return qualifying_df
        
    # Sum points by Team
    team_points = recent_results_df.groupby("TeamName")["Points"].sum()
    max_points = team_points.max()
    
    if max_points == 0:
        max_points = 1 # Avoid division by zero
        
    team_scores = (team_points / max_points).to_dict()
    
    # If qualifying_df doesn't have TeamName, we have a problem.
    # The API loader now adds it.
    if "TeamName" in qualifying_df.columns:
        qualifying_df["TeamPerformanceScore"] = qualifying_df["TeamName"].map(team_scores).fillna(0.1)
    else:
        # Fallback if TeamName missing
        qualifying_df["TeamPerformanceScore"] = 0.5
        
    return qualifying_df

def process_sector_times(laps_df):
    """
    Aggregates sector times from a laps dataframe.
    """
    if laps_df.empty:
        return pd.DataFrame()
        
    # Group by driver and calculate mean sector times
    sector_times = laps_df.groupby("Driver").agg({
        "Sector1Time (s)": "mean",
        "Sector2Time (s)": "mean",
        "Sector3Time (s)": "mean"
    }).reset_index()

    sector_times["TotalSectorTime (s)"] = (
        sector_times["Sector1Time (s)"] +
        sector_times["Sector2Time (s)"] +
        sector_times["Sector3Time (s)"]
    )
    return sector_times

def prepare_race_features(qualifying_df, historical_laps_df, recent_results_df=None, practice_df=None, track_stats=None, weather_data=None):
    """
    Merges qualifying data with historical data and calculates features dynamically.
    """
    # 1. Feature: Team Performance (Dynamic)
    qualifying_df = calculate_team_performance(qualifying_df, recent_results_df)
    
    # 2. Feature: Recent Form (Dynamic)
    if recent_results_df is not None:
        qualifying_df = add_rolling_average_feature(qualifying_df, recent_results_df)
    else:
        qualifying_df["RecentForm"] = 10.0

    # 3. Feature: Overtaking Potential (Track/Driver Specific)
    if track_stats:
        qualifying_df["AveragePositionChange"] = qualifying_df["Driver"].map(track_stats).fillna(0.0)
    else:
        qualifying_df["AveragePositionChange"] = 0.0

    # 4. Feature: Practice Pace (The "Real" Race Pace)
    if practice_df is not None and not practice_df.empty:
        qualifying_df = qualifying_df.merge(practice_df, on="Driver", how="left")
        
        # Impute missing practice pace with Qualifying Time * 1.1 (approx 10% slower)
        # or use the median of other drivers
        median_pace = qualifying_df["PracticePace (s)"].median()
        if pd.isna(median_pace):
            median_pace = qualifying_df["QualifyingTime (s)"].mean() * 1.1
            
        qualifying_df["PracticePace (s)"] = qualifying_df["PracticePace (s)"].fillna(median_pace)
        
        # Simple mapping for Tyres (Soft=1, Medium=2, Hard=3, Intermediate=4, Wet=5)
        tyre_map = {"SOFT": 1, "MEDIUM": 2, "HARD": 3, "INTERMEDIATE": 4, "WET": 5}
        qualifying_df["TyreCode"] = qualifying_df["TyreCompound"].map(tyre_map).fillna(2) # Assume Medium
    else:
        # Fallback if no practice data
        qualifying_df["PracticePace (s)"] = qualifying_df["QualifyingTime (s)"] * 1.1
        qualifying_df["TyreCode"] = 2
    
    # 5. Weather Adjustment (Prediction8 Logic)
    rain_prob = weather_data.get("rain_probability", 0) if weather_data else 0
    
    # Prediction8 logic: if rain >= 0.75, apply wet factor.
    # We don't have the "WetPerformanceFactor" column, so we will apply a flat penalty
    # based on recent form? Or just pass the probability as a strong feature.
    # Let's enhance the feature itself.
    
    # Note: We treat "QualifyingTime" as the BASE feature.
    qualifying_df["QualifyingTime"] = qualifying_df["QualifyingTime (s)"]
    
    if rain_prob >= 0.75:
        # Mocking a "Wet Factor": Slower cars (higher Quali time) might suffer more?
        # Or just add a flag.
        qualifying_df["IsWetRace"] = 1
    else:
        qualifying_df["IsWetRace"] = 0

    # 6. Merge with Historical Sector Times
    sector_times = process_sector_times(historical_laps_df)
    merged_data = qualifying_df.merge(sector_times[["Driver", "TotalSectorTime (s)"]], on="Driver", how="left")
    
    # Add scalar features
    merged_data["RainProbability"] = rain_prob
    merged_data["Temperature"] = weather_data.get("temperature", 20) if weather_data else 20
    
    return merged_data
def impute_missing_features(X_df):
    """
    Imputes missing values in the feature set.
    """
    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X_df)
    return X_imputed
