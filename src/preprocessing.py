import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from .hardcoded_data import CLEAN_AIR_RACE_PACE, TEAM_POINTS, DRIVER_TO_TEAM, AVERAGE_POSITION_CHANGE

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

def prepare_race_features(qualifying_df, historical_laps_df, weather_data=None):
    """
    Merges qualifying data with historical data and calculates features.
    
    Args:
        qualifying_df (pd.DataFrame): Dataframe with 'Driver' and 'QualifyingTime (s)'.
        historical_laps_df (pd.DataFrame): Historical race laps.
        weather_data (dict): Optional dict with 'rain_probability' and 'temperature'.
        
    Returns:
        pd.DataFrame: The merged and processed dataframe ready for training/inference.
    """
    # 1. Feature: Clean Air Race Pace
    qualifying_df["CleanAirRacePace (s)"] = qualifying_df["Driver"].map(CLEAN_AIR_RACE_PACE)
    
    # 2. Feature: Team Performance
    max_points = max(TEAM_POINTS.values())
    team_performance_score = {team: points / max_points for team, points in TEAM_POINTS.items()}
    
    qualifying_df["Team"] = qualifying_df["Driver"].map(DRIVER_TO_TEAM)
    qualifying_df["TeamPerformanceScore"] = qualifying_df["Team"].map(team_performance_score)
    
    # 3. Feature: Average Position Change
    qualifying_df["AveragePositionChange"] = qualifying_df["Driver"].map(AVERAGE_POSITION_CHANGE)
    
    # 4. Weather Adjustment
    rain_prob = weather_data.get("rain_probability", 0) if weather_data else 0
    temp = weather_data.get("temperature", 20) if weather_data else 20
    
    # Apply simple rain penalty logic (if > 75% rain, reduce performance)
    # Note: In the original script, it multiplied by 'WetPerformanceFactor' but that column didn't exist in the source shown.
    # We'll implement a simplified logic here or leave it as identity for now if factors aren't provided.
    qualifying_df["QualifyingTime"] = qualifying_df["QualifyingTime (s)"]
    if rain_prob >= 0.75:
         # Placeholder for wet adjustment if we had a wet factor per driver
         pass

    # 5. Merge with Historical Sector Times
    sector_times = process_sector_times(historical_laps_df)
    merged_data = qualifying_df.merge(sector_times[["Driver", "TotalSectorTime (s)"]], on="Driver", how="left")
    
    # Add scalar features
    merged_data["RainProbability"] = rain_prob
    merged_data["Temperature"] = temp
    
    return merged_data

def impute_missing_features(X_df):
    """
    Imputes missing values in the feature set.
    """
    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X_df)
    return X_imputed
