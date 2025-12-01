import fastf1
import pandas as pd
import os

# Enable caching globally for the module
CACHE_DIR = "f1_cache"
if not os.path.exists(CACHE_DIR):
    os.makedirs(CACHE_DIR)
fastf1.Cache.enable_cache(CACHE_DIR)

def load_race_data(year, race_id, session_type="R"):
    """
    Loads a specific race session using FastF1.
    
    Args:
        year (int): Season year (e.g., 2024)
        race_id (int or str): Race number (e.g., 8) or name (e.g., "Monaco")
        session_type (str): Session identifier (default "R" for Race)
        
    Returns:
        fastf1.core.Session: The loaded session object.
    """
    try:
        session = fastf1.get_session(year, race_id, session_type)
        session.load()
        return session
    except Exception as e:
        print(f"Error loading session {year} - {race_id}: {e}")
        return None

def extract_lap_data(session):
    """
    Extracts and processes lap times and sector times from a loaded session.
    
    Args:
        session (fastf1.core.Session): The loaded session object.
        
    Returns:
        pd.DataFrame: Processed DataFrame containing Driver, LapTime (s), and Sector times.
    """
    if session is None or session.laps is None:
        return pd.DataFrame()

    # Select relevant columns
    laps = session.laps[["Driver", "LapTime", "Sector1Time", "Sector2Time", "Sector3Time"]].copy()
    
    # Drop rows with missing timing data
    laps.dropna(subset=["LapTime"], inplace=True)

    # Convert timdelta to seconds
    time_cols = ["LapTime", "Sector1Time", "Sector2Time", "Sector3Time"]
    for col in time_cols:
        if col in laps.columns:
            laps[f"{col} (s)"] = laps[col].dt.total_seconds()

    # Return the cleaned dataframe
    return laps
