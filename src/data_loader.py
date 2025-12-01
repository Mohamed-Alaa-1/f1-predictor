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
    Filters out Pit Stops (In/Out laps) and Safety Car laps for pure race pace.
    
    Args:
        session (fastf1.core.Session): The loaded session object.
        
    Returns:
        pd.DataFrame: Processed DataFrame containing Driver, LapTime (s), and Sector times.
    """
    if session is None or session.laps is None:
        return pd.DataFrame()

    # Pick only valid racing laps:
    # - No 'InLap' or 'OutLap' (Pit stops)
    # - TrackStatus == '1' (Green flag, no SC/VSC)
    # - Not deleted laps
    
    # Note: fastf1 'pick_quicklaps' does some of this, but let's be explicit.
    laps = session.laps.copy()
    
    # Filter out pit laps
    laps = laps[(laps["PitOutTime"].isna()) & (laps["PitInTime"].isna())]
    
    # Filter for Green Flag only (if TrackStatus data is available)
    if "TrackStatus" in laps.columns:
        laps = laps[laps["TrackStatus"] == "1"]
        
    # Drop rows with missing timing data
    laps.dropna(subset=["LapTime"], inplace=True)

    # Select relevant columns
    cols = ["Driver", "LapTime", "Sector1Time", "Sector2Time", "Sector3Time"]
    # Ensure cols exist
    cols = [c for c in cols if c in laps.columns]
    laps = laps[cols].copy()

    # Convert timdelta to seconds
    time_cols = ["LapTime", "Sector1Time", "Sector2Time", "Sector3Time"]
    for col in time_cols:
        if col in laps.columns:
            laps[f"{col} (s)"] = laps[col].dt.total_seconds()

    # Return the cleaned dataframe
    return laps

def get_driver_mapping(session):
    """
    Extracts a mapping of DriverName -> Abbreviation (e.g. 'Max Verstappen' -> 'VER')
    and Team Name from a loaded session.
    
    Args:
        session (fastf1.core.Session): The loaded session object.
        
    Returns:
        dict: Mapping of Full Name -> TLA (Three Letter Acronym)
        dict: Mapping of TLA -> Team Name
    """
    if session.results is None:
        return {}, {}
        
    # FastF1 results object contains the driver info
    drivers = session.results
    
    name_to_code = {}
    code_to_team = {}
    
    for _, row in drivers.iterrows():
        # create full name
        full_name = f"{row['FirstName']} {row['LastName']}"
        tla = row['Abbreviation']
        team = row['TeamName']
        
        name_to_code[full_name] = tla
        code_to_team[tla] = team
        
    return name_to_code, code_to_team

def load_qualifying_data(csv_path):
    """
    Loads qualifying data from a CSV file.
    Expected columns: 'Driver', 'QualifyingTime'
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Qualifying data file not found: {csv_path}")
        
    df = pd.read_csv(csv_path)
    
    # Rename columns to match internal schema if necessary, or just validate
    if "QualifyingTime" in df.columns:
         df.rename(columns={"QualifyingTime": "QualifyingTime (s)"}, inplace=True)
         
    return df

def load_qualifying_session_from_api(year, race_id):
    """
    Fetches the actual Qualifying session results from FastF1.
    
    Args:
        year (int): Year of the race.
        race_id (int): Race number.
        
    Returns:
        pd.DataFrame: DataFrame with ['Driver', 'QualifyingTime (s)']
    """
    try:
        session = fastf1.get_session(year, race_id, "Q")
        session.load()
        
        if session.results is None:
            return pd.DataFrame()
            
        # Extract Driver and Qualifying Time
        # FastF1 'Time' column in results is the gap to winner in Race, 
        # but in Quali results, we usually look at 'Q3', 'Q2', 'Q1' columns.
        # However, session.results usually has a 'Q3' column with timedelta.
        
        results = session.results.copy()
        
        # We want the fastest time set by the driver.
        # Usually 'Q3' is the final time for top 10, 'Q2' for 11-15, etc.
        # But simpler is to take the minimum of valid Q1, Q2, Q3 times if available, 
        # or use the 'Time' column if it represents the grid position time.
        # Actually, session.results['Q3'] is the Q3 time.
        
        # Let's prioritize Q3 -> Q2 -> Q1
        # Note: fastf1 v3.x results structure:
        # Columns: Driver, Abbreviation, Q1, Q2, Q3 ...
        
        def get_best_quali_time(row):
            # Times are NaT if not set
            q3 = row['Q3']
            q2 = row['Q2']
            q1 = row['Q1']
            
            if pd.notna(q3): return q3
            if pd.notna(q2): return q2
            if pd.notna(q1): return q1
            return pd.NaT

        results['BestQualiTime'] = results.apply(get_best_quali_time, axis=1)
        
        # Drop drivers with no time
        results.dropna(subset=['BestQualiTime'], inplace=True)
        
        # Convert to seconds
        results['QualifyingTime (s)'] = results['BestQualiTime'].dt.total_seconds()
        
        # Rename Abbreviation to Driver to match our schema
        results.rename(columns={'Abbreviation': 'Driver'}, inplace=True)
        
        # Include TeamName if available
        cols = ['Driver', 'QualifyingTime (s)']
        if 'TeamName' in results.columns:
            cols.append('TeamName')
            
        return results[cols]
        
    except Exception as e:
        print(f"Error loading qualifying session from API: {e}")
        return pd.DataFrame()

def get_recent_results(year, current_race_id, n_races=3):
    """
    Fetches the results of the last N races to calculate form.
    
    Args:
        year (int): Current season year.
        current_race_id (int): Current race number (we want races BEFORE this).
        n_races (int): Number of previous races to fetch.
        
    Returns:
        pd.DataFrame: DataFrame with columns ['Driver', 'Position', 'RaceID', 'TeamName', 'Points']
    """
    all_results = []
    
    # Calculate range of races to fetch
    # If current_race_id is 8, we want 7, 6, 5.
    start_race = max(1, current_race_id - n_races)
    end_race = current_race_id - 1
    
    if end_race < start_race:
        return pd.DataFrame()

    for race_num in range(start_race, end_race + 1):
        try:
            session = fastf1.get_session(year, race_num, "R")
            session.load(laps=False, telemetry=False, weather=False, messages=False) # optimize load
            
            if session.results is not None:
                results = session.results[["Abbreviation", "Position", "TeamName", "Points"]].copy()
                results.rename(columns={"Abbreviation": "Driver"}, inplace=True)
                results["RaceID"] = race_num
                all_results.append(results)
        except Exception as e:
            print(f"Could not load recent race {race_num}: {e}")
            continue
            
    if not all_results:
        return pd.DataFrame()
        
    return pd.concat(all_results)

def get_practice_pace(year, race_id, session_type="FP2"):
    """
    Fetches practice data to calculate race pace simulations.
    FP2 is usually the best representative for race pace.
    
    Returns:
        pd.DataFrame: ['Driver', 'PracticePace (s)', 'TyreCompound']
    """
    try:
        session = fastf1.get_session(year, race_id, session_type)
        session.load(weather=False, messages=False) # Light load
        
        if session.laps is None or session.laps.empty:
            return pd.DataFrame()
            
        # Filter for representative laps:
        # 1. Not an 'Out Lap' or 'In Lap'
        # 2. Clean laps (not deleted)
        laps = session.laps.pick_quicklaps().copy() # Removes outliers automatically
        
        # We want the average pace, which represents the 'Long Run' pace
        # Group by Driver
        practice_data = laps.groupby("Driver").agg({
            "LapTime": "mean",
            "Compound": lambda x: x.mode().iloc[0] if not x.mode().empty else "UNKNOWN"
        }).reset_index()
        
        practice_data["PracticePace (s)"] = practice_data["LapTime"].dt.total_seconds()
        practice_data.rename(columns={"Compound": "TyreCompound"}, inplace=True)
        
        return practice_data[["Driver", "PracticePace (s)", "TyreCompound"]]
        
    except Exception as e:
        print(f"Error loading practice data ({session_type}): {e}")
        return pd.DataFrame()

def get_track_overtaking_stats(year, race_id, lookback_years=2):
    """
    Calculates the average position change (Grid - Finish) for the specific track
    based on previous years.
    
    Returns:
        float: Average position change per driver (Global stat for the track)
        or dict: Average position change per driver (if driver specific)
    """
    # For simplicity, we want a "Track Factor" -> Is this track easy to overtake?
    # High positive number = Hard to overtake (people stay in pos? No wait.)
    # Grid - Finish:
    # Start P1, Finish P1 = 0
    # Start P10, Finish P5 = 5 (Gained)
    # Start P1, Finish P5 = -4 (Lost)
    
    # Actually, prediction8 used a static map per DRIVER.
    # "average_position_change_monaco" -> VER: -1.0 (Lost 1 spot on avg), NOR: +1.0 (Gained 1 spot)
    # We should calculate this PER DRIVER if possible.
    
    stats = {}
    
    # Try fetching previous 2 years of THIS race
    # Problem: race_id changes. We need to match by Circuit Name?
    # For this V2 scope, let's just try (year-1) and (year-2) with same race_id
    # Limitation: Calendar changes (Qatar wasn't race 23 in 2023).
    # We will stick to the passed 'train_race_id' assuming it is the same track.
    
    # Let's implement a simplified version: Get stats from the TRAINING year (which is historical).
    try:
        session = fastf1.get_session(year, race_id, "R")
        session.load(laps=False, telemetry=False, weather=False, messages=False)
        
        if session.results is not None:
            res = session.results.copy()
            # GridPosition vs Position
            res["PosChange"] = res["GridPosition"] - res["Position"]
            
            # Return dict of Driver -> Change
            return res.set_index("Abbreviation")["PosChange"].to_dict()
            
    except Exception as e:
        print(f"Error calculating track stats: {e}")
        
    return {}
