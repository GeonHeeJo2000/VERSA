# Accessing Statsbomb data based on the given path
# Public datasets (LaLiga 2017/2018, World Cup 2018): https://github.com/statsbomb/open-data.git  
# Request-based dataset (J1 League 2024): https://www.hudl.com/blog/j1-league-free-data-statsbomb  
# Since the J1 League data format differs from the existing StatsBomb loader, an additional preprocessing step was implemented to unify the data formats.

import os
import copy
import json
import warnings
import pandas as pd
from tqdm import tqdm
warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)

from env import STATSBOMB_DATA_DIR

# J League info
J_LEAGUE_INFO = {
    "competition_id": 108, 
    "season_id": 282, 
    "country_name": "Japan", 
    "competition_name": "J1 League", 
    "competition_gender": "male",
    "competition_youth": False,
    "competition_international": False,
    "season_name": "2024",
    "match_updated": None,
    "match_updated_360": None,
    "match_available_360": None,
    "match_available": None
}

def reconstruct_nested_dict(data: list[dict]) -> list[dict]:
    """
        Reconstructs nested dictionaries from a list of flattened dictionaries.
        ex) [{"player.id": 1, "player.name": 2] -> [{"player": {"id": 1, "name": 2}}]
    """

    def is_missing_value(value) -> bool:
        """Check if a value is missing."""
        return (
            (not isinstance(value, list) and pd.isna(value)) or
            (isinstance(value, list) and pd.isna(value[0])) or
            (isinstance(value, list) and (value[0] == "null"))
        )
    
    nested_list = []
    for flat_data in tqdm(data, desc="Reconstructing nested dictionaries"):
        nested_data = {}

        for key, value in flat_data.items():
            if is_missing_value(value):
                continue
            
            current_level = nested_data
            parts = key.split('.') # Split by '.' to create nested dictionaries
            for part in parts[:-1]:
                current_level = current_level.setdefault(part, {}) # Create a new dict if the part doesn't exist
            
            current_level[parts[-1]] = value
        nested_list.append(nested_data)
     
    return nested_list

def load_public_data():
    # !git clone https://github.com/statsbomb/open-data.git
    # !mv open-data/data/events open-data/data/lineups open-data/data/matches open-data/data/competitions.json $STATSBOMB_DATA_DIR
    # !rm -rf open-data

    if os.path.exists(os.path.join(STATSBOMB_DATA_DIR, "competitions.json")):
        print(f"Public data already exists in {STATSBOMB_DATA_DIR}. Skipping download.")
    else:
        os.system(f"git clone https://github.com/statsbomb/open-data.git")
        os.system(f"mv open-data/data/events open-data/data/lineups open-data/data/matches open-data/data/competitions.json {STATSBOMB_DATA_DIR}")
        os.system(f"rm -rf open-data")

def load_competitions() -> pd.DataFrame:
    competition_json = os.path.join(STATSBOMB_DATA_DIR, "competitions.json")
    with open(competition_json, "r") as file:
        competitions = json.load(file)

    competitions = pd.DataFrame(competitions)
    
    # LaLiga and World Cup
    competitions = competitions[
        ((competitions["competition_id"] == 11) & (competitions["season_id"] == 1)) |
        ((competitions["competition_id"] == 43) & (competitions["season_id"] == 3)) 
    ]
    
    # Adding J League info to competitions DataFrame
    competitions = pd.concat([competitions, pd.DataFrame([J_LEAGUE_INFO])], ignore_index=True)
    
    # Saving the updated competitions DataFrame to competitions.json
    with open(STATSBOMB_DATA_DIR / "competitions.json", "w", encoding="utf-8") as f:
        json.dump(competitions.to_dict(orient="records"), f, ensure_ascii=False, indent=4)
    
    return competitions

def load_matches() -> pd.DataFrame:
    matches_json = os.path.join(STATSBOMB_DATA_DIR, "JLEAGUE1", "sb_matches.json")
    with open(matches_json, "r") as file:
        match_json = json.load(file)
        
    match_nested_list = reconstruct_nested_dict(match_json)

    # Save matches/108/282.json
    os.makedirs(STATSBOMB_DATA_DIR / "matches" / str(J_LEAGUE_INFO["competition_id"]), exist_ok=True)
    with open(STATSBOMB_DATA_DIR / "matches" / str(J_LEAGUE_INFO["competition_id"]) / str(f"{J_LEAGUE_INFO['season_id']}.json"), "w", encoding="utf-8") as f:
        json.dump(match_nested_list, f, ensure_ascii=False, indent=4)
    
    return pd.DataFrame(match_nested_list)

def load_events(match_ids) -> pd.DataFrame:
    events_json = os.path.join(STATSBOMB_DATA_DIR, "JLEAGUE1", "Statsbomb_J1_League.json")
    with open(events_json, "r") as file:
        event_dict = json.load(file)
        
    event_json = pd.DataFrame(event_dict).to_dict(orient="records")
    event_nested_list = reconstruct_nested_dict(event_json)
    
    all_match_events = []
    os.makedirs(STATSBOMB_DATA_DIR / "events", exist_ok=True)
    for match_id in tqdm(match_ids, desc="Reconstructing events for each match and saving to JSON files"):
        match_events = copy.deepcopy([event for event in event_nested_list if event["match_id"] == match_id]) # list class is mutable in Python

        for e in match_events:
            # Reconstruct tactics information
            e["tactics"] = {
                "formation": e.get("tactics", {}).get("formation"),
                "lineup": [
                    {
                        "player": {
                            "id": row.get("player.id"),
                            "name": row.get("player.name")
                        },
                        "position": {
                            "id": row.get("position.id"),
                            "name": row.get("position.name")
                        },
                        "jersey_number": row.get("jersey_number")
                    }
                    for row in pd.DataFrame(e.get("tactics", {}).get("lineup", [])).to_dict(orient="records")
                ]
            }

        all_match_events.extend(match_events)
        with open(STATSBOMB_DATA_DIR / "events" / f"{match_id}.json", "w", encoding="utf-8") as f:
            json.dump(match_events, f, ensure_ascii=False, indent=4)
        
    return pd.DataFrame(all_match_events)
    
def load_lineups(match_ids) -> pd.DataFrame:
    events_json = os.path.join(STATSBOMB_DATA_DIR, "JLEAGUE1", "Statsbomb_J1_League.json")
    with open(events_json, "r") as file:
        event_dict = json.load(file)
        
    event_json = pd.DataFrame(event_dict).to_dict(orient="records")
    event_nested_list = reconstruct_nested_dict(event_json)
    
    all_lineups = []
    os.makedirs(STATSBOMB_DATA_DIR / "lineups", exist_ok=True)
    for match_id in tqdm(match_ids, desc="Reconstructing lineup"):
        match_events = [event for event in event_nested_list if event["match_id"] == match_id]
        match_lineup = [
            {
                "team_id": e.get("team", {}).get("id"), 
                "team_name": e.get("team", {}).get("name"),
                "player_id": row.get("player.id"), 
                "player_name": row.get("player.name"), 
                "player_nickname": row.get("player.name"), 
                "jersey_number": row.get("jersey_number"),
                "positions": [{"position_id": row.get("position.id"), "position_name": row.get("position.name")}],
                
            }
            for e in match_events
            for row in pd.DataFrame(e.get("tactics", {}).get("lineup", [])).to_dict(orient="records")
        ]

        # drop duplicates 
        df_lineup = pd.DataFrame(match_lineup).drop_duplicates(subset=["player_id", "team_id"])

        # restructure lineup by team
        nested_lineup = [{
                "team_id": int(team_id),
                "team_name": team_name,
                "lineup": group_df.drop(columns=["team_id", "team_name"]).to_dict(orient="records")
            }
            for (team_id, team_name), group_df in df_lineup.groupby(["team_id", "team_name"])
        ]           
        
        all_lineups.extend(match_lineup)
        with open(STATSBOMB_DATA_DIR / "lineups" / f"{match_id}.json", "w", encoding="utf-8") as f:
            json.dump(nested_lineup, f, ensure_ascii=False, indent=4)

    return pd.DataFrame(all_lineups)

def load_statsbomb_data():
    """
        Public datasets are already saved by Git Clone (load_public_data).
        We access the data separately and save it under statsbomb/JLEAGUE (https://www.hudl.com/blog/j1-league-free-data-statsbomb).
        These data (competitions, matches, events, and lineups) can then be added to the existing StatsBomb directory structure.
    """
    os.makedirs(STATSBOMB_DATA_DIR, exist_ok=True)
    
    # download the public data
    load_public_data()

    print(f"== StatsBomb Data Loaded ==")
    competitions = load_competitions()
    print(f"\nCompetitions: {len(competitions)}")
    print(competitions)
    
    games = load_matches()
    print(f"\nGames: {len(games)}")
    print(games)
    
    events = load_events(games["match_id"].tolist())
    print(f"\nEvents: {len(events)}")
    print(events)
    
    lineups = load_lineups(games["match_id"].tolist())
    print(f"\nLineups: {len(lineups)}")
    print(lineups)
    
    print(f"== StatsBomb Data Saved to {STATSBOMB_DATA_DIR} ==")