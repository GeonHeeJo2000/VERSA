import os
import copy
import json
import warnings
import pandas as pd
from tqdm import tqdm
from joblib import Parallel, delayed
from tqdm_joblib import tqdm_joblib

warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)

from env import BEPRO_DATA_DIR

AUTHORIZATION_TOKEN = "" # Replace with your actual api token
COMPETITION_URL_TEMPLATE = "" # Replace with the actual league URL
SEASON_URL_TEMPLATE = "" # Replace with the actual season URL template
TEAM_URL_TEMPLATE = "" # Replace with the actual team URL template
PLAYER_URL_TEMPLATE = "" # Replace with the actual player URL template
MATCH_URL_TEMPLATE = "" # Replace with the actual match URL template
DETAILED_MATCH_URL_TEMPLATE = "" # Replace with the actual detailed match URL template

def load_competitions() -> pd.DataFrame:
    competition_path = os.path.join(BEPRO_DATA_DIR, "competitions.json")
    command = f'curl -X GET {COMPETITION_URL_TEMPLATE} -H "Authorization: Bearer {AUTHORIZATION_TOKEN}" -o {competition_path}'
    os.system(command)

    with open(competition_path, "r") as f:
        competitions = json.load(f)
    
    # Filter for K LEAGUE 1 and K LEAGUE 2
    competitions = [league_info for league_info in competitions["result"] if league_info["name_en"] in ["K LEAGUE 1", "K LEAGUE 2"]]
    
    with open(BEPRO_DATA_DIR / "competitions.json", "w", encoding="utf-8") as f:
        json.dump(competitions, f, ensure_ascii=False, indent=4)

    # Create directories for each league
    for competition_info in competitions:
        competition_name = competition_info["name_en"].replace(" ", "")
        competition_path = os.path.join(BEPRO_DATA_DIR, competition_name)
        
        os.makedirs(competition_path, exist_ok=True)
        print(f"{competition_name} directory created.")
        
    return pd.DataFrame(competitions)

def load_seasons() -> pd.DataFrame:
    with open(BEPRO_DATA_DIR / "competitions.json", "r") as f:
        competitions = json.load(f)
    
    all_seasons = []
    for competition_info in competitions:
        competition_name = competition_info["name_en"].replace(" ", "")
        competition_id = competition_info["id"]

        season_path = os.path.join(BEPRO_DATA_DIR, competition_name, "season.json")
        season_url_template = SEASON_URL_TEMPLATE.format(league_id=competition_id)

        command = f'curl -X GET {season_url_template} -H "Authorization: Bearer {AUTHORIZATION_TOKEN}" -o {season_path}'
        os.system(command)

        with open(season_path, "r") as f:
            season = json.load(f)
            
        # Save season data as JSON
        season = [season_info for season_info in season["result"] if season_info["name"] in ["2021", "2022", "2023", "2024", "2025", "2026"]] # Filter for seasons 2021-2025
        with open(season_path, "w", encoding="utf-8") as f:
            json.dump(season, f, ensure_ascii=False, indent=4)
        
        all_seasons.extend(season)

    # Create directories for each season
    for competition_info in competitions:
        competition_name = competition_info["name_en"].replace(" ", "")
        competition_id = competition_info["id"]

        season_path = os.path.join(BEPRO_DATA_DIR, competition_name, "season.json")
        with open(season_path, "r") as f:
            season = json.load(f)

        for season_info in season:
            season_path = os.path.join(BEPRO_DATA_DIR, competition_name, season_info["name"])
            os.makedirs(season_path, exist_ok=True)
        
    return pd.DataFrame(all_seasons)

def load_teams(league_season_dict: dict) -> pd.DataFrame:
    all_teams = []
    for league_name, season_dict in league_season_dict.items():
        for season_name, season_id in season_dict.items():
            team_path = os.path.join(BEPRO_DATA_DIR, league_name, season_name, "team.json")

            team_url_template = TEAM_URL_TEMPLATE.format(season_id=season_id)
            print(team_url_template)
            dd
            command = f'curl -X GET {team_url_template} -H "Authorization: Bearer {AUTHORIZATION_TOKEN}" -o {team_path}'
            os.system(command)

            with open(team_path, "r") as f:
                team = json.load(f)
            print(team)
            dd
            # Save team data as JSON
            team = [team_info for team_info in team["result"]]
            with open(team_path, "w", encoding="utf-8") as f:
                json.dump(team, f, ensure_ascii=False, indent=4)
            
            all_teams.extend(team)
            
    return pd.DataFrame(all_teams)

def load_players(league_season_dict: dict) -> pd.DataFrame:
    all_players = []
    for league_name, season_dict in tqdm(league_season_dict.items(), desc="Processing leagues"):
        for season_name, season_id in season_dict.items():
            season_path = os.path.join(BEPRO_DATA_DIR, league_name, season_name)
            team_path = os.path.join(season_path, "team.json")
            
            # Create player directory.
            base_player_path = os.path.join(season_path, "player")
            os.makedirs(base_player_path, exist_ok=True)

            with open(team_path, "r") as f:
                team = json.load(f)

            for team_info in team:
                team_id = team_info["id"]
                player_path = os.path.join(base_player_path, f"{team_id}.json")
                
                player_url_template = PLAYER_URL_TEMPLATE.format(team_id=team_id)
                command = f'curl -X GET {player_url_template} -H "Authorization: Bearer {AUTHORIZATION_TOKEN}" -o {player_path}'
                os.system(command)
                
                with open(player_path, "r") as f:
                    player = json.load(f)
                
                # Save player data as JSON
                player = [player_info for player_info in player["result"]]  
                with open(player_path, "w", encoding="utf-8") as f:
                    json.dump(player, f, ensure_ascii=False, indent=4)
                    
                all_players.extend(player)
                
    return pd.DataFrame(all_players)

def load_matches(league_season_dict: dict) -> pd.DataFrame:
    all_matches = []
    for league_name, season_dict in tqdm(league_season_dict.items(), desc="Processing leagues"):
        for season_name, season_id in season_dict.items():
            season_path = os.path.join(BEPRO_DATA_DIR, league_name, season_name)

            # If the data extraction limit of 100 is exceeded, use match_url to fetch the next set of data.
            match_url_template = MATCH_URL_TEMPLATE.format(season_id=season_id)
            match_url = match_url_template

            # file_list: For merging the limited match data later.
            file_list = []
            file_number = 1

            while True:
                # The path for storing the divided match data. ex) match_1.json, match_2.json, ... 
                match_path = os.path.join(season_path, f"match_{file_number}.json")
                file_list.append(match_path)

                command = f'curl -X GET {match_url} -H "Authorization: Bearer {AUTHORIZATION_TOKEN}" -o {match_path}'
                os.system(command)
                
                with open(match_path, "r") as f:
                    match = json.load(f)
                
                # next: URL for fetching the next set of divided data
                next = match["next"]
                if next is None: # still no more matches to load.
                    break
                else:
                    # match_url: When passing the URL directly to the shell command, it must be enclosed in double quotes ("URL").
                    match_url = f'"{next}"'
                    file_number += 1

            # Merging the divided match data stored in file_list.
            merged_result = []
            for file_name in file_list:
                with open(file_name, 'r') as file:
                    data = json.load(file)

                merged_result.extend(data["result"])
                os.remove(file_name)  # Delete the file after merging

            # Merged match data storage
            match_path = os.path.join(season_path, "match.json")
            with open(match_path, "w", encoding="utf-8") as f:
                json.dump(merged_result, f, ensure_ascii=False, indent=4)
                
            all_matches.extend(merged_result)

    return pd.DataFrame(all_matches)
      
def load_match_infos(league_season_dict: dict, n_jobs=-1) -> pd.DataFrame:
    """
        For each match, we load detailed match data (lineup, formation, team stats, player stats, player stats extended, sequence data, physical event data).
    """
    def preprocess_detailed_match_data(league_name, season_name):
        season_path = os.path.join(BEPRO_DATA_DIR, league_name, season_name)
        with open(os.path.join(season_path, "match.json"), "r") as f:
            match = json.load(f)

        all_season_match_infos = []
        for match_id in [m["id"] for m in match]:
            detailed_match_path = os.path.join(season_path, "match", str(match_id))
            os.makedirs(detailed_match_path, exist_ok=True)
            
            match_url_template = DETAILED_MATCH_URL_TEMPLATE.format(match_id=match_id)
                        
            # The path for storing the info dataset (info.json)
            match_info_path = os.path.join(detailed_match_path, "info.json")
            command = f'curl -X GET {match_url_template} -H "Authorization: Bearer {AUTHORIZATION_TOKEN}" -o {match_info_path}'
            os.system(command)

            with open(match_info_path, "r") as f:
                match_info = json.load(f)

            print(f"\n====== Match Info for Match ID {match_id} ======")
            print(match_info)
            
            
            # Save match info data as JSON. match_info: Dict
            with open(match_info_path, "w", encoding="utf-8") as f:
                json.dump(match_info["result"], f, ensure_ascii=False, indent=4)
            all_season_match_infos.append(match_info["result"]) # match_info["result"]: dict
            
            for data_format in ['tracking', 'lineup', 'formation', 'team_stats', 'player_stats', 
                                'player_stats_extended', 'sequence_data', 'physical_event_data']:
                # The path for storing the detailed match data. ex) lineup.json, formation.json, team_stats.json, ...
                detailed_match_info_path = os.path.join(detailed_match_path, f"{data_format}.json")
                
                detailed_match_url_template = os.path.join(match_url_template, data_format)
                command = f'curl -X GET {detailed_match_url_template} -H "Authorization: Bearer {AUTHORIZATION_TOKEN}" -o {detailed_match_info_path}'
                os.system(command)  
                
                with open(detailed_match_info_path, "r") as f:
                    detailed_match_info = json.load(f)
                
                print(f"\n====== {data_format} for Match ID {match_id} ======")
                print(detailed_match_info)
                dd

                if "result" in detailed_match_info: # Save detailed match data as JSON
                    with open(detailed_match_info_path, "w", encoding="utf-8") as f:
                        json.dump(detailed_match_info["result"], f, ensure_ascii=False, indent=4)
                else:
                    # No permissions to view data
                    pass
        
        return all_season_match_infos

    tasks = []
    for league_name, season_dict in league_season_dict.items():
        for season_name, season_id in season_dict.items():
            tasks.append((league_name, season_name))
    
    all_match_infos = []
    if n_jobs == 1:
        for league_name, season_name in tqdm(tasks, desc="Downloading Detailed Match Data (Single Processing)"):
            match_infos = preprocess_detailed_match_data(league_name, season_name)
            all_match_infos.extend(match_infos)
    else:
        # The reason for not parallelizing at the match level is that the files are stored in a divided manner, so there is a file conflict when parallelizing.
        with tqdm_joblib(tqdm(total=len(tasks), desc="Downloading Detailed Match Data (League/Season Level)")):
            match_infos_list = Parallel(n_jobs=n_jobs, batch_size="auto", backend="threading")(
                delayed(preprocess_detailed_match_data)(league_name, season_name)
                for league_name, season_name in tasks
            )
            
            # Parallel processing returns a list of lists (match_infos_list), so we need to flatten it to get a single list of match infos (all_match_infos).
            for match_infos in match_infos_list:
                all_match_infos.extend(match_infos)
    
    return pd.DataFrame(all_match_infos)
                
def load_events(league_season_dict: dict, n_jobs=-1) -> pd.DataFrame:
    def preprocess_event_data(league_name, season_name):
        season_path = os.path.join(BEPRO_DATA_DIR, league_name, season_name)
        with open(os.path.join(season_path, "match.json"), "r") as f:
            match = json.load(f)
        
        all_season_events = []
        for match_id in [m["id"] for m in match]:
            detailed_match_path = os.path.join(season_path, "match", str(match_id)) 
            os.makedirs(detailed_match_path, exist_ok=True)
            
            match_url_template = DETAILED_MATCH_URL_TEMPLATE.format(match_id=match_id)
            event_url_template = os.path.join(match_url_template, "event_data")
            event_url = event_url_template

            # file_list: For merging the limited match data later. ex) event_data_1.json, event_data_2.json, ...
            file_list = []
            file_number = 1

            while True:
                event_path = os.path.join(detailed_match_path, f"event_data_{file_number}.json")
                command = f'curl -X GET {event_url} -H "Authorization: Bearer {AUTHORIZATION_TOKEN}" -o {event_path}'
                os.system(command)

                file_list.append(event_path)

                with open(event_path, "r") as f:
                    event = json.load(f)
                try:
                    next = event["next"]
                except KeyError:
                    print(event)
                    exit()
                if next is None:
                    break
                else:
                    event_url = f'"{next}"'
                    file_number += 1

            # Merging the divided match data stored in file_list.
            merged_result = []
            for file_name in file_list:
                with open(file_name, 'r') as file:
                    data = json.load(file)
                merged_result.extend(data["result"])
                
            # Merged match data storage
            with open(os.path.join(detailed_match_path, "event_data.json"), "w", encoding="utf-8") as f:
                json.dump(merged_result, f, ensure_ascii=False, indent=4)
            
            # Due to Multi processing, the divided match data stored in file_list is deleted after merging.
            for file_name in file_list:
                os.remove(file_name)  # Delete the file after merging
            
            all_season_events.extend(merged_result)
            
        return all_season_events
    
    tasks = []
    for league_name, season_dict in league_season_dict.items():
        for season_name, season_id in season_dict.items():
            tasks.append((league_name, season_name))
    
    all_events = []
    if n_jobs == 1:
        for league_name, season_name in tasks:
            events = preprocess_event_data(league_name, season_name)
            all_events.extend(events)
    else:
        # The reason for not parallelizing at the match level is that the files are stored in a divided manner, so there is a file conflict when parallelizing.
        with tqdm_joblib(tqdm(total=len(tasks), desc="Downloading Event Data (League/Season Level)")):
            events_list = Parallel(n_jobs=n_jobs, batch_size="auto", backend="threading")(
                delayed(preprocess_event_data)(league_name, season_name)
                for league_name, season_name in tasks
            )
            
            # Parallel processing returns a list of lists (events_list), so we need to flatten it to get a single list of events (all_events).
            for events in events_list:
                all_events.extend(events)
            
    return pd.DataFrame(all_events)
        
def load_bepro_data():
    """
    """
    os.makedirs(BEPRO_DATA_DIR, exist_ok=True)
    
    print(f"== BEPRO Data Loaded ==")
    
    print(f"== Loading Bepro Competitions ==")
    competitions = load_competitions()
    print(f"Competitions: {len(competitions)}")
    print(competitions)
    
    print(f"\n== Loading Bepro Seasons ==")
    seasons = load_seasons()
    print(f"\nSeasons: {len(seasons)}")
    print(seasons)
    
    # Create a dictionary to hold league and season information (fast lookup)
    league_season_dict = {} # dictionary to hold league and season
    for competition_info in competitions.itertuples():
        competition_name = competition_info.name_en.replace(" ", "")
        league_season_dict[competition_name] = {}

        for season_info in seasons[seasons["league_id"] == competition_info.id].itertuples():
            league_season_dict[competition_name][season_info.name] = season_info.id
            break
        break
    print(f"\nLeague-Season Dictionary: {league_season_dict}")
  
    print(f"\n== Loading Bepro Teams ==")
    teams = load_teams(league_season_dict)
    print(f"\nTeams: {len(teams)}")
    print(teams)
    
    # print(f"\n== Loading Bepro Players ==")
    # players = load_players(league_season_dict)
    # print(f"\nPlayers: {len(players)}")
    # print(players)

    # print(f"\n== Loading Bepro Matches ==")
    # games = load_matches(league_season_dict)
    # print(f"\nGames: {len(games)}")
    # print(games)
    
    print(f"\n== Loading Bepro Match Infos ==")
    match_infos = load_match_infos(league_season_dict)
    print(f"\nMatch Infos: {len(match_infos)}")
    print(match_infos)
    
    print(f"\n== Loading Bepro Events ==")
    events = load_events(league_season_dict)
    print(f"\nEvents: {len(events)}")
    print(events)
    
    print(f"== BEPRO Data Saved to {BEPRO_DATA_DIR} ==")