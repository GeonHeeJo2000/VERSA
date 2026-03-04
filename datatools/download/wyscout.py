# Accessing data based on the given path
# Download based on Wyscout API

import os
import json
import warnings
import pandas as pd
from tqdm import tqdm
warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)

from datatools.loaders.wyscout import PublicWyscoutLoader
from env import WYSCOUNT_DATA_DIR

def load_public_data():
    # download: download the data if not already present in WYSCOUNT_DATA_DIR
    
    if os.path.exists(os.path.join(WYSCOUNT_DATA_DIR, "competitions.json")):
        print(f"Public data already exists in {WYSCOUNT_DATA_DIR}. Skipping download.")
        wyscout_loader = PublicWyscoutLoader(root=WYSCOUNT_DATA_DIR, download=False)
    else:
        wyscout_loader = PublicWyscoutLoader(root=WYSCOUNT_DATA_DIR, download=True)
    
    return wyscout_loader

def load_competitions(wyscout_loader: PublicWyscoutLoader) -> pd.DataFrame:
    """
    Load competitions data from WyscoutLoader and filter for specific competitions (LaLiga, EPL, Serie A, Bundesliga, Ligue 1, World Cup).
    """
    competitions = wyscout_loader.competitions()
      
    return competitions

def load_matches(wyscout_loader: PublicWyscoutLoader, competitions: pd.DataFrame) -> pd.DataFrame:
    # Get games from all selected competitions
    games = pd.concat([
        wyscout_loader.games(row.competition_id, row.season_id)
        for row in competitions.itertuples()
    ])
    
    return games
    
def load_teams(wyscout_loader: PublicWyscoutLoader, games: pd.DataFrame) -> pd.DataFrame:
    games_verbose = tqdm(list(games.itertuples()), desc="Loading team data")
    teams = pd.concat([
        wyscout_loader.teams(game.game_id)
        for game in games_verbose
    ])
    teams = teams.drop_duplicates(subset=["team_id"]).reset_index(drop=True)
    
    return teams

def load_players(wyscout_loader: PublicWyscoutLoader, games: pd.DataFrame) -> pd.DataFrame:
    games_verbose = tqdm(list(games.itertuples()), desc="Loading player data")
    players = pd.concat(
        [wyscout_loader.players(game.game_id) 
         for game in games_verbose]
    )
    players = players.drop_duplicates(subset=["player_id"]).reset_index(drop=True)
    
    return players

def load_events(wyscout_loader: PublicWyscoutLoader, games: pd.DataFrame) -> pd.DataFrame:
    games_verbose = tqdm(list(games.itertuples()), desc="Loading event data")
    events = pd.concat(
        [wyscout_loader.events(game.game_id) 
         for game in games_verbose]        
    )

    return events

def load_wyscout_data():
    """
        Most of the Wyscout data (competitions, games, teams, players, events) are already saved by the WyscoutLoader (load_public_data).
        We only need to save the competitions file separately for easier access.
    """
    os.makedirs(WYSCOUNT_DATA_DIR, exist_ok=True)
    
    # download the public data
    wyscout_loader = load_public_data()

    print(f"== Wyscout Data Loaded ==")
    competitions = load_competitions(wyscout_loader)
    print(f"\nCompetitions: {len(competitions)}")
    print(competitions)
    
    games = load_matches(wyscout_loader, competitions)
    print(f"\nGames: {len(games)}")
    print(games)
    
    teams = load_teams(wyscout_loader, games)
    print(f"\nTeams: {len(teams)}")
    print(teams)
    
    players = load_players(wyscout_loader, games)
    print(f"\nPlayers: {len(players)}")
    print(players)
    
    events = load_events(wyscout_loader, games)
    print(f"\nEvents: {len(events)}")
    print(events)
    
    print(f"== Wyscout Data Saved to {WYSCOUNT_DATA_DIR} ==")