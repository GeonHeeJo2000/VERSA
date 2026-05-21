import os
import warnings
import argparse
import pandas as pd
from tqdm import tqdm

from joblib import Parallel, delayed
from tqdm_joblib import tqdm_joblib

from env import PROJECT_DIR, BEPRO_DATA_DIR, STATSBOMB_DATA_DIR, WYSCOUNT_DATA_DIR

# loaders modules
from datatools.loaders.bepro import BeproLoader
from datatools.loaders.statsbomb import StatsBombLoader
from datatools.loaders.wyscout import PublicWyscoutLoader

# representation modules
import datatools.representation.spadl as spadl
import datatools.representation.atomic as atomic
import datatools.representation.versa as versa

warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)

data_dict = {
    "bepro": BEPRO_DATA_DIR,
    "statsbomb": STATSBOMB_DATA_DIR,
    "wyscout": WYSCOUNT_DATA_DIR
}
loader_dict = {
    "bepro": BeproLoader,
    "statsbomb": StatsBombLoader,
    "wyscout": PublicWyscoutLoader
}

representation_dict = {
    "bepro_spadl": spadl.bepro.convert_to_actions,
    "statsbomb_spadl": spadl.statsbomb.convert_to_actions,
    "wyscout_spadl": spadl.wyscout.convert_to_actions,

    "bepro_atomic": atomic.convert_to_atomic,
    "statsbomb_atomic": atomic.convert_to_atomic,
    "wyscout_atomic": atomic.convert_to_atomic,

    "bepro_versa": versa.bepro.convert_to_actions,
    "statsbomb_versa": versa.statsbomb.convert_to_actions,
    "wyscout_versa": versa.wyscout.convert_to_actions,
}

def convert_events_to_spadl(provider, save_path, n_jobs):
    loader = loader_dict[provider](getter="local", root=data_dict[provider])
    spadl_func = representation_dict[f"{provider}_spadl"]
   
    competitions = loader.competitions()
    games = pd.concat([
        loader.games(row.competition_id, row.season_id)
        for row in competitions.itertuples()
    ]).reset_index(drop=True)
    
    games_verbose = tqdm(list(games.itertuples()), desc="Loading game data (spadl)")

    def process_game(loader,game):
        df_teams = loader.teams(game.game_id)
        df_players = loader.players(game.game_id)
        df_events = loader.events(game.game_id)
        df_sequences = loader.sequences(game.game_id)

        actions = spadl_func(
            df_events, 
            df_sequences, 
            home_team_id=game.home_team_id, 
            xy_fidelity_version=2, 
            shot_fidelity_version=2
        )
        return df_teams, df_players, actions
    
    if n_jobs == 1:
        teams, players = [], []
        actions_dict = {}
        for game in games_verbose:      
            df_teams, df_players, df_actions = process_game(loader, game)
            teams.append(df_teams)
            players.append(df_players)
            actions_dict[game.game_id] = df_actions
    else:
        with tqdm_joblib(tqdm(desc="Processing games in parallel (spadl)", total=len(games))):
            results = Parallel(n_jobs=n_jobs, backend="loky", batch_size="auto")(
                delayed(process_game)(loader, game) 
                for game in games.itertuples()
            )

        # Parallel processing returns a list of lists (events_list), so we need to flatten it to get a single list of events.
        teams = [result[0] for result in results]
        players = [result[1] for result in results]
        actions_dict = {game.game_id: result[2] for game, result in zip(games.itertuples(), results)}

    teams = pd.concat(teams).drop_duplicates(subset="team_id")
    players = pd.concat(players)
    
    print("saving spadl h5 data....")
    os.makedirs(save_path, exist_ok=True)
    with pd.HDFStore(os.path.join(save_path, "data.h5")) as store:
        store["competitions"] = competitions
        store["games"] = games
        store["teams"] = teams
        store["players"] = players[['player_id', 'player_name', 'nickname']].drop_duplicates(subset='player_id')
        store["player_games"] = players[['player_id', 'game_id', 'team_id', 'is_starter', 
                                         'starting_position_name', 'minutes_played', "nickname", 'rating']]
        
        # saving spadl actions
        for game in games_verbose:
            store[f"actions/game_{game.game_id}"] = actions_dict[game.game_id]

def convert_events_to_atomic(provider, save_path, n_jobs):
    loader = loader_dict[provider](getter="local", root=data_dict[provider])
    spadl_func = representation_dict[f"{provider}_spadl"]
    atomic_func = representation_dict[f"{provider}_atomic"]
   
    competitions = loader.competitions()
    games = pd.concat([
        loader.games(row.competition_id, row.season_id)
        for row in competitions.itertuples()
    ]).reset_index(drop=True)

    games_verbose = tqdm(list(games.itertuples()), desc="Loading game data (atomic)")
    
    def process_game(loader, game):
        df_teams = loader.teams(game.game_id)
        df_players = loader.players(game.game_id)
        df_events = loader.events(game.game_id)
        df_sequences = loader.sequences(game.game_id)

        spadl_actions = spadl_func(
            df_events, 
            df_sequences, 
            home_team_id=game.home_team_id, 
            xy_fidelity_version=2, 
            shot_fidelity_version=2
        )
        atomic_actions = atomic_func(spadl_actions)
        return df_teams, df_players, atomic_actions
    
    if n_jobs == 1:
        teams, players = [], []
        actions_dict = {}
        for game in games_verbose:      
            df_teams, df_players, df_actions = process_game(loader, game)
            teams.append(df_teams)
            players.append(df_players)
            actions_dict[game.game_id] = df_actions
    else:
        with tqdm_joblib(tqdm(desc="Processing games in parallel (atomic)", total=len(games))):
            results = Parallel(n_jobs=n_jobs, backend="loky", batch_size="auto")(
                delayed(process_game)(loader, game) 
                for game in games.itertuples()
            )
            
            # Parallel processing returns a list of lists (events_list), so we need to flatten it to get a single list of events.
            teams = [result[0] for result in results]
            players = [result[1] for result in results]
            actions_dict = {game.game_id: result[2] for game, result in zip(games.itertuples(), results)}
            
    teams = pd.concat(teams).drop_duplicates(subset="team_id")
    players = pd.concat(players)
  
    print("saving atomic h5 data....")
    os.makedirs(save_path, exist_ok=True)
    with pd.HDFStore(os.path.join(save_path, "data.h5")) as store:
        store["competitions"] = competitions
        store["games"] = games
        store["teams"] = teams
        store["players"] = players[['player_id', 'player_name', 'nickname']].drop_duplicates(subset='player_id')
        store["player_games"] = players[['player_id', 'game_id', 'team_id', 'is_starter', 
                                         'starting_position_name', 'minutes_played', "nickname", 'rating']]
        
        # saving atomic actions
        for game in games_verbose:
            store[f"actions/game_{game.game_id}"] = actions_dict[game.game_id]

def convert_events_to_versa(provider, save_path, n_jobs):
    loader = loader_dict[provider](getter="local", root=data_dict[provider])
    versa_func = representation_dict[f"{provider}_versa"]
   
    competitions = loader.competitions()
    games = pd.concat([
        loader.games(row.competition_id, row.season_id)
        for row in competitions.itertuples()
    ]).reset_index(drop=True)

    #games = games[games.game_id.isin([2576015])]
    # wyscout
    if provider == "wyscout":
        wyscout_competition_id, wyscout_season_id = 28, 10078 # laliga, world cup
        wyscout_game_id = [
            2565554, 2565559, 2565577, 2565580, 
            2565592, 2565603, 2565615, 2565626, 
            2565629, 2565647, 2565653, 2565658, 
            2565672, 2565681, 2565692, 2565704, 
            2565711, 2565718, 2565737, 2565740, 
            2565754, 2565759, 2565777, 2565781, 
            2565791, 2565807, 2565817, 2565830, 
            2565845, 2565856, 2565858, 2565874, 
            2565889, 2565907, 2565884, 2565922
        ]
        games = games[
            ((games.competition_id==wyscout_competition_id) & (games.season_id==wyscout_season_id)) |
            (games.game_id.isin(wyscout_game_id))
        ].reset_index(drop=True)
    elif provider == "statsbomb":
        games = games[
        ((games.competition_id == 43) & (games.season_id == 3)) |
        ((games.competition_id == 11) & (games.season_id == 1))
        ].reset_index(drop=True)
    else:
        raise ValueError(f"Unsupported provider for versa representation: {provider}")
    print(games)
    
    games_verbose = tqdm(list(games.itertuples()), desc="Loading game data")
    error_game_ids = []
    def process_game(loader, game, window_size, yaml_file):
        df_teams = loader.teams(game.game_id)
        df_players = loader.players(game.game_id)
        df_events = loader.events(game.game_id)
        df_sequences = loader.sequences(game.game_id)

        df_actions_std = versa_func(
            df_events, 
            df_sequences, 
            home_team_id=game.home_team_id, 
            xy_fidelity_version=2, 
            shot_fidelity_version=2,
        )
        
        validator = versa.Validator(window_size=window_size, yaml_file=yaml_file)
        df_actions_full, df_errors = [], []
        for period_id in df_actions_std.period_id.unique():
            period_actions, period_error = validator.validate_sequence(
                df_actions_std[df_actions_std.period_id == period_id].reset_index(drop=True)
            )
            df_actions_full.append(period_actions)
            df_errors.append(period_error)
            
        df_actions_full = pd.concat(df_actions_full, ignore_index=True) 
        df_errors = pd.concat(df_errors, ignore_index=True)

        return df_teams, df_players, df_actions_std, df_actions_full, df_errors

        # TODO: remove simplified actions for now, as we are not sure about the mapping yet. We can add it later if needed.
        # df_actions_simp = df_actions_full.copy()
        # df_actions_simp[["type_name"]] = df_actions_simp.apply(
        #     lambda x: pd.Series(
        #         versa.simplify_versa_map.get(
        #             (x.type_name, x.result_name), 
        #             versa.simplify_versa_map.get((x.type_name, "*"), "Delete")
        #         )
        #     ),
        #     axis=1,
        # )
        # df_actions_simp = df_actions_simp[df_actions_simp["type_name"] != "Delete"].reset_index(drop=True)
        # df_actions_simp["type_id"] = df_actions_simp["type_name"].map(lambda t: versa.config.simply_actiontypes.index(t))
        # df_actions_simp["action_id"] = range(len(df_actions_simp))  
        
        # return df_teams, df_players, df_actions_std, df_actions_full, df_actions_simp, df_errors
    
    window_size = 5 #if provider in ["bepro", "statsbomb"] else 10 # wyscout has more action sequences, so we use a larger window size for validation
    yaml_file = os.path.join(PROJECT_DIR, "datatools", "representation", "versa", "transitions.yaml")
    if n_jobs == 1:
        teams, players = [], []
        actions_std_dict, actions_full_dict, actions_simp_dict, errors_dict = {}, {}, {}, {}
        for game in games_verbose:      
            #df_teams, df_players, df_actions_std, df_actions_full, df_actions_simp, df_errors = process_game(loader, game, window_size, yaml_file)
            df_teams, df_players, df_actions_std, df_actions_full, df_errors = process_game(loader, game, window_size, yaml_file)
          
            teams.append(df_teams)
            players.append(df_players)
            actions_std_dict[game.game_id] = df_actions_std
            actions_full_dict[game.game_id] = df_actions_full
            # actions_simp_dict[game.game_id] = df_actions_simp
            errors_dict[game.game_id] = df_errors
    else:
        with tqdm_joblib(tqdm(desc="Processing games in parallel (versa)", total=len(games))):
            results = Parallel(n_jobs=n_jobs, backend="loky", batch_size="auto")(
                delayed(process_game)(loader, game, window_size, yaml_file) 
                for game in games.itertuples()
            )
        actions_std_dict = {game.game_id: result for game, result in zip(games.itertuples(), results)}
                
        teams = [result[0] for result in results]
        players = [result[1] for result in results]
        actions_std_dict = {game.game_id: result[2] for game, result in zip(games.itertuples(), results)}
        actions_full_dict = {game.game_id: result[3] for game, result in zip(games.itertuples(), results)}
        # actions_simp_dict = {game.game_id: result[4] for game, result in zip(games.itertuples(), results)}
        errors_dict = {game.game_id: result[4] for game, result in zip(games.itertuples(), results)}
    
    print(f"Games with errors ({len(error_game_ids)}): {error_game_ids}")
    df_events = []
    for game in games_verbose:
        df_events.append(actions_full_dict[game.game_id])
    df_events = pd.concat(df_events, ignore_index=True)
    
    print(df_events)
    print(df_events[["type_name"]].value_counts().sort_index())

    teams = pd.concat(teams).drop_duplicates(subset="team_id")
    players = pd.concat(players)

    print("saving versa h5 data....")
    os.makedirs(save_path, exist_ok=True)
    with pd.HDFStore(os.path.join(save_path, "data.h5")) as store:
        store["competitions"] = competitions
        store["games"] = games
        store["teams"] = teams
        store["players"] = players[['player_id', 'player_name', 'nickname']].drop_duplicates(subset='player_id')
        store["player_games"] = players[['player_id', 'game_id', 'team_id', 'is_starter', 
                                         'starting_position_name', 'minutes_played', "nickname", 'rating']]

        for game in games_verbose:
            game_id = game.game_id
        
            store[f"errors/game_{game_id}"] = errors_dict[game_id]
            store[f"actions_std/game_{game_id}"] = actions_std_dict[game_id]   # save the standardized actions for reference
            store[f"actions_full/game_{game_id}"] = actions_full_dict[game_id] # save the validated and corrected actions for reference 
            #store[f"actions_simp/game_{game_id}"] = actions_simp_dict[game_id] # save the simplified actions for modeling
            
if __name__ == "__main__":
    """
        # spadl representation
        python preprocess_data.py --provider bepro --representation spadl --save_path ./data/processed/bepro/spadl --n_jobs -1
        python preprocess_data.py --provider statsbomb --representation spadl --save_path ./data/processed/statsbomb/spadl --n_jobs -1
        python preprocess_data.py --provider wyscout --representation spadl --save_path ./data/processed/wyscout/spadl --n_jobs -1
        
        # atomic representation
        python preprocess_data.py --provider bepro --representation atomic --save_path ./data/processed/bepro/atomic --n_jobs -1
        python preprocess_data.py --provider statsbomb --representation atomic --save_path ./data/processed/statsbomb/atomic --n_jobs -1
        python preprocess_data.py --provider wyscout --representation atomic --save_path ./data/processed/wyscout/atomic --n_jobs -1
        
        # versa representation
        python preprocess_data.py --provider bepro --representation versa --save_path ./data/processed/bepro/versa --n_jobs -1
        python preprocess_data.py --provider statsbomb --representation versa --save_path ./data/wo_modify_processed/statsbomb/versa --n_jobs -1
        python preprocess_data.py --provider wyscout --representation versa --save_path ./data/wo_modify_processed/wyscout/versa --n_jobs -1
        
        # all representations
        python preprocess_data.py --provider bepro --representation all --save_path ./data/processed/bepro --n_jobs -1
        python preprocess_data.py --provider statsbomb --representation all --save_path ./data/processed/statsbomb --n_jobs -1
        python preprocess_data.py --provider wyscout --representation all --save_path ./data/processed/wyscout --n_jobs -1
    """
    
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--provider",
        type=str,
        choices=["bepro", "statsbomb", "wyscout"],
        required=True,
        help="Data provider to use (bepro, statsbomb, wyscout)"
    )
    parser.add_argument(
        "--representation",
        type=str,
        choices=["spadl", "atomic", "versa", "all"],
        required=True,
        help="Data representation to use (spadl, atomic, versa)"
    )
    parser.add_argument(
        "--save_path",
        type=str,
        required=True,
        help="Path to save the processed data"
    )
    parser.add_argument(
        "--n_jobs",
        type=int,
        default=1,
        help="Number of parallel jobs to use"
    )
    args = parser.parse_args()

    if args.representation == "all":
        convert_events_to_spadl(args.provider, save_path=os.path.join(args.save_path, "spadl"), n_jobs=args.n_jobs)
        convert_events_to_atomic(args.provider, save_path=os.path.join(args.save_path, "atomic"), n_jobs=args.n_jobs)
        convert_events_to_versa(args.provider, save_path=os.path.join(args.save_path, "versa"), n_jobs=args.n_jobs)
    elif args.representation == "spadl":
        convert_events_to_spadl(args.provider, save_path=args.save_path, n_jobs=args.n_jobs)
    elif args.representation == "atomic":
        convert_events_to_atomic(args.provider, save_path=args.save_path, n_jobs=args.n_jobs)
    elif args.representation == "versa":
        convert_events_to_versa(args.provider, save_path=args.save_path, n_jobs=args.n_jobs)
    else:
        raise ValueError(f"Invalid representation: {args.representation}")
    