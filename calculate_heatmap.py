
import os
import warnings
import json
import math
import pickle
import pandas as pd
from tqdm import tqdm
warnings.simplefilter(action='ignore', category=pd.errors.PerformanceWarning)  

import joblib
from joblib import Parallel, delayed

from collections import defaultdict
from datatools.loaders.bepro import BeproLoader
import datatools.representation.versa as versa
import datatools.vaep.versa.formula as vaepformula
import datatools.heatmap.versa as heatmap

from env import PROJECT_DIR, BEPRO_DATA_DIR
bepro_data_path = os.path.join(PROJECT_DIR, "data", "processed", "bepro")
heatmap_data_path = os.path.join(PROJECT_DIR, "data", "heatmap")
print(f"Creating directory at: {heatmap_data_path}")
os.makedirs(heatmap_data_path, exist_ok=True)

test_ids = [
    (587, 4539),   # Bepro k_league1_2025
    (588, 4540),   # Bepro k_league2_2025
]

on_ball = [
    "Pass",
    "Carry",
    "Clearance",
    "Cross",
    "Shot",
    "Catch",
    "Take-On",
    "Parry",

    # exception case: on-ball contribution
    "Pass Received",
    "Ball Received",
    
    "Error", # touch miss
]

off_ball = [
    "Pass Received",
    "Duel",
    "Intervention",
    "Recovery",
    "Block",
    "Interception",
    "Foul",
    "Handball_Foul",
    "Tackle",
    "Ball Received",
    "Error",
    "Hit",
    "Aerial Clearance",
    "Defensive Line Support",
    "Deflection"
]
radius = 5
time_window = 45 + 15 # 45분 경기 + 추가 시간 (15분) 고려
bins = (105, 68)
sigma = 30

provider_dict = {
    587: "Bepro",
    588: "Bepro",
}


def _clean_events(df_events: pd.DataFrame) -> pd.DataFrame:
    """
    데이터프레임에서 특정 이벤트 타입을 제거하는 함수.
    """

    # 처음부터 빈 리스트이거나 제거하므로써 빈 리스트가 된 행 제거
    missing_cond = (
        (df_events['event_types'].apply(len) == 0)
        | (df_events["player_id"].isna())
    )
    df_events = df_events[~missing_cond].reset_index(drop=True)

    # keep=fist: 중복된 데이터 중 첫번째 데이터만 남기고 나머지 제거(첫번째 데이터만 False)
    df = df_events.copy()
    duplicated_cond1 = df.duplicated(subset="event_id", keep="first") # 첫번째 데이터만 False -> ~False=True

    non_event_cols = list(filter(lambda col: col != "event_id", df.columns)) # event_id 이외 컬럼
    for col in non_event_cols:
        df[col] = df[col].apply(lambda x: str(x) if isinstance(x, list) or isinstance(x, dict) else x) # duplicated함수는 list, dict를 지원하지 않음
    duplicated_cond2 = df.duplicated(subset=non_event_cols, keep="first") # 첫번째 데이터만 False -> ~False=True
    
    df_events = df_events[~(duplicated_cond1 | duplicated_cond2)].reset_index(drop=True)

    return df_events.reset_index(drop=True)

def calculate_played_time(events):
    """
    events_df는 다음 컬럼을 포함한다고 가정합니다:
      - event_time: 마이크로초 단위의 이벤트 시간
      - event_type: 이벤트 종류 ("Substitution" 등)
      - subtype: 교체 세부 유형 ("off", "on")
      - player_id: 선수 식별자
      - period_id: 경기 구간 식별자 (예: 전반, 후반)
    """
    events = events.copy()
    events["time_seconds"] = (
        events["event_time"] * 0.001 
        - ((events.period_id > 1) * 45 * 60) 
        - ((events.period_id > 2) * 45 * 60)
        - ((events.period_id > 3) * 15 * 60)
        - ((events.period_id > 4) * 15 * 60)
    ) # 후반전도 0초 부터 시작
 
    events = _clean_events(events)
    period_end_times = events.groupby("period_id")["time_seconds"].max().to_dict()
    period_end_times = {k: math.ceil(v) for k, v in period_end_times.items()} # round: 부동소수점 오차 방지

    # played_time: game_id: (player_id, period_id), value: 특정 선수의 누적 플레이 시간
    # start_time: key: (player_id, period_id), value: 특정 선수의 시작 시점
    played_time = defaultdict(int)                  
    start_time  = {}                  

    for row in events.itertuples():
        key = f"{int(row.player_id)}_{int(row.period_id)}"
        subtype = [event_type["sub_event_type"] for event_type in row.event_types if "sub_event_type" in event_type.keys()] # list
        time = row.time_seconds

        if "Off" in subtype:
            # off 이벤트: 만약 현재 시작 시점이 기록되어 있지 않다면,
            # 해당 선수는 period 시작부터 플레이한 것으로 가정 (예: 시작 시간을 0으로 가정)
            if key not in start_time:
                start_time[key] = 0

            # 누적 시간 player_time에 저장하고, 선수 제거: off 이벤트 이후에는 더 이상 플레이 시간 누적X
            played_time[key] = [start_time[key], time] 
            start_time.pop(key, None) 
        elif "On" in subtype:
            # on 이벤트: 선수는 새로 필드에 들어오므로 새로운 시작 시점으로 설정
            start_time[key] = time
        else:
            # on이벤트가 처음에 등장하지 않는다면 시작 시간을 0으로 설정
            if key not in start_time:
                start_time[key] = 0

    # 4. period 종료 시, 필드에 남아있는 선수들에 대해 누적 시간 계산
    for key, time in start_time.items():        
        period_id = int(key.split("_")[1])
        played_time[key] = [time, period_end_times[period_id]]

    return played_time

def single_process_heatmap(game, game_df):
    """
        하나의 game_id에 대해 heatmap + prob 생성 처리
    """
    game_df = game_df.reset_index(drop=False) # game_id을 index에서 컬럼으로 이동
    for key, event_types in event_types_dict.items():
        save_path = os.path.join(heatmap_data_path, f"{key}(time={time_window}_and_sigma={sigma})", f"{game.game_id}")
        if os.path.exists(os.path.join(save_path, "prob.parquet")):
            print(f"Game {game.game_id} already processed. Skipping...")
            continue
        else:
            os.makedirs(save_path, exist_ok=True)
        
        hmgt = heatmap.HeatmapGenerator(
            save_path,
            bins=bins,
            include_event_types=event_types
        )
        prob_maps = hmgt.generate_prob_maps_by_time(
            game.game_id,
            game_df,
            sigma=sigma,
            time_window=time_window
        )
    
        pptr = heatmap.ProbabilityPointer(
            game=game,
            prob_maps=prob_maps,
            player_time=player_time[str(game.game_id)],
            bins=bins,
            radius=radius
        )
        g_df_with_prob = pptr.process_static(game_df)

        with open(os.path.join(save_path, "prob.pkl"), "wb") as f:
            pickle.dump(g_df_with_prob[["game_id", "period_id", "action_id", "home_prob_static", "away_prob_static"]], f)

    return game.game_id

if __name__ == "__main__":
    bepro = BeproLoader(getter="local", root=BEPRO_DATA_DIR)
    competitions = bepro.competitions()
    # Get games from all selected competitions
    games = pd.concat([
        bepro.games(row.competition_id, row.season_id)
        for row in competitions.itertuples()
    ]).reset_index(drop=True)
    print(f"\n==== Total games loaded: {len(games)} ====")
    print(competitions)
    print(games)
    
    player_time_path = os.path.join(heatmap_data_path, "player_time.json")
    if os.path.exists(player_time_path):
        with open(player_time_path, "r") as f:
            player_time = json.load(f)
    else:
        games_verbose = tqdm(list(games.itertuples()), desc="Loading game data")
        player_time = {game_id: {} for game_id in games.game_id}
        for game in games_verbose:
            events = bepro.events(game.game_id)
            player_time[game.game_id] = calculate_played_time(events)

        with open(os.path.join(heatmap_data_path, "player_time.json"), "w") as f:
            json.dump(player_time, f)
    print(f"\nPlayer Time (Game ID: {list(player_time.keys())[0]}): {player_time[list(player_time.keys())[0]]}")
    
    # 데이터 및 모델 경로
    model_path = os.path.join(PROJECT_DIR, "stores", "versa", "catboost", '011') 
    params_path = os.path.join(model_path, "params.json")

    with open(params_path, "r") as f:
        params = json.load(f)
    params["save_path"] = model_path 

    args_path = os.path.join(model_path, "args.json")
    with open(args_path, "r") as f:
        args = json.load(f)
        
    df_preds = pd.read_csv(os.path.join(model_path, "df_preds.csv"))

    test_game_ids = df_preds["game_id"].unique().tolist()
    df_preds = df_preds.rename(
        columns={f"scores_by_{args['task']}": f"label_scores_by_{args['task']}", 
                f"concedes_by_{args['task']}": f"label_concedes_by_{args['task']}",
                f"scores_by_{args['task']}.1": f"scores_by_{args['task']}",
                f"concedes_by_{args['task']}.1": f"concedes_by_{args['task']}"
    })
    print(f"\n==== Predictions loaded: {len(df_preds)} ====")
    print(df_preds)

    df_games, df_players, df_teams, df_player_games = [], [], [], []
    data_h5 = os.path.join(bepro_data_path, "versa", "data.h5")
    with pd.HDFStore(data_h5, mode='r') as store:
        games = store["games"]
        games = (
            games
            .merge(store["competitions"], how='left')
            .merge(store["teams"].add_prefix('home_'), how='left')
            .merge(store["teams"].add_prefix('away_'), how='left')
            )
        games = games[
            games[["competition_id", "season_id"]]
            .apply(tuple, axis=1)
            .isin(test_ids)
        ].reset_index(drop=True)

        players = store["players"]
        teams = store["teams"]
        
        player_games = store["player_games"]
        player_games = player_games[player_games["game_id"].isin(games["game_id"])].reset_index(drop=True)
        
        df_games.append(games)
        df_players.append(players)
        df_teams.append(teams)
        df_player_games.append(player_games)

    df_games = pd.concat(df_games).reset_index(drop=True)
    df_players = pd.concat(df_players).reset_index(drop=True)
    df_teams = pd.concat(df_teams).reset_index(drop=True)
    df_player_games = pd.concat(df_player_games).reset_index(drop=True)
    print(f"\n==== Games after merge: {len(df_games)} ====")
    print(df_games)
    print(df_player_games)

    score_label = f"scores_by_{args['task']}"
    concede_label = f"concedes_by_{args['task']}"

    A = []
    for game in tqdm(list(df_games.itertuples()), desc="Rating actions"): 
        actions = df_preds[df_preds["game_id"] == game.game_id].reset_index(drop=True)
        
        actions = (
            versa.add_names(actions)
            .merge(df_players, how="left")
            .merge(df_teams, how="left")
            .sort_values(["game_id", "period_id", "action_id"])
            .reset_index(drop=True)
        )

        values = vaepformula.value(actions, actions[score_label], actions[concede_label])
        A.append(pd.concat([actions, values], axis=1))
        
    A = pd.concat(A).reset_index(drop=True)
    A = A.merge(
        df_games[['game_id', 'competition_name']],
        on='game_id',
        how='left'
    )
    A = A.set_index("game_id")
    # 예외 처리: time_seconds가 음수인 경우 bin 계산 시 음수로 나누어져 -1이 되는 경우가 존재하여 제거. ex) game_id =165579, original_event_id=185962871.0
    A.loc[A["time_seconds"] < 0, "time_seconds"] = 0
    A["time_bin"] = (A["time_seconds"] // (time_window * 60)).astype(int)
    
    print(f"\n==== Final action dataframe A: {len(A)} ====")
    print(A)
    
    event_types_dict = {"on_ball": on_ball, "off_ball": off_ball}
    for key, event_types in event_types_dict.items():
        save_path = os.path.join(heatmap_data_path, f"{key}(time={time_window}_and_sigma={sigma})")
        os.makedirs(save_path, exist_ok=True)
    
    print(f"Available CPU: {os.cpu_count()}")
    results = Parallel(n_jobs=-1)(
        delayed(single_process_heatmap)(game, A.loc[game.game_id]) 
        for game in tqdm(list(df_games.itertuples()), desc="Drawing Heatmap (Parallel):")
    )

    print(f"Completed Games: {len(results)}")