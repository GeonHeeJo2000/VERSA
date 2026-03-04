import os
import json
from tqdm import tqdm

import numpy as np
import pandas as pd

from pathlib import Path
from env import PROJECT_DIR, BEPRO_DATA_DIR
metric_path = Path(PROJECT_DIR / "application" / "K-metrics")

# tsg : K-league2024
tsg_team_dict = {
    '수원': 328,
    '울산': 2354,
    '광주': 4648,
    '제주': 4641,
    '서울': 316,
    '대전': 4657,
    '인천': 4646,
    '수원FC': 4220,
    '포항': 4639,
    '전북': 4640,
    '대구': 4644,
    '강원': 4643,
    "김천": 2353
}

# ADIDAS_POINT : K-league2023
AP_team_dict = {
    '수원 삼성': 328,
    "울산 현대" : 2354, # K-league중복....팀으로 설정....진짜 대충 만들었네...
    '울산 HD': 2354,
    '광주FC': 4648,
    '제주 Utd': 4641,
    'FC서울': 316,
    '대전 하나 시티즌': 4657,
    '인천 Utd': 4646,
    '수원FC': 4220,
    '포항 스틸러스': 4639,
    '전북 현대': 4640,
    '대구FC': 4644,
    '강원FC': 4643
}


# K리그 이름을 Bepro 형태에 맞게 변환
kleague_to_bepro_mapper = {  
    "아마노 준" : "아마노준",        #bepro : 아마노준, k-league : 아마노 준
    "조나탄 링" : "링",              # bepro : 링, k-league : 조나탄 링
    "밥신"      : "벨톨라",          # bepro: 벨톨라, K-league : 밥신
    "하파 실바" : "하파엘",          # bepro : "하파엘", K-league : 하파 실바
    "박희준1"   : "박희준",          # bepro : "박희준", K-league : 박희준1
    "디노"      : "디노이슬라모비치", # bepro : "디노이슬라모비치", K-league : 디노
    "호세"     : "몬레알"          # bepro : "디노이슬라모비치", K-league : 호세세
}

def loading_tsg(games, player_games, folder_path):
    games["game_number"] = np.nan
    player_games["tsg_rating"] = np.nan

    csv_files = [file for file in os.listdir(folder_path)]
    for file in tqdm(csv_files, desc="loading_tsg"):

        file_path = os.path.join(folder_path, file)
        rating = pd.read_csv(file_path)

        rating["team_id"] = rating["team_name_ko"].map(tsg_team_dict)
        rating["player_name_ko"] = rating["player_name_ko"].map(lambda p: kleague_to_bepro_mapper.get(p, p))

        game_number = rating["game_number"][0]
        game_day = np.ceil(game_number/6).astype(int) # 1~6번 경기는 1라운드, 7~12번 경기는 2라운드, 13~18번 경기는 3라운드식으로 진행
        df_games = games[games["game_day"] == game_day] 
        
        home_team_id = rating[rating.home_team]["team_id"].iloc[0]
        away_team_id = rating[~rating.home_team]["team_id"].iloc[0]

        df_game = df_games[(df_games["home_team_id"] == home_team_id) & (df_games["away_team_id"] == away_team_id)]

        game_id = df_game["game_id"].iloc[0]
        games.loc[games["game_id"] == game_id, "game_number"] = game_number

        for team_id in [home_team_id, away_team_id]:
            df_rating = rating[rating["team_id"] == team_id]
            df_rating.loc[df_rating['tsg_rating'] == 0.0, 'tsg_rating'] = np.nan # 경기를 뛰지 않은 경우인데 0으로 기록 -> 추후 aggregation시 문제를 예방하기 위해 결측치 처리
            
            player_by_position = dict(zip(df_rating["player_name_ko"], df_rating["position"]))
            player_by_rating = dict(zip(df_rating["player_name_ko"], df_rating["tsg_rating"]))

            player_games.loc[(player_games["team_id"] == team_id) & (player_games["game_id"] == game_id), "tsg_rating"] \
                = player_games.loc[(player_games["team_id"] == team_id) & (player_games["game_id"] == game_id), "player_name_ko"].map(player_by_rating)

    return games, player_games

# if game_id is None, load all match player stats
def loading_player_stats(league_name, season_name):
    stat_path = Path(BEPRO_DATA_DIR / league_name / season_name / "match")
    game_ids = os.listdir(stat_path)
    player_stats = {}
    for game_id in game_ids:
        file_path = os.path.join(stat_path, game_id, "player_stats.json")

        with open(file_path, "r") as f:
            player_stats[game_id] = json.load(f)

    data = []
    for game_id, player_stats in tqdm(player_stats.items(), desc="loading player stats"):
        for team in player_stats["result"]:
            team_id = team['team_id']

            for player in team['players']:
                player_id = player['player_id']


                stats = player['stats']

                stats['player_id'] = int(player_id)
                stats["game_id"] = int(game_id)
                stats['team_id'] = int(team_id)
                                
                data.append(stats)

    return pd.DataFrame(data)

def loading_ADIDAS_POINT(games, round = None):
    load_path = Path(metric_path / "ADIDAS_POINT")
    ADIDAS_POINT = {}

    if round is None:
        round_ids = os.listdir(load_path)
        
        for round_id in round_ids:
            file_path = os.path.join(load_path, round_id)

            game_day = int(round_id[:3])
            ADIDAS_POINT[game_day] = pd.read_csv(file_path)

    else:
        file_path = os.path.join(load_path, round)
        ADIDAS_POINT[round] = pd.read_csv(file_path)

    
    AP_df = []
    for round, data in tqdm(ADIDAS_POINT.items(), desc="loading ADIDAS POINT"):
        data["선수명"] = data["선수명"].map(lambda player_name: kleague_to_bepro_mapper.get(player_name, player_name))
        data["team_id"] = data["클럽"].map(AP_team_dict)
        data["game_day"] = round
    
        data["game_id"] = np.nan
        for idx, row in data.iterrows():
            team_id = row["team_id"]
            game_id = games[(games["game_day"] == round) & ((games["home_team_id"] == team_id) | (games["away_team_id"] == team_id))]["game_id"].iloc[0]
            
            data.at[idx, "game_id"] = int(game_id)

        AP_df.append(data)

    return pd.concat(AP_df, ignore_index=True)