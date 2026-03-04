import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from torch.utils.data import Dataset

import datatools.vaep.versa.features as fs
import datatools.vaep.versa.labels as lab
import datatools.representation.versa as versa
import datatools.representation.versa.config as versaconfig
class TabularDataset(Dataset):
    def __init__(
            self, 
            games: pd.DataFrame, 
            model: str,
            task: str, 
            format: str,
            nb_prev_actions: int,
        ):

        self.games = games
        self.model = model
        self.task = task
        self.format = format
        self.nb_prev_actions = nb_prev_actions

        self.score_label = f"scores_by_{task}"
        self.concede_label = f"concedes_by_{task}"

        self.add_name_func = versa.add_names if self.format in ["std", "full"] else versa.add_simplified_names
        self.actiontypes = versaconfig.actiontypes if self.format in ["std", "full"] else versa.simply_actiontypes

        self.actions = pd.concat([
            self.get_actions(game) 
            for game in tqdm(list(self.games.itertuples()),desc=f"Loading actions")
        ], axis=0).reset_index(drop=True)

        self.xfns = self.get_xfns()
        self.yfns = self.get_yfns()

        self.X = self.compute_features()
        self.Y = self.compute_labels()

        self.categorical_cols = list(self.X.select_dtypes(include=['object', 'category']).columns)
        if fs.team in self.xfns:
            self.categorical_cols.extend(["team_1", "team_2"])
        self.numerical_cols = [col for col in self.X.columns if col not in self.categorical_cols]

        self.categorical_dims =  {} # class counts
        self.preprocess()

        self.X = self.X[self.categorical_cols + self.numerical_cols].copy() # feature의 초기 인덱스는 category feature로

        # 각 범주형 변수의 인덱스(cat_idxs), 고유한 값의 개수(cat_dims), 임베딩 차원(cat_emb_dim)
        self.cat_info = [
            (idx, self.categorical_dims[col], int(self.categorical_dims[col]**0.5)) 
            for idx, col in enumerate(self.X.columns) if col in self.categorical_cols
        ]
        self.cat_idxs, self.cat_dims, self.cat_emb_dim = map(list, zip(*self.cat_info)) 
        self.field_dims = pd.Series(self.categorical_dims) # 각 범주형 변수의 고유한 값의 개수(torchfm에서 임베팅 차원으로 활용 : pd.Series)

        self.items = self.X.copy()
        self.targets = self.Y.copy()

        self.Y_scores = self.targets[self.score_label].to_numpy(dtype=np.float32)
        self.Y_concedes = self.targets[self.concede_label].to_numpy(dtype=np.float32)

    def get_actions(self, game: pd.Series) -> pd.DataFrame:
        with pd.HDFStore(game.data_path) as versastore:
            actions = versastore[f"actions_{self.format}/game_{game.game_id}"]
        
        actions = self.add_name_func(actions)
        return actions
    
    def compute_features(self) -> pd.DataFrame:
        df_features = []
        for game in tqdm(list(self.games.itertuples()),desc=f"Loading and Computing features", total=len(self.games)):
            actions = self.get_actions(game)

            gamestates = fs.gamestates(actions, self.nb_prev_actions)
            gamestates = fs.play_left_to_right(gamestates, game.home_team_id)

            df_features.append(pd.concat([fn(gamestates) for fn in self.xfns], axis=1))

        return pd.concat(df_features, axis=0).reset_index(drop=True)

    def compute_labels(self) -> pd.DataFrame:
        df_labels = []
        for game in tqdm(list(self.games.itertuples()), desc=f"Loading and Computing labels.", total=len(self.games)):
            actions = self.get_actions(game)

            df_labels.append(
                pd.concat(
                    [
                        fn(actions, **params).rename(columns={fn.__name__:fn_name}) 
                        for fn, params, fn_name in self.yfns
                    ],
                    axis=1
                ))
   
        return pd.concat(df_labels, axis=0).reset_index(drop=True)[[self.score_label, self.concede_label]]
    
    def preprocess(self):
        encoding_map = {
            "actiontype": {value: idx for idx, value in enumerate(self.actiontypes)},
            "team" : {False : 0, True : 1}
        }

        for col in (self.categorical_cols):
            col_type = col.split("_")[0]  # actiontype_a0, actiontype_a1 -> actiontype

            if self.model in ["xgboost", "catboost"]:
                # For machine learning (e.g., CatBoost), only the column ID (cat_features) is needed
                self.X[col] = self.X[col].astype('category')
            else: 
                # For deep learning, label encoding is required
                self.X[col] = self.X[col].map(encoding_map[col_type]).astype(np.int64)
                   
            self.categorical_dims[col] = len(encoding_map[col_type])

        if self.numerical_cols:
            self.X[self.numerical_cols] = self.X[self.numerical_cols].astype(np.float32)
        
    def get_xfns(self):
        xfns = []
        if self.format in ["std", "full"]:
            xfns.extend([
                fs.actiontype,
                #fs.simply_actiontype,
                fs.actiontype_onehot,
                
                fs.goalscore,
                fs.location,
                fs.polar,
                fs.direction,
                fs.movement_polar,

                fs.team,
                fs.time,
                # fs.time_delta
            ])
        else:
            xfns.extend([
                #fs.actiontype,
                fs.simply_actiontype,
                #fs.actiontype_onehot,
                
                fs.goalscore,
                fs.location,
                fs.polar,
                fs.direction,
                fs.movement_polar,

                fs.team,
                fs.time,
                # fs.time_delta
            ])

        return xfns
        
    def get_yfns(self):
        yfns = [
            (lab.scores_by_actions, {"nr_actions": 10}, "scores_by_10_actions"),
            (lab.concedes_by_actions, {"nr_actions": 10}, "concedes_by_10_actions"),
            # (lab.scores_by_actions, {"nr_actions": 15}, "scores_by_15_actions"),
            # (lab.concedes_by_actions, {"nr_actions": 15}, "concedes_by_15_actions"),

            # (lab.scores_by_seconds, {"n_seconds": 10}, "scores_by_10_seconds"),
            # (lab.concedes_by_seconds, {"n_seconds": 10}, "concedes_by_10_seconds"),
            # (lab.scores_by_seconds, {"n_seconds": 15}, "scores_by_15_seconds"),
            # (lab.concedes_by_seconds, {"n_seconds": 15}, "concedes_by_15_seconds"),
            # (lab.scores_by_seconds, {"n_seconds": 20}, "scores_by_20_seconds"),
            # (lab.concedes_by_seconds, {"n_seconds": 20}, "concedes_by_20_seconds"),
        ]

        return yfns

    def __getitem__(self, idx):
        item = self.items.iloc[idx].values
        
        target_dict = {
            self.score_label: torch.tensor(self.Y_scores[idx], dtype=torch.float32),
            self.concede_label: torch.tensor(self.Y_concedes[idx], dtype=torch.float32),
        }

        if self.model not in ["xgboost", "catboost"]:
            item = torch.tensor(item, dtype=torch.float32) 
            target_dict = {key: torch.tensor(value, dtype=torch.float32) for key, value in target_dict.items()}

        return item, target_dict
        
    def __len__(self):
        return len(self.items)

class SequenceDataset(TabularDataset):
    """
        Sequence dataset (N, T, F).
        - super().__init__()에서 compute_features(), preprocess()가 자식 메서드로 호출됨
        - compute_features(): time-step별 feature를 각각 계산 → self.X_seq_dfs에 저장
        - preprocess(): 각 time-step별 encoding → self.X_num, self.X_cat numpy 캐시 생성
        - __getitem__(): x_num[T, F_num], x_cat[T, F_cat], target_dict 반환
    """

    def __init__(self, games, model, task, format, nb_prev_actions):
        super().__init__(games, model, task, format, nb_prev_actions)

    def compute_features(self) -> pd.DataFrame:
        """
        부모의 compute_features()를 override.
        time-step별 feature를 self.X_seq_dfs (list[DataFrame])에 저장.
        부모 흐름 호환을 위해 t=0의 DataFrame을 self.X로 반환 (categorical_cols 검출용).
        """
        per_t = [[] for _ in range(self.nb_prev_actions)]

        for game in tqdm(list(self.games.itertuples()), desc="Computing sequence features", total=len(self.games)):
            actions = self.get_actions(game)
            actions["home_away"] = actions.team_id == game.home_team_id
            
            gamestates = fs.gamestates(actions, self.nb_prev_actions)
            gamestates = fs.play_left_to_right(gamestates, game.home_team_id)
            
            for t in range(self.nb_prev_actions):
                gs_t = [gamestates[t]]
                x_t = pd.concat([fn(gs_t) for fn in self.xfns], axis=1)
                x_t.columns = [c[:-3] if c.endswith("_a0") else c for c in x_t.columns]
                per_t[t].append(x_t.reset_index(drop=True))

        # nb_prev_actions * dataframe
        self.seq_df = [
            pd.concat(per_t[t], axis=0).reset_index(drop=True)
            for t in range(self.nb_prev_actions)
        ]

        return self.seq_df[0]

    def preprocess(self):
        """
        부모의 preprocess()를 override.
        각 time-step별 encoding 후 [N, T, F_num], [N, T, F_cat] numpy 캐시 생성.
        """
        encoding_map = {
            "actiontype": {v: i for i, v in enumerate(self.actiontypes)},
            "home_away": {"home": 0, "away": 1},
        }

        for t in range(self.nb_prev_actions):
            df = self.seq_df[t]

            for col in self.categorical_cols:
                df[col] = df[col].map(encoding_map[col]).astype(np.int64)
                self.categorical_dims[col] = len(encoding_map[col])

            if len(self.numerical_cols) > 0:
                df[self.numerical_cols] = df[self.numerical_cols].astype(np.float32)

            self.seq_df[t] = df

        # [N, T, F_num] # N: samples, T: time steps, F_num: numerical features
        if len(self.numerical_cols) > 0:
            X_num = np.stack(
                [self.seq_df[t][self.numerical_cols].to_numpy(dtype=np.float32)
                 for t in range(self.nb_prev_actions)],
                axis=1,
            ) 
            self.X_num = np.nan_to_num(X_num, nan=0.0)
        else:
            self.X_num = np.zeros((len(self.seq_df[0]), self.nb_prev_actions, 0), dtype=np.float32)

        # [N, T, F_cat] # N: samples, T: time steps, F_cat: categorical features
        if len(self.categorical_cols) > 0:
            self.X_cat = np.stack(
                [self.seq_df[t][self.categorical_cols].to_numpy(dtype=np.int64)
                 for t in range(self.nb_prev_actions)],
                axis=1,
            ) 
        else:
            self.X_cat = np.zeros((len(self.seq_df[0]), self.nb_prev_actions, 0), dtype=np.int64)
        
    def get_xfns(self):
        xfns = []
        if self.format in ["std", "full"]:
            xfns.extend([
                fs.actiontype,
                #fs.simply_actiontype,
                #fs.actiontype_onehot,

                fs.goalscore,
                fs.location,
                fs.polar,
                fs.direction,
                fs.movement_polar,

                fs.seq_team,
                fs.time,
                #fs.time_delta
            ])
        else:
            xfns.extend([
                #fs.actiontype,
                fs.simply_actiontype,
                #fs.actiontype_onehot,

                fs.goalscore,
                fs.location,
                fs.polar,
                fs.direction,
                fs.movement_polar,

                fs.seq_team,
                fs.time,
                #fs.time_delta
            ])

        return xfns
    
    def __getitem__(self, idx):
        x_num = torch.from_numpy(self.X_num[idx]) # [T, F_num] 
        x_cat = torch.from_numpy(self.X_cat[idx]) # [T, F_cat]
        
        target_dict = {
            self.score_label: torch.tensor(self.Y_scores[idx], dtype=torch.float32),
            self.concede_label: torch.tensor(self.Y_concedes[idx], dtype=torch.float32),
        }
        
        return x_num, x_cat, target_dict

    def __len__(self):
        return self.X_num.shape[0]