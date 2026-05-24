import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

import datatools.vaep.spadl.features as spadlfs
import datatools.vaep.spadl.labels as spadllab
import datatools.representation.spadl as spadl
import datatools.representation.spadl.config as spadlconfig

import datatools.vaep.atomic.features as atomicspadlfs
import datatools.vaep.atomic.labels as atomicspadllab
import datatools.representation.atomic as atomicspadl
import datatools.representation.atomic.config as atomicspadlconfig

import datatools.vaep.versa.features as versafs
import datatools.vaep.versa.labels as versalab
import datatools.representation.versa as versa
import datatools.representation.versa.config as versaconfig

from model.sequence.constrained import TransitionMask

class TabularDataset(Dataset):
    """Flat VERSA dataset.

    VAEP uses one label at a time, e.g. ``scores_by_15_seconds`` or
    ``concedes_by_15_seconds``. Event prediction/correction are implemented in
    ``SequenceDataset`` because they need sequence-shaped tensors and states.
    """

    def __init__(self, games: pd.DataFrame, representation: str, format: str, task: str, model: str, nb_prev_actions: int, label: str):
        self.games = games.reset_index(drop=True)
        self.representation = representation
        self.format = format
        self.task = task
        self.model = model
        self.nb_prev_actions = nb_prev_actions
        self.label = f"{label}_by_15_seconds"
        
        if self.representation == "versa":
            self.transition_mask = TransitionMask.from_versa(
                actiontypes=self.actiontypes,
            )

        self.actions = pd.concat([
            self.get_actions(game) 
            for game in tqdm(list(self.games.itertuples()),desc=f"Loading actions")
        ], axis=0).reset_index(drop=True)
        self.actions_dict = {game_id: self.actions[self.actions.game_id == game_id].reset_index(drop=True) for game_id in self.games.game_id}
        print(f"==== Handler type distribution for representation {self.representation} and format {self.format} ====")
        print(self.actions["handler_type"].value_counts())
        
        self.xfns = self.get_xfns()
        self.yfns = self.get_yfns()
        
        self.inputs = self.compute_features()
        self.targets = self.compute_labels()

        self.categorical_cols = list(self.inputs.select_dtypes(include=["object", "category"]).columns)
        self.numerical_cols = [c for c in self.inputs.columns if c not in self.categorical_cols]
        
        self.X, self.categorical_dims = self.preprocess()
        self.Y = self.targets[self.label].to_numpy(dtype=np.float32)

        self.cat_info = [
            (idx, self.categorical_dims[col], max(1, int(self.categorical_dims[col] ** 0.5)))
            for idx, col in enumerate(self.X.columns)
            if col in self.categorical_cols
        ]
        self.cat_idxs, self.cat_dims, self.cat_emb_dim = map(list, zip(*self.cat_info)) if self.cat_info else ([], [], [])
        self.field_dims = pd.Series(self.categorical_dims)
    
    @property
    def add_name_func(self):
        add_name_dict = {
            "spadl": spadl.add_names,
            "atomic": atomicspadl.add_names,
            "versa": versa.add_names
        }
        return add_name_dict[self.representation]

    @property
    def actiontypes(self):
        actiontypes_dict = {
            "spadl": spadlconfig.actiontypes,
            "atomic": atomicspadlconfig.actiontypes,
            "versa": versaconfig.actiontypes
        }
        return actiontypes_dict[self.representation]

    @property
    def results(self):
        results_dict = {
            "spadl": spadlconfig.results,
            "atomic": [],
            "versa": []
        }
        return results_dict[self.representation]
    
    @property
    def feature_func(self):
        feature_dict = {
            "spadl": spadlfs,
            "atomic": atomicspadlfs,    
            "versa": versafs
        }
        return feature_dict[self.representation]

    @property
    def label_func(self):
        label_dict = {
            "spadl": spadllab,
            "atomic": atomicspadllab,
            "versa": versalab
        }
        return label_dict[self.representation]

    @property
    def encoding_map(self):
        encoding_map_dict = {
            "spadl": {
                "actiontype": {value: idx for idx, value in enumerate(self.actiontypes)},
                "result": {value: idx for idx, value in enumerate(self.results)},
                #"bodypart": {value: idx for idx, value in enumerate(self.bodyparts)},
                "home_away": {"home": 0, "away": 1},
            },
            "atomic": {
                "actiontype": {value: idx for idx, value in enumerate(self.actiontypes)},
                #"bodypart": {value: idx for idx, value in enumerate(self.bodyparts)},
                "team" : {False : 0, True : 1}  
            },
            "versa": {
                "actiontype": {value: idx for idx, value in enumerate(self.actiontypes)},
                "team": {False: 0, True: 1},
                "home": {"home": 0, "away": 1},
                "home_away": {"home": 0, "away": 1},
            }
        }
        
        return encoding_map_dict[self.representation]
    
    def get_actions(self, game: pd.Series) -> pd.DataFrame:
        if self.representation == "spadl":
            with pd.HDFStore(game.data_path) as store:
                actions = store[f"actions/game_{game.game_id}"]
            assert actions[["start_x", "start_y", "end_x", "end_y"]].notnull().all().all(), f"SPADL actions should not have missing location values, but found in game_id {game.game_id}"
        elif self.representation == "atomic":
            with pd.HDFStore(game.data_path) as store:
                actions = store[f"actions/game_{game.game_id}"]
            assert actions[["x", "y", "dx", "dy"]].notnull().all().all(), f"Atomic actions should not have missing location values, but found in game_id {game.game_id}"
        elif self.representation == "versa":
            if self.format == "std":
                with pd.HDFStore(game.data_path) as store:
                    actions = store[f"actions_{self.format}/game_{game.game_id}"]
            elif self.format == "full":
                with pd.HDFStore(game.data_path) as store:
                    actions = store[f"actions_{self.format}/game_{game.game_id}"]
    
                actions = actions[actions["handler_type"] != versaconfig.DELETE].reset_index(drop=True)
                actions = actions[actions["type_name"] != "Pause"].reset_index(drop=True)
            else:
                raise ValueError(f"Unsupported format: {self.format}")
            assert actions[["start_x", "start_y", "end_x", "end_y"]].notnull().all().all(), f"VERSA actions should not have missing location values, but found in game_id {game.game_id}"
            
        else:
            raise ValueError(f"Unsupported representation: {self.representation}")
        
        actions = self.add_name_func(actions)
        return actions

    def compute_features(self) -> pd.DataFrame:
        frames = []
        for game in tqdm(list(self.games.itertuples()), desc="Computing tabular features", total=len(self.games)):
            #actions = self.get_actions(game)
            actions = self.actions_dict[game.game_id]
            actions["home_away"] = actions.team_id == game.home_team_id

            gamestates = self.feature_func.gamestates(actions, self.nb_prev_actions)
            gamestates = self.feature_func.play_left_to_right(gamestates, game.home_team_id)

            frames.append(pd.concat([fn(gamestates) for fn in self.xfns], axis=1))

        return pd.concat(frames, axis=0).reset_index(drop=True)

    def compute_labels(self) -> pd.DataFrame:
        frames = []
        for game in tqdm(list(self.games.itertuples()), desc="Computing VAEP labels", total=len(self.games)):
            #actions = self.get_actions(game)
            actions = self.actions_dict[game.game_id]
            labels = pd.concat(
                [fn(actions, **params).rename(columns={fn.__name__: name}) for fn, params, name in self.yfns],
                axis=1,
            )
            frames.append(labels[[self.label]])
        return pd.concat(frames, axis=0).reset_index(drop=True)

    def preprocess(self):
        categorical_dims = {}
        X = self.inputs.copy()
        for col in self.categorical_cols:
            key = col.split("_")[0]
            mapping = self.encoding_map[key]
            if self.model in ["xgboost", "catboost"]:
                X[col] = X[col].astype("category")
            else:
                X[col] = X[col].map(mapping).fillna(0).astype(np.int64)
            categorical_dims[col] = len(mapping)

        if self.numerical_cols:
            X[self.numerical_cols] = X[self.numerical_cols].astype(np.float32)

        return X[self.categorical_cols + self.numerical_cols].copy(), categorical_dims

    def get_xfns(self):
        if self.representation == "spadl":
            return [
                self.feature_func.actiontype,
                self.feature_func.actiontype_onehot,

                # self.feature_func.bodypart,
                # self.feature_func.bodypart_onehot,

                # self.feature_func.result,
                # self.feature_func.result_onehot,

                self.feature_func.goalscore,

                self.feature_func.startlocation,
                self.feature_func.endlocation,
                self.feature_func.movement,
                self.feature_func.space_delta,
                self.feature_func.startpolar,
                self.feature_func.endpolar,

                # self.feature_func.player_possession_time,
                self.feature_func.team,
                self.feature_func.speed,

                self.feature_func.time,
                #self.feature_func.time_delta
            ]      
        elif self.representation == "atomic":
            return [
                self.feature_func.actiontype,
                self.feature_func.actiontype_onehot,

                # self.feature_func.bodypart,
                # self.feature_func.bodypart_onehot,

                self.feature_func.goalscore,
                self.feature_func.location,
                self.feature_func.polar,
                self.feature_func.direction,
                self.feature_func.movement_polar,
                
                self.feature_func.team,
                self.feature_func.time,
                #self.feature_func.time_delta
            ]
        elif self.representation == "versa":
            return [
                self.feature_func.actiontype,
                self.feature_func.goalscore,
                self.feature_func.location,
                self.feature_func.polar,
                self.feature_func.direction,
                self.feature_func.movement_polar,
                self.feature_func.seq_team,
                self.feature_func.time,
            ]
        else:
            raise ValueError(f"Unsupported representation: {self.representation}")

    def get_yfns(self):
        return [
            # (self.label_func.scores_by_actions, {"nr_actions": 10}, "scores_by_10_actions"),
            # (self.label_func.concedes_by_actions, {"nr_actions": 10}, "concedes_by_10_actions"),
            (self.label_func.scores_by_seconds, {"n_seconds": 15}, "scores_by_15_seconds"),
            (self.label_func.concedes_by_seconds, {"n_seconds": 15}, "concedes_by_15_seconds"),
        ]

    def get_input_dim(self):
        return f"X = {self.X.shape}, Y = {self.Y.shape}"
    
    def __getitem__(self, idx):
        X = self.X.iloc[idx].values
        Y = torch.tensor(self.Y[idx], dtype=torch.float32)

        return X, Y

    def __len__(self):
        return len(self.X)

class SequenceDataset(TabularDataset):
    """Sequence VERSA dataset with explicit task contracts.

    Returned samples:
    - vaep:    ``(x_num[T,F], x_cat[T,C], {target, source_state_ids[T], target_state_ids[T]})``
    - predict: ``target_action_id[K]`` and ``decoder_state_id[K]`` for autoregressive horizons
    - correct: ``target_action_id[T]`` and ``decoder_state_id[T]`` for noisy-to-clean correction
    """

    def __init__(self, games: pd.DataFrame, representation: str, format: str, task: str, model: str, nb_prev_actions: int, label: str):
        self.games = games.reset_index(drop=True)
        self.representation = representation
        self.format = format
        self.task = task
        self.model = model
        self.nb_prev_actions = nb_prev_actions
        self.label = f"{label}_by_15_seconds"

        if self.representation == "versa":
            self.transition_mask = TransitionMask.from_versa(
                actiontypes=self.actiontypes,
            )
   
        self.actions = pd.concat([
            self.get_actions(game) 
            for game in tqdm(list(self.games.itertuples()),desc=f"Loading actions")
        ], axis=0).reset_index(drop=True)
        self.actions_dict = {game_id: self.actions[self.actions.game_id == game_id].reset_index(drop=True) for game_id in self.games.game_id}
        # print(f"==== Handler type distribution for representation {self.representation} and format {self.format} ====")
        # print(self.actions["handler_type"].value_counts())
        
        self.xfns = self.get_xfns()
        self.yfns = self.get_yfns()

        self.inputs = self.compute_features() # List[DataFrame] of length nb_prev_actions, each DataFrame has one row per action and columns for gamestate features at that time
        self.targets = self.compute_labels()  # DataFrame with one row per action and columns for each label, e.g. scores_by_15_seconds, concedes_by_15_seconds

        # self.inputs[0]: Current action features (DataFrame) -> Extract data types for categorical vs numerical columns based on current action features
        self.categorical_cols = list(self.inputs[0].select_dtypes(include=["object", "category"]).columns)
        self.numerical_cols = [c for c in self.inputs[0].columns if c not in self.categorical_cols]

        self.X_num, self.X_cat, self.categorical_dims = self.preprocess()
        self.Y = self.targets[self.label].to_numpy(dtype=np.float32)
 
        self.cat_info = [
            (idx, self.categorical_dims[col], max(1, int(self.categorical_dims[col] ** 0.5)))
            for idx, col in enumerate(self.categorical_cols + self.numerical_cols)
            if col in self.categorical_cols
        ]
        self.cat_idxs, self.cat_dims, self.cat_emb_dim = map(list, zip(*self.cat_info)) if self.cat_info else ([], [], [])
        self.field_dims = pd.Series(self.categorical_dims)
        
    def compute_features(self) -> list[pd.DataFrame]:
        per_t = [[] for _ in range(self.nb_prev_actions)]
        for game in tqdm(list(self.games.itertuples()), desc="Computing tabular features", total=len(self.games)):
            #actions = self.get_actions(game)
            actions = self.actions_dict[game.game_id]
            actions["home_away"] = actions.team_id == game.home_team_id
            
            # List[DataFrame] of length nb_prev_actions, each DataFrame has one row per action and columns for gamestate features at that time
            # gamestates[t] has gamestate features for the t-th previous action (0 = current action, 1 = previous action, 2 = 2 actions ago, etc.)
            gamestates = self.feature_func.gamestates(actions, self.nb_prev_actions) 
            gamestates = self.feature_func.play_left_to_right(gamestates, game.home_team_id)

            for t in range(self.nb_prev_actions):
                x_t = pd.concat([fn([gamestates[t]]) for fn in self.xfns], axis=1)
                per_t[t].append(x_t.reset_index(drop=True))
       
        return [pd.concat(frames, axis=0).reset_index(drop=True) for frames in per_t]

    def preprocess(self):
        categorical_dims = {}
        encoded = []
        
        X = self.inputs.copy()
        for df in X:
            df = df.copy()
            for col in self.categorical_cols:
                key = col.split("_")[0]
                mapping = self.encoding_map[key]
                df[col] = df[col].map(mapping).fillna(0).astype(np.int64)
                categorical_dims[col] = len(mapping)
            
            if self.numerical_cols:
                df[self.numerical_cols] = df[self.numerical_cols].astype(np.float32)
            encoded.append(df)

        if self.numerical_cols:
            x_num = np.stack([df[self.numerical_cols].to_numpy(dtype=np.float32) for df in encoded], axis=1)
            x_num = np.nan_to_num(x_num, nan=0.0)
        else:
            x_num = np.zeros((len(encoded[0]), self.nb_prev_actions, 0), dtype=np.float32)

        if self.categorical_cols:
            x_cat = np.stack([df[self.categorical_cols].to_numpy(dtype=np.int64) for df in encoded], axis=1)
        else:
            x_cat = np.zeros((len(encoded[0]), self.nb_prev_actions, 0), dtype=np.int64)

        return x_num, x_cat, categorical_dims

    def get_input_dim(self):
        return f"X_num = {self.X_num.shape}, X_cat = {self.X_cat.shape}, Y = {self.Y.shape}"
    
    def __getitem__(self, idx):
        x_num = torch.from_numpy(self.X_num[idx])
        x_cat = torch.from_numpy(self.X_cat[idx])
        y = torch.tensor(self.Y[idx], dtype=torch.float32)

        return x_num, x_cat, y

    def __len__(self):
        return self.X_num.shape[0]
