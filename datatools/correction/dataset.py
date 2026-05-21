from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

import datatools.representation.versa as versa
import datatools.representation.versa.config as versaconfig
from model.sequence.constrained import TransitionMask


PAD_ID = 0
MISSING_ID = 1
EOS_ID = 2
SPECIAL_TOKENS = 3

CAT_COLS = [
    "original_event_id",
    "action_id",
    "relative_event_id",
    "type_id",
    "result_id",
    "team_id",
    "player_id",
    "period_id",
    "relative_team_id",
    "relative_player_id",
]
NUM_COLS = [
    "time_seconds",
    "relative_time_seconds",
    "start_x",
    "start_y",
    "end_x",
    "end_y",
]
FIXED_CARDINALITIES = {
    "original_event_id": 50003,
    "action_id": 5003,
    "relative_event_id": 50003,
    "team_id": 4099,
    "player_id": 32771,
    "relative_team_id": 4099,
    "relative_player_id": 32771,
}


@dataclass
class CorrectionSample:
    noisy: pd.DataFrame
    clean: pd.DataFrame


class EventCorrectionDataset(Dataset):
    """VERSA noisy-to-clean sequence alignment dataset.

    Input is the standardized provider stream:
    ``actions_std/game_{game_id}``.

    Target is the rule-validated VERSA stream:
    ``actions_full/game_{game_id}``, with ``handler_type == Delete`` removed.
    Clean windows are fixed length and the noisy input is selected by
    ``original_event_id`` anchors from the first and last clean rows that have
    an original id.
    """

    categorical_cols = CAT_COLS
    numerical_cols = NUM_COLS
    pad_id = PAD_ID
    missing_id = MISSING_ID
    eos_id = EOS_ID

    def __init__(
        self,
        games: pd.DataFrame,
        model: str,
        task: str,
        format: str,
        nb_prev_actions: int,
        representation: str = "versa",
        label: str | None = None,
        clean_window_size: int | None = None,
        noisy_max_len: int | None = None,
        clean_max_len: int | None = None,
        stride: int | None = None,
        add_eos: bool = True,
    ):
        if task != "correct":
            raise ValueError("EventCorrectionDataset only supports task='correct'")
        if format != "full":
            raise ValueError("Event correction requires VERSA format='full'")
        if representation != "versa":
            raise ValueError("Event correction requires representation='versa'")
        
        self.games = games.reset_index(drop=True)
        self.model = model
        self.task = task
        self.objective = "correct"
        self.representation = representation
        self.format = format
        self.nb_prev_actions = nb_prev_actions
        self.clean_window_size = int(clean_window_size or nb_prev_actions or 30)
        self.clean_max_len = int(clean_max_len or self.clean_window_size + int(add_eos))
        self.noisy_max_len = int(noisy_max_len or max(self.clean_max_len * 2, self.clean_max_len + 16))
        self.stride = int(stride or self.clean_window_size)
        self.add_eos = add_eos

        self.actiontypes = versaconfig.actiontypes
        self.transition_mask = TransitionMask.from_versa(actiontypes=self.actiontypes)
        self.type_col_idx = CAT_COLS.index("type_id")

        samples = []
        for game in tqdm(list(self.games.itertuples()), desc="Building correction windows"):
            samples.extend(self._samples_for_game(game))
        if not samples:
            raise ValueError("No correction windows were built. Check game splits and window settings.")
        self.samples = samples

        self._build_vocab()
        self._tensorize_samples()

        self.actions = pd.concat([s.clean for s in self.samples], axis=0).reset_index(drop=True)
        self.targets = pd.DataFrame({"sample_id": np.arange(len(self.samples))})

        self.items = self.targets.copy()
        self.cat_info = [
            (i, self.categorical_dims[col], min(64, max(4, int(self.categorical_dims[col] ** 0.5))))
            for i, col in enumerate(CAT_COLS)
        ]
        self.cat_idxs, self.cat_dims, self.cat_emb_dim = map(list, zip(*self.cat_info))
        self.field_dims = pd.Series(self.categorical_dims)


    def _samples_for_game(self, game) -> list[CorrectionSample]:
        with pd.HDFStore(game.data_path) as store:
            noisy = store[f"actions_std/game_{game.game_id}"].copy()
            clean = store[f"actions_full/game_{game.game_id}"].copy()

        noisy = versa.add_names(noisy.reset_index(drop=True))
        clean = versa.add_names(clean.reset_index(drop=True))
        noisy["original_event_id"] = noisy["original_event_id"].apply(lambda id: str(int(id)) if isinstance(id, (int, float)) and pd.notna(id) else str(id) if pd.notna(id) else "")
        clean["original_event_id"] = clean["original_event_id"].apply(lambda id: str(int(id)) if isinstance(id, (int, float)) and pd.notna(id) else str(id) if pd.notna(id) else "")
        if "handler_type" in clean.columns:
            clean = clean[clean["handler_type"] != versaconfig.DELETE].reset_index(drop=True)

        samples = []
        noisy_id_set = set(noisy["original_event_id"].dropna().astype(str).tolist())
        for start in range(0, max(len(clean) - self.clean_window_size + 1, 0), self.stride):
            clean_window = clean.iloc[start : start + self.clean_window_size].reset_index(drop=True)
            anchor_ids = clean_window["original_event_id"].dropna()
            anchor_ids = anchor_ids[anchor_ids.astype(str).str.len() > 0]
            anchor_ids = anchor_ids[anchor_ids.astype(str).isin(noisy_id_set)]
            if anchor_ids.empty:
                anchor_ids = clean_window["original_event_id"].dropna()
                anchor_ids = anchor_ids[anchor_ids.astype(str).str.len() > 0]
                anchor_ids = anchor_ids[anchor_ids.astype(str).isin(noisy_id_set)]

                raise ValueError(
                    f"Clean window has no original_event_id anchors that exist in noisy actions: "
                    f"game_id={game.game_id}, clean_start={start}"
                )

            start_id = anchor_ids.iloc[0]
            end_id = anchor_ids.iloc[-1]
            noisy_ids = noisy["original_event_id"]
            start_matches = noisy.index[noisy_ids == start_id].tolist()
            end_matches = noisy.index[noisy_ids == end_id].tolist()
            if not start_matches or not end_matches:
                raise ValueError(
                    f"Noisy anchor mapping failed: game_id={game.game_id}, "
                    f"clean_start={start}, start_id={start_id}, end_id={end_id}"
                )

            noisy_start = start_matches[0]
            noisy_end_candidates = [i for i in end_matches if i >= noisy_start]
            if not noisy_end_candidates:
                raise ValueError(
                    f"Noisy end anchor appears before start anchor: game_id={game.game_id}, "
                    f"clean_start={start}, start_id={start_id}, end_id={end_id}"
                )
            noisy_end = noisy_end_candidates[-1]
            noisy_window = noisy.iloc[noisy_start : noisy_end + 1].reset_index(drop=True)
            samples.append(CorrectionSample(noisy=noisy_window, clean=clean_window))

        return samples

    def _build_vocab(self):
        self.categorical_dims = {}
        for col in CAT_COLS:
            if col == "type_id":
                self.categorical_dims[col] = len(versaconfig.actiontypes) + SPECIAL_TOKENS
            elif col == "result_id":
                self.categorical_dims[col] = len(versaconfig.results) + SPECIAL_TOKENS
            elif col == "period_id":
                self.categorical_dims[col] = 8 + SPECIAL_TOKENS
            else:
                self.categorical_dims[col] = FIXED_CARDINALITIES[col]

    @staticmethod
    def _hash_value(value, cardinality: int) -> int:
        digest = hashlib.blake2b(str(value).encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "little") % (cardinality - SPECIAL_TOKENS) + SPECIAL_TOKENS

    def _encode_cat_frame(self, frame: pd.DataFrame, max_len: int, add_eos: bool) -> tuple[np.ndarray, np.ndarray]:
        """
        고정된 길이의 categorical feature 배열과 패딩 마스크를 반환합니다. NaN은 MISSING_ID로, 패딩은 PAD_ID로 인코딩됩니다. add_eos가 True이면 EOS_ID가 추가됩니다.
        mask: True인 위치는 실제 데이터가 존재하는 곳이고, False인 위치는 패딩입니다. EOS_ID가 추가된 경우, EOS_ID 위치도 True로 마스킹됩니다.
        """
        
        arr = np.full((max_len, len(CAT_COLS)), PAD_ID, dtype=np.int64)
        mask = np.zeros(max_len, dtype=bool)
        length = min(len(frame), max_len)
        for row_idx in range(length):
            for col_idx, col in enumerate(CAT_COLS):
                value = frame.iloc[row_idx].get(col, np.nan)
                if pd.isna(value):
                    arr[row_idx, col_idx] = MISSING_ID
                elif col == "type_id":
                    arr[row_idx, col_idx] = int(value) + SPECIAL_TOKENS
                elif col == "result_id":
                    arr[row_idx, col_idx] = int(value) + SPECIAL_TOKENS
                elif col == "period_id":
                    arr[row_idx, col_idx] = min(int(value), self.categorical_dims[col] - SPECIAL_TOKENS - 1) + SPECIAL_TOKENS
                else:
                    arr[row_idx, col_idx] = self._hash_value(value, self.categorical_dims[col])
            mask[row_idx] = True

        if add_eos and length < max_len:
            arr[length, :] = EOS_ID
            mask[length] = True
        return arr, mask

    def _encode_num_frame(self, frame: pd.DataFrame, max_len: int) -> np.ndarray:
        arr = np.zeros((max_len, len(NUM_COLS)), dtype=np.float32)
        if len(frame) == 0:
            return arr

        local = frame.copy()
        first_time = float(local["time_seconds"].iloc[0]) if "time_seconds" in local else 0.0
        local["time_seconds"] = local.get("time_seconds", 0.0).astype(float) - first_time
        local["relative_time_seconds"] = local.get("relative_time_seconds", 0.0).astype(float)
        for col in ["start_x", "end_x"]:
            local[col] = local.get(col, 0.0).astype(float) / versaconfig.field_length
        for col in ["start_y", "end_y"]:
            local[col] = local.get(col, 0.0).astype(float) / versaconfig.field_width
        local["time_seconds"] = local["time_seconds"] / 15.0
        local["relative_time_seconds"] = local["relative_time_seconds"] / 15.0

        length = min(len(local), max_len)
        arr[:length] = local[NUM_COLS].iloc[:length].to_numpy(dtype=np.float32)
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    def _tensorize_samples(self):
        x_cat, x_num, x_mask = [], [], []
        y_cat, y_num, y_mask, y_state = [], [], [], []

        for sample in self.samples:
            xc, xm = self._encode_cat_frame(sample.noisy, self.noisy_max_len, add_eos=False)
            yc, ym = self._encode_cat_frame(sample.clean, self.clean_max_len, add_eos=self.add_eos)
            x_cat.append(xc)
            x_num.append(self._encode_num_frame(sample.noisy, self.noisy_max_len))
            x_mask.append(xm)
            y_cat.append(yc)
            y_num.append(self._encode_num_frame(sample.clean, self.clean_max_len))
            y_mask.append(ym)

            states = sample.clean.get("source_state", pd.Series([self.transition_mask.initial_state] * len(sample.clean)))
            state_ids = self.transition_mask.state_ids(states.astype(str).tolist())
            if self.add_eos and len(state_ids) < self.clean_max_len:
                state_ids = state_ids + [state_ids[-1] if state_ids else 0]
            state_ids = (state_ids + [0] * self.clean_max_len)[: self.clean_max_len]
            y_state.append(np.asarray(state_ids, dtype=np.int64))

        self.X_cat = np.stack(x_cat)
        self.X_num = np.stack(x_num)
        self.X_mask = np.stack(x_mask)
        self.Y_cat = np.stack(y_cat)
        self.Y_num = np.stack(y_num)
        self.Y_mask = np.stack(y_mask)
        self.decoder_state_ids = np.stack(y_state)

    @property
    def cat_cardinalities(self) -> list[int]:
        return [self.categorical_dims[col] for col in CAT_COLS]

    @property
    def num_numeric_features(self) -> int:
        return len(NUM_COLS)

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.X_num[idx]),
            torch.from_numpy(self.X_cat[idx]),
            {
                "src_key_padding_mask": torch.from_numpy(~self.X_mask[idx]),
                "target_cat": torch.from_numpy(self.Y_cat[idx]),
                "target_num": torch.from_numpy(self.Y_num[idx]),
                "target_mask": torch.from_numpy(self.Y_mask[idx]),
                "decoder_state_id": torch.from_numpy(self.decoder_state_ids[idx]),
            },
        )

    def __len__(self):
        return self.X_cat.shape[0]
