"""Implements the binary VAEP component."""
import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch

from sklearn.metrics import (
    precision_score,
    recall_score,
    brier_score_loss,
    roc_auc_score,
    log_loss,
    f1_score,
)

import torch.nn.functional as F
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torchmetrics.classification import BinaryCalibrationError
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy

import datatools.correction.dataset as correction_dataset
import datatools.representation.versa.config as versaconfig

from model.sequence import (
    CorrectionSeq2SeqLightning,
    CorrectionSeq2SeqModel,
    UnifiedSequenceModel,
    UnifiedSequenceLightning,
)
class Binary_Component():
    """The pass selection component.

    From any given game situation where a player controls the ball, the model
    estimates the most likely destination of a potential pass.
    """

    component_name = "Correction"
    
    def __init__(
        self,
        model,
        params,
    ):
        self.model = None 
        self.model_cls = model # model instance
        self.params = params


    def _get_metrics(self, y, y_hat):
        """ multiclass """
        y = pd.Series(y).astype(float)
        y_hat = pd.Series(y_hat).astype(float)

        return {
            "precision": precision_score(y, y_hat, average="macro", zero_division=0),
            "recall": recall_score(y, y_hat, average="macro", zero_division=0),
            "f1": f1_score(y, y_hat, average="macro", zero_division=0),
            "log_loss": log_loss(y, y_hat),
            "AUC": roc_auc_score(y, y_hat, multi_class="ovr"),
        }
        return metrics

class SequenceComponent(Binary_Component):
    """
    Unified sequence component for event correction.
    """

    @staticmethod
    def _is_eos_row(cat_row: np.ndarray) -> bool:
        return np.all(cat_row == correction_dataset.EOS_ID)

    def _valid_mask(self, dataset) -> np.ndarray:
        default_mask = np.ones((len(dataset), getattr(dataset, "clean_max_len", 1)), dtype=bool)
        mask = np.asarray(getattr(dataset, "Y_mask", default_mask), dtype=bool)
        if mask.ndim != 2 or not hasattr(dataset, "Y_cat"):
            return mask

        eos_rows = np.all(np.asarray(dataset.Y_cat) == correction_dataset.EOS_ID, axis=-1)
        return mask & ~eos_rows

    def _decode_cat_value(self, col: str, value: int):
        token = int(value)
        if token in (correction_dataset.PAD_ID, correction_dataset.MISSING_ID):
            return None
        if token == correction_dataset.EOS_ID:
            return "<EOS>"

        if col == "type_id":
            decoded = token - correction_dataset.SPECIAL_TOKENS
            return decoded if 0 <= decoded < len(versaconfig.actiontypes) else token

        if col == "result_id":
            decoded = token - correction_dataset.SPECIAL_TOKENS
            return decoded if 0 <= decoded < len(versaconfig.results) else token

        if col == "period_id":
            return token - correction_dataset.SPECIAL_TOKENS

        return token

    def _decode_num_value(self, col: str, value: float):
        value = float(value)
        if col in {"time_seconds", "relative_time_seconds"}:
            return value * 15.0
        if col in {"start_x", "end_x"}:
            return value * versaconfig.field_length
        if col in {"start_y", "end_y"}:
            return value * versaconfig.field_width
        return value

    def _sequence_to_event_rows(
        self,
        cat_array: np.ndarray,
        num_array: np.ndarray,
        mask: np.ndarray,
        sample_id: int,
        prefix: str,
        drop_eos: bool = True,
    ) -> list[dict]:
        rows = []
        for timestep in range(cat_array.shape[0]):
            if not mask[timestep]:
                continue

            cat_row = cat_array[timestep]
            if drop_eos and self._is_eos_row(cat_row):
                continue

            row = {
                "sample_id": sample_id,
                "timestep": timestep,
                f"{prefix}is_eos": bool(self._is_eos_row(cat_row)),
            }

            for col_idx, col in enumerate(correction_dataset.CAT_COLS):
                token = int(cat_row[col_idx])
                row[f"{prefix}{col}_token"] = token
                row[f"{prefix}{col}"] = self._decode_cat_value(col, token)
                if col == "type_id" and row[f"{prefix}{col}"] is not None:
                    row[f"{prefix}type_name"] = versaconfig.actiontypes[int(row[f"{prefix}{col}"])]
                elif col == "result_id" and row[f"{prefix}{col}"] is not None:
                    row[f"{prefix}result_name"] = versaconfig.results[int(row[f"{prefix}{col}"])]

            for col_idx, col in enumerate(correction_dataset.NUM_COLS):
                value = float(num_array[timestep, col_idx])
                row[f"{prefix}{col}"] = self._decode_num_value(col, value)
                row[f"{prefix}{col}_value"] = value

            rows.append(row)

        return rows

    def train(self, train_dataset, valid_dataset):
        self.task = "correct"
   
        train_loader = DataLoader(train_dataset, shuffle=True, **self.params["DataConfig"])
        valid_loader = DataLoader(valid_dataset, shuffle=False, **self.params["DataConfig"])

        model_cfg = self.params["ModelConfig"].copy()
        model = CorrectionSeq2SeqModel(
            num_numeric_features=train_dataset.num_numeric_features,
            cat_cardinalities=train_dataset.cat_cardinalities,
            d_model=model_cfg.get("hidden_dim", 192),
            num_layers=model_cfg.get("num_layers", 3),
            nhead=model_cfg.get("decoder_nhead", model_cfg.get("transformer_nhead", 8)),
            dim_feedforward=model_cfg.get("decoder_ff_dim", model_cfg.get("transformer_ff_dim", 768)),
            dropout=model_cfg.get("dropout", 0.1),
            max_src_len=getattr(train_dataset, "noisy_max_len", model_cfg.get("max_seq_len", 96)),
            max_tgt_len=getattr(train_dataset, "clean_max_len", model_cfg.get("max_seq_len", 64)),
        )
        lit_model = CorrectionSeq2SeqLightning(
            model=model,
            transition_mask=getattr(train_dataset, "transition_mask", None),
            type_col_idx=getattr(train_dataset, "type_col_idx", 3),
            **self.params["OptimizerConfig"]["optimizer_params"]
        )
        
        self.logger = TensorBoardLogger(
            name="tensorboard_logs",
            save_dir=self.params["experiment_name"],
        )
        
        checkpoint_callback = ModelCheckpoint(
            monitor="correct/val_loss",
            dirpath=self.logger.log_dir,
            filename="sequence_correct",
            save_top_k=1,
            verbose=True,
            mode="min",
        )
        early_stop_callback = EarlyStopping(
            monitor="correct/val_loss",
            **self.params["EarlyStopConfig"],
        )
        trainer = pl.Trainer(
            callbacks=[checkpoint_callback, early_stop_callback],
            logger=self.logger,
            #strategy=DDPStrategy(find_unused_parameters=True) if torch.cuda.is_available() else None,
            **self.params["TrainerConfig"],
        )
        trainer.fit(model=lit_model, train_dataloaders=train_loader, val_dataloaders=valid_loader)

        self.model = lit_model
        self.best_ckpt = checkpoint_callback.best_model_path
        
        return None

    # def test(self, dataset):
     
    #     loader = DataLoader(dataset, shuffle=False, **self.params["DataConfig"])
    #     trainer = pl.Trainer(accelerator="auto", devices=1, logger=False)
    #     outputs = trainer.predict(model=self.model, dataloaders=loader, ckpt_path=self.best_ckpt)

    #     preds_cat = np.concatenate([o[0] for o in outputs], axis=0)
    #     true_cat = np.concatenate([o[1] for o in outputs], axis=0)
    #     pred_num = np.concatenate([o[2] for o in outputs], axis=0)
    #     true_num = np.concatenate([o[3] for o in outputs], axis=0)
        
    #     print(f"preds_cat: {preds_cat.shape}, true_cat: {true_cat.shape}, pred_num: {pred_num.shape}, true_num: {true_num.shape}")
    #     metrics = {
    #         #"cat": self._get_metrics(true_cat.reshape(-1), preds_cat.reshape(-1)),
    #         "num": {"MSE": np.mean((true_num - pred_num) ** 2)},
    #     }
        
    #     return metrics

    # def predict(self, dataset):
    #     loader = DataLoader(dataset, shuffle=False, **self.params["DataConfig"])
    #     trainer = pl.Trainer(accelerator="auto", devices=1, logger=False)
    #     outputs = trainer.predict(model=self.model, dataloaders=loader, ckpt_path=self.best_ckpt)

    #     target = getattr(dataset, "label", "label")
    #     preds_cat = np.concatenate([o[0] for o in outputs], axis=0)
    #     true_cat = np.concatenate([o[1] for o in outputs], axis=0)
    #     preds_num = np.concatenate([o[2] for o in outputs], axis=0)
    #     true_num = np.concatenate([o[3] for o in outputs], axis=0)
        
    #     return pd.DataFrame({
    #         f"pred_{target}_cat": preds_cat.reshape(-1),
    #         f"true_{target}_cat": true_cat.reshape(-1),
    #         f"pred_{target}_num": preds_num.reshape(-1),
    #         f"true_{target}_num": true_num.reshape(-1),
    #     })   

    def test(self, dataset, drop_eos: bool = True):
        """Evaluate predictions on token IDs and normalized numeric values.

        This keeps the existing debug-style `test()` intact, but provides a
        cleaner metric view that ignores padding and, by default, EOS rows.
        """
        loader = DataLoader(dataset, shuffle=False, **self.params["DataConfig"])
        trainer = pl.Trainer(accelerator="auto", devices=1, logger=False)
        outputs = trainer.predict(model=self.model, dataloaders=loader, ckpt_path=self.best_ckpt)

        preds_cat = np.concatenate([o[0] for o in outputs], axis=0)
        true_cat = np.concatenate([o[1] for o in outputs], axis=0)
        pred_num = np.concatenate([o[2] for o in outputs], axis=0)
        true_num = np.concatenate([o[3] for o in outputs], axis=0)

        valid_mask = self._valid_mask(dataset)
        if drop_eos:
            valid_mask = valid_mask & ~np.all(true_cat == correction_dataset.EOS_ID, axis=-1)

        if valid_mask.any():
            cat_token_accuracy = float((preds_cat[valid_mask] == true_cat[valid_mask]).mean())
            num_mse = float(np.mean((true_num[valid_mask] - pred_num[valid_mask]) ** 2))
        else:
            cat_token_accuracy = float("nan")
            num_mse = float("nan")

        return {
            "cat_token_accuracy": cat_token_accuracy,
            "num_mse": num_mse,
            "num_valid_tokens": int(valid_mask.sum()),
        }

    def predict(self, dataset, include_true: bool = False, drop_eos: bool = True) -> pd.DataFrame:
        """Decode model outputs back into an event-shaped dataframe.

        Categorical values that were hashed during encoding cannot be inverted
        to the original provider IDs. For those columns, the returned value is
        the decoded token ID.
        """
        loader = DataLoader(dataset, shuffle=False, **self.params["DataConfig"])
        trainer = pl.Trainer(accelerator="auto", devices=1, logger=False)
        outputs = trainer.predict(model=self.model, dataloaders=loader, ckpt_path=self.best_ckpt)

        preds_cat = np.concatenate([o[0] for o in outputs], axis=0)
        true_cat = np.concatenate([o[1] for o in outputs], axis=0)
        preds_num = np.concatenate([o[2] for o in outputs], axis=0)
        true_num = np.concatenate([o[3] for o in outputs], axis=0)

        valid_mask = self._valid_mask(dataset)
        rows = []

        for sample_id in range(len(dataset)):
            sample_mask = valid_mask[sample_id]
            rows.extend(
                self._sequence_to_event_rows(
                    preds_cat[sample_id],
                    preds_num[sample_id],
                    sample_mask,
                    sample_id=sample_id,
                    prefix="pred_",
                    drop_eos=drop_eos,
                )
            )

            if include_true:
                rows.extend(
                    self._sequence_to_event_rows(
                        true_cat[sample_id],
                        true_num[sample_id],
                        sample_mask,
                        sample_id=sample_id,
                        prefix="true_",
                        drop_eos=drop_eos,
                    )
                )

        return pd.DataFrame(rows)
        
    