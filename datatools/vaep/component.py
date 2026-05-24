"""Implements the binary VAEP component."""
import os
import re

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch

import xgboost
import catboost
from tqdm import tqdm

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
from torch.utils.data import DataLoader, WeightedRandomSampler
from tabpfn import TabPFNClassifier
from torchmetrics.classification import BinaryCalibrationError
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy

from model.torchfm.torchfm_model import get_model, get_model_parameters, PytorchFMModel
from model.tabnet.pytorch_tabnet.tab_model import TabNetClassifier
from model.tabnet.pytorch_tabnet.augmentations import ClassificationSMOTE

from model.pytorch_tabular import TabularModel
from model.pytorch_tabular.models import CategoryEmbeddingModelConfig
from model.pytorch_tabular.config import DataConfig, OptimizerConfig, TrainerConfig, ExperimentConfig
from model.pytorch_tabular.config.config import InferredConfig
from model.pytorch_tabular.models.common.heads import LinearHeadConfig
from model.pytorch_tabular.utils import get_balanced_sampler, get_class_weighted_cross_entropy
from omegaconf import OmegaConf

from model.sequence import (
    CorrectionSeq2SeqLightning,
    CorrectionSeq2SeqModel,
    SequenceBinaryLightning,
    UnifiedSequenceModel,
    UnifiedSequenceLightning,
)
class Binary_Component():
    """The pass selection component.

    From any given game situation where a player controls the ball, the model
    estimates the most likely destination of a potential pass.
    """

    component_name = "VAEP"
    
    def __init__(
        self,
        model,
        params,
    ):
        self.model = None 
        self.model_cls = model # model instance
        self.params = params

    def test(self, dataset):
        test_X, test_Y = dataset.X, dataset.Y

        preds = [p[1] for p in self.model.predict_proba(test_X)]
        metrics = self._get_metrics(test_Y, preds)
        Y_hat = pd.DataFrame(
            preds, 
            index=test_X.index, columns=[getattr(dataset, "label", "label")]
        )

        return metrics, Y_hat

    def predict(self, dataset):
        test_X, _ = dataset.X, dataset.Y

        preds = [p[1] for p in self.model.predict_proba(test_X)]
        Y_hat = pd.DataFrame(
            preds, 
            index=test_X.index, columns=[getattr(dataset, "label", "label")]
        )

        return Y_hat
    
    def _get_metrics(self, y, y_hat):
        y = pd.Series(y).astype(float)
        y_hat = pd.Series(y_hat).astype(float)

        bce_l1 = BinaryCalibrationError(n_bins=10,norm='l1')
        metrics = {
            "precision": precision_score(y, y_hat > 0.5, zero_division=0),
            "recall": recall_score(y, y_hat > 0.5, zero_division=0),
            "f1": f1_score(y, y_hat > 0.5, zero_division=0),
            "log_loss": log_loss(y, y_hat, labels=[0, 1]),
            "brier": brier_score_loss(y, y_hat),
            "ECE": bce_l1(torch.Tensor(y_hat.to_numpy()), torch.Tensor(y.to_numpy())).item(),
            "AUC": roc_auc_score(y, y_hat),
        }
        return metrics

class XGBoostComponent(Binary_Component):
    """A XGBoost model based on handcrafted features."""

    def train(self, train_dataset, valid_dataset):
        train_X, train_Y = train_dataset.X, train_dataset.Y
        valid_X, valid_Y = valid_dataset.X, valid_dataset.Y

        clf = CalibratedClassifierCV(self.model_cls(**self.params["ModelConfig"]), method='isotonic', cv=5, ensemble=True)
        #clf = self.model_cls(**self.params["ModelConfig"]) # new instance
        clf.fit(train_X, train_Y, eval_set=[(valid_X, valid_Y)])
        self.model = clf

        return None

class CatBoostComponent(Binary_Component):
    """A CatBoost model based on handcrafted features."""

    def train(self, train_dataset, valid_dataset):
        categorical_cols = train_dataset.categorical_cols

        train_X, train_Y = train_dataset.X, train_dataset.Y
        valid_X, valid_Y = valid_dataset.X, valid_dataset.Y

        clf = CalibratedClassifierCV(self.model_cls(**self.params["ModelConfig"]), method='isotonic', cv=5, ensemble=True)
        #clf = self.model_cls(**self.params["ModelConfig"])
        clf.fit(train_X, train_Y, eval_set=[(valid_X, valid_Y)],
                    cat_features=categorical_cols, use_best_model=True)
        self.model = clf

        return None

class TabPFNComponent(Binary_Component):
    """
    A TabPFN model based on handcrafted features.
    https://github.com/PriorLabs/TabPFN/blob/main/src/tabpfn/classifier.py
    python -c "from tabpfn import TabPFNClassifier; import inspect; print(list(inspect.signature(TabPFNClassifier.__init__).parameters.keys()))"
    """

    def train(self, train_dataset, valid_dataset):
        categorical_cols = train_dataset.categorical_cols

        train_X, train_Y = train_dataset.X, train_dataset.Y
        valid_X, valid_Y = valid_dataset.X, valid_dataset.Y

        # TabPFN doesn't support validation set, so we combine train and valid to train the final model.
        train_X = pd.concat([train_X, valid_X], axis=0)
        train_Y = np.concatenate([train_Y, valid_Y], axis=0)
        print(f"TabPFN train size: {train_X.shape} samples, {train_X.shape} features.")
        
        # TabPFN은 데이터셋 크기를 최대 1,000,000개로 제한하므로 샘플링이 필요할 수 있음.
        # train_Y의 클래스 비율을 유지하면서 최대 1,000,000개로 샘플링.
        if len(train_X) > 1_000_000:
            print(f"Sampling down to 1,000,000 samples for TabPFN training...")
            from sklearn.model_selection import train_test_split
            train_X, _, train_Y, _ = train_test_split(train_X, train_Y, train_size=1_000_000, stratify=train_Y, random_state=42)
            print(f"After sampling, TabPFN train size: {train_X.shape} samples, {train_X.shape} features.")
            
        #clf = CalibratedClassifierCV(self.model_cls(**self.params["ModelConfig"]), method='isotonic', cv=5, ensemble=True)
        clf = self.model_cls(**self.params["ModelConfig"])
        clf.fit(train_X, train_Y)
        self.model = clf

        return None

    def test(self, dataset):
        test_X, test_Y = dataset.X, dataset.Y

        # TabPFN의 predict_proba는 대량의 데이터를 한 번에 처리할 때 메모리 문제가 발생할 수 있으므로, 배치 단위로 예측을 수행.
        batch_size = 16  # depends on hardware
        predictions = []
        for i in tqdm(range(0, len(test_X), batch_size), desc="Predicting with TabPFN"):
            batch = self.model.predict_proba(test_X[i:i + batch_size])
            predictions.append(batch)
            
        predictions = np.vstack(predictions)
        metrics = self._get_metrics(test_Y, predictions[:, 1])
        
        Y_hat = pd.DataFrame(
            predictions[:, 1], 
            index=test_X.index, columns=[getattr(dataset, "label", "label")]
        )
        return metrics, Y_hat
    
    def predict(self, dataset):
        test_X, _ = dataset.X, dataset.Y

        # TabPFN의 predict_proba는 대량의 데이터를 한 번에 처리할 때 메모리 문제가 발생할 수 있으므로, 배치 단위로 예측을 수행.
        batch_size = 16  # depends on hardware
        predictions = []
        for i in tqdm(range(0, len(test_X), batch_size), desc="Predicting with TabPFN"):
            batch = self.model.predict_proba(test_X[i:i + batch_size])
            predictions.append(batch)
            
        predictions = np.vstack(predictions)
        Y_hat = pd.DataFrame(
            predictions[:, 1], 
            index=test_X.index, columns=[getattr(dataset, "label", "label")]
        )

        return Y_hat
    
class DeepTabularComponent(Binary_Component):
    """https://github.com/manujosephv/pytorch_tabular"""

    def train(self, train_dataset, valid_dataset):
        train_X, train_Y = train_dataset.X, train_dataset.Y
        valid_X, valid_Y = valid_dataset.X, valid_dataset.Y

        # Convert to DataFrame and specify column names for PyTorch Tabular.
        target = [getattr(train_dataset, "label", "label")]
        train_Y = pd.DataFrame(train_Y, columns=target)
        valid_Y = pd.DataFrame(valid_Y, columns=target)

        num_col_names = train_dataset.numerical_cols
        cat_col_names = train_dataset.categorical_cols

        data_config = DataConfig(
            target=target, # pytorch_tabular expects target (str or list of str)
            continuous_cols=num_col_names,  # continuous columns(str)
            categorical_cols=cat_col_names, # categorical columns(str)

            # normalize_continuous_features(bool): PyTorch Tabular normalizes the continuous features
            # continuous_feature_transform(bool): Whether to transform the continuous feature : [None, "yeo-johnson", "box-cox", "quantile_normal", "quantile_uniform"]
            **self.params["DataConfig"],
        )

        trainer_config = TrainerConfig(
            # auto_lr_find(bool): Runs the LRFinder to automatically derive a learning rate
            # early_stopping(str): Monitor valid_loss for early stopping
            # early_stopping_mode(str): Set the mode as min because for val_loss, lower is better
            # early_stopping_patience(int): No. of epochs of degradation training will wait before terminating
            # checkpoints(str): Save best checkpoint monitoring vald_loss
            # load_best(bool): After training, load the best checkpoint
            **self.params["TrainerConfig"]
        )

        optimizer_config = OptimizerConfig(optimizer_params= self.params["OptimizerConfig"]["optimizer_params"]) # if auto_lr_find = True, not use lr

        head_config = LinearHeadConfig(
            # head_layers: No additional layer in head, just a mapping layer to output_dim
            **self.params["HeadConfig"]
        ).__dict__ # Convert to dict to pass to the model config (OmegaConf doesn't accept objects)

        experiment_config = ExperimentConfig(
            # project_name (str): The name of the project under which all runs will be logged. For Tensorboard this defines the folder under which the logs will be saved and for W&B it defines the project name
            # run_name (Optional[str]): The name of the run; a specific identifier to recognize the run. If leftblank, will be assigned an auto-generated name
            # log_target (str): Determines where logging happens - Tensorboard or W&B. Choices are:[`wandb`,`tensorboard`].
            run_name = f'{self.params["experiment_name"]}/parameter',
            project_name=self.params["experiment_name"],    
            **self.params["ExperimentConfig"]
        )

        model_config = self.model_cls(
            # layers: Number of nodes in each layer
            # activation: Activation between each layers
            # head: Linear Head
            # head_config: Linear Head Config
            # metrics_params: f1_score needs num_classes
            # metrics_prob_input: f1_score, auc needs probability scores, while accuracy doesn't
            head_config = head_config,
            **self.params["ModelConfig"]
        )

        clf = TabularModel(
            data_config=data_config,
            model_config=model_config,
            optimizer_config=optimizer_config,
            trainer_config=trainer_config,
            experiment_config=experiment_config
        )

        train = pd.concat([train_X, train_Y], axis=1)
        valid = pd.concat([valid_X, valid_Y], axis=1)

        # train, valid의 결측치가 존재하는 검사
        self.strategy = self.params["strategy"]
        if self.strategy is None:
            train_sampler = None
            weighted_loss = None
        elif self.strategy == "BalancedSampler":
            train_sampler = get_balanced_sampler(train_Y.values.ravel())
            weighted_loss = None
        elif self.strategy == "WeightedLoss":
            train_sampler = None
            weighted_loss = get_class_weighted_cross_entropy(train_Y.values.ravel(), mu=0.1)
        else:
            raise ValueError(f"Invalid strategy: strategy={self.strategy}")

        clf.fit(train=train, validation=valid, train_sampler=train_sampler, loss=weighted_loss)
        self.model = clf

        return None

    def _read_parse_config(self, config, cls):
        from model.pytorch_tabular.config import (
            DataConfig,
            ExperimentConfig,
            ExperimentRunManager,
            ModelConfig,
            OptimizerConfig,
            TrainerConfig,
        )
        from model.pytorch_tabular.utils import (
            OOMException,
            OutOfMemoryHandler,
            count_parameters,
            get_logger,
            getattr_nested,
            pl_load,
            suppress_lightning_logs,
        )

        if isinstance(config, str):
            if os.path.exists(config):
                _config = OmegaConf.load(config)
                if cls == ModelConfig:
                    cls = getattr_nested(_config._module_src, _config._config_name)
                config = cls(
                    **{
                        k: v
                        for k, v in _config.items()
                        if (k in cls.__dataclass_fields__.keys()) and (cls.__dataclass_fields__[k].init)
                    }
                )
            else:
                raise ValueError(f"{config} is not a valid path")
        config = OmegaConf.structured(config)
        return config
    
    def get_model(self, dataset):
        target = [getattr(dataset, "label", "label")]
        num_col_names = dataset.numerical_cols
        cat_col_names = dataset.categorical_cols

        data_config = DataConfig(
            target=target, # pytorch_tabular expects target (str or list of str)
            continuous_cols=num_col_names,  # continuous columns(str)
            categorical_cols=cat_col_names, # categorical columns(str)

            # normalize_continuous_features(bool): PyTorch Tabular normalizes the continuous features
            # continuous_feature_transform(bool): Whether to transform the continuous feature : [None, "yeo-johnson", "box-cox", "quantile_normal", "quantile_uniform"]
            **self.params["DataConfig"],
        )

        trainer_config = TrainerConfig(
            # auto_lr_find(bool): Runs the LRFinder to automatically derive a learning rate
            # early_stopping(str): Monitor valid_loss for early stopping
            # early_stopping_mode(str): Set the mode as min because for val_loss, lower is better
            # early_stopping_patience(int): No. of epochs of degradation training will wait before terminating
            # checkpoints(str): Save best checkpoint monitoring vald_loss
            # load_best(bool): After training, load the best checkpoint
            **self.params["TrainerConfig"]
        )

        optimizer_config = OptimizerConfig(optimizer_params= self.params["OptimizerConfig"]["optimizer_params"]) # if auto_lr_find = True, not use lr

        head_config = LinearHeadConfig(
            # head_layers: No additional layer in head, just a mapping layer to output_dim
            **self.params["HeadConfig"]
        ).__dict__ # Convert to dict to pass to the model config (OmegaConf doesn't accept objects)

        experiment_config = ExperimentConfig(
            # project_name (str): The name of the project under which all runs will be logged. For Tensorboard this defines the folder under which the logs will be saved and for W&B it defines the project name
            # run_name (Optional[str]): The name of the run; a specific identifier to recognize the run. If leftblank, will be assigned an auto-generated name
            # log_target (str): Determines where logging happens - Tensorboard or W&B. Choices are:[`wandb`,`tensorboard`].
            run_name = f'{self.params["experiment_name"]}/parameter',
            project_name=self.params["experiment_name"],    
            **self.params["ExperimentConfig"]
        )

        model_config = self.model_cls(
            # layers: Number of nodes in each layer
            # activation: Activation between each layers
            # head: Linear Head
            # head_config: Linear Head Config
            # metrics_params: f1_score needs num_classes
            # metrics_prob_input: f1_score, auc needs probability scores, while accuracy doesn't
            head_config = head_config,
            **self.params["ModelConfig"]
        )

        clf = TabularModel(
            data_config=data_config,
            model_config=model_config,
            optimizer_config=optimizer_config,
            trainer_config=trainer_config,
            experiment_config=experiment_config
        )

        checkpoint_path = "/root/soccer-metric-lab/stores/versa/ft_transformer/002/parameter/1/epoch=19-valid_loss=0.04.ckpt"
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        # Try to read embedding/cardinality information from the checkpoint so the
        # constructed model matches the saved architecture. Fall back to dataset
        # cardinalities if checkpoint doesn't contain embedding weights.
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        state = ckpt.get("state_dict", ckpt)

        embedding_infos = {}
        for k, v in state.items():
            m = re.search(r"cat_embedding_layers\.(\d+)\.embed.weight$", k)
            if m:
                idx = int(m.group(1))
                embedding_infos[idx] = v.shape

        test_X = dataset.X
        categorical_cols = dataset.categorical_cols
        category_cols = test_X[categorical_cols].select_dtypes(include="category").columns
        test_X[category_cols] = test_X[category_cols].astype("category")
        print(f"Categorical columns with pandas Categorical dtype: {list(category_cols)}")
        
        # categorical_cardinality = [
        #     int(x) + 1 for x in list(test_X[categorical_cols].nunique().values)
        # ]
        # embedding_dims = [(x, min(50, (x + 1) // 2)) for x in categorical_cardinality]
        # print(categorical_cardinality)
        # print(embedding_dims)
                    
        if embedding_infos:
            max_idx = max(embedding_infos.keys())
            categorical_cardinality = [int(embedding_infos[i][0]) for i in range(max_idx + 1)]
            embedding_dims = [(int(embedding_infos[i][0]), int(embedding_infos[i][1])) for i in range(max_idx + 1)]
        for col in categorical_cols:
            print(f"Column '{col}' has {test_X[col].nunique()} unique values.")
        print(categorical_cardinality)
        print(embedding_dims)
        
        # else:
        #     categorical_cardinality = [int(dataset.categorical_dims[c]) for c in cat_col_names]
        #     embedding_dims = [((int(dataset.categorical_dims[c]), max(1, int(int(dataset.categorical_dims[c]) ** 0.5)))) for c in cat_col_names] if cat_col_names else None

        inferred_config = InferredConfig(
            categorical_dim=len(cat_col_names),
            continuous_dim=len(num_col_names),
            output_dim=2,
            output_cardinality=[2],
            categorical_cardinality=categorical_cardinality,
            embedding_dims=embedding_dims,
        )
        inferred_config = OmegaConf.structured(inferred_config)
        model = clf.model_callable(
            clf.config,
            inferred_config=inferred_config,
            custom_loss=None,
            custom_metrics=None,
            custom_metrics_prob_inputs=None,
            custom_optimizer=None,
            custom_optimizer_params={},
        )
        TabularModel._load_weights(model, checkpoint_path)
        clf.model = model
        return clf

    def _predict_with_loaded_model(self, tabular_model, dataset):
        test_X = dataset.X
        categorical_cols = dataset.categorical_cols
        category_cols = test_X[categorical_cols].select_dtypes(include="category").columns
        test_X[category_cols] = test_X[category_cols].astype("category")
        categorical_cols = dataset.categorical_cols
        numerical_cols = dataset.numerical_cols

        # Inference batch size (can be overridden via params)
        batch_size = self.params.get("InferenceBatchSize", 1024)
        # Determine device: prefer explicit override, otherwise first available GPU
        requested_device = self.params.get("device", None)
        if requested_device is not None:
            device = torch.device(requested_device)
        else:
            device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device} for inference")

        # Move model to device
        try:
            tabular_model = tabular_model.to(device)
        except Exception:
            # Some Lightning wrappers may require model.model
            try:
                tabular_model.model = tabular_model.model.to(device)
            except Exception:
                pass

        # Inspect embedding sizes from the model so we can assert on the exact failing column.
        embedding_limits = {}
        if hasattr(tabular_model, "embedding_layer") and hasattr(tabular_model.embedding_layer, "cat_embedding_layers"):
            for idx, embedding_layer in enumerate(tabular_model.embedding_layer.cat_embedding_layers):
                try:
                    embedding_limits[idx] = int(embedding_layer.embed.num_embeddings)
                except Exception:
                    pass

        # Ensure categorical columns are integer indices (no object dtype)
        if categorical_cols:
            cat_df = test_X[categorical_cols].copy()
            for idx, c in enumerate(categorical_cols):
                dtype = cat_df[c].dtype
                # If pandas Categorical, use codes, but fail loudly if missing values appear as -1.
                if pd.api.types.is_categorical_dtype(dtype):
                    codes = cat_df[c].cat.codes.astype(np.int64)
                    if (codes < 0).any():
                        bad_rows = cat_df.index[codes < 0].tolist()[:10]
                        bad_values = cat_df.loc[codes < 0, c].astype(str).head(10).tolist()
                        raise AssertionError(
                            f"Invalid categorical codes detected in column '{c}'. "
                            f"Rows={bad_rows}, values={bad_values}. "
                            f"This means preprocessing produced missing categories for the test set."
                        )
                    cat_df[c] = codes
                # If already integer dtype, keep as-is
                elif pd.api.types.is_integer_dtype(dtype):
                    cat_df[c] = cat_df[c].astype(np.int64)
                else:
                    # Any non-integer, non-categorical categorical column is a preprocessing bug.
                    sample_values = cat_df[c].head(10).tolist()
                    raise TypeError(
                        f"Categorical column '{c}' has unsupported dtype {dtype}. "
                        f"Sample values={sample_values}. Expected encoded integer or pandas Categorical."
                    )

                col_min = int(cat_df[c].min()) if len(cat_df[c]) else 0
                col_max = int(cat_df[c].max()) if len(cat_df[c]) else 0
                if idx in embedding_limits:
                    limit = embedding_limits[idx]
                    if col_min < 0 or col_max >= limit:
                        bad_mask = (cat_df[c] < 0) | (cat_df[c] >= limit)
                        bad_rows = cat_df.index[bad_mask].tolist()[:10]
                        bad_values = cat_df.loc[bad_mask, c].tolist()[:10]
                        
                        test_X, test_Y = dataset.X, dataset.Y
                        target = [getattr(dataset, "label", "label")]
                        test_Y = pd.DataFrame(test_Y, columns=target)
                        test = pd.concat([test_X, test_Y], axis=1)
                        print(test.iloc[bad_rows])
                        raise AssertionError(
                            f"Categorical index out of bounds for column '{c}'. "
                            f"min={col_min}, max={col_max}, embedding_limit={limit}, "
                            f"bad_rows={bad_rows}, bad_values={bad_values}."
                        )
            cat_array = cat_df.to_numpy(dtype=np.int64)
        else:
            cat_array = np.zeros((len(test_X), 0), dtype=np.int64)

        # Ensure continuous columns are float32
        if numerical_cols:
            cont_array = test_X[numerical_cols].to_numpy(dtype=np.float32)
        else:
            cont_array = np.zeros((len(test_X), 0), dtype=np.float32)

        tabular_model.eval()
        preds_list = []
        n = len(test_X)
        with torch.no_grad():
            for i in tqdm(range(0, n, batch_size), desc=f"Predicting with loaded model (Batch size={batch_size})"):
                j = min(i + batch_size, n)
                if categorical_cols:
                    batch_cat = cat_df.iloc[i:j].to_numpy(dtype=np.int64)
                else:
                    batch_cat = np.zeros((j - i, 0), dtype=np.int64)
                if numerical_cols:
                    batch_cont = cont_array[i:j]
                else:
                    batch_cont = np.zeros((j - i, 0), dtype=np.float32)

                batch_x = {
                    "categorical": torch.as_tensor(batch_cat, dtype=torch.long, device=device),
                    "continuous": torch.as_tensor(batch_cont, dtype=torch.float32, device=device),
                }

                logits = tabular_model.predict(batch_x)
                if isinstance(logits, torch.Tensor):
                    out = logits
                else:
                    out = torch.as_tensor(logits, device=device)

                if out.ndim == 1 or out.shape[-1] == 1:
                    batch_preds = torch.sigmoid(out).reshape(-1)
                else:
                    batch_preds = torch.softmax(out, dim=-1)[:, 1]

                preds_list.append(batch_preds.detach().cpu())

        preds = torch.cat(preds_list, dim=0)
        return preds.numpy()
    
    def test(self, dataset):
        test_X, test_Y = dataset.X, dataset.Y

        target = [getattr(dataset, "label", "label")]
        test_Y = pd.DataFrame(test_Y, columns=target)

        test = pd.concat([test_X, test_Y], axis=1)
        print(test)
        
        model = self.get_model(dataset)
        preds = self._predict_with_loaded_model(model.model, dataset)

        metrics = self._get_metrics(test_Y.values.ravel(), preds)
        Y_hat = pd.DataFrame(preds, index=test_X.index, columns=target)
        return metrics, Y_hat
    
    # def test(self, dataset):
    #     test_X, test_Y = dataset.X, dataset.Y

    #     target = [getattr(dataset, "label", "label")]
    #     test_Y = pd.DataFrame(test_Y, columns=target)

    #     test = pd.concat([test_X, test_Y], axis=1)
    #     preds = self.model.predict(test).iloc[:, 1].to_numpy() # if binary, col= ['False_probability', 'True_probability', 'prediction']

    #     metrics = self._get_metrics(test_Y.values.ravel(), preds)
    #     Y_hat = pd.DataFrame(preds, index=test_X.index, columns=target)
    #     return metrics, Y_hat

    def predict(self, dataset):
        test_X, test_Y = dataset.X, dataset.Y

        target = [getattr(dataset, "label", "label")]
        test_Y = pd.DataFrame(test_Y, columns=target)

        test = pd.concat([test_X, test_Y], axis=1)
        preds = self.model.predict(test).iloc[:, 1].to_numpy() # if binary, col= ['False_probability', 'True_probability', 'prediction']
        
        Y_hat = pd.DataFrame(preds, index=test_X.index, columns=target)
        return Y_hat

class SequenceComponent(Binary_Component):
    """
        sequence component for VAEP.
    """

    def train(self, train_dataset, valid_dataset):
        self.task = "vaep"
        target = getattr(train_dataset, "label", "label")
        output_dim = 1

        score_pos_weight, concede_pos_weight = None, None
        if self.task == "vaep":
            score_pos_weight = self._pos_weight(train_dataset.targets[target].astype(float).values)
            print(f"VAEP pos weight ({target}) = {score_pos_weight}")

        train_loader = DataLoader(train_dataset, shuffle=True, **self.params["DataConfig"])
        valid_loader = DataLoader(valid_dataset, shuffle=False, **self.params["DataConfig"])

        model_cfg = self.params["ModelConfig"].copy()
        encoder_kwargs = dict(
            model_type=model_cfg.get("model_type", "lstm"),
            num_numeric_features=len(train_dataset.numerical_cols),
            cat_cardinalities=[int(train_dataset.categorical_dims[c]) for c in train_dataset.categorical_cols],
            cat_embedding_dims=model_cfg.get("cat_embedding_dims", None),
            hidden_dim=model_cfg.get("hidden_dim", 128),
            num_layers=model_cfg.get("num_layers", 2),
            dropout=model_cfg.get("dropout", 0.1),
            bidirectional=model_cfg.get("bidirectional", False),
            transformer_nhead=model_cfg.get("transformer_nhead", 4),
            transformer_ff_dim=model_cfg.get("transformer_ff_dim", 256),
            max_seq_len=model_cfg.get("max_seq_len", train_dataset.nb_prev_actions),
            pooling=model_cfg.get("pooling", "attention"),
            use_cls_token=model_cfg.get("use_cls_token", True),
        )
        decoder_kwargs = dict(
            output_dim = output_dim,
            decoder_layers=model_cfg.get("decoder_layers", 2),
            decoder_nhead=model_cfg.get("decoder_nhead", model_cfg.get("transformer_nhead", 8)),
            decoder_ff_dim=model_cfg.get("decoder_ff_dim", model_cfg.get("transformer_ff_dim", 768)),
            dropout=model_cfg.get("dropout", model_cfg.get("dropout", 0.1)),
        )

        model = self.model_cls(
            task=self.task,
            encoder_kwargs=encoder_kwargs,
            decoder_kwargs=decoder_kwargs,
        )

        lit_model = UnifiedSequenceLightning(
            model=model,
            task=self.task,
            transition_mask=getattr(train_dataset, "transition_mask", None),
            score_pos_weight=score_pos_weight,
            concede_pos_weight=concede_pos_weight,
            **self.params["OptimizerConfig"]["optimizer_params"]
        )

        self.logger = TensorBoardLogger(
            save_dir=self.params["experiment_name"]
        )
        
        checkpoint_callback = ModelCheckpoint(
            monitor=f"{self.task}/val_loss",
            dirpath=self.logger.log_dir,
            filename=f"sequence_{self.task}",
            save_top_k=1,
            verbose=True,
            mode="min",
        )
        early_stop_callback = EarlyStopping(
            monitor=f"{self.task}/val_loss",
            **self.params["EarlyStopConfig"],
        )

        trainer = pl.Trainer(
            callbacks=[checkpoint_callback, early_stop_callback],
            logger=self.logger,
            strategy=DDPStrategy(find_unused_parameters=True) if torch.cuda.is_available() else None,
            **self.params["TrainerConfig"],
        )
        trainer.fit(model=lit_model, train_dataloaders=train_loader, val_dataloaders=valid_loader)

        self.model = lit_model
        self.best_ckpt = checkpoint_callback.best_model_path

        return None

    def test(self, dataset):
        loader = DataLoader(dataset, shuffle=False, **self.params["DataConfig"])
        trainer = pl.Trainer(accelerator="auto", devices=1, logger=False)
        outputs = trainer.predict(model=self.model, dataloaders=loader, ckpt_path=self.best_ckpt)

        target = getattr(dataset, "label", "label")
        preds = np.concatenate([o[0] for o in outputs], axis=0)
        targets = np.concatenate([o[1] for o in outputs], axis=0)
        metrics = self._get_metrics(
            pd.Series(targets.reshape(-1)), pd.Series(preds.reshape(-1))
        )
        return metrics, pd.DataFrame({target: preds.reshape(-1)})
  
    def predict(self, dataset):
        loader = DataLoader(dataset, shuffle=False, **self.params["DataConfig"])
        trainer = pl.Trainer(accelerator="auto", devices=1, logger=False)
        outputs = trainer.predict(model=self.model, dataloaders=loader, ckpt_path=self.best_ckpt)

        target = getattr(dataset, "label", "label")
        preds = np.concatenate([o[0] for o in outputs], axis=0)
        
        return pd.DataFrame({target: preds.reshape(-1)})

    @staticmethod
    def _pos_weight(y):
        pos = float(np.sum(y))
        neg = float(len(y) - pos)
        if pos <= 0:
            return None
        return min(neg / pos, 5.0)
