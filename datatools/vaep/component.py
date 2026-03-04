"""Implements the binary VAEP component."""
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
from model.pytorch_tabular.models.common.heads import LinearHeadConfig
from model.pytorch_tabular.utils import get_balanced_sampler, get_class_weighted_cross_entropy

from model.sequence import SequenceBackbone, SequenceBinaryLightning
class Binary_Component():
    """The pass selection component.

    From any given game situation where a player controls the ball, the model
    estimates the most likely destination of a potential pass.
    """

    component_name = "VAEP"

    def _get_metrics(self, y, y_hat):

        bce_l1 = BinaryCalibrationError(n_bins=10,norm='l1')
        return {
            "precision": precision_score(y, y_hat > 0.5),
            "recall": recall_score(y, y_hat > 0.5),
            "f1": f1_score(y, y_hat > 0.5),
            "log_loss": log_loss(y, y_hat),
            "brier": brier_score_loss(y, y_hat),
            "AUC": roc_auc_score(y, y_hat),
            "ECE": bce_l1(torch.Tensor(y_hat.to_numpy()), torch.Tensor(y.to_numpy())).item(),
        }

class XGBoostComponent(Binary_Component):
    """A XGBoost model based on handcrafted features."""
        
    def __init__(
        self,
        model: xgboost.XGBClassifier,
        params,
    ):
        self.models = {}
        self.model = model # model instance
        self.params = params
        self.tasks = None

    def train(self, train_dataset, valid_dataset):
        self.tasks = [train_dataset.score_label, train_dataset.concede_label]

        train_X, train_Y = train_dataset.items, train_dataset.targets
        valid_X, valid_Y = valid_dataset.items, valid_dataset.targets

        for col in tqdm(self.tasks, desc="Train a model(XGBoost)"):
            clf = CalibratedClassifierCV(self.model(**self.params["ModelConfig"]), method='isotonic', cv=5, ensemble=True)  
            #clf = self.model(**self.params["ModelConfig"]) # new instance
            clf.fit(train_X, train_Y[col], eval_set=[(valid_X, valid_Y[col])])
            self.models[col] = clf
 
        return None

    def test(self, dataset):
        test_X, test_Y = dataset.items, dataset.targets

        metrics = {}
        Y_hat = pd.DataFrame(index=test_X.index, columns = self.tasks)
        for col in tqdm(self.tasks, desc="Test a model(XGBoost)"):
            Y_hat[col] = [p[1] for p in self.models[col].predict_proba(test_X)]
            metrics[col] = self._get_metrics(test_Y[col], Y_hat[col])

        return metrics

    def predict(self, dataset):
        test_X, test_Y = dataset.items, dataset.targets

        Y_hat = pd.DataFrame(index=test_X.index, columns = self.tasks)
        for col in tqdm(self.tasks, desc="Predict a model(XGBoost)"):
            Y_hat[col] = [p[1] for p in self.models[col].predict_proba(test_X)]

        return Y_hat
    
class CatBoostComponent(Binary_Component):

    """A XGBoost model based on handcrafted features."""
        
    def __init__(
        self,
        model: catboost.CatBoostClassifier,
        params,
    ):
        
        self.models = {}
        self.model = model # model instance
        self.params = params
        self.task = None

    def train(self, train_dataset, valid_dataset):
        self.tasks = [train_dataset.score_label, train_dataset.concede_label]
        categorical_cols = train_dataset.categorical_cols

        train_X, train_Y = train_dataset.items, train_dataset.targets
        valid_X, valid_Y = valid_dataset.items, valid_dataset.targets

        for col in tqdm(self.tasks, desc="Train a model(CatBoost)"):
            clf = CalibratedClassifierCV(self.model(**self.params["ModelConfig"]), method='isotonic', cv=5, ensemble=True)  
            #print("clf :", clf)
            #clf = self.model(**self.params["ModelConfig"])
            clf.fit(train_X, train_Y[col], eval_set=[(valid_X, valid_Y[col])],
                      cat_features=categorical_cols, use_best_model=True)

            self.models[col] = clf

        return None

    def test(self, test_dataset):
        test_X, test_Y = test_dataset.items, test_dataset.targets

        metrics = {}
        Y_hat = pd.DataFrame(index=test_X.index, columns = self.tasks)
        for col in tqdm(self.tasks, desc="Test a model(CatBoost)"):
            Y_hat[col] = [p[1] for p in self.models[col].predict_proba(test_X)]
            metrics[col] = self._get_metrics(test_Y[col], Y_hat[col])

        return metrics
    
    def predict(self, dataset):
        test_X, test_Y = dataset.items, dataset.targets

        Y_hat = pd.DataFrame(index=test_X.index, columns = self.tasks)
        for col in tqdm(self.tasks, desc="Predict a model(CatBoost)"):
            Y_hat[col] = [p[1] for p in self.models[col].predict_proba(test_X)]

        return Y_hat

from tabpfn import TabPFNClassifier
class TabPFNComponent(Binary_Component):
    """A TabPFN model based on handcrafted features."""
        
    def __init__(
        self,
        model,
        params,
    ):
        self.models = {}
        self.model = model # model instance
        self.params = params
        self.task = None

    def train(self, train_dataset, valid_dataset):
        self.tasks = [train_dataset.score_label, train_dataset.concede_label]
        categorical_cols = train_dataset.categorical_cols

        train_X, train_Y = train_dataset.items, train_dataset.targets
        valid_X, valid_Y = valid_dataset.items, valid_dataset.targets

        for col in tqdm(self.tasks, desc="Train a model(TabPFN)"):
            #clf = CalibratedClassifierCV(self.model(**self.params), method='isotonic', cv=5, ensemble=True)  
            #print("clf :", clf)
            clf = self.model(ignore_pretraining_limits=True) 
            clf.fit(train_X, train_Y[col])

            self.models[col] = clf

        return None

    def test(self, test_dataset):
        test_X, test_Y = test_dataset.items, test_dataset.targets

        metrics = {}
        Y_hat = pd.DataFrame(index=test_X.index, columns = self.tasks)
        for col in tqdm(self.tasks, desc="Test a model(CatBoost)"):
            Y_hat[col] = [p[1] for p in self.models[col].predict_proba(test_X)]
            metrics[col] = self._get_metrics(test_Y[col], Y_hat[col])

        return metrics
    
    def predict(self, dataset):
        test_X, test_Y = dataset.items, dataset.targets

        Y_hat = pd.DataFrame(index=test_X.index, columns = self.tasks)
        for col in tqdm(self.tasks, desc="Predict a model(CatBoost)"):
            Y_hat[col] = [p[1] for p in self.models[col].predict_proba(test_X)]

        return Y_hat


class PytorchFMComponent(Binary_Component):
    '''https://github.com/rixwew/pytorch-fm'''

    def __init__(self, model, params):
        self.models = {}  # 'scores'와 'concedes'에 대한 모델 저장
        self.model_name = model # model name(get_model함수를 통해 instance추출)
        self.params = params
        self.task = None
        self.criterion = torch.nn.BCELoss()

        self.logger = TensorBoardLogger(
            name=self.params["ExperimentConfig"]["run_name"],
            save_dir=self.params["ExperimentConfig"]["project_name"],
        )

    def train(self, train_dataset, valid_dataset):
        self.tasks = [train_dataset.score_label, train_dataset.concede_label]
        model_params = get_model_parameters(train_dataset, **self.params["ModelConfig"])

        for col in tqdm(self.tasks, desc="Train a model(Factorization Machine models)"):
            accurate_values = train_dataset.targets[col].astype("int")
            class_counts = np.bincount(accurate_values)
            total_samples = len(accurate_values)
            samples_weight = [total_samples / class_counts[i] for i in accurate_values]
            sampler = WeightedRandomSampler(weights=samples_weight, num_samples=len(samples_weight), replacement=True)

            train_loader = DataLoader(
                train_dataset,
                sampler=sampler,
                **self.params["DataConfig"]
            )
            valid_loader = DataLoader(
                valid_dataset,
                shuffle=False,
                **self.params["DataConfig"]
            )

            checkpoint_callback = ModelCheckpoint(
                monitor=f"{col}/val_loss",
                dirpath= self.logger.log_dir,
                filename=col,
                save_top_k=1,
                verbose=True,
                mode='min'
            )

            early_stop_callback = EarlyStopping(
                monitor=f"{col}/val_loss",
                **self.params["EarlyStopConfig"]
            )

            trainer = pl.Trainer(
                callbacks=[checkpoint_callback, early_stop_callback],
                logger=self.logger,
                **self.params["TrainerConfig"]
            )

            model_instance = get_model(self.model_name, model_params)  # model instance
            clf = PytorchFMModel(
                model=model_instance,
                criterion=self.criterion,
                col=col,
                **self.params["OptimizerConfig"]
            )

            trainer.fit(
                model=clf,
                train_dataloaders=train_loader,
                val_dataloaders=valid_loader,
            )
            
            self.models[col] = trainer #clf.model
            
    def test(self, dataset):
        dataloader = DataLoader(
            dataset,
            shuffle=False,
            **self.params["DataConfig"]
        )

        metrics = {}           
        for col in self.tasks:
            outputs = self.models[col].predict(dataloaders=dataloader, ckpt_path="best")
            preds, targets = zip(*outputs) # preds: probability

            all_preds = np.concatenate(preds, axis=0)
            all_targets = np.concatenate(targets, axis=0)

            metrics[col] = self._get_metrics(all_targets, all_preds)
       
        return metrics
    
    def predict(self, dataset):
        dataloader = DataLoader(
            dataset,
            shuffle=False,
            **self.params["DataConfig"]
        )

        Y_hat = pd.DataFrame(columns=self.tasks)
        for col in self.tasks:
            outputs = self.models[col].predict(dataloaders=dataloader, ckpt_path="best")
            preds, _ = zip(*outputs)

            all_preds = np.concatenate(preds, axis=0)

            Y_hat[col] = all_preds

        return Y_hat
  
class DeepTabularComponent(Binary_Component):
    """https://github.com/manujosephv/pytorch_tabular"""

    def __init__(
        self,
        model,
        params,
    ):
        self.models = {}
        self.model = model # model instance
        self.params = params
        self.task = None

        # strategy = [None, BalancedSampler, WeightedLoss]
        self.strategy = self.params["strategy"]

    def train(self, train_dataset, valid_dataset):
        self.tasks = [train_dataset.score_label, train_dataset.concede_label]
        train_X, train_Y = train_dataset.items, train_dataset.targets
        valid_X, valid_Y = valid_dataset.items, valid_dataset.targets

        num_col_names = train_dataset.numerical_cols
        cat_col_names = train_dataset.categorical_cols

        for col in tqdm(self.tasks, desc="Train a model(DeepTabularComponent)"):
            data_config = DataConfig(
                target=[col], 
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
                **self.params["ExperimentConfig"]
            )

            model_config = self.model(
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

            train = pd.concat([train_X, train_Y[col]], axis=1)
            valid = pd.concat([valid_X, valid_Y[col]], axis=1)

            if self.strategy is None:
                train_sampler = None
                weighted_loss = None
            elif self.strategy == "BalancedSampler":
                train_sampler = get_balanced_sampler(train[col].values.ravel())
                weighted_loss = None
            elif self.strategy == "WeightedLoss":
                train_sampler = None
                weighted_loss = get_class_weighted_cross_entropy(train[col].values.ravel(), mu=0.1)
            else:
                raise ValueError(f"Invalid strategy: strategy={self.strategy}")

            clf.fit(train=train, validation=valid, train_sampler=train_sampler, loss=weighted_loss)
            self.models[col] = clf

        return None

    def test(self, dataset):
        test_X, test_Y = dataset.items, dataset.targets

        metrics = {}
        Y_hat = pd.DataFrame(index=test_X.index, columns = self.tasks)
        for col in tqdm(self.tasks, desc="Test a model(DeepTabularComponent)"):
            test = pd.concat([test_X, test_Y[col]], axis=1)

            Y_hat[col] = self.models[col].predict(test).iloc[:, 1] # if binary, col= ['False_probability', 'True_probability', 'prediction']
            metrics[col] = self._get_metrics(test_Y[col], Y_hat[col])

        return metrics

    def predict(self, dataset):
        test_X, test_Y = dataset.items, dataset.targets

        Y_hat = pd.DataFrame(index=test_X.index, columns = self.tasks)
        for col in tqdm(self.tasks, desc="Predict a model(DeepTabularComponent)"):
            test = pd.concat([test_X, test_Y[col]], axis=1)
            Y_hat[col] = self.models[col].predict(test).iloc[:, 1] # if binary, col= ['False_probability', 'True_probability', 'prediction']

        return Y_hat

class SequenceComponent(Binary_Component):
    """
        LSTM, GRU, Transformer based sequence model component.
        VersaVAEPSequenceDataset의 __getitem__:
            (x_num[T, F_num], x_cat[T, F_cat], target_dict)
    """

    class _TaskDataset(Dataset):
        """target_dict에서 task_key에 해당하는 값만 꺼내는 래퍼."""
        def __init__(self, base_dataset, task_key: str):
            self.base_dataset = base_dataset
            self.task_key = task_key

        def __len__(self):
            return len(self.base_dataset)

        def __getitem__(self, idx):
            x_num, x_cat, target_dict = self.base_dataset[idx]
            y = target_dict[self.task_key]
            return x_num, x_cat, y

    def __init__(self, model, params):
        self.models = {}
        self.model = model
        self.params = params
        self.tasks = None

        self.logger = TensorBoardLogger(
            name="tensorboard_logs",
            save_dir=params["experiment_name"],
        )
        print(f"TensorBoard logs will be saved to: {self.logger.log_dir}")

    def train(self, train_dataset, valid_dataset):
        self.tasks = [train_dataset.score_label, train_dataset.concede_label]

        dl_cfg = self.params["DataConfig"].copy()
        model_cfg = self.params["ModelConfig"].copy()
        optim_cfg = self.params["OptimizerConfig"]["optimizer_params"]

        n_num = len(train_dataset.numerical_cols)
        cat_cardinalities = [int(train_dataset.categorical_dims[c]) for c in train_dataset.categorical_cols]

        for task in tqdm(self.tasks, desc="Train a model(SequenceComponent)"):
            train_loader = DataLoader(
                self._TaskDataset(train_dataset, task), shuffle=True, **dl_cfg
            )
            valid_loader = DataLoader(
                self._TaskDataset(valid_dataset, task), shuffle=False, **dl_cfg
            )

            # pos_weight 계산
            # pos_weight = neg / pos. 극도로 불균형한 데이터에서 너무 큰 값이 나오면 학습 불안정
            # 상한선(50)을 두어 extreme weighting 방지
            y_train = train_dataset.targets[task].astype(float).values
            pos = float(y_train.sum())
            neg = float(len(y_train) - pos)
            pos_weight = (neg / max(pos, 1.0)) if pos > 0 else None
            if pos_weight is not None:
                pos_weight = min(pos_weight, 5.0)  # 상한선: 10
            print(f"Sample Ratio: Positive (1): {pos}, Negative (0): {neg}, Pos Weight (clamped): {pos_weight}")
            #pos_weight = None # For calibrated loss, we set pos_weight to None and rely on calibration to handle imbalance
            
            backbone = SequenceBackbone(
                model_type=model_cfg.get("model_type", "lstm"),
                num_numeric_features=n_num,
                cat_cardinalities=cat_cardinalities,
                cat_embedding_dims=model_cfg.get("cat_embedding_dims", None),
                hidden_dim=model_cfg.get("hidden_dim", 128),
                num_layers=model_cfg.get("num_layers", 2),
                dropout=model_cfg.get("dropout", 0.1),
                bidirectional=model_cfg.get("bidirectional", False),
                transformer_nhead=model_cfg.get("transformer_nhead", 4),
                transformer_ff_dim=model_cfg.get("transformer_ff_dim", 256),
                max_seq_len=model_cfg.get("max_seq_len", train_dataset.nb_prev_actions),
            )

            lit_model = SequenceBinaryLightning(
                model=backbone,
                col=task,
                lr=optim_cfg.get("lr", 1e-3),
                weight_decay=optim_cfg.get("weight_decay", 1e-5),
                pos_weight=pos_weight,
                label_smoothing=optim_cfg.get("label_smoothing", 0.0),
                use_temperature_scaling=optim_cfg.get("use_temperature_scaling", False),
                init_temperature=optim_cfg.get("init_temperature", 1.5),
                trainable_temperature=optim_cfg.get("trainable_temperature", True),
            )

            checkpoint_callback = ModelCheckpoint(
                monitor=f"{task}/val_loss",
                dirpath=self.logger.log_dir,
                filename=f"sequence_{task}",
                save_top_k=1,
                verbose=True,
                mode="min"
            )
            early_stop_callback = EarlyStopping(
                monitor=f"{task}/val_loss",
                **self.params["EarlyStopConfig"],
            )

            trainer = pl.Trainer(
                callbacks=[checkpoint_callback, early_stop_callback],
                logger=self.logger,
                **self.params["TrainerConfig"],
            )

            trainer.fit(
                model=lit_model,
                train_dataloaders=train_loader,
                val_dataloaders=valid_loader,
            )

            self.models[task] = {
                "trainer": trainer,
                "model": lit_model,
                "task_key": task,
                "best_ckpt": checkpoint_callback.best_model_path,
            }

        return None

    def test(self, dataset):
        metrics = {}
        Y_hat = pd.DataFrame(index=range(len(dataset)), columns=self.tasks)
        single_trainer = pl.Trainer(
            accelerator="gpu",
            devices=1,
            logger=False,
        )

        for task in tqdm(self.tasks, desc="Test a model(SequenceComponent)"):
            state = self.models[task]
            loader = DataLoader(
                self._TaskDataset(dataset, state["task_key"]),
                shuffle=False, **self.params["DataConfig"],
            )

            # outputs = state["trainer"].predict(
            #     model=state["model"], dataloaders=loader, ckpt_path="best",
            # )
            outputs = single_trainer.predict(
                model=state["model"], dataloaders=loader,
                ckpt_path=state["best_ckpt"]
            )

            preds = np.concatenate([o[0] for o in outputs], axis=0)
            targets = np.concatenate([o[1] for o in outputs], axis=0)

            Y_hat[task] = preds
            metrics[task] = self._get_metrics(pd.Series(targets), pd.Series(preds))

        return metrics

    def predict(self, dataset):
        Y_hat = pd.DataFrame(index=range(len(dataset)), columns=self.tasks)
        single_trainer = pl.Trainer(
            accelerator="gpu",
            devices=1,
            logger=False,
        )

        for task in tqdm(self.tasks, desc="Predict a model(SequenceComponent)"):
            state = self.models[task]
            loader = DataLoader(
                self._TaskDataset(dataset, state["task_key"]),
                shuffle=False, **self.params["DataConfig"],
            )

            outputs = single_trainer.predict(
                model=state["model"], dataloaders=loader,
                ckpt_path=state["best_ckpt"]
            )

            preds = np.concatenate([o[0] for o in outputs], axis=0)
            Y_hat[task] = preds

        return Y_hat