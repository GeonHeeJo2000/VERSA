# FMModel.py
import numpy as np
import torch
import pytorch_lightning as pl
from .model import (
    lr, fm, ffm, fnn, wd, pnn, dcn, edcn, nfm, ncf, fnfm, dfm, xdfm, afm, afi, afn
)

class PytorchFMModel(pl.LightningModule):
    def __init__(self, model, criterion, learning_rate, weight_decay, col):
        super(PytorchFMModel, self).__init__()

        self.model = model
        self.col = col  # 'scores' or 'concedes'

        self.criterion = criterion #torch.nn.BCELoss()

        self.learning_rate = learning_rate
        self.weight_decay = weight_decay

    def forward(self, x):
        return self.model(x)

    def step(self, batch):
        x, y = batch
        y_hat = self.forward(x)

        # multiclass : CE 손실 함수일 경우, target은 long이어야 함
        if isinstance(self.criterion, torch.nn.CrossEntropyLoss):
            loss = self.criterion(y_hat, y[self.col].long())  
        else: # binary : BCE의 경우, target은 float이어야 함
            loss = self.criterion(y_hat, y[self.col])  
            
        return loss, y_hat, y[self.col]

    def training_step(self, batch, batch_idx):
        loss, preds, targets = self.step(batch)
        self.log(f"{self.col}/train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, preds, targets = self.step(batch)
        self.log(f"{self.col}/val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def test_step(self, batch, batch_idx):
        loss, preds, targets = self.step(batch)
        return loss

    def predict_step(self, batch, batch_idx):
        loss, preds, targets = self.step(batch)
        return preds, targets

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)

def get_model_parameters(dataset, embed_dim, num_layers, mlp_dim, 
                         dropout, output_dim):
    # Get categorical variable unique values
    categorical_cols = dataset.categorical_cols
    numerical_cols = dataset.numerical_cols
    cat_dims = dataset.cat_dims

    # Embedding dimensions for each categorical feature
    categorical_nuniques_to_dims = list(zip(cat_dims, [embed_dim] * len(cat_dims)))

    fc_layers_construction = [len(numerical_cols)]

    params = {
        'categorical_nuniques_to_dims': categorical_nuniques_to_dims,
        'num_numerical_features': len(numerical_cols),
        'fc_layers_construction': fc_layers_construction,
        'categorical_feature': categorical_cols,
        'numerical_cols': numerical_cols,

        "field_dims" : dataset.field_dims,
        "user_field_idx" : np.array((0, ), dtype=np.compat.long),
        "item_field_idx" : np.array((1, ), dtype=np.compat.long),

        "embed_dim" : embed_dim,
        "num_layers" : num_layers,
        "mlp_dim" : mlp_dim,
        "dropout" : dropout,
        "output_dim" : output_dim,
    }

    return params

def get_model(model_name, params):
    field_dims = params["field_dims"]
    embed_dim = params["embed_dim"]
    num_layers = params["num_layers"]
    mlp_dim = params["mlp_dim"]
    dropout = params["dropout"]
    output_dim = params["output_dim"]

    user_field_idx = params["user_field_idx"]
    item_field_idx = params["item_field_idx"]

    if model_name == 'lr':
        return lr.LogisticRegressionModel(field_dims)
    elif model_name == 'fm':
        return fm.FactorizationMachineModel(field_dims, embed_dim=256)
    elif model_name == 'ffm':
        return ffm.FieldAwareFactorizationMachineModel(field_dims, embed_dim=4)
    elif model_name == 'fnn':
        return fnn.FactorizationSupportedNeuralNetworkModel(field_dims, embed_dim=16, mlp_dims=(16, 16), dropout=0.2)
    elif model_name == 'wd':
        return wd.WideAndDeepModel(field_dims, embed_dim=16, mlp_dims=(16, 16), dropout=0.2)
    elif model_name == 'ipnn':
        return pnn.ProductNeuralNetworkModel(field_dims, embed_dim=16, mlp_dims=(16,), method='inner', dropout=0.2)
    elif model_name == 'opnn':
        return pnn.ProductNeuralNetworkModel(field_dims, embed_dim=16, mlp_dims=(16,), method='outer', dropout=0.2)
    elif model_name == 'dcn':
        return dcn.DeepCrossNetworkModel(field_dims, embed_dim=16, num_layers=3, mlp_dims=(16, 16), dropout=0.2)
    elif model_name == 'edcn':
        # MultiLayerPerceptron과 CrossNetwork에서 GBN(Ghost Batch Normalization)적용
        return edcn.EntityDCN(
            params['categorical_nuniques_to_dims'], params['num_numerical_features'],
            params['fc_layers_construction'], field_dims, embed_dim=embed_dim,
            num_layers=num_layers, mlp_dims=(mlp_dim, mlp_dim), dropout=dropout, output_dim=output_dim
        )
    elif model_name == 'nfm':
        return nfm.NeuralFactorizationMachineModel(field_dims, embed_dim=64, mlp_dims=(64,), dropouts=(0.2, 0.2))
    elif model_name == 'ncf':
        # Only supports datasets with identifiable user/item columns
        return ncf.NeuralCollaborativeFiltering(
            field_dims, embed_dim=16, mlp_dims=(16, 16), dropout=0.2,
            user_field_idx=user_field_idx, item_field_idx=item_field_idx
        )
    elif model_name == 'fnfm':
        return fnfm.FieldAwareNeuralFactorizationMachineModel(field_dims, embed_dim=4, mlp_dims=(64,), dropouts=(0.2, 0.2))
    elif model_name == 'dfm':
        return dfm.DeepFactorizationMachineModel(field_dims, embed_dim=64, mlp_dims=(64, 64), dropout=0.2)
    elif model_name == 'xdfm':
        return xdfm.ExtremeDeepFactorizationMachineModel(
            field_dims, embed_dim=16, cross_layer_sizes=(16, 16), split_half=False,
            mlp_dims=(16, 16), dropout=0.2
        )
    elif model_name == 'afm':
        return afm.AttentionalFactorizationMachineModel(field_dims, embed_dim=16, attn_size=16, dropouts=(0.2, 0.2))
    elif model_name == 'afi':
        return afi.AutomaticFeatureInteractionModel(
            field_dims, embed_dim=16, atten_embed_dim=64, num_heads=2, num_layers=3,
            mlp_dims=(400, 400), dropouts=(0, 0, 0)
        )
    elif model_name == 'afn':
        return afn.AdaptiveFactorizationNetwork(
            field_dims, embed_dim=16, LNN_dim=1500, mlp_dims=(400, 400, 400), dropouts=(0, 0, 0)
        )
    else:
        raise ValueError('Unknown model name: ' + model_name)
