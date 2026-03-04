import torch
import pytorch_lightning as pl

from torch import nn

class SequenceBackbone(nn.Module):
    """
    Unified sequence backbone for: lstm | gru | transformer
    Input:
      x_num: [B, T, F_num]
      x_cat: [B, T, F_cat] (int64)
    """

    def __init__(
        self,
        model_type: str,
        num_numeric_features: int,
        cat_cardinalities: list[int] | None = None,
        cat_embedding_dims: list[int] | None = None,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = False,
        transformer_nhead: int = 4,
        transformer_ff_dim: int = 256,
        max_seq_len: int = 64,
    ):
        super().__init__()
        self.model_type = model_type.lower()
        self.hidden_dim = hidden_dim
        self.bidirectional = bidirectional

        cat_cardinalities = cat_cardinalities or []
        if cat_embedding_dims is None:
            cat_embedding_dims = [min(50, (c + 1) // 2) for c in cat_cardinalities]

        if len(cat_cardinalities) != len(cat_embedding_dims):
            raise ValueError("cat_cardinalities and cat_embedding_dims length mismatch")

        self.embeddings = nn.ModuleList(
            [nn.Embedding(c + 1, d) for c, d in zip(cat_cardinalities, cat_embedding_dims)]
        )

        categorical_emb_dim = int(sum(cat_embedding_dims)) if len(cat_embedding_dims) > 0 else 0

        # Input Processing: separate normalized latent space for numeric and categorical
        self.num_input_proj = nn.Linear(num_numeric_features, hidden_dim) if num_numeric_features > 0 else None
        self.cat_input_proj = nn.Linear(categorical_emb_dim, hidden_dim) if categorical_emb_dim > 0 else None
        
        # input_proj: concat num/cat projections -> linear reduction -> norm + dropout
        self.input_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
        )

        # Encoder: Sequential Model
        print(f"Load Sequenetial Model {self.model_type}")
        if self.model_type == "lstm":
            self.encoder = nn.LSTM(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0.0,
                batch_first=True,
                bidirectional=bidirectional,
            )
            out_dim = hidden_dim * (2 if bidirectional else 1)

        elif self.model_type == "gru":
            self.encoder = nn.GRU(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0.0,
                batch_first=True,
                bidirectional=bidirectional,
            )
            out_dim = hidden_dim * (2 if bidirectional else 1)

        elif self.model_type == "transformer":
            self.pos_embedding = nn.Embedding(max_seq_len, hidden_dim)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=transformer_nhead,
                dim_feedforward=transformer_ff_dim,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
            out_dim = hidden_dim
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")

        # Deocder: Score (or Concede) Probability
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(out_dim, 1),
        )

    def _embed_categorical(self, x_cat: torch.Tensor | None):
        if x_cat is None or x_cat.size(-1) == 0 or len(self.embeddings) == 0:
            return None

        embs = []
        for i, emb in enumerate(self.embeddings):
            embs.append(emb(x_cat[:, :, i]))
        return torch.cat(embs, dim=-1)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor | None = None):
        x_cat_emb = self._embed_categorical(x_cat)

        latent_parts = []
        if self.num_input_proj is not None:
            latent_parts.append(self.num_input_proj(x_num))
        if x_cat_emb is not None and self.cat_input_proj is not None:
            latent_parts.append(self.cat_input_proj(x_cat_emb))

        if len(latent_parts) == 0:
            raise ValueError("No valid input features found for sequence backbone")
        elif len(latent_parts) == 1:
            x = latent_parts[0]
        else:
            x = torch.cat(latent_parts, dim=-1)
        
        x = self.input_proj(x)

        if self.model_type in ("lstm", "gru"):
            out, _ = self.encoder(x)
            h = out[:, -1, :]
        else:
            b, t, _ = x.shape
            pos = torch.arange(t, device=x.device).unsqueeze(0).expand(b, -1)
            x = x + self.pos_embedding(pos)
            out = self.encoder(x)
            h = out[:, -1, :]

        logits = self.head(h).squeeze(-1)

        return logits

class SequenceBinaryLightning(pl.LightningModule):
    def __init__(
        self,
        model: nn.Module,
        col: str,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        pos_weight: float | None = None,
        # TODO: calibrate the output probabilities 
        label_smoothing: float = 0.0,
        use_temperature_scaling: bool = False,
        init_temperature: float = 1.5,
        trainable_temperature: bool = True,
    ):
        super().__init__()
        self.model = model
        self.col = col
        self.lr = lr
        self.weight_decay = weight_decay

        self.label_smoothing = label_smoothing
        self.use_temperature_scaling = use_temperature_scaling

        if use_temperature_scaling:
            if trainable_temperature:
                self.log_temperature = nn.Parameter(torch.log(torch.tensor(float(init_temperature))))
                self.temperature = None
            else:
                self.log_temperature = None
                self.register_buffer("temperature", torch.tensor(float(init_temperature)))
        else:
            self.log_temperature = None
            self.temperature = None
        
        # BCEWithLogitsLoss로 변경: Focal Loss보다 calibration이 훨씬 좋음
        if pos_weight is None:
            self.criterion = nn.BCEWithLogitsLoss()
        else:
            pw = torch.tensor([pos_weight], dtype=torch.float32)
            self.criterion = nn.BCEWithLogitsLoss(pos_weight=pw)

    def forward(self, x_num, x_cat):
        return self.model(x_num, x_cat)

    def _apply_temperature(self, logits: torch.Tensor) -> torch.Tensor:
        if not self.use_temperature_scaling:
            return logits

        if self.log_temperature is not None:
            temperature = torch.exp(self.log_temperature).clamp(0.5, 5.0)
        else:
            temperature = self.temperature

        return logits / temperature

    def training_step(self, batch, batch_idx):
        # x: # B x T x F, y: B x 1
        x_num, x_cat, y = batch 

        logits = self(x_num, x_cat)
        
        # TODO: Label smoothing for better calibration
        #loss = self.criterion(logits, y)
        if self.label_smoothing > 0:
            y_smooth = y * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
        else:
            y_smooth = y

        scaled_logits = self._apply_temperature(logits)
        loss = self.criterion(scaled_logits, y_smooth)

        self.log(f"{self.col}/train_loss", loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x_num, x_cat, y = batch

        logits = self(x_num, x_cat)
        scaled_logits = self._apply_temperature(logits)
        loss = self.criterion(scaled_logits, y)
            
        self.log(f"{self.col}/val_loss", loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x_num, x_cat, y = batch

        logits = self(x_num, x_cat)
        scaled_logits = self._apply_temperature(logits)

        probs = torch.sigmoid(scaled_logits)
        return probs.detach().cpu().numpy(), y.detach().cpu().numpy()

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)