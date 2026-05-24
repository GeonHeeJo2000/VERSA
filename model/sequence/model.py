import torch
import pytorch_lightning as pl

from torch import nn
import torch.nn.functional as F

PAD_ID = 0

class SequenceEncoder(nn.Module):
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
        pooling: str = "last",
        use_cls_token: bool = False,
    ):
        super().__init__()
        self.model_type = "transformer" if model_type.lower() in ["st_transformer", "transformer_encoder"] else model_type.lower()
        self.hidden_dim = hidden_dim
        self.bidirectional = bidirectional
        self.pooling = pooling
        self.use_cls_token = bool(use_cls_token and self.model_type == "transformer")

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
        self.single_input_norm = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Dropout(dropout))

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
            self.pos_embedding = nn.Embedding(max_seq_len + int(self.use_cls_token), hidden_dim)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim)) if self.use_cls_token else None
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

        # Decoder: Score (or Concede) Probability
        # self.head = nn.Sequential(
        #     nn.Dropout(dropout),
        #     nn.Linear(out_dim, 1),
        # )
        self.out_dim = out_dim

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
            x = self.single_input_norm(latent_parts[0])
        else:
            x = torch.cat(latent_parts, dim=-1)
            x = self.input_proj(x)

        if self.model_type in ("lstm", "gru"):
            out, _ = self.encoder(x)
            h = out[:, -1, :]
        else:
            b, t, _ = x.shape
            if self.use_cls_token:
                cls = self.cls_token.expand(b, -1, -1)
                x = torch.cat([cls, x], dim=1)
                t = t + 1
            pos = torch.arange(t, device=x.device).unsqueeze(0).expand(b, -1)
            x = x + self.pos_embedding(pos)
            out = self.encoder(x)
            if self.use_cls_token:
                h = out[:, 0, :]
                out = out[:, 1:, :]
            elif self.pooling == "mean":
                h = out.mean(dim=1)
            else:
                h = out[:, -1, :]

        return out, h

    # def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor | None = None):
    #     _, h = self.encode(x_num, x_cat)
    #     logits = self.head(h).squeeze(-1)

    #     return logits

class sequenceDecoder(nn.Module):
    """
    Sequence decoder for next-action prediction or action correction.
    """

    def __init__(
        self,
        hidden_dim: int,
        output_dim: int,
        decoder_layers: int = 2,
        decoder_nhead: int = 4,
        decoder_ff_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        dec_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=decoder_nhead,
            dim_feedforward=decoder_ff_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        #self.decoder = nn.TransformerDecoder(dec_layer, num_layers=decoder_layers)
        self.head = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, encoder_out: torch.Tensor):
        # For simplicity, use encoder output as both memory and target (auto-regressive decoding can be implemented if needed)
        #dec_out = self.decoder(encoder_out, encoder_out)
        #logits = self.head(dec_out)
        logits = self.head(encoder_out)
        return logits
    
class UnifiedSequenceModel(nn.Module):
    """
    One encoder with task-specific heads.
    - vaep: two binary logits, score and concede
    - predict: next-action logits
    - correct: per-timestep clean-action logits
    """

    def __init__(
        self,
        task: str,
        encoder_kwargs: dict,
        decoder_kwargs: dict,
    ):
        super().__init__()
        self.task = task
        self.encoder = SequenceEncoder(**encoder_kwargs)
        self.decoder = sequenceDecoder(hidden_dim=self.encoder.out_dim, **decoder_kwargs)

    def forward(
        self,
        x_num: torch.Tensor,
        x_cat: torch.Tensor | None = None,
        state_ids: torch.Tensor | None = None,
        transition_mask=None,
    ):
        seq_out, pooled = self.encoder(x_num, x_cat)

        #if self.task == "vaep":
        return self.decoder(pooled).squeeze(-1)

        # if self.task == "predict":
        #     logits = self.decoder(pooled)
        #     if transition_mask is not None:
        #         logits = transition_mask.apply(logits, state_ids)
        #     return logits

        # if self.task == "correct":
        #     logits = self.decoder(seq_out)
        #     if transition_mask is not None and state_ids is not None:
        #         flat_logits = logits.reshape(-1, logits.size(-1))
        #         flat_states = state_ids.reshape(-1)
        #         flat_logits = transition_mask.apply(flat_logits, flat_states)
        #         logits = flat_logits.reshape_as(logits)
        #     return logits

        raise ValueError(f"Unsupported sequence task: {self.task}")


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


class UnifiedSequenceLightning(pl.LightningModule):
    def __init__(
        self,
        model: nn.Module,
        task: str,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        transition_mask=None,
        label_smoothing: float = 0.0,
        score_pos_weight: float | None = None,
        concede_pos_weight: float | None = None,
    ):
        super().__init__()
        self.model = model
        self.task = task
        self.lr = lr
        self.weight_decay = weight_decay
        self.transition_mask = transition_mask
        self.label_smoothing = label_smoothing
        self.criterion = nn.BCEWithLogitsLoss()
        weights = []
        for value in (score_pos_weight, concede_pos_weight):
            weights.append(1.0 if value is None else float(value))
        self.register_buffer("vaep_pos_weight", torch.tensor(weights, dtype=torch.float32))

    def forward(self, x_num, x_cat, state_ids=None):
        return self.model(x_num, x_cat)

    # def _loss(self, batch):
    #     if self.task == "vaep":
    #         x_num, x_cat, y = batch
    #         logits = self(x_num, x_cat)
    #         if self.label_smoothing > 0:
    #             y = y * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
    #         pos_weight = self.vaep_pos_weight[:1] if self.vaep_pos_weight.numel() else None
    #         return F.binary_cross_entropy_with_logits(logits, y.float(), pos_weight=pos_weight)

    #     if self.task == "predict":
    #         x_num, x_cat, state_ids, y = batch
    #         logits = self(x_num, x_cat, state_ids)
    #         return F.cross_entropy(logits, y.long(), label_smoothing=self.label_smoothing)

    #     if self.task == "correct":
    #         x_num, x_cat, state_ids, y = batch
    #         logits = self(x_num, x_cat, state_ids)
    #         return F.cross_entropy(
    #             logits.reshape(-1, logits.size(-1)),
    #             y.long().reshape(-1),
    #             label_smoothing=self.label_smoothing,
    #         )

    #     raise ValueError(f"Unsupported task: {self.task}")

    def training_step(self, batch, batch_idx):
        # loss = self._loss(batch)
        x_num, x_cat, y = batch
        logits = self(x_num, x_cat)
        loss = self.criterion(logits, y)
        self.log(f"{self.task}/train_loss", loss.item(), prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        # loss = self._loss(batch)
        x_num, x_cat, y = batch
        logits = self(x_num, x_cat)
        loss = self.criterion(logits, y)
        self.log(f"{self.task}/val_loss", loss.item(), prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x_num, x_cat, y = batch
        logits = self(x_num, x_cat)
        probs = torch.sigmoid(logits)
        return probs.detach().cpu().numpy(), y.detach().cpu().numpy()
        # if self.task == "vaep":
        #     x_num, x_cat, y = batch
        #     probs = torch.sigmoid(self(x_num, x_cat))
        #     return probs.detach().cpu().numpy(), y.detach().cpu().numpy()

        # x_num, x_cat, state_ids, y = batch
        # logits = self(x_num, x_cat, state_ids)
        # probs = torch.softmax(logits, dim=-1)
        # pred = torch.argmax(probs, dim=-1)
        # return pred.detach().cpu().numpy(), y.detach().cpu().numpy(), probs.detach().cpu().numpy()

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)

class ActionTokenEmbedding(nn.Module):
    def __init__(
        self,
        num_numeric_features: int,
        cat_cardinalities: list[int],
        d_model: int = 192,
        cat_embedding_dims: list[int] | None = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        if cat_embedding_dims is None:
            cat_embedding_dims = [min(64, max(4, int(c ** 0.5))) for c in cat_cardinalities]
        self.embeddings = nn.ModuleList([
            nn.Embedding(cardinality, dim, padding_idx=PAD_ID)
            for cardinality, dim in zip(cat_cardinalities, cat_embedding_dims)
        ])
        cat_dim = int(sum(cat_embedding_dims))
        self.num_proj = nn.Linear(num_numeric_features, d_model) if num_numeric_features else None
        self.cat_proj = nn.Linear(cat_dim, d_model) if cat_dim else None
        in_dim = d_model * int(num_numeric_features > 0) + d_model * int(cat_dim > 0)
        self.out = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        pieces = []
        if self.embeddings:
            cat = torch.cat([emb(x_cat[:, :, i].long()) for i, emb in enumerate(self.embeddings)], dim=-1)
            pieces.append(self.cat_proj(cat))
        if self.num_proj is not None:
            pieces.append(self.num_proj(x_num.float()))
        return self.out(torch.cat(pieces, dim=-1))


class CorrectionSeq2SeqModel(nn.Module):
    def __init__(
        self,
        num_numeric_features: int,
        cat_cardinalities: list[int],
        d_model: int = 192,
        num_layers: int = 3,
        nhead: int = 8,
        dim_feedforward: int = 768,
        dropout: float = 0.1,
        max_src_len: int = 96,
        max_tgt_len: int = 64,
    ):
        super().__init__()
        self.cat_cardinalities = list(cat_cardinalities)
        self.embed = ActionTokenEmbedding(num_numeric_features, cat_cardinalities, d_model=d_model, dropout=dropout)
        self.src_pos = nn.Embedding(max_src_len, d_model)
        self.tgt_pos = nn.Embedding(max_tgt_len, d_model)
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.cat_heads = nn.ModuleList([nn.Linear(d_model, cardinality) for cardinality in cat_cardinalities])
        self.num_head = nn.Linear(d_model, num_numeric_features)

    def forward(
        self,
        src_num: torch.Tensor,
        src_cat: torch.Tensor,
        tgt_num: torch.Tensor,
        tgt_cat: torch.Tensor,
        src_key_padding_mask: torch.Tensor | None = None,
    ):
        b, src_t, _ = src_cat.shape
        tgt_t = tgt_cat.size(1)
        src = self.embed(src_num, src_cat)
        tgt = self.embed(tgt_num, tgt_cat)
        src = src + self.src_pos(torch.arange(src_t, device=src.device)).unsqueeze(0)
        tgt = tgt + self.tgt_pos(torch.arange(tgt_t, device=tgt.device)).unsqueeze(0)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_t, device=tgt.device)
        out = self.transformer(
            src,
            tgt,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_key_padding_mask,
        )
        return {
            "cat_logits": [head(out) for head in self.cat_heads],
            "num": self.num_head(out),
        }


class CorrectionSeq2SeqLightning(pl.LightningModule):
    def __init__(
        self,
        model: CorrectionSeq2SeqModel,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        lambda_cat: float = 0.5,
        lambda_reg: float = 0.5,
        transition_mask=None,
        type_col_idx: int = 3,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.model = model
        self.lr = lr
        self.weight_decay = weight_decay
        self.lambda_cat = lambda_cat
        self.lambda_reg = lambda_reg
        self.transition_mask = transition_mask
        self.type_col_idx = type_col_idx

    def _shift_right(self, target_num, target_cat):
        dec_num = torch.zeros_like(target_num)
        dec_cat = torch.full_like(target_cat, PAD_ID)
        dec_num[:, 1:] = target_num[:, :-1]
        dec_cat[:, 1:] = target_cat[:, :-1]
        return dec_num, dec_cat

    def _step(self, batch):
        src_num, src_cat, target = batch
        tgt_cat = target["target_cat"].long()
        tgt_num = target["target_num"].float()
        tgt_mask = target["target_mask"].bool()
        dec_num, dec_cat = self._shift_right(tgt_num, tgt_cat)
        out = self.model(
            src_num.float(),
            src_cat.long(),
            dec_num,
            dec_cat,
            src_key_padding_mask=target.get("src_key_padding_mask"),
        )

        cat_losses = []
        for i, logits in enumerate(out["cat_logits"]):
            if i == self.type_col_idx and self.transition_mask is not None:
                states = target["decoder_state_id"].long().reshape(-1)
                flat_logits = logits.reshape(-1, logits.size(-1))
                mask_width = self.transition_mask.mask.size(1)
                if flat_logits.size(1) == mask_width:
                    flat_logits = self.transition_mask.apply(flat_logits, states)
                elif flat_logits.size(1) >= mask_width + 3:
                    special = flat_logits[:, :3]
                    action_logits = self.transition_mask.apply(flat_logits[:, 3 : 3 + mask_width], states)
                    rest = flat_logits[:, 3 + mask_width :]
                    flat_logits = torch.cat([special, action_logits, rest], dim=1)
                logits = flat_logits.reshape_as(logits)
            cat_losses.append(
                F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    tgt_cat[:, :, i].reshape(-1),
                    ignore_index=PAD_ID,
                )
            )
        cat_loss = torch.stack(cat_losses).mean()

        reg_mask = tgt_mask.unsqueeze(-1).float()
        reg_loss = F.mse_loss(out["num"] * reg_mask, tgt_num * reg_mask, reduction="sum") / reg_mask.sum().clamp_min(1.0)
        return self.lambda_cat * cat_loss + self.lambda_reg * reg_loss

    def training_step(self, batch, batch_idx):
        loss = self._step(batch)
        self.log("correct/train_loss", loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self._step(batch)
        self.log("correct/val_loss", loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        src_num, src_cat, target = batch
        tgt_cat = target["target_cat"].long()
        tgt_num = target["target_num"].float()
        dec_num, dec_cat = self._shift_right(tgt_num, tgt_cat)
        out = self.model(src_num.float(), src_cat.long(), dec_num, dec_cat, target.get("src_key_padding_mask"))
        
        pred_num = out["num"].detach().cpu().numpy()
        pred_cat = torch.stack([logits.argmax(dim=-1) for logits in out["cat_logits"]], dim=-1)
        return pred_cat.detach().cpu().numpy(), tgt_cat.detach().cpu().numpy(), pred_num, tgt_num.detach().cpu().numpy()

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
