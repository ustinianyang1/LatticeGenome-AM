import os
import math
import time
import joblib
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score

from src.logger import logger

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 50):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # [1, max_len, d_model]
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [batch_size, seq_len, d_model]
        """
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return x

class LatticeTransformer(nn.Module):
    def __init__(self, 
                 input_dim: int = 1,
                 d_model: int = 64,
                 nhead: int = 4,
                 num_layers: int = 3,
                 dim_feedforward: int = 256,
                 dropout: float = 0.1,
                 output_dim: int = 2):
        super().__init__()
        
        # 线性映射将单维特征升维
        self.input_projection = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model=d_model, max_len=20)
        
        # Transformer 编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 回归预测头
        self.regressor = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, output_dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, SeqLen, InputDim] -> [B, 7, 1]
        """
        # [B, SeqLen, d_model]
        x = self.input_projection(x)
        x = self.pos_encoder(x)
        
        # [B, SeqLen, d_model]
        x = self.transformer_encoder(x)
        
        # 聚合时序特征 (使用平均池化)
        # [B, d_model]
        x_pooled = x.mean(dim=1)
        
        # [B, OutputDim]
        output = self.regressor(x_pooled)
        return output

def get_data():
    train_data = torch.load("data/processed/train.pt", weights_only=True)
    val_data = torch.load("data/processed/val.pt", weights_only=True)
    
    # 提取特征并去掉用于 Transformer 的通道维度，恢复至 [N, features_num]
    X_train = train_data["X"].squeeze(-1).numpy()
    Y_train = train_data["Y"].numpy()
    
    X_val = val_data["X"].squeeze(-1).numpy()
    Y_val = val_data["Y"].numpy()
    
    return X_train, Y_train, X_val, Y_val

def build_model():
    """
    根据论文《Lattice Genome Framework》中提到的集成学习框架进行架构复现。
    “Random Forest and Linear Regression were used as base learners ... 
    Ridge Regression served as the meta-learner to regularize and fuse the base-learner outputs”
    """
    base_learners = [
        ('rf', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),
        ('lr', LinearRegression())
    ]
    meta_learner = Ridge(alpha=1.0)
    
    model = StackingRegressor(
        estimators=base_learners,
        final_estimator=meta_learner,
        cv=5
    )
    return model

def train(model_type="stacking"):
    os.makedirs("checkpoints", exist_ok=True)
    X_train, Y_train, X_val, Y_val = get_data()
    
    if model_type == "stacking":
        # 论文中分别对弹模 (Elastic Modulus) 和抗压强度 (Compressive Strength) 构造两个监督学习模型
        target_names = ["elastic_modulus", "compressive_strength"]
        
        for i, target_name in enumerate(target_names):
            logger.info(f"Training Stacking Ensemble model for {target_name}...")
            
            y_train_target = Y_train[:, i]
            y_val_target = Y_val[:, i]
            
            model = build_model()
            
            start_time = time.time()
            model.fit(X_train, y_train_target)
            end_time = time.time()
            
            # 预测与评估
            train_preds = model.predict(X_train)
            val_preds = model.predict(X_val)
            
            train_r2 = r2_score(y_train_target, train_preds)
            val_r2 = r2_score(y_val_target, val_preds)
            train_mse = mean_squared_error(y_train_target, train_preds)
            val_mse = mean_squared_error(y_val_target, val_preds)
            
            logger.info(f"=== {target_name} Results ===")
            logger.info(f"  Train R2 : {train_r2:.4f} | Train MSE : {train_mse:.4f}")
            logger.info(f"  Val R2   : {val_r2:.4f} | Val MSE   : {val_mse:.4f}")
            logger.info(f"  Training took {end_time - start_time:.2f} seconds.")
            
            # 保存模型
            model_path = os.path.join("checkpoints", f"stacking_model_{target_name}.joblib")
            joblib.dump(model, model_path)
            logger.info(f"Saved optimized model to {model_path}\n")
            
    elif model_type == "transformer":
        logger.info("Initializing Transformer architecture training stub...")
        
        # Test Stub 示例，未来可以在这里实现完整的 Epoch-based DL Training loop
        dummy_input = torch.randn(8, 7, 1)
        net = LatticeTransformer()
        out = net(dummy_input)
        
        logger.info(f"Transformer model initialized. Stub output shape test: {out.shape}")
        logger.info("Deep learning training loop (optimizer, loss function, epochs) will go here.")

if __name__ == "__main__":
    train(model_type="stacking")