import os
import json
import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset, DataLoader
from src.logger import logger

def generate_lattice_data(num_samples=20000):
    np.random.seed(42)
    
    # 拓扑类型 (6, 8, 10, 12 nodes)
    nodes = np.random.choice([6, 8, 10, 12], size=num_samples)
    
    # 几何特征
    relative_density = np.random.uniform(0.1, 0.9, size=num_samples)
    strut_count = nodes * np.random.randint(2, 5, size=num_samples)
    avg_strut_length = np.random.uniform(1.0, 5.0, size=num_samples)
    avg_strut_radius = relative_density * avg_strut_length * np.random.uniform(0.1, 0.3, size=num_samples)
    angle_mean = np.random.uniform(30, 90, size=num_samples)
    angle_std = np.random.uniform(5, 20, size=num_samples)
    
    # 构建 DataFrame
    df = pl.DataFrame({
        "lattice_id": np.arange(num_samples),
        "node_count": nodes,
        "relative_density": relative_density,
        "strut_count": strut_count,
        "avg_strut_length": avg_strut_length,
        "avg_strut_radius": avg_strut_radius,
        "angle_mean": angle_mean,
        "angle_std": angle_std
    })
    
    # 力学性能 (非线性组合+噪声)
    # 弹性模量 = f(相对密度, 节点数, 杆件参数...)
    elastic_modulus = (
        10000 * (relative_density ** 2) 
        + 500 * nodes 
        - 200 * avg_strut_length
        + 1000 * avg_strut_radius
        + np.random.normal(0, 500, size=num_samples)
    )
    
    # 压缩强度 = g(相对密度, 节点数...)
    compressive_strength = (
        500 * (relative_density ** 1.5) 
        + 10 * nodes 
        + 5 * angle_mean
        + np.random.normal(0, 20, size=num_samples)
    )
    
    df = df.with_columns([
        pl.Series("elastic_modulus", elastic_modulus).clip(lower_bound=100),
        pl.Series("compressive_strength", compressive_strength).clip(lower_bound=10)
    ])
    
    output_dir = "data/raw"
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "lattice_genome.csv")
    df.write_csv(out_path)
    logger.info(f"Generated {num_samples} mock data samples -> {out_path}")

def process_data():
    raw_path = "data/raw/lattice_genome.csv"
    if not os.path.exists(raw_path):
        logger.error(f"Data file {raw_path} not found. Running generation first.")
        generate_lattice_data()
        
    df = pl.read_csv(raw_path)
    
    # 提取特征和目标
    feature_cols = [
        "node_count", "relative_density", "strut_count", 
        "avg_strut_length", "avg_strut_radius", "angle_mean", "angle_std"
    ]
    target_cols = ["elastic_modulus", "compressive_strength"]
    
    # 计算统计量用于归一化
    stats = {}
    for col in feature_cols + target_cols:
        mean_val = df[col].mean()
        std_val = df[col].std()
        stats[col] = {"mean": mean_val, "std": std_val}
        # 归一化
        df = df.with_columns(
            ((pl.col(col) - mean_val) / (std_val + 1e-8)).alias(col)
        )
        
    # 转换为 PyTorch 张量
    # 对于基于 Transformer 的架构，我们将特征处理为时序(序列)形式，假设序列长度为特征数 (简单映射)
    # 输入形状: [num_samples, seq_len(7), 1]  目标形状: [num_samples, 2]
    
    X = df.select(feature_cols).to_numpy()
    Y = df.select(target_cols).to_numpy()
    
    # Sequence mapping
    X_tensor = torch.tensor(X, dtype=torch.float32).unsqueeze(-1)  # [N, 7, 1]
    Y_tensor = torch.tensor(Y, dtype=torch.float32)                # [N, 2]
    
    # 划分训练/验证集 (80/20)
    num_samples = len(df)
    train_size = int(0.8 * num_samples)
    
    # 随机打乱
    indices = torch.randperm(num_samples)
    X_tensor = X_tensor[indices]
    Y_tensor = Y_tensor[indices]
    
    train_x, val_x = X_tensor[:train_size], X_tensor[train_size:]
    train_y, val_y = Y_tensor[:train_size], Y_tensor[train_size:]
    
    os.makedirs("data/processed", exist_ok=True)
    torch.save({"X": train_x, "Y": train_y}, "data/processed/train.pt")
    torch.save({"X": val_x, "Y": val_y}, "data/processed/val.pt")
    
    with open("data/processed/stats.json", "w") as f:
        json.dump(stats, f, indent=4)
        
    logger.info("Data processed and saved to data/processed/")

class LatticeDataset(Dataset):
    def __init__(self, data_path: str):
        data = torch.load(data_path, weights_only=True)
        self.X = data["X"]
        self.Y = data["Y"]
        
    def __len__(self):
        return len(self.X)
        
    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]

def get_dataloaders(batch_size=64):
    train_dataset = LatticeDataset("data/processed/train.pt")
    val_dataset = LatticeDataset("data/processed/val.pt")
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, pin_memory=False)
    
    return train_loader, val_loader

if __name__ == "__main__":
    generate_lattice_data()
    process_data()