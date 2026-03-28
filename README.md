# LatticeGenome-AM

本项目旨在通过机器学习和相关分析从模拟和提取的晶格特征中预测弹模与抗压强度。

## 项目架构

```text
LatticeGenome-AM/
├── checkpoints/          # 保存的模型文件 (.joblib 等)
├── data/
│   ├── processed/        # 预处理后及生成的临时数据文件
│   └── raw/              # 原始数据
├── logs/                 # 应用运行日志
├── results/              # 评估与结果图表
├── src/                  # 源代码位置
│   ├── logger.py         # 自定义严格日志系统 (只输出 [INFO], [WARNING], [ERROR])
│   ├── data_pipeline.py  # 整合数据生成、预处理及数据集加载
│   ├── train.py          # 包含深度学习模型构建与 Stacking 集成学习的训练逻辑
│   └── visualize.py      # 模型评估与数据分析相关的可视化图表生成
├── .gitignore            # Git 忽略配置
├── requirements.txt      # 运行项目核心组件的 Python 依赖
├── README.md             # 项目简介与使用说明
└── extract_pdf.py        # PDF 特征提取工具
```

## 使用说明

1. 确保使用 Python 3.11，并在项目根目录下激活虚拟环境。
2. 安装依赖：`pip install -r requirements.txt`。
3. 可通过运行 `src/data_pipeline.py` 进行数据准备，然后通过 `src/train.py` 开启模型训练并序列化权重，最后用 `src/visualize.py` 生成可视化报告。所有操作记录均输出到 `logs/app.log`。
