# GPUN-PUR: 白盒完全可解释物理展开神经网络

**通用物理展开网络——油气藏两相渗流实例模型**

基于 PyTorch 实现的端到端可微油藏数值模拟器。将隐式有限体积数值求解过程展开为可微神经网络层，
实现渗透率场 (K) 和孔隙度场 (φ) 的自动反演与历史拟合。每一网络层对应一个物理计算步骤
（传导率 → 压力 CG 求解 → 达西速度 → 饱和度更新），全白盒可解释。

> 📄 **论文**: 白盒完全可解释神经网络算法 (GPUN-PUR), Nature Water 投稿
> 
> ⚠️ **数据声明**: 论文中郝现河4区块 (39口井, 24×24×5网格) 真实生产数据受保密协议约束，
> **未包含在本仓库中**。本项目提供等规格的合成浊积水道油藏数据集用于开源验证。
> 合成数据集可通过 `python data/generate_synthetic.py` 生成。

## 📋 项目结构

```
purnet-real/
├── train.py                         # ★ 一键训练入口
├── requirements.txt                 # Python 依赖
├── setup.py                         # 安装脚本
├── config/
│   └── haohe_config.json           # 模型配置 (24×24×5, CG=50)
├── data/
│   ├── generate_synthetic.py       # ★ 合成浊积水道数据生成器
│   ├── synthetic_channel/          # 生成的公开数据集
│   │   └── dataset.npz             # K, φ, 井产量/压力时序
│   ├── load_excel.py               # 数据加载器 (支持 NPZ & Excel)
│   └── assets/                     # 原始数据 (保密，未提交)
├── purnet_model/
│   ├── network.py                  # ★ PURNetwork (PyTorch nn.Module)
│   ├── utils.py                    # 相渗函数 (Corey+Sor/Swir) + K初始化
│   └── layers/
│       ├── transmissibility.py     # 传导率层 (调和平均 + Darcy常数)
│       ├── pressure_solver.py      # 压力层 (CG 展开 50 次固定迭代)
│       ├── velocity.py             # 速度层 (达西定律 + 重力)
│       ├── saturation.py           # 饱和度层 (显式 FV + IMPES)
│       ├── calculation.py          # 完整物理计算层
│       └── boundary.py             # 边界层 + Peaceman 井模型
├── training/
│   └── trainer.py                  # ★ 训练器 (论文损失函数 + 全参数投影)
└── outputs/                        # 训练输出 (自动创建)
    ├── final_model.pth             # 模型权重
    ├── K_inverted.npy              # 反演渗透率场
    └── training_results.json        # 训练指标
```

## 🔧 运行环境要求

| 要求 | 说明 |
|------|------|
| **操作系统** | Windows / Linux / macOS |
| **Python** | ≥ 3.9 |
| **GPU（推荐）** | NVIDIA GPU + CUDA 11.8+（训练约2-4小时） |
| **CPU（可用）** | 可用但慢（训练约10-20小时） |
| **磁盘空间** | 约 5GB（含 PyTorch 安装） |

## ⚡ 快速开始

### 1. 环境配置

```bash
# 创建虚拟环境
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 安装 PyTorch (CUDA 12.4)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# 安装其他依赖
pip install -r requirements.txt
```

### 2. 生成公开合成数据

```bash
# 生成浊积水道合成油藏数据 (24×24×5, 39口井, 360天)
python data/generate_synthetic.py --plot

# 输出: data/synthetic_channel/dataset.npz
#       data/synthetic_channel/synthetic_overview.png
```

### 3. 训练模型

```bash
# 快速测试 (10 epochs, GPU)
python train.py --epochs 10 --device cuda

# 完整训练 (500 epochs, GPU)
python train.py --epochs 500 --device cuda

# CPU 训练
python train.py --epochs 500 --device cpu
```

## 📊 数据保密声明

本仓库不包含论文中的郝现河4区块真实生产数据。该数据受保密协议约束。
仓库提供等规格 (24×24×5网格, 24采油井+15注水井, 360天生产历史) 的
**合成浊积水道油藏数据集**。

合成数据集保留了论文的地质特征：
- 3条弯曲浊积水道 (宽 165-201m, 厚 ~10m)
- 23个泥质夹层 (厚 0.2-0.5m, K=1-5 mD)
- 水道核部 K=280-350 mD, 边缘 K=120-180 mD
- 基于 Peaceman 井模型生成的产量/压力时序

```bash
# 生成合成数据
python data/generate_synthetic.py --plot
```

### 方法二：使用 pip

```bash
# 1. 创建虚拟环境
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2. 安装 PyTorch（去 pytorch.org 选择适合你的命令）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 3. 安装其他依赖
pip install -r requirements.txt

# 4. 运行训练
python train.py
```

### 方法三：使用 PyCharm

1. 在 PyCharm 中打开 `purnet-real/` 文件夹
2. 设置 Python 解释器（File → Settings → Project → Python Interpreter）
3. 安装依赖：打开 `requirements.txt`，点击"Install requirements"
4. 右键 `train.py` → Run

## 🎮 训练选项

```bash
# 完整训练（1000轮，GPU约2-4小时）
python train.py

# 快速测试（100轮，10分钟）
python train.py --epochs 100

# 超快测试（小网格+少层数）
python train.py --quick-test

# CPU训练
python train.py --cpu

# 自定义网格
python train.py --nx 30 --ny 30 --nz 5

# 自定义学习率
python train.py --lr 5e-4
```

## 📊 输出结果说明

训练完成后，`outputs/` 目录中会生成：

| 文件 | 内容 | 说明 |
|------|------|------|
| `purnet_final.pth` | 模型权重 | 可用 `torch.load()` 加载 |
| `K_inferred.npy` | 反演渗透率场 | 24×24×5×3 网格 |
| `phi_inferred.npy` | 反演孔隙度场 | 24×24×5 网格 |
| `production_fitting.png` | 产液量拟合图 | 23口采油井 × 时序 |
| `pressure_fitting.png` | 压力拟合图 | 油压拟合对比 |
| `training_log.txt` | 训练日志 | 每轮Loss记录 |
| `metrics.json` | 拟合指标 | R², RMSE等 |

## 🎓 核心创新

| 维度 | 传统方法 (IMPES) | GPUN-PUR |
|------|-----------------|----------|
| 求解方式 | Fortran/C 黑盒 | PyTorch nn.Module (白盒) |
| 梯度计算 | 伴随法 (手写推导) | 自动微分 (autograd 穿过 CG) |
| 硬件 | CPU 串行 | GPU 端到端 |
| 历史拟合 | 手工试错 | 一次反向传播 |
| 可解释性 | 黑盒 | 每层 = 一个物理算子 |

## 📚 参考文献

- Aziz K, Settari A. Petroleum reservoir simulation[M]. London: Applied Science Publishers, 1979.
- Peaceman D W. Interpretation of well-block pressures in numerical reservoir simulation[J]. SPE Journal, 1978, 18(3): 183-194.
- 论文: 白盒完全可解释神经网络算法 (GPUN-PUR), Nature Water, 2025