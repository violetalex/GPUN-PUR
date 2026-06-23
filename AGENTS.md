## 项目概述
- **名称**: PURNet - 郝现河4区块油藏物理展开神经网络
- **功能**: 将有限差分数值模拟器展开为可学习的神经网络，反演渗透率(K)和孔隙度(φ)场

### 文件结构
```
purnet-real/
├── generate_data.py          # 一键生成所有真实数据
├── train.py                  # 训练入口
├── config/
│   └── haohe_config.json     # 训练配置
├── data/
│   ├── assets/               # 数据文件（运行generate_data.py生成）
│   └── load_excel.py         # 数据加载器
├── purnet_model/
│   ├── network.py            # PURNetwork 主网络
│   ├── layers/
│   │   ├── calculation.py    # ReservoirCalculationLayer
│   │   ├── transmissibility.py  # 传导率计算
│   │   ├── pressure_solver.py   # 多相压力求解器
│   │   ├── velocity.py          # 达西速度计算
│   │   └── saturation.py        # 饱和度更新
│   └── utils.py              # 物理算子工具
└── training/
    └── trainer.py            # HaoheTrainer 训练器
```

### 修复的Bug清单
| 问题 | 文件 | 修复 |
|------|------|------|
| 注水井Excel数据为空 | `data/load_excel.py` | 统一日期为2024-01-01起始 |
| 3D张量F.pad不支持 | `saturation.py`, `utils.py`, `velocity.py` | 为3D输入添加unsqueeze/squeeze |
| 上风格式方向索引错误 | `saturation.py` | 重写 `_compute_upwind_flux` |
| K是4D但transmissibility期望3D | `transmissibility.py` | 修复FullTransmissibilityCalculator |
| geology loss nan | `trainer.py` | 移除多余的torch.exp |
| 矩阵组装float/tensor混合 | `pressure_solver.py` | 统一为tensor |
| 压力求解器标量转换 | `pressure_solver.py` | 用.detach()替代.item() |
| compute_gradient形状 | `utils.py` | 确保3D输入/输出 |
| 画图函数维度错误 | `trainer.py` | 正确处理4D K场切片 |