# 数据保密声明

## 郝现河4区块数据

本仓库的论文（白盒完全可解释神经网络算法, Nature Water 投稿）中使用的
**郝现河4区块真实生产数据**受保密协议约束，**未包含在本开源仓库中**。

论文中数据规格:
- 网格: 24 × 24 × 5 = 2,880 个网格单元
- 井数: 24 口采油井 + 15 口注水井 = 39 口井 (论文中同时提及 49 口井)
- 时间跨度: 360 天 (120 个时间步)
- 地质特征: 深水浊积扇-浊积水道沉积体系

## 替代数据

本仓库提供等规格的 **合成浊积水道油藏数据集** 用于开源验证:

```bash
python data/generate_synthetic.py --plot
```

生成的数据集:
- data/synthetic_channel/dataset.npz: K, φ, 井产量/压力时序
- data/synthetic_channel/wells.txt: 井列表
- data/synthetic_channel/config.json: 数据集配置
- data/synthetic_channel/synthetic_overview.png: 可视化

合成数据保留了与论文相同的网格规模、地质特征和物理参数。
