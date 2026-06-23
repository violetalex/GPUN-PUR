#!/usr/bin/env python3
"""
PUR-Net 真实历史拟合训练脚本

基于郝现河4区块32口真实井的生产数据，
使用PUR-Net (Physics-Unrolled Reservoir Network)
反演非均质渗透率场(K)和孔隙度场(φ)，
使模拟结果与真实产液量、注水量拟合。

快速测试（20轮）：
    python train.py --epochs 20

完整训练（~500轮）：
    python train.py --epochs 500 --device cuda
"""

import os
import sys

# 将项目根目录加入路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from training.trainer import HaoheTrainer


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='PUR-Net 郝现河4区块真实历史拟合')
    parser.add_argument('--epochs', type=int, default=500,
                        help='训练轮数 (默认: 500)')
    parser.add_argument('--config', type=str, default='config/haohe_config.json',
                        help='配置文件路径')
    parser.add_argument('--data-dir', type=str, default='data/synthetic_channel',
                        help='数据目录 (默认: 合成浊积水道数据集)')
    parser.add_argument('--device', type=str, default='cuda',
                        help='计算设备 (cuda/cpu, 默认: cuda)')
    parser.add_argument('--quick-test', action='store_true',
                        help='快速测试模式（小网格+少层数）')
    parser.add_argument('--nx', type=int, default=None,
                        help='自定义网格X (覆盖配置)')
    parser.add_argument('--ny', type=int, default=None,
                        help='自定义网格Y (覆盖配置)')
    parser.add_argument('--nz', type=int, default=None,
                        help='自定义网格Z (覆盖配置)')
    parser.add_argument('--lr', type=float, default=None,
                        help='自定义学习率 (覆盖配置)')
    args = parser.parse_args()

    # ---- GPU 检测与报告 ----
    print(f"\n{'='*60}")
    print(f"PUR-Net 郝现河4区块 真实历史拟合")
    print(f"{'='*60}")
    print(f"PyTorch 版本: {torch.__version__}")

    device = args.device
    if device == 'cuda':
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory // 1024**2
            cuda_ver = torch.version.cuda
            print(f"✓ GPU 检测成功:")
            print(f"  设备名称: {gpu_name}")
            print(f"  显存容量: {vram} MB")
            print(f"  CUDA 版本: {cuda_ver}")
            print(f"  推荐训练轮数: 500 (预计 {int(vram/3.5)}-{int(vram/2.5)} 分钟)")
        else:
            print(f"⚠ CUDA 不可用! 回退到 CPU 模式")
            print(f"  CPU 训练约需 10-20 小时 (对比 GPU 约 2-4 小时)")
            device = 'cpu'
    else:
        print(f"使用 CPU 模式 (指定 --device cuda 启用 GPU)")
    print(f"{'='*60}\n")

    # ---- 快速测试模式 ----
    if args.quick_test:
        print("⚡ 快速测试模式：小网格 + 少层数")
        # 覆盖配置
        args.nx = args.nx or 12
        args.ny = args.ny or 12
        args.nz = args.nz or 3
        args.epochs = 20

    # 创建训练器
    trainer = HaoheTrainer(args.config, args.data_dir, device)

    # 命令行覆盖配置
    if args.nx is not None:
        trainer.nx = args.nx
    if args.ny is not None:
        trainer.ny = args.ny
    if args.nz is not None:
        trainer.nz = args.nz
    if args.lr is not None:
        trainer.lr = args.lr

    # 覆盖训练轮数
    trainer.max_epochs = args.epochs

    # 加载数据
    trainer.load_data()

    # 构建模型
    trainer.build_model()

    # 开始训练
    model = trainer.train()

    print("\n✅ 训练完成！")
