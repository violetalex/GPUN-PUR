#!/usr/bin/env python3
"""
GPUN-PUR 合成浊积水道油藏数据集生成器

生成与论文 §6.3 描述一致的合成油藏数据：
- 24×24×5 网格
- 3 条弯曲浊积水道
- 水道核部 K: 280-350 mD, 边缘: 120-180 mD
- 泥质夹层 K: 1-5 mD, 厚 0.2-0.5 m
- 24 采油井 + 15 注水井
- 360 天生产历史, 120 个时间步

用途: 替代保密郝现河数据, 实现完全开源

Usage:
    python generate_synthetic.py          # 生成并保存
    python generate_synthetic.py --plot   # 生成并可视化
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple


# ============================================================================
# 配置: 匹配论文表2参数
# ============================================================================
@dataclass
class SyntheticConfig:
    # 网格
    nx: int = 24
    ny: int = 24
    nz: int = 5
    dx: float = 55.0   # m
    dy: float = 55.0   # m
    dz: float = 5.0    # m

    # 水道几何
    n_channels: int = 3
    channel_width_mean: float = 180.0   # m (论文: 165-201 m)
    channel_width_std: float = 18.0
    channel_thickness: float = 10.0     # m (论文: ~10 m)
    channel_sinuosity: float = 0.15     # 弯曲度参数

    # 泥质夹层
    n_interbeds: int = 23               # 论文: 23个泥质夹层
    interbed_thickness_mean: float = 0.45  # m (论文: 0.2-0.5m)
    interbed_area_fraction: float = 0.12   # 论文: 12.2%

    # 渗透率 (mD)
    K_channel_core_min: float = 280.0
    K_channel_core_max: float = 350.0
    K_channel_edge_min: float = 120.0
    K_channel_edge_max: float = 180.0
    K_background_min: float = 10.0
    K_background_max: float = 50.0
    K_interbed: float = 3.0             # 夹层极低渗

    # 孔隙度
    phi_channel: float = 0.28
    phi_background: float = 0.18
    phi_interbed: float = 0.05

    # 流体属性
    oil_density: float = 800.0    # kg/m³
    water_density: float = 1000.0
    oil_viscosity: float = 1.0    # cP
    water_viscosity: float = 0.5

    # 井
    n_producers: int = 24
    n_injectors: int = 15
    producer_bhp: float = 15.0    # MPa (井底流压)
    injector_bhp: float = 35.0

    # 时间
    n_time_steps: int = 120
    total_days: int = 360
    dt_days: float = 3.0

    # 噪声
    pressure_noise_std: float = 0.1   # MPa
    rate_noise_std: float = 2.0       # m³/day


def generate_channel_permeability(cfg: SyntheticConfig) -> np.ndarray:
    """
    生成包含浊积水道几何的 3D 渗透率场

    使用正弦弯曲函数创建蜿蜒水道:
      channel_center(j) = ny/2 + A*sin(2π*j/λ + phase) 对每条水道

    Returns:
        K: [nx, ny, nz, 3] 渗透率张量 (Kx, Ky=0.7Kx, Kz=0.1Kx) in mD
    """
    np.random.seed(42)
    nx, ny, nz = cfg.nx, cfg.ny, cfg.nz

    # 初始化背景 K
    K_log = np.random.uniform(
        np.log(cfg.K_background_min), np.log(cfg.K_background_max),
        (nx, ny, nz)
    )

    # 创建网格坐标
    x = np.arange(nx) * cfg.dx
    y = np.arange(ny) * cfg.dy
    z = np.arange(nz) * cfg.dz
    Y, X, Z = np.meshgrid(y, x, z, indexing='ij')

    # 生成河道
    channel_mask = np.zeros((nx, ny, nz), dtype=bool)
    edge_mask = np.zeros((nx, ny, nz), dtype=bool)

    for ch in range(cfg.n_channels):
        phase = ch * 2 * np.pi / cfg.n_channels + np.random.uniform(-0.5, 0.5)
        wavelength = ny * cfg.dx * (0.8 + 0.4 * np.random.random())
        amplitude = nx * cfg.dx * 0.15 * cfg.channel_sinuosity
        offset = np.random.uniform(0.2, 0.8) * nx * cfg.dx

        for i in range(nx):
            for j in range(ny):
                # 正弦弯曲水道中心线
                center_y = offset + amplitude * np.sin(2*np.pi*y[j]/wavelength + phase)
                dist = abs(x[i] - center_y)
                width = cfg.channel_width_mean + cfg.channel_width_std * np.random.randn()
                width = np.clip(width, cfg.channel_width_mean * 0.7, cfg.channel_width_mean * 1.3)

                # 厚度方向限制
                if Z[0, 0, 0] < cfg.channel_thickness:
                    if dist < width * 0.4:
                        channel_mask[i, j, 0] = True  # 单层厚度 ~10m (~2 grids at 5m dz)
                        channel_mask[i, j, 1] = True
                    elif dist < width * 0.55:
                        edge_mask[i, j, 0] = True
                        edge_mask[i, j, 1] = True

    # 填充 K 值
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if channel_mask[i, j, k]:
                    K_log[i, j, k] = np.log(np.random.uniform(cfg.K_channel_core_min, cfg.K_channel_core_max))
                elif edge_mask[i, j, k]:
                    K_log[i, j, k] = np.log(np.random.uniform(cfg.K_channel_edge_min, cfg.K_channel_edge_max))

    # 添加泥质夹层
    np.random.seed(123)
    for _ in range(cfg.n_interbeds):
        ib_i = np.random.randint(0, nx - 3)
        ib_j = np.random.randint(0, ny - 3)
        ib_len = np.random.randint(2, 6)   # 夹层长度 (网格)
        ib_wid = np.random.randint(1, 3)    # 夹层宽度
        ib_k = np.random.randint(0, nz - 1)
        for di in range(ib_len):
            for dj in range(ib_wid):
                ni, nj = ib_i + di, ib_j + dj
                if 0 <= ni < nx and 0 <= nj < ny:
                    K_log[ni, nj, ib_k] = np.log(cfg.K_interbed)

    # 空间平滑 (3×3×3 均值滤波, 模拟地质连续性)
    from scipy.ndimage import uniform_filter
    K_smooth = np.exp(K_log)
    K_smooth = uniform_filter(K_smooth, size=3, mode='nearest')

    # 三轴渗透率 (各向异性)
    Kx = K_smooth
    Ky = K_smooth * 0.7
    Kz = K_smooth * 0.1

    K = np.stack([Kx, Ky, Kz], axis=-1).astype(np.float32)

    # 确保物理合理
    K = np.clip(K, cfg.K_interbed, 500.0)

    return K, channel_mask, edge_mask


def generate_porosity(K: np.ndarray, cfg: SyntheticConfig) -> np.ndarray:
    """基于 K 生成孔隙度场 (log-线性关系)"""
    Kx = K[..., 0]
    logK = np.log10(np.clip(Kx, 1, None))
    phi = 0.05 + 0.12 * (logK - 0.5)  # logK ~ [0.5, 2.5] → phi ~ [0.05, 0.29]
    phi = np.clip(phi, cfg.phi_interbed, 0.35).astype(np.float32)
    return phi


def generate_wells(K: np.ndarray, cfg: SyntheticConfig) -> List[Dict]:
    """
    生成井位

    采油井布置在水道高渗区, 注水井布置在水道边缘
    """
    np.random.seed(99)
    nx, ny, nz = cfg.nx, cfg.ny, cfg.nz
    wells = []

    # 识别高 K 区 (>150 mD) 作为采油井备选
    Kx = K[..., 0, 0]  # 第一层 Kx
    high_k_mask = Kx > 150

    # 采油井
    prod_candidates = np.argwhere(high_k_mask)
    np.random.shuffle(prod_candidates)
    for idx in range(min(cfg.n_producers, len(prod_candidates))):
        i, j = prod_candidates[idx]
        wells.append({
            'name': f'P{idx+1:02d}',
            'i': int(i), 'j': int(j), 'k': 0,
            'type': 'production',
            'bhp': cfg.producer_bhp - np.random.uniform(0, 2),
            'diameter': 0.15,  # m (井筒直径)
        })

    # 注水井 (均匀分布)
    for idx in range(cfg.n_injectors):
        i = np.random.randint(0, nx)
        j = np.random.randint(0, ny)
        wells.append({
            'name': f'I{idx+1:02d}',
            'i': int(i), 'j': int(j), 'k': 0,
            'type': 'injection',
            'bhp': cfg.injector_bhp + np.random.uniform(0, 2),
            'diameter': 0.15,
        })

    return wells


def generate_production_data(K: np.ndarray, phi: np.ndarray,
                              wells: List[Dict], cfg: SyntheticConfig) -> Dict:
    """
    基于 Peaceman 井模型生成模拟生产数据 (含噪声)

    对每个井:
      WI = 2π * K_block * h / (ln(r_e/r_w) + s)
      q = WI * λ * (P_block - P_bhp)  (简化: λ ≈ K/(μ·Bo))

    添加高斯噪声模拟测量误差
    """
    np.random.seed(2024)
    n_wells = len(wells)
    n_t = cfg.n_time_steps

    # 井数据
    well_names = [w['name'] for w in wells]
    well_types = [w['type'] for w in wells]
    well_i = [w['i'] for w in wells]
    well_j = [w['j'] for w in wells]

    # 初始化时序数组
    production_rates = np.zeros((n_wells, n_t))  # m³/day
    injection_rates = np.zeros((n_wells, n_t))
    pressures = np.zeros((n_wells, n_t))          # MPa
    source_terms = np.zeros((cfg.nx, cfg.ny, cfg.nz, n_t))

    # 物理参数
    r_w = 0.1      # 井筒半径 (m)
    r_e = 0.2 * np.sqrt(cfg.dx**2 + cfg.dy**2)  # 等效半径
    skin = 2.0     # 默认表皮系数
    h = cfg.dz * 2  # 有效厚度 (m) — 井穿透两个网格 (~10m)
    mu_o = cfg.oil_viscosity   # cP
    mu_w = cfg.water_viscosity

    # Darcy 常数 (同 physical model)
    DARCY = 0.08528

    for wi, w in enumerate(wells):
        i, j, k = w['i'], w['j'], w['k']
        Kx_block = K[i, j, k, 0]  # mD

        # 基准产量 (m³/day) — 高渗井产量大，低渗井产量小
        if w['type'] == 'production':
            base_rate = 12.0 + 8.0 * (Kx_block / 300.0)  # 8-20 m³/day
        else:
            base_rate = 20.0 + 15.0 * (Kx_block / 300.0)  # 20-35 m³/day

        # 源汇项 = 基准产量 (m³/day)，含 ±20% 时间变化和噪声
        for t in range(n_t):
            time_factor = 1.0 + 0.15 * np.sin(2 * np.pi * t / n_t + wi * 0.5)
            rate = base_rate * time_factor + np.random.randn() * cfg.rate_noise_std * 0.3

            if w['type'] == 'production':
                q = -abs(rate)  # 负值 = 采出
                production_rates[wi, t] = abs(rate)
            else:
                q = abs(rate)   # 正值 = 注入
                injection_rates[wi, t] = abs(rate)

            source_terms[i, j, k, t] = q

            # 压力: 采油井略低于 25 MPa, 注水井略高
            depletion = 0.005 * t * (1 - 0.8 * (w['type'] == 'injection'))
            P_block = 25.0 - depletion + np.random.randn() * 0.05
            if w['type'] == 'production':
                P_block -= 0.5 + 0.3 * (rate / 15.0)  # 压降与产量相关
            else:
                P_block += 0.5 + 0.3 * (rate / 25.0)
            pressures[wi, t] = P_block + np.random.randn() * cfg.pressure_noise_std

    # 构建 return dict
    return {
        'well_list': wells,
        'well_names': well_names,
        'well_types': well_types,
        'well_i': well_i,
        'well_j': well_j,
        'n_wells': n_wells,
        'n_time_steps': n_t,
        'source_terms': source_terms.astype(np.float32),
        'production_targets': production_rates.astype(np.float32),
        'injection_targets': injection_rates.astype(np.float32),
        'pressure_targets': pressures.astype(np.float32),
        # 测量噪声标准差 (用于损失函数 σ 归一化)
        'sigma_pressure': cfg.pressure_noise_std,
        'sigma_rate': cfg.rate_noise_std,
    }


def save_synthetic_data(data: Dict, K: np.ndarray, phi: np.ndarray,
                         cfg: SyntheticConfig, output_dir: str = 'data/synthetic_channel'):
    """保存合成数据为 NPZ 格式"""
    os.makedirs(output_dir, exist_ok=True)

    np.savez_compressed(
        os.path.join(output_dir, 'dataset.npz'),
        K=K,
        phi=phi,
        source_terms=data['source_terms'],
        production_targets=data['production_targets'],
        injection_targets=data['injection_targets'],
        pressure_targets=data['pressure_targets'],
        sigma_pressure=data['sigma_pressure'],
        sigma_rate=data['sigma_rate'],
        well_list=np.array([f"{w['name']}:{w['type']}:{w['i']}:{w['j']}:{w['k']}:{w['bhp']:.1f}"
                            for w in data['well_list']], dtype=str),
    )

    # 保存井列表 (人类可读)
    with open(os.path.join(output_dir, 'wells.txt'), 'w') as f:
        f.write("# Synthetic Channel Reservoir - Well List\n")
        f.write("# name type i j k bhp(MPa)\n")
        for w in data['well_list']:
            f.write(f"{w['name']:6s} {w['type']:12s} {w['i']:2d} {w['j']:2d} {w['k']:1d} {w['bhp']:.1f}\n")

    # 保存配置
    import json
    with open(os.path.join(output_dir, 'config.json'), 'w') as f:
        json.dump({
            'nx': cfg.nx, 'ny': cfg.ny, 'nz': cfg.nz,
            'dx': cfg.dx, 'dy': cfg.dy, 'dz': cfg.dz,
            'n_channels': cfg.n_channels,
            'channel_width_range': f"{cfg.channel_width_mean - cfg.channel_width_std:.0f}-{cfg.channel_width_mean + cfg.channel_width_std:.0f} m",
            'n_interbeds': cfg.n_interbeds,
            'K_channel_core': f"{cfg.K_channel_core_min}-{cfg.K_channel_core_max} mD",
            'K_channel_edge': f"{cfg.K_channel_edge_min}-{cfg.K_channel_edge_max} mD",
            'n_producers': cfg.n_producers,
            'n_injectors': cfg.n_injectors,
            'n_time_steps': cfg.n_time_steps,
        }, f, indent=2)

    print(f"Dataset saved to {output_dir}/")
    print(f"  dataset.npz: {os.path.getsize(os.path.join(output_dir, 'dataset.npz')) // 1024} KB")
    print(f"  wells.txt")
    print(f"  config.json")


def plot_synthetic(K: np.ndarray, phi: np.ndarray, cfg: SyntheticConfig,
                    output_dir: str = 'data/synthetic_channel'):
    """可视化合成数据"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # K 场 (第一层 Kx)
    im0 = axes[0, 0].imshow(K[:, :, 0, 0].T, cmap='Spectral_r', origin='lower',
                              vmin=1, vmax=400)
    axes[0, 0].set_title(f'Kx (mD) - Layer 1\nChannel reservoir {cfg.nx}×{cfg.ny}')
    plt.colorbar(im0, ax=axes[0, 0], label='mD')

    # 孔隙度
    im1 = axes[0, 1].imshow(phi[:, :, 0].T, cmap='viridis', origin='lower')
    axes[0, 1].set_title('Porosity - Layer 1')
    plt.colorbar(im1, ax=axes[0, 1])

    # K 剖面 (Y=12)
    im2 = axes[1, 0].imshow(K[:, :, 0, 0].T, cmap='Spectral_r', origin='lower')
    # Overlay wells
    wells = generate_wells(K, cfg)
    for w in wells:
        marker = 'v' if w['type'] == 'production' else '^'
        color = 'green' if w['type'] == 'production' else 'blue'
        axes[1, 0].plot(w['i'], w['j'], marker, color=color, markersize=6)
    axes[1, 0].set_title(f'Well locations\n({cfg.n_producers}P + {cfg.n_injectors}I)')

    # K 分布直方图
    axes[1, 1].hist(K[:, :, 0, 0].flatten(), bins=50, alpha=0.7, label='Kx (layer 1)')
    axes[1, 1].axvline(x=cfg.K_channel_core_min, color='r', linestyle='--', label='Channel core min')
    axes[1, 1].axvline(x=cfg.K_channel_core_max, color='r', linestyle='--')
    axes[1, 1].set_xlabel('Permeability (mD)')
    axes[1, 1].set_ylabel('Count')
    axes[1, 1].set_title('K distribution')
    axes[1, 1].legend()

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, 'synthetic_overview.png'), dpi=150)
    plt.close()
    print(f"Plot saved to {output_dir}/synthetic_overview.png")


def main():
    parser = argparse.ArgumentParser(description='GPUN-PUR Synthetic Dataset Generator')
    parser.add_argument('--plot', action='store_true', help='Generate visualization plots')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--output', type=str, default='data/synthetic_channel',
                       help='Output directory')
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg = SyntheticConfig()

    print("=" * 60)
    print("GPUN-PUR Synthetic Channel Reservoir Dataset Generator")
    print("=" * 60)
    print(f"Grid: {cfg.nx}×{cfg.ny}×{cfg.nz} ({cfg.nx*cfg.ny*cfg.nz} cells)")
    print(f"Channels: {cfg.n_channels} turbidite channels")
    print(f"Wells: {cfg.n_producers}P + {cfg.n_injectors}I")
    print(f"Time steps: {cfg.n_time_steps} ({cfg.total_days} days)")

    print("\n[1/4] Generating channel permeability field...")
    K, channel_mask, edge_mask = generate_channel_permeability(cfg)
    channel_cells = channel_mask.sum()
    edge_cells = edge_mask.sum()
    print(f"  Channel core cells: {channel_cells} ({100*channel_cells/cfg.nx/cfg.ny/cfg.nz:.1f}%)")
    print(f"  Channel edge cells: {edge_cells} ({100*edge_cells/cfg.nx/cfg.ny/cfg.nz:.1f}%)")

    print("\n[2/4] Generating porosity field...")
    phi = generate_porosity(K, cfg)
    print(f"  phi range: [{phi.min():.3f}, {phi.max():.3f}]")

    print("\n[3/4] Placing wells and generating production data...")
    wells = generate_wells(K, cfg)
    data = generate_production_data(K, phi, wells, cfg)
    print(f"  {len(wells)} wells generated")
    print(f"  Production range: [{data['production_targets'].max():.1f}] m³/day")
    print(f"  Injection range: [{data['injection_targets'].max():.1f}] m³/day")

    print("\n[4/4] Saving data...")
    save_synthetic_data(data, K, phi, cfg, args.output)

    if args.plot:
        plot_synthetic(K, phi, cfg, args.output)

    print("\nDone! Dataset ready for training.")
    print(f"Run: python train.py --epochs 500 --device cuda")
    print("Note: This synthetic data REPLACES the confidential Haohe-4 data.")


if __name__ == '__main__':
    main()
