"""
PUR-Net: 工具函数模块
包含相对渗透率函数、毛细管压力函数等物理相关函数
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Optional


# ============================================================================
# 相对渗透率函数
# ============================================================================

def kr_o_corey(S_o: torch.Tensor, kr_o_end: float = 0.8, no: int = 2,
               Sor: float = 0.2, Swir: float = 0.2) -> torch.Tensor:
    """
    油相相对渗透率 - Corey模型 (含残余油饱和度 Sor)

    kr_o = kr_o_end * ((S_o - Sor) / (1 - Swir - Sor))^no

    Args:
        S_o: 油饱和度 [Nx, Ny, Nz]
        kr_o_end: 端点油相渗透率
        no: Corey指数
        Sor: 残余油饱和度 (论文可训练参数)
        Swir: 束缚水饱和度 (论文可训练参数)

    Returns:
        kr_o: 油相相对渗透率
    """
    denom = 1.0 - Swir - Sor
    if isinstance(denom, torch.Tensor):
        denom = torch.clamp(denom, min=0.01)
    else:
        denom = max(denom, 0.01)
    S_o_norm = torch.clamp((S_o - Sor) / denom, 0.0, 1.0)
    kr_o = kr_o_end * (S_o_norm ** no)
    return kr_o


def kr_w_corey(S_w: torch.Tensor, kr_w_end: float = 0.3, Swir: float = 0.2, nw: int = 2,
               Sor: float = 0.2) -> torch.Tensor:
    """
    水相相对渗透率 - Corey模型 (含残余油饱和度 Sor)

    kr_w = kr_w_end * ((S_w - Swir) / (1 - Swir - Sor))^nw

    Args:
        S_w: 水饱和度 [Nx, Ny, Nz]
        kr_w_end: 端点水相渗透率
        Swir: 束缚水饱和度 (论文可训练参数)
        nw: Corey指数
        Sor: 残余油饱和度 (论文可训练参数)

    Returns:
        kr_w: 水相相对渗透率
    """
    denom = 1.0 - Swir - Sor
    if isinstance(denom, torch.Tensor):
        denom = torch.clamp(denom, min=0.01)
    else:
        denom = max(denom, 0.01)
    S_w_norm = torch.clamp((S_w - Swir) / denom, 0.0, 1.0)
    kr_w = kr_w_end * (S_w_norm ** nw)
    return kr_w


def kr_g_corey(S_g: torch.Tensor, kr_g_end: float = 0.6, Sgc: float = 0.05, ng: int = 2) -> torch.Tensor:
    """
    气相相对渗透率 - Corey模型
    
    Args:
        S_g: 气饱和度 [Nx, Ny, Nz]
        kr_g_end: 端点气相渗透率
        Sgc: 临界气饱和度
        ng: Corey指数
    
    Returns:
        kr_g: 气相相对渗透率
    """
    # 归一化饱和度
    S_g_norm = torch.clamp((S_g - Sgc) / (1.0 - Sgc), 0.0, 1.0)
    
    # Corey模型
    kr_g = kr_g_end * (S_g_norm ** ng)
    
    return kr_g


# ============================================================================
# 毛细管压力函数
# ============================================================================

def Pc_o_w(S_w: torch.Tensor, Pc_max: float = 0.5, lambda_pc: float = 2.0, Swir: float = 0.2) -> torch.Tensor:
    """
    油-水毛细管压力 - Brooks-Corey模型
    
    Args:
        S_w: 水饱和度
        Pc_max: 最大毛细管压力
        lambda_pc: 孔径分布指数
        Swir: 束缚水饱和度
    
    Returns:
        Pc_o_w: 油-水毛细管压力
    """
    # 有效饱和度
    Se_w = torch.clamp((S_w - Swir) / (1.0 - Swir), 0.0, 1.0)
    
    # Brooks-Corey模型
    Pc_o_w = Pc_max * (Se_w ** (-1/lambda_pc))
    
    # 限制最大值
    Pc_o_w = torch.clamp(Pc_o_w, 0.0, Pc_max * 10)
    
    return Pc_o_w


def Pc_g_o(S_g: torch.Tensor, Pc_g_max: float = 1.0, lambda_g: float = 2.0, Sgc: float = 0.05) -> torch.Tensor:
    """
    气-油毛细管压力 - Brooks-Corey模型
    
    Args:
        S_g: 气饱和度
        Pc_g_max: 最大气-油毛细管压力
        lambda_g: 孔径分布指数
        Sgc: 临界气饱和度
    
    Returns:
        Pc_g_o: 气-油毛细管压力
    """
    # 有效饱和度
    Se_g = torch.clamp((S_g - Sgc) / (1.0 - Sgc), 0.0, 1.0)
    
    # Brooks-Corey模型
    Pc_g_o = Pc_g_max * (Se_g ** (-1/lambda_g))
    
    # 限制最大值
    Pc_g_o = torch.clamp(Pc_g_o, 0.0, Pc_g_max * 10)
    
    return Pc_g_o


# ============================================================================
# PVT函数
# ============================================================================

def Bo_oil(P: torch.Tensor, Bob: float = 1.2, Co: float = 1e-4, Pb: float = 20.0) -> torch.Tensor:
    """
    油相体积系数
    
    Args:
        P: 压力 [MPa]
        Bob: 泡点压力下的体积系数
        Co: 压缩系数 [1/MPa]
        Pb: 泡点压力 [MPa]
    
    Returns:
        Bo: 油相体积系数
    """
    # 未饱和情况
    Bo = Bob * torch.exp(Co * (P - Pb))
    
    # 限制范围
    Bo = torch.clamp(Bo, 0.8, 2.0)
    
    return Bo


def Rso_oil(P: torch.Tensor, Rsb: float = 100.0, Pb: float = 20.0, Cg: float = 0.001) -> torch.Tensor:
    """
    溶解气油比
    
    Args:
        P: 压力 [MPa]
        Rsb: 泡点压力下的溶解气油比
        Pb: 泡点压力 [MPa]
        Cg: 气体溶解系数
    
    Returns:
        Rso: 溶解气油比
    """
    # 未饱和情况
    Rso = Rsb * (1.0 + Cg * (P - Pb))
    
    # 饱和情况
    Rso = torch.where(P < Pb, Rsb * (P / Pb) ** 1.5, Rso)
    
    # 限制范围
    Rso = torch.clamp(Rso, 0.0, 1000.0)
    
    return Rso


def mu_oil(P: torch.Tensor, mu_o_b: float = 1.0, P_b: float = 20.0, C_mu: float = 0.01) -> torch.Tensor:
    """
    油相粘度
    
    Args:
        P: 压力 [MPa]
        mu_o_b: 泡点压力下的粘度 [cP]
        P_b: 泡点压力 [MPa]
        C_mu: 粘度压力系数
    
    Returns:
        mu_o: 油相粘度 [cP]
    """
    # 粘度随压力变化
    mu_o = mu_o_b * torch.exp(C_mu * (P - P_b))
    
    # 限制范围
    mu_o = torch.clamp(mu_o, 0.1, 100.0)
    
    return mu_o


def mu_water(P: torch.Tensor, mu_w_b: float = 0.5, P_b: float = 20.0, C_mu_w: float = 0.005) -> torch.Tensor:
    """
    水相粘度
    
    Args:
        P: 压力 [MPa]
        mu_w_b: 基准压力下的粘度 [cP]
        P_b: 基准压力 [MPa]
        C_mu_w: 粘度压力系数
    
    Returns:
        mu_w: 水相粘度 [cP]
    """
    # 水粘度随压力变化
    mu_w = mu_w_b * torch.exp(C_mu_w * (P - P_b))
    
    # 限制范围
    mu_w = torch.clamp(mu_w, 0.1, 10.0)
    
    return mu_w


def mu_gas(P: torch.Tensor, mu_g_b: float = 0.02, P_b: float = 20.0, C_mu_g: float = 0.001) -> torch.Tensor:
    """
    气相粘度
    
    Args:
        P: 压力 [MPa]
        mu_g_b: 基准压力下的粘度 [cP]
        P_b: 基准压力 [MPa]
        C_mu_g: 粘度压力系数
    
    Returns:
        mu_g: 气相粘度 [cP]
    """
    # 气粘度随压力变化
    mu_g = mu_g_b * (1.0 + C_mu_g * (P - P_b))
    
    # 限制范围
    mu_g = torch.clamp(mu_g, 0.005, 1.0)
    
    return mu_g


# ============================================================================
# 密度函数
# ============================================================================

def rho_oil(P: torch.Tensor, rho_o_b: float = 800.0, C_rho_o: float = 1e-4) -> torch.Tensor:
    """
    油相密度
    
    Args:
        P: 压力 [MPa]
        rho_o_b: 基准压力下的密度 [kg/m³]
        C_rho_o: 密度压缩系数 [1/MPa]
    
    Returns:
        rho_o: 油相密度 [kg/m³]
    """
    rho_o = rho_o_b * torch.exp(C_rho_o * P)
    
    return rho_o


def rho_water(P: torch.Tensor, rho_w_b: float = 1000.0, C_rho_w: float = 5e-5) -> torch.Tensor:
    """
    水相密度
    
    Args:
        P: 压力 [MPa]
        rho_w_b: 基准压力下的密度 [kg/m³]
        C_rho_w: 密度压缩系数 [1/MPa]
    
    Returns:
        rho_w: 水相密度 [kg/m³]
    """
    rho_w = rho_w_b * torch.exp(C_rho_w * P)
    
    return rho_w


def rho_gas(P: torch.Tensor, P_b: float = 20.0, rho_g_b: float = 1.0) -> torch.Tensor:
    """
    气相密度（理想气体定律）
    
    Args:
        P: 压力 [MPa]
        P_b: 基准压力 [MPa]
        rho_g_b: 基准压力下的密度 [kg/m³]
    
    Returns:
        rho_g: 气相密度 [kg/m³]
    """
    rho_g = rho_g_b * (P / P_b)
    
    return rho_g


# ============================================================================
# 数值计算工具函数
# ============================================================================

def compute_laplacian(field: torch.Tensor, dx: float, dy: float, dz: float) -> torch.Tensor:
    """
    计算3D场的拉普拉斯算子
    
    Args:
        field: 3D场 [Nx, Ny, Nz]
        dx, dy, dz: 网格尺寸
    
    Returns:
        laplacian: 拉普拉斯场
    """
    # 添加batch维度（如果输入是3D）
    if field.dim() == 3:
        field = field.unsqueeze(0)  # [1, Nx, Ny, Nz]
    
    field_padded = F.pad(field, (1, 1, 1, 1, 1, 1), mode='replicate')
    
    # X方向二阶导
    d2x_dx2 = (field_padded[:, 2:, 1:-1, 1:-1] - 
               2 * field_padded[:, 1:-1, 1:-1, 1:-1] + 
               field_padded[:, :-2, 1:-1, 1:-1]) / (dx ** 2)
    
    # Y方向二阶导
    d2y_dy2 = (field_padded[:, 1:-1, 2:, 1:-1] - 
               2 * field_padded[:, 1:-1, 1:-1, 1:-1] + 
               field_padded[:, 1:-1, :-2, 1:-1]) / (dy ** 2)
    
    # Z方向二阶导
    d2z_dz2 = (field_padded[:, 1:-1, 1:-1, 2:] - 
               2 * field_padded[:, 1:-1, 1:-1, 1:-1] + 
               field_padded[:, 1:-1, 1:-1, :-2]) / (dz ** 2)
    
    laplacian = d2x_dx2 + d2y_dy2 + d2z_dz2
    
    return laplacian


def compute_divergence(vx: torch.Tensor, vy: torch.Tensor, vz: torch.Tensor,
                      dx: float, dy: float, dz: float) -> torch.Tensor:
    """
    计算向量场的散度
    
    Args:
        vx, vy, vz: 速度分量 [Nx, Ny, Nz]
        dx, dy, dz: 网格尺寸
    
    Returns:
        divergence: 散度场
    """
    # PyTorch: 3D输入需升维至4D才支持6pad值
    vx_4d = vx.unsqueeze(0) if vx.dim() == 3 else vx
    vy_4d = vy.unsqueeze(0) if vy.dim() == 3 else vy
    vz_4d = vz.unsqueeze(0) if vz.dim() == 3 else vz
    vx_padded = F.pad(vx_4d, (1, 1, 1, 1, 1, 1), mode='replicate')
    vy_padded = F.pad(vy_4d, (1, 1, 1, 1, 1, 1), mode='replicate')
    vz_padded = F.pad(vz_4d, (1, 1, 1, 1, 1, 1), mode='replicate')
    
    # 梯度
    dvx_dx = (vx_padded[:, 2:, 1:-1, 1:-1] - vx_padded[:, :-2, 1:-1, 1:-1]) / (2 * dx)
    dvy_dy = (vy_padded[:, 1:-1, 2:, 1:-1] - vy_padded[:, 1:-1, :-2, 1:-1]) / (2 * dy)
    dvz_dz = (vz_padded[:, 1:-1, 1:-1, 2:] - vz_padded[:, 1:-1, 1:-1, :-2]) / (2 * dz)
    
    divergence = dvx_dx + dvy_dy + dvz_dz
    
    # 如果加了batch维，去掉以保持输入输出维度一致
    if divergence.dim() == 4 and divergence.shape[0] == 1:
        divergence = divergence.squeeze(0)
    
    return divergence


def compute_gradient(field: torch.Tensor, dx: float, dy: float, dz: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    计算3D场的梯度
    
    PyTorch中3D张量不支持6个pad值，需提升为4D再padding。
    
    Args:
        field: 3D场 [Nx, Ny, Nz]
        dx, dy, dz: 网格尺寸
    
    Returns:
        grad_x, grad_y, grad_z: 梯度分量 [Nx, Ny, Nz]
    """
    field_4d = field.unsqueeze(0)  # [1, Nx, Ny, Nz]
    field_padded = F.pad(field_4d, (1, 1, 1, 1, 1, 1), mode='replicate')
    
    grad_x = (field_padded[:, 2:, 1:-1, 1:-1] - 
              field_padded[:, :-2, 1:-1, 1:-1]) / (2 * dx)
    
    grad_y = (field_padded[:, 1:-1, 2:, 1:-1] - 
              field_padded[:, 1:-1, :-2, 1:-1]) / (2 * dy)
    
    grad_z = (field_padded[:, 1:-1, 1:-1, 2:] - 
              field_padded[:, 1:-1, 1:-1, :-2]) / (2 * dz)
    
    return grad_x.squeeze(0), grad_y.squeeze(0), grad_z.squeeze(0)


def harmonic_average(k1: torch.Tensor, k2: torch.Tensor, epsilon: float = 1e-10) -> torch.Tensor:
    """
    计算调和平均
    
    Args:
        k1, k2: 两个值
        epsilon: 小常数避免除零
    
    Returns:
        k_harmonic: 调和平均值
    """
    return 2 * k1 * k2 / (k1 + k2 + epsilon)


# ============================================================================
# 物理约束函数
# ============================================================================

def normalize_saturations(S_o: torch.Tensor, S_w: torch.Tensor, S_g: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    归一化饱和度，确保 S_o + S_w + S_g = 1
    
    Args:
        S_o, S_w, S_g: 饱和度场
    
    Returns:
        S_o_norm, S_w_norm, S_g_norm: 归一化后的饱和度
    """
    S_total = S_o + S_w + S_g + 1e-10
    
    S_o_norm = S_o / S_total
    S_w_norm = S_w / S_total
    S_g_norm = S_g / S_total
    
    return S_o_norm, S_w_norm, S_g_norm


def clamp_saturations(S_o: torch.Tensor, S_w: torch.Tensor, S_g: torch.Tensor,
                     min_S: float = 0.0, max_S: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    饱和度范围约束
    
    Args:
        S_o, S_w, S_g: 饱和度场
        min_S, max_S: 最小和最大饱和度
    
    Returns:
        S_o_clamped, S_w_clamped, S_g_clamped: 约束后的饱和度
    """
    S_o_clamped = torch.clamp(S_o, min_S, max_S)
    S_w_clamped = torch.clamp(S_w, min_S, max_S)
    S_g_clamped = torch.clamp(S_g, min_S, max_S)
    
    return S_o_clamped, S_w_clamped, S_g_clamped


# ============================================================================
# 初始化函数
# ============================================================================

def initialize_permeability_field(nx: int, ny: int, nz: int, K_base: float = 100.0,
                                  heterogeneity: float = 0.5, anisotropy: float = 1.0,
                                  device: str = 'cpu') -> torch.Tensor:
    """
    初始化渗透率场（基于郝现河4区块砂岩储层特征）

    真实数据范围: 10 ~ 200 mD（中等渗透率砂岩）
    水平各向异性: Ky ~ 0.7×Kx
    垂向各向异性: Kz ~ 0.1×Kx

    Args:
        nx, ny, nz: 网格数
        K_base: 基础渗透率 [mD]
        heterogeneity: 非均质性程度 [0-1]
        anisotropy: 各向异性 (Kx:Ky:Kz)
        device: 计算设备 ('cpu'/'cuda')

    Returns:
        K: 渗透率场 [Nx, Ny, Nz, 3]
    """
    torch.manual_seed(42)

    # ★ 返回 log(K) 而非 K_linear
    # log10 范围 [1.0, 2.7] → 等价于 K ∈ [10, 500] mD
    # 使用自然对数 ln(10) * log10 转换
    ln10 = 2.302585
    log_K_x = torch.empty(nx, ny, nz, device=device).uniform_(1.0 * ln10, 2.7 * ln10)
    # 各向异性比例在 log 空间中表现为加法
    log_K_y = log_K_x + torch.log(torch.tensor(0.7, device=device))
    log_K_z = log_K_x + torch.log(torch.tensor(0.1, device=device))

    # 空间平滑（在 log 空间中进行，因为 log-K 是高斯场）
    kernel = torch.ones(1, 1, 3, 3, 3, device=device) / 27.0
    log_K_x = F.conv3d(log_K_x.view(1, 1, nx, ny, nz), kernel, padding=1).squeeze()
    log_K_y = F.conv3d(log_K_y.view(1, 1, nx, ny, nz), kernel, padding=1).squeeze()
    log_K_z = F.conv3d(log_K_z.view(1, 1, nx, ny, nz), kernel, padding=1).squeeze()

    K_log = torch.stack([log_K_x, log_K_y, log_K_z], dim=-1)
    # log 空间 clamp: ln(1)=0, ln(5000)≈8.52
    K_log = torch.clamp(K_log, 0.0, 8.52)

    return K_log


def initialize_porosity_field(nx: int, ny: int, nz: int, phi_base: float = 0.25,
                               phi_std: float = 0.05, device: str = 'cpu') -> torch.Tensor:
    """
    初始化孔隙度场

    Args:
        nx, ny, nz: 网格数
        phi_base: 基础孔隙度
        phi_std: 孔隙度标准差
        device: 计算设备 ('cpu'/'cuda')

    Returns:
        phi: 孔隙度场 [Nx, Ny, Nz]
    """
    torch.manual_seed(42)

    # 生成随机扰动
    phi = torch.ones(nx, ny, nz, device=device) * phi_base
    phi += torch.randn(nx, ny, nz, device=device) * phi_std

    # 约束范围
    phi = torch.clamp(phi, 0.01, 0.5)

    return phi


def initialize_pressure_field(nx: int, ny: int, nz: int, P_initial: float = 25.0,
                              gradient: float = 0.1, device: str = 'cpu') -> torch.Tensor:
    """
    初始化压力场（线性梯度）

    Args:
        nx, ny, nz: 网格数
        P_initial: 初始压力 [MPa]
        gradient: 压力梯度 [MPa/m]
        device: 计算设备 ('cpu'/'cuda')

    Returns:
        P: 压力场 [Nx, Ny, Nz]
    """
    P = torch.ones(nx, ny, nz, device=device) * P_initial

    # 添加深度梯度
    for k in range(nz):
        P[:, :, k] -= k * gradient

    return P


def initialize_saturation_field(nx: int, ny: int, nz: int, Swir: float = 0.2,
                                device: str = 'cpu') -> Dict[str, torch.Tensor]:
    """
    初始化饱和度场

    Args:
        nx, ny, nz: 网格数
        Swir: 束缚水饱和度
        device: 计算设备 ('cpu'/'cuda')

    Returns:
        saturations: {'S_o', 'S_w', 'S_g'}
    """
    S_w = torch.ones(nx, ny, nz, device=device) * Swir
    S_o = torch.ones(nx, ny, nz, device=device) * (1.0 - Swir)
    S_g = torch.zeros(nx, ny, nz, device=device)

    return {'S_o': S_o, 'S_w': S_w, 'S_g': S_g}
