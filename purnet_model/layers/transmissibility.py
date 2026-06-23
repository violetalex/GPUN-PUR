"""
传导率计算层
计算网格间的传导率场
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

from ..utils import (
    kr_o_corey, kr_w_corey, kr_g_corey,
    harmonic_average
)

# Darcy 常数: 将 (mD, cP, MPa/m) 转换为 (m³/(day·MPa))
# C = (9.869e-16 m²/mD) / (1e-3 Pa·s/cP) * 86400 s/day * 1e6 Pa/MPa
#   = 0.08528
DARCY_CONSTANT = 0.08528


class TransmissibilityConv3d(nn.Module):
    """
    传导率计算 - 3D卷积操作
    
    物理意义：
    - 计算相邻网格间的传导率
    - T = (A·K·kr)/(μ·ΔL)
    
    神经网络映射：
    - 卷积核：计算相邻网格的调和平均
    - 权重：渗透率、相对渗透率、几何系数
    - 输出：传导率场（各相）
    """
    
    def __init__(self, nx: int, ny: int, nz: int, direction: str,
                 dx: float, dy: float, dz: float,
                 learnable_correction: bool = True):
        """
        Args:
            nx, ny, nz: 网格数
            direction: 方向 ('x', 'y', 'z')
            dx, dy, dz: 网格尺寸 [m]
            learnable_correction: 是否学习渗透率修正因子
        """
        super().__init__()
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.direction = direction
        self.dx = dx
        self.dy = dy
        self.dz = dz
        
        # 几何参数
        if direction == 'x':
            self.area = dy * dz
            self.distance = dx
        elif direction == 'y':
            self.area = dx * dz
            self.distance = dy
        elif direction == 'z':
            self.area = dx * dy
            self.distance = dz
        else:
            raise ValueError(f"Unknown direction: {direction}")
        
        # 可学习的渗透率修正因子
        if learnable_correction:
            self.K_correction = nn.Parameter(torch.ones(1))
        else:
            self.register_buffer('K_correction', torch.ones(1))
        
        # 可学习的相渗曲线参数
        self.kr_o_end = nn.Parameter(torch.tensor(0.8))
        self.kr_w_end = nn.Parameter(torch.tensor(0.3))
        self.kr_g_end = nn.Parameter(torch.tensor(0.6))
        
        self.no = nn.Parameter(torch.tensor(2.0))
        self.nw = nn.Parameter(torch.tensor(2.0))
        self.ng = nn.Parameter(torch.tensor(2.0))

        # ★ 论文可训练参数: 残余油/束缚水饱和度
        self.Sor = nn.Parameter(torch.tensor(0.2))
        self.Swir = nn.Parameter(torch.tensor(0.2))
    
    def forward(self, K: torch.Tensor, mu_o: torch.Tensor, mu_w: torch.Tensor, mu_g: torch.Tensor,
                S_o: torch.Tensor, S_w: torch.Tensor, S_g: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        计算传导率场
        
        Args:
            K: 渗透率场 [Nx, Ny, Nz, 3] (Kx, Ky, Kz)
            mu_o, mu_w, mu_g: 粘度 [cP] (可以是标量或场)
            S_o, S_w, S_g: 饱和度 [Nx, Ny, Nz]
        
        Returns:
            T_o, T_w, T_g: 各相传导率场 [Nx, Ny, Nz]
        """
        # 计算相对渗透率 (使用可训练的 Sor, Swir - 保持梯度流)
        kr_o = kr_o_corey(S_o, self.kr_o_end, self.no,
                          Sor=self.Sor, Swir=self.Swir)
        kr_w = kr_w_corey(S_w, self.kr_w_end, Swir=self.Swir,
                          nw=self.nw, Sor=self.Sor)
        kr_g = kr_g_corey(S_g, self.kr_g_end, Sgc=0.05, ng=self.ng)
        
        # 计算有效渗透率
        K_eff_o = K * kr_o.unsqueeze(-1) * self.K_correction
        K_eff_w = K * kr_w.unsqueeze(-1) * self.K_correction
        K_eff_g = K * kr_g.unsqueeze(-1) * self.K_correction
        
        # 根据方向计算传导率
        T_o = self._compute_transmissibility_single(K_eff_o[..., self._get_direction_index()], mu_o)
        T_w = self._compute_transmissibility_single(K_eff_w[..., self._get_direction_index()], mu_w)
        T_g = self._compute_transmissibility_single(K_eff_g[..., self._get_direction_index()], mu_g)
        
        return T_o, T_w, T_g
    
    def _get_direction_index(self) -> int:
        """获取方向索引"""
        if self.direction == 'x':
            return 0
        elif self.direction == 'y':
            return 1
        elif self.direction == 'z':
            return 2
        else:
            raise ValueError(f"Unknown direction: {self.direction}")
    
    def _compute_transmissibility_single(self, K_eff: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        """
        计算单相传导率
        
        沿指定方向计算相邻网格间的传导率（调和平均）
        T = A * K_{i+1/2} / (ΔL * μ_{i+1/2})
        
        Args:
            K_eff: 有效渗透率 [Nx, Ny, Nz]
            mu: 粘度 [cP] [Nx, Ny, Nz] 或标量
        
        Returns:
            T: 传导率场 [Nx, Ny, Nz, 2] (正向和反向)
        """
        epsilon = 1e-10
        nx, ny, nz = K_eff.shape
        device = K_eff.device
        
        # 辅助函数：沿指定维度填充边界（replicate模式）
        def _pad_replicate_1d(tensor, dim, left=0, right=0):
            """沿dim维度填充，左右各left/right个元素"""
            device = tensor.device
            shape = list(tensor.shape)
            slices = [slice(None)] * len(shape)

            # 创建结果张量
            new_shape = shape.copy()
            new_shape[dim] += left + right
            result = torch.zeros(new_shape, device=device, dtype=tensor.dtype)
            
            # 复制原始数据
            slices_src = [slice(None)] * len(shape)
            slices_dst = [slice(None)] * len(shape)
            slices_dst[dim] = slice(left, left + shape[dim])
            result[tuple(slices_dst)] = tensor
            
            # 填充左边界（复制第一个切片）
            if left > 0:
                slices_dst_left = [slice(None)] * len(shape)
                slices_dst_left[dim] = slice(0, left)
                slices_src_left = [slice(None)] * len(shape)
                slices_src_left[dim] = 0
                result[tuple(slices_dst_left)] = tensor[tuple(slices_src_left)].unsqueeze(dim).expand(
                    *[-1 if i != dim else left for i in range(len(shape))]
                )
            
            # 填充右边界（复制最后一个切片）
            if right > 0:
                slices_dst_right = [slice(None)] * len(shape)
                slices_dst_right[dim] = slice(shape[dim], shape[dim] + right)
                slices_src_right = [slice(None)] * len(shape)
                slices_src_right[dim] = shape[dim] - 1
                result[tuple(slices_dst_right)] = tensor[tuple(slices_src_right)].unsqueeze(dim).expand(
                    *[-1 if i != dim else right for i in range(len(shape))]
                )
            
            return result
        
        # === X方向：沿第0维切片 ===
        if self.direction == 'x':
            # 界面调和平均渗透率 [nx-1, ny, nz]
            K_interface = harmonic_average(K_eff[:-1, :, :], K_eff[1:, :, :], epsilon)
            # 界面粘度 [nx-1, ny, nz]
            mu_interface = 0.5 * (mu[:-1, :, :] + mu[1:, :, :])
            # 界面传导率 [nx-1, ny, nz]，乘以 Darcy 常数统一单位
            T_interface = DARCY_CONSTANT * self.area * K_interface / (self.distance * mu_interface + epsilon)
            
            # 填充边界至 [nx, ny, nz]：右边界复制（正向） / 左边界复制（反向）
            T_plus = _pad_replicate_1d(T_interface, dim=0, left=0, right=1)
            T_minus = _pad_replicate_1d(T_interface, dim=0, left=1, right=0)
        
        # === Y方向：沿第1维切片 ===
        elif self.direction == 'y':
            K_interface = harmonic_average(K_eff[:, :-1, :], K_eff[:, 1:, :], epsilon)
            mu_interface = 0.5 * (mu[:, :-1, :] + mu[:, 1:, :])
            T_interface = DARCY_CONSTANT * self.area * K_interface / (self.distance * mu_interface + epsilon)
            
            T_plus = _pad_replicate_1d(T_interface, dim=1, left=0, right=1)
            T_minus = _pad_replicate_1d(T_interface, dim=1, left=1, right=0)
            
        # === Z方向：沿第2维切片 ===
        elif self.direction == 'z':
            K_interface = harmonic_average(K_eff[:, :, :-1], K_eff[:, :, 1:], epsilon)
            mu_interface = 0.5 * (mu[:, :, :-1] + mu[:, :, 1:])
            T_interface = DARCY_CONSTANT * self.area * K_interface / (self.distance * mu_interface + epsilon)
            
            T_plus = _pad_replicate_1d(T_interface, dim=2, left=0, right=1)
            T_minus = _pad_replicate_1d(T_interface, dim=2, left=1, right=0)
        
        # 组合正向和反向传导率 [Nx, Ny, Nz, 2]
        T = torch.stack([T_plus, T_minus], dim=-1)
        
        return T


class FullTransmissibilityCalculator(nn.Module):
    """
    全方向传导率计算器
    
    计算X、Y、Z三个方向的传导率场
    """
    
    def __init__(self, nx: int, ny: int, nz: int, dx: float, dy: float, dz: float,
                 learnable_correction: bool = True):
        """
        Args:
            nx, ny, nz: 网格数
            dx, dy, dz: 网格尺寸
            learnable_correction: 是否学习渗透率修正因子
        """
        super().__init__()
        self.nx = nx
        self.ny = ny
        self.nz = nz
        
        # 三个方向的传导率计算层
        self.trans_x = TransmissibilityConv3d(nx, ny, nz, 'x', dx, dy, dz, learnable_correction)
        self.trans_y = TransmissibilityConv3d(nx, ny, nz, 'y', dx, dy, dz, learnable_correction)
        self.trans_z = TransmissibilityConv3d(nx, ny, nz, 'z', dx, dy, dz, learnable_correction)
    
    def forward(self, K: torch.Tensor, mu_o: torch.Tensor, mu_w: torch.Tensor, mu_g: torch.Tensor,
                S_o: torch.Tensor, S_w: torch.Tensor, S_g: torch.Tensor) -> dict:
        """
        计算全方向传导率
        
        Args:
            K: 渗透率场 [Nx, Ny, Nz, 3]
            mu_o, mu_w, mu_g: 粘度
            S_o, S_w, S_g: 饱和度
        
        Returns:
            dict: {
                'Tx_o', 'Tx_w', 'Tx_g': X方向传导率 [Nx, Ny, Nz, 2]
                'Ty_o', 'Ty_w', 'Ty_g': Y方向传导率 [Nx, Ny, Nz, 2]
                'Tz_o', 'Tz_w', 'Tz_g': Z方向传导率 [Nx, Ny, Nz, 2]
            }
        """
        # X方向
        Tx = self.trans_x(K, mu_o, mu_w, mu_g, S_o, S_w, S_g)
        Tx_o, Tx_w, Tx_g = Tx
        
        # Y方向
        Ty = self.trans_y(K, mu_o, mu_w, mu_g, S_o, S_w, S_g)
        Ty_o, Ty_w, Ty_g = Ty
        
        # Z方向
        Tz = self.trans_z(K, mu_o, mu_w, mu_g, S_o, S_w, S_g)
        Tz_o, Tz_w, Tz_g = Tz
        
        return {
            'Tx_o': Tx_o, 'Tx_w': Tx_w, 'Tx_g': Tx_g,
            'Ty_o': Ty_o, 'Ty_w': Ty_w, 'Ty_g': Ty_g,
            'Tz_o': Tz_o, 'Tz_w': Tz_w, 'Tz_g': Tz_g,
        }
