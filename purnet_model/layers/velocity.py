"""
速度场计算层
基于达西定律计算速度场
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

from ..utils import (
    kr_o_corey, kr_w_corey, kr_g_corey,
    compute_gradient, mu_oil, mu_water, mu_gas
)

# Darcy 常数: 将 (mD, cP, MPa/m) 转换为 (m/day)
# C = (9.869e-16 m²/mD) / (1e-3 Pa·s/cP) * 86400 s/day * 1e6 Pa/MPa
#   = 0.08528
DARCY_CONSTANT = 0.08528


class VelocityConv3d(nn.Module):
    """
    速度场计算 - 3D卷积操作
    
    物理意义：
    - 达西定律: v = -(K·kr/μ)·∇P
    - 计算压力梯度和速度场
    
    神经网络映射：
    - 卷积核：计算压力梯度
    - 权重：渗透率、相对渗透率、粘度
    - 输出：各相速度场
    """
    
    def __init__(self, nx: int, ny: int, nz: int, dx: float, dy: float, dz: float,
                 learnable_viscosity: bool = True,
                 learnable_rel_perm: bool = True):
        """
        Args:
            nx, ny, nz: 网格数
            dx, dy, dz: 网格尺寸 [m]
            learnable_viscosity: 是否学习粘度参数
            learnable_rel_perm: 是否学习相对渗透率参数
        """
        super().__init__()
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.dx = dx
        self.dy = dy
        self.dz = dz
        
        # 可学习的相渗曲线参数
        if learnable_rel_perm:
            self.kr_o_end = nn.Parameter(torch.tensor(0.8))
            self.kr_w_end = nn.Parameter(torch.tensor(0.3))
            self.kr_g_end = nn.Parameter(torch.tensor(0.6))
            
            self.no = nn.Parameter(torch.tensor(2.0))
            self.nw = nn.Parameter(torch.tensor(2.0))
            self.ng = nn.Parameter(torch.tensor(2.0))
        else:
            self.register_buffer('kr_o_end', torch.tensor(0.8))
            self.register_buffer('kr_w_end', torch.tensor(0.3))
            self.register_buffer('kr_g_end', torch.tensor(0.6))
            self.register_buffer('no', torch.tensor(2.0))
            self.register_buffer('nw', torch.tensor(2.0))
            self.register_buffer('ng', torch.tensor(2.0))
        
        # 可学习的粘度参数
        if learnable_viscosity:
            self.mu_o_base = nn.Parameter(torch.tensor(1.0))   # [cP]
            self.mu_w_base = nn.Parameter(torch.tensor(0.5))   # [cP]
            self.mu_g_base = nn.Parameter(torch.tensor(0.02))  # [cP]
            
            self.P_base = nn.Parameter(torch.tensor(20.0))      # [MPa]
            self.C_mu_o = nn.Parameter(torch.tensor(0.01))
            self.C_mu_w = nn.Parameter(torch.tensor(0.005))
            self.C_mu_g = nn.Parameter(torch.tensor(0.001))
        else:
            self.register_buffer('mu_o_base', torch.tensor(1.0))
            self.register_buffer('mu_w_base', torch.tensor(0.5))
            self.register_buffer('mu_g_base', torch.tensor(0.02))
            self.register_buffer('P_base', torch.tensor(20.0))
            self.register_buffer('C_mu_o', torch.tensor(0.01))
            self.register_buffer('C_mu_w', torch.tensor(0.005))
            self.register_buffer('C_mu_g', torch.tensor(0.001))
        
        # 可学习的非达西流修正（Forchheimer方程）
        self.beta_o = nn.Parameter(torch.tensor(0.0))  # 油相Forchheimer系数
        self.beta_w = nn.Parameter(torch.tensor(0.0))  # 水相Forchheimer系数
        self.beta_g = nn.Parameter(torch.tensor(0.0))  # 气相Forchheimer系数

        # ★ 论文可训练参数: 残余油/束缚水饱和度
        self.Sor = nn.Parameter(torch.tensor(0.2))
        self.Swir = nn.Parameter(torch.tensor(0.2))
    
    def forward(self, P: torch.Tensor, K: torch.Tensor, S_o: torch.Tensor, S_w: torch.Tensor, S_g: torch.Tensor) -> dict:
        """
        计算速度场
        
        Args:
            P: 压力场 [Nx, Ny, Nz]
            K: 渗透率场 [Nx, Ny, Nz, 3]
            S_o, S_w, S_g: 饱和度 [Nx, Ny, Nz]
        
        Returns:
            dict: {
                'v_o': 油相速度 [Nx, Ny, Nz, 3] (vx, vy, vz)
                'v_w': 水相速度 [Nx, Ny, Nz, 3]
                'v_g': 气相速度 [Nx, Ny, Nz, 3]
            }
        """
        # 计算压力梯度
        grad_P_x, grad_P_y, grad_P_z = compute_gradient(P, self.dx, self.dy, self.dz)
        
        # 计算相对渗透率
        kr_o = kr_o_corey(S_o, self.kr_o_end, self.no, Sor=self.Sor, Swir=self.Swir)
        kr_w = kr_w_corey(S_w, self.kr_w_end, Swir=self.Swir, nw=self.nw, Sor=self.Sor)
        kr_g = kr_g_corey(S_g, self.kr_g_end.item(), Sgc=0.05, ng=int(self.ng.item()))
        
        # 计算粘度
        mu_o = mu_oil(P, self.mu_o_base.item(), self.P_base.item(), self.C_mu_o.item())
        mu_w = mu_water(P, self.mu_w_base.item(), self.P_base.item(), self.C_mu_w.item())
        mu_g = mu_gas(P, self.mu_g_base.item(), self.P_base.item(), self.C_mu_g.item())
        
        # 计算各相速度（达西定律）
        v_o = self._compute_darcy_velocity(K, kr_o, mu_o, grad_P_x, grad_P_y, grad_P_z, self.beta_o)
        v_w = self._compute_darcy_velocity(K, kr_w, mu_w, grad_P_x, grad_P_y, grad_P_z, self.beta_w)
        v_g = self._compute_darcy_velocity(K, kr_g, mu_g, grad_P_x, grad_P_y, grad_P_z, self.beta_g)
        
        return {
            'v_o': v_o,
            'v_w': v_w,
            'v_g': v_g
        }
    
    def _compute_darcy_velocity(self, K: torch.Tensor, kr: torch.Tensor, mu: torch.Tensor,
                                grad_P_x: torch.Tensor, grad_P_y: torch.Tensor, grad_P_z: torch.Tensor,
                                beta: torch.Tensor) -> torch.Tensor:
        """
        计算达西速度（包含非达西流修正）
        
        v = -(K·kr/μ)·∇P / (1 + β|v|)
        
        Args:
            K: 渗透率场 [Nx, Ny, Nz, 3]
            kr: 相对渗透率 [Nx, Ny, Nz]
            mu: 粘度 [Nx, Ny, Nz]
            grad_P_x, grad_P_y, grad_P_z: 压力梯度
            beta: Forchheimer系数
        
        Returns:
            v: 速度场 [Nx, Ny, Nz, 3]
        """
        epsilon = 1e-10
        
        # 有效渗透率
        K_eff = K * kr.unsqueeze(-1)
        
        # 达西速度（初始估计），应用 Darcy 常数统一单位
        v_darcy_x = -DARCY_CONSTANT * (K_eff[..., 0] / (mu + epsilon)) * grad_P_x
        v_darcy_y = -DARCY_CONSTANT * (K_eff[..., 1] / (mu + epsilon)) * grad_P_y
        v_darcy_z = -DARCY_CONSTANT * (K_eff[..., 2] / (mu + epsilon)) * grad_P_z
        
        # 速度大小
        v_magnitude = torch.sqrt(v_darcy_x**2 + v_darcy_y**2 + v_darcy_z**2 + epsilon)
        
        # Forchheimer非达西流修正
        forchheimer_factor = 1.0 / (1.0 + beta * v_magnitude)
        
        # 修正后的速度
        v_x = v_darcy_x * forchheimer_factor
        v_y = v_darcy_y * forchheimer_factor
        v_z = v_darcy_z * forchheimer_factor
        
        # 组合
        v = torch.stack([v_x, v_y, v_z], dim=-1)
        
        return v


class VelocityCalculatorWithGravity(nn.Module):
    """
    考虑重力的速度计算器
    
    v = -(K·kr/μ)·(∇P - ρ·g·∇D)
    """
    
    def __init__(self, nx: int, ny: int, nz: int, dx: float, dy: float, dz: float,
                 g: float = 9.81, learnable_density: bool = True):
        """
        Args:
            nx, ny, nz: 网格数
            dx, dy, dz: 网格尺寸 [m]
            g: 重力加速度 [m/s²]
            learnable_density: 是否学习密度参数
        """
        super().__init__()
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.dx = dx
        self.dy = dy
        self.dz = dz
        self.g = g
        
        # 基础速度计算器
        self.velocity_calculator = VelocityConv3d(nx, ny, nz, dx, dy, dz)
        
        # 可学习的密度参数
        if learnable_density:
            self.rho_o_base = nn.Parameter(torch.tensor(800.0))   # [kg/m³]
            self.rho_w_base = nn.Parameter(torch.tensor(1000.0))  # [kg/m³]
            self.rho_g_base = nn.Parameter(torch.tensor(1.0))     # [kg/m³]
            
            self.C_rho_o = nn.Parameter(torch.tensor(1e-4))  # [1/MPa]
            self.C_rho_w = nn.Parameter(torch.tensor(5e-5))
            self.C_rho_g = nn.Parameter(torch.tensor(0.0))
        else:
            self.register_buffer('rho_o_base', torch.tensor(800.0))
            self.register_buffer('rho_w_base', torch.tensor(1000.0))
            self.register_buffer('rho_g_base', torch.tensor(1.0))
            self.register_buffer('C_rho_o', torch.tensor(1e-4))
            self.register_buffer('C_rho_w', torch.tensor(5e-5))
            self.register_buffer('C_rho_g', torch.tensor(0.0))
    
    def forward(self, P: torch.Tensor, K: torch.Tensor, S_o: torch.Tensor, S_w: torch.Tensor, S_g: torch.Tensor,
                depth: Optional[torch.Tensor] = None) -> dict:
        """
        计算考虑重力的速度场
        
        Args:
            P: 压力场 [Nx, Ny, Nz]
            K: 渗透率场 [Nx, Ny, Nz, 3]
            S_o, S_w, S_g: 饱和度 [Nx, Ny, Nz]
            depth: 深度场 [Nx, Ny, Nz] (可选，默认使用网格索引)
        
        Returns:
            dict: 各相速度场
        """
        # 如果未提供深度场，使用网格索引计算
        if depth is None:
            depth = torch.arange(self.nz, dtype=torch.float32).view(1, 1, -1).expand(self.nx, self.ny, self.nz)
            depth = depth * self.dz
        
        # 计算达西速度（不含重力）
        velocity = self.velocity_calculator(P, K, S_o, S_w, S_g)
        
        # 计算密度
        rho_o = self.rho_o_base * torch.exp(self.C_rho_o * P)
        rho_w = self.rho_w_base * torch.exp(self.C_rho_w * P)
        rho_g = self.rho_g_base * (P / 20.0)  # 理想气体
        
        # 计算重力梯度
        grad_D_x = torch.zeros_like(P)
        grad_D_y = torch.zeros_like(P)
        grad_D_z = torch.ones_like(P)
        
        # 重力修正项（计算局部 kr 和粘度值，使用可训练参数）
        vc = self.velocity_calculator
        kr_o_g = kr_o_corey(S_o, vc.kr_o_end, vc.no, Sor=vc.Sor, Swir=vc.Swir)
        kr_w_g = kr_w_corey(S_w, vc.kr_w_end, Swir=vc.Swir, nw=vc.nw, Sor=vc.Sor)
        kr_g_g = kr_g_corey(S_g, vc.kr_g_end, Sgc=0.05, ng=vc.ng)
        mu_o_g = mu_oil(P, vc.mu_o_base, vc.P_base, vc.C_mu_o)
        mu_w_g = mu_water(P, vc.mu_w_base, vc.P_base, vc.C_mu_w)
        mu_g_g = mu_gas(P, vc.mu_g_base, vc.P_base, vc.C_mu_g)

        gravity_o_x = -DARCY_CONSTANT * (K[..., 0] * kr_o_g / (mu_o_g + 1e-10)) * (-rho_o * self.g * grad_D_x)
        gravity_o_y = -DARCY_CONSTANT * (K[..., 1] * kr_o_g / (mu_o_g + 1e-10)) * (-rho_o * self.g * grad_D_y)
        gravity_o_z = -DARCY_CONSTANT * (K[..., 2] * kr_o_g / (mu_o_g + 1e-10)) * (-rho_o * self.g * grad_D_z)

        gravity_w_x = -DARCY_CONSTANT * (K[..., 0] * kr_w_g / (mu_w_g + 1e-10)) * (-rho_w * self.g * grad_D_x)
        gravity_w_y = -DARCY_CONSTANT * (K[..., 1] * kr_w_g / (mu_w_g + 1e-10)) * (-rho_w * self.g * grad_D_y)
        gravity_w_z = -DARCY_CONSTANT * (K[..., 2] * kr_w_g / (mu_w_g + 1e-10)) * (-rho_w * self.g * grad_D_z)

        gravity_g_x = -DARCY_CONSTANT * (K[..., 0] * kr_g_g / (mu_g_g + 1e-10)) * (-rho_g * self.g * grad_D_x)
        gravity_g_y = -DARCY_CONSTANT * (K[..., 1] * kr_g_g / (mu_g_g + 1e-10)) * (-rho_g * self.g * grad_D_y)
        gravity_g_z = -DARCY_CONSTANT * (K[..., 2] * kr_g_g / (mu_g_g + 1e-10)) * (-rho_g * self.g * grad_D_z)
        
        # 叠加重力项
        velocity['v_o'] = velocity['v_o'] + torch.stack([gravity_o_x, gravity_o_y, gravity_o_z], dim=-1)
        velocity['v_w'] = velocity['v_w'] + torch.stack([gravity_w_x, gravity_w_y, gravity_w_z], dim=-1)
        velocity['v_g'] = velocity['v_g'] + torch.stack([gravity_g_x, gravity_g_y, gravity_g_z], dim=-1)
        
        return velocity


class VelocityPostProcessor(nn.Module):
    """
    速度后处理模块
    
    功能：
    1. 边界速度校正
    2. 质量守恒检查
    3. 速度平滑
    """
    
    def __init__(self, nx: int, ny: int, nz: int, dx: float, dy: float, dz: float):
        super().__init__()
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.dx = dx
        self.dy = dy
        self.dz = dz
        
        # 可学习的人工弥散系数
        self.diffusion_coefficient = nn.Parameter(torch.tensor(0.01))
    
    def forward(self, velocity: dict) -> dict:
        """
        后处理速度场
        
        Args:
            velocity: 速度字典
        
        Returns:
            velocity_processed: 处理后的速度
        """
        velocity_processed = {}
        
        for phase in ['v_o', 'v_w', 'v_g']:
            v = velocity[phase]
            
            # 1. 边界速度校正（无流边界）
            v = self._apply_no_flow_boundary(v)
            
            # 2. 速度平滑（可选）
            v = self._smooth_velocity(v)
            
            velocity_processed[phase] = v
        
        return velocity_processed
    
    def _apply_no_flow_boundary(self, v: torch.Tensor) -> torch.Tensor:
        """施加无流边界条件"""
        v_processed = v.clone()
        
        # X方向边界
        v_processed[0, :, :, 0] = 0.0
        v_processed[-1, :, :, 0] = 0.0
        
        # Y方向边界
        v_processed[:, 0, :, 1] = 0.0
        v_processed[:, -1, :, 1] = 0.0
        
        # Z方向边界
        v_processed[:, :, 0, 2] = 0.0
        v_processed[:, :, -1, 2] = 0.0
        
        return v_processed
    
    def _smooth_velocity(self, v: torch.Tensor) -> torch.Tensor:
        """速度平滑"""
        device = v.device
        # 3x3x3卷积核
        kernel = torch.ones(1, 1, 3, 3, 3, dtype=torch.float32, device=device) / 27.0

        # 对每个速度分量分别平滑
        v_smoothed = torch.zeros_like(v)

        for dim in range(3):
            # 提取单分量: [B, Nx, Ny, Nz] 或 [Nx, Ny, Nz]
            comp = v[..., dim]
            # 确保为4D: [B_or_1, Nx, Ny, Nz]
            if comp.dim() == 3:
                comp = comp.unsqueeze(0)
            # 添加通道维 → [B, 1, Nx, Ny, Nz]
            comp = comp.unsqueeze(1)
            # Pad空间维度: (1,1,1,1,1,1) 对5D输入pad最后3维(Nz,Ny,Nx)
            comp = F.pad(comp, (1, 1, 1, 1, 1, 1), mode='replicate')
            # Conv3d输出尺寸 = 原始空间尺寸 (因pad抵消)
            comp = F.conv3d(comp, kernel, padding=0)
            v_smoothed[..., dim] = comp.squeeze()

        # 混合平滑和原始速度
        v_smoothed = v + self.diffusion_coefficient * (v_smoothed - v)

        return v_smoothed
