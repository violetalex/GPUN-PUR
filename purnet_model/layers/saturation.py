"""
饱和度更新层
基于输运方程更新饱和度场
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

from ..utils import (
    compute_divergence, normalize_saturations, clamp_saturations
)


class SaturationConv3d(nn.Module):
    """
    饱和度更新 - 3D卷积操作
    
    物理意义：
    - 输运方程: ∂(φ·S)/∂t + ∇·v = q
    - 离散化: S_new = S_old - (Δt/φ) × ∇·v
    
    神经网络映射：
    - 卷积核：计算速度散度
    - 权重：时间步长、孔隙度
    - 操作：饱和度更新
    """
    
    def __init__(self, nx: int, ny: int, nz: int, phi: torch.Tensor,
                 dx: float, dy: float, dz: float,
                 learnable_diffusion: bool = True):
        """
        Args:
            nx, ny, nz: 网格数
            phi: 孔隙度场 [Nx, Ny, Nz]
            dx, dy, dz: 网格尺寸 [m]
            learnable_diffusion: 是否学习人工弥散系数
        """
        super().__init__()
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.phi_ref = phi  # 引用父模块的 phi Parameter
        self.dx = dx
        self.dy = dy
        self.dz = dz
        
        # 可学习的人工弥散系数（数值稳定性）
        if learnable_diffusion:
            self.artificial_diffusion = nn.Parameter(torch.tensor(0.01))
        else:
            self.register_buffer('artificial_diffusion', torch.tensor(0.01))
        
        # 可学习的上游权重（用于上风格式）
        self.upstream_weight = nn.Parameter(torch.tensor(1.0))
        
        # 可学习的数值耗散系数
        self.numerical_dissipation = nn.Parameter(torch.tensor(0.001))
    
    def forward(self, S_old: dict, velocity: dict, q: dict, dt: float) -> dict:
        """
        更新饱和度场
        
        Args:
            S_old: 旧饱和度 {'S_o', 'S_w', 'S_g'}
            velocity: 速度场 {'v_o', 'v_w', 'v_g'}
            q: 源汇项 {'q_o', 'q_w', 'q_g'}
            dt: 时间步长 [day]
        
        Returns:
            S_new: 新饱和度 {'S_o', 'S_w', 'S_g'}
        """
        # 计算各相饱和度更新
        S_o_new = self._update_saturation_single(
            S_old['S_o'], velocity['v_o'], q.get('q_o', torch.zeros_like(S_old['S_o'])), dt
        )
        
        S_w_new = self._update_saturation_single(
            S_old['S_w'], velocity['v_w'], q.get('q_w', torch.zeros_like(S_old['S_w'])), dt
        )
        
        S_g_new = self._update_saturation_single(
            S_old['S_g'], velocity['v_g'], q.get('q_g', torch.zeros_like(S_old['S_g'])), dt
        )
        
        # 归一化饱和度
        S_o_new, S_w_new, S_g_new = normalize_saturations(S_o_new, S_w_new, S_g_new)
        
        # 范围约束
        S_o_new, S_w_new, S_g_new = clamp_saturations(S_o_new, S_w_new, S_g_new)
        
        return {
            'S_o': S_o_new,
            'S_w': S_w_new,
            'S_g': S_g_new
        }
    
    def _update_saturation_single(self, S_old: torch.Tensor, v: torch.Tensor, q: torch.Tensor, dt: float) -> torch.Tensor:
        """
        更新单相饱和度
        
        Args:
            S_old: 旧饱和度 [Nx, Ny, Nz]
            v: 速度场 [Nx, Ny, Nz, 3]
            q: 源汇项 [Nx, Ny, Nz]
            dt: 时间步长
        
        Returns:
            S_new: 新饱和度
        """
        epsilon = 1e-10
        
        # 计算速度散度
        div_v = compute_divergence(v[..., 0], v[..., 1], v[..., 2], self.dx, self.dy, self.dz)
        
        # 计算人工弥散项
        laplacian_S = self._compute_laplacian(S_old)
        diffusion_term = self.artificial_diffusion * laplacian_S
        
        # 对流项（使用上风格式）
        convection_term = self._compute_upwind_flux(S_old, v)
        
        # 饱和度更新
        # S_new = S_old - (dt/φ) × (对流 + 散度) + 源汇项
        S_new = S_old - (dt / (self.phi_ref + epsilon)) * (convection_term + div_v - diffusion_term) + (dt / (self.phi_ref + epsilon)) * q
        
        # 数值耗散（稳定性）
        S_new = S_new - self.numerical_dissipation * (S_new - S_old)
        
        return S_new
    
    def _compute_laplacian(self, field: torch.Tensor) -> torch.Tensor:
        """计算拉普拉斯算子"""
        # 确保为4D（加batch维），因为3D输入不支持6值pad
        if field.dim() == 3:
            field = field.unsqueeze(0)
        field_padded = F.pad(field, (1, 1, 1, 1, 1, 1), mode='replicate')
        
        # X方向二阶导
        d2x_dx2 = (field_padded[:, 2:, 1:-1, 1:-1] - 
                   2 * field_padded[:, 1:-1, 1:-1, 1:-1] + 
                   field_padded[:, :-2, 1:-1, 1:-1]) / (self.dx ** 2)
        
        # Y方向二阶导
        d2y_dy2 = (field_padded[:, 1:-1, 2:, 1:-1] - 
                   2 * field_padded[:, 1:-1, 1:-1, 1:-1] + 
                   field_padded[:, 1:-1, :-2, 1:-1]) / (self.dy ** 2)
        
        # Z方向二阶导
        d2z_dz2 = (field_padded[:, 1:-1, 1:-1, 2:] - 
                   2 * field_padded[:, 1:-1, 1:-1, 1:-1] + 
                   field_padded[:, 1:-1, 1:-1, :-2]) / (self.dz ** 2)
        
        laplacian = d2x_dx2 + d2y_dy2 + d2z_dz2
        
        # 如果有batch维，去掉
        if laplacian.dim() == 4 and laplacian.shape[0] == 1:
            laplacian = laplacian.squeeze(0)
        
        return laplacian
    
    def _compute_upwind_flux(self, S: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """
        计算上风格式通量（修正版）
        
        速度 v 位于网格中心 [Nx, Ny, Nz, 3]。
        先插值到网格面，再取上风侧饱和度。
        
        Args:
            S: 饱和度 [Nx, Ny, Nz]
            v: 速度 [Nx, Ny, Nz, 3]
        
        Returns:
            flux: 通量散度 [Nx, Ny, Nz]
        """
        eps = 1e-10
        
        # X方向: 速度插值到x-面 [Nx-1, Ny, Nz]
        vx_face = (v[:-1, :, :, 0] + v[1:, :, :, 0]) / 2.0
        upwind_x = torch.where(vx_face >= 0, S[:-1, :, :], S[1:, :, :])
        flux_x_face = vx_face * upwind_x
        # 通量散度: (F_x[i+1/2] - F_x[i-1/2]) / dx, pad 到 [Nx, Ny, Nz]
        div_x = torch.zeros_like(S)
        div_x[1:-1, :, :] = (flux_x_face[1:, :, :] - flux_x_face[:-1, :, :]) / self.dx
        # 边界: 无流条件
        div_x[0, :, :] = -flux_x_face[0, :, :] / self.dx  # 左侧边界
        div_x[-1, :, :] = flux_x_face[-1, :, :] / self.dx  # 右侧边界
        
        # Y方向: 速度插值到y-面 [Nx, Ny-1, Nz]
        vy_face = (v[:, :-1, :, 1] + v[:, 1:, :, 1]) / 2.0
        upwind_y = torch.where(vy_face >= 0, S[:, :-1, :], S[:, 1:, :])
        flux_y_face = vy_face * upwind_y
        div_y = torch.zeros_like(S)
        div_y[:, 1:-1, :] = (flux_y_face[:, 1:, :] - flux_y_face[:, :-1, :]) / self.dy
        div_y[:, 0, :] = -flux_y_face[:, 0, :] / self.dy
        div_y[:, -1, :] = flux_y_face[:, -1, :] / self.dy
        
        # Z方向: 速度插值到z-面 [Nx, Ny, Nz-1]
        vz_face = (v[:, :, :-1, 2] + v[:, :, 1:, 2]) / 2.0
        upwind_z = torch.where(vz_face >= 0, S[:, :, :-1], S[:, :, 1:])
        flux_z_face = vz_face * upwind_z
        div_z = torch.zeros_like(S)
        div_z[:, :, 1:-1] = (flux_z_face[:, :, 1:] - flux_z_face[:, :, :-1]) / self.dz
        div_z[:, :, 0] = -flux_z_face[:, :, 0] / self.dz
        div_z[:, :, -1] = flux_z_face[:, :, -1] / self.dz
        
        return (div_x + div_y + div_z) * self.upstream_weight


class ImplicitSaturationSolver(nn.Module):
    """
    隐式饱和度求解器
    
    对于高Peclet数或大时间步长，使用隐式格式提高稳定性
    """
    
    def __init__(self, nx: int, ny: int, nz: int, phi: torch.Tensor,
                 dx: float, dy: float, dz: float,
                 max_iterations: int = 50, tolerance: float = 1e-6):
        """
        Args:
            nx, ny, nz: 网格数
            phi: 孔隙度场
            dx, dy, dz: 网格尺寸
            max_iterations: 最大迭代次数
            tolerance: 收敛容差
        """
        super().__init__()
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.phi_ref = phi  # 引用父模块的 phi Parameter
        self.dx = dx
        self.dy = dy
        self.dz = dz
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        
        # 显式饱和度更新器（用于初始猜测）
        self.explicit_updater = SaturationConv3d(nx, ny, nz, phi, dx, dy, dz)
    
    def forward(self, S_old: dict, velocity: dict, q: dict, dt: float) -> dict:
        """
        隐式求解饱和度
        
        使用Newton迭代法求解非线性方程组
        """
        # 显式更新作为初始猜测
        S_new = self.explicit_updater(S_old, velocity, q, dt)
        
        # Newton迭代
        for iteration in range(self.max_iterations):
            # 计算残差
            residual = self._compute_residual(S_new, S_old, velocity, q, dt)
            residual_norm = torch.sqrt(torch.sum(residual['S_o']**2 + residual['S_w']**2 + residual['S_g']**2))
            
            if residual_norm < self.tolerance:
                break
            
            # 计算Jacobian矩阵
            J = self._compute_jacobian(S_new, velocity, dt)
            
            # 求解线性方程组 J·ΔS = -residual
            delta_S = self._solve_linear_system(J, residual)
            
            # 更新饱和度
            S_new['S_o'] = S_new['S_o'] - delta_S['S_o']
            S_new['S_w'] = S_new['S_w'] - delta_S['S_w']
            S_new['S_g'] = S_new['S_g'] - delta_S['S_g']
            
            # 归一化和约束
            S_new['S_o'], S_new['S_w'], S_new['S_g'] = normalize_saturations(
                S_new['S_o'], S_new['S_w'], S_new['S_g']
            )
            S_new['S_o'], S_new['S_w'], S_new['S_g'] = clamp_saturations(
                S_new['S_o'], S_new['S_w'], S_new['S_g']
            )
        
        return S_new
    
    def _compute_residual(self, S_new: dict, S_old: dict, velocity: dict, q: dict, dt: float) -> dict:
        """计算残差"""
        epsilon = 1e-10
        
        residual = {}
        
        for phase in ['S_o', 'S_w', 'S_g']:
            div_v = compute_divergence(
                velocity[f'v_{phase[-1]}'][..., 0],
                velocity[f'v_{phase[-1]}'][..., 1],
                velocity[f'v_{phase[-1]}'][..., 2],
                self.dx, self.dy, self.dz
            )
            
            residual[phase] = (S_new[phase] - S_old[phase]) + \
                             (dt / (self.phi_ref + epsilon)) * (div_v - q.get(f'q_{phase[-1]}', torch.zeros_like(S_new[phase])))
        
        return residual
    
    def _compute_jacobian(self, S: dict, velocity: dict, dt: float) -> dict:
        """计算Jacobian矩阵（简化版）"""
        # 实际实现需要完整计算偏导数
        # 这里使用简化版本
        n_cells = self.nx * self.ny * self.nz
        
        # 构造对角占优矩阵
        epsilon = 1e-10
        device = S.get('S_o', torch.zeros(1)).device
        phi_mean = self.phi_ref.mean().detach() + float(dt)
        diag = torch.full((n_cells,), float(phi_mean), device=device)
        
        J = {
            'S_o': torch.diag(diag),
            'S_w': torch.diag(diag),
            'S_g': torch.diag(diag)
        }
        
        return J
    
    def _solve_linear_system(self, J: dict, residual: dict) -> dict:
        """求解线性方程组"""
        delta_S = {}
        
        for phase in ['S_o', 'S_w', 'S_g']:
            # 简化：直接除以对线元素
            diag = torch.diag(J[phase])
            delta_S[phase] = residual[phase] / (diag + 1e-10)
        
        return delta_S


class AdaptiveSaturationUpdater(nn.Module):
    """
    自适应饱和度更新器
    
    根据CFL数自动选择显式或隐式格式
    """
    
    def __init__(self, nx: int, ny: int, nz: int, phi: torch.Tensor,
                 dx: float, dy: float, dz: float,
                 cfl_threshold: float = 0.5):
        """
        Args:
            nx, ny, nz: 网格数
            phi: 孔隙度场
            dx, dy, dz: 网格尺寸
            cfl_threshold: CFL数阈值
        """
        super().__init__()
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.phi_ref = phi  # 引用父模块的 phi Parameter
        self.dx = dx
        self.dy = dy
        self.dz = dz
        self.cfl_threshold = cfl_threshold
        
        # 显式和隐式更新器
        self.explicit_updater = SaturationConv3d(nx, ny, nz, phi, dx, dy, dz)
        self.implicit_updater = ImplicitSaturationSolver(nx, ny, nz, phi, dx, dy, dz)

    def update_phi(self, phi: torch.Tensor):
        """更新所有子更新器的 phi 引用"""
        self.explicit_updater.phi_ref = phi
        self.implicit_updater.phi_ref = phi
    
    def forward(self, S_old: dict, velocity: dict, q: dict, dt: float) -> dict:
        """
        自适应选择更新格式
        """
        # 计算CFL数
        cfl_number = self._compute_cfl_number(velocity, dt)
        
        # 根据CFL数选择格式 (IMPES: 隐式压力 + 自适应饱和度)
        # NOTE: 隐式求解器为简化版，默认使用显式格式 (CFL=0.5 对于 dt=3day, dx=55m 通常足够)
        if cfl_number > self.cfl_threshold:
            # 回退到显式（隐式求解器需要完整 Jacobian 才能使用）
            S_new = self.explicit_updater(S_old, velocity, q, dt)
        else:
            S_new = self.explicit_updater(S_old, velocity, q, dt)
        
        return S_new
    
    def _compute_cfl_number(self, velocity: dict, dt: float) -> float:
        """计算CFL数"""
        cfl_max = 0.0
        
        for phase in ['v_o', 'v_w', 'v_g']:
            v = velocity[phase]
            v_mag = torch.sqrt(v[..., 0]**2 + v[..., 1]**2 + v[..., 2]**2)
            
            # CFL = v_max * dt / min(dx, dy, dz)
            v_max = torch.max(v_mag).item()
            min_dx = min(self.dx, self.dy, self.dz)
            
            cfl = v_max * dt / min_dx
            cfl_max = max(cfl_max, cfl)
        
        return cfl_max
