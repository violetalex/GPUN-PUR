"""
完整的物理计算层
整合所有物理计算步骤：传导率→压力→速度→饱和度
"""

import torch
import torch.nn as nn
from typing import Dict, Optional

from .transmissibility import FullTransmissibilityCalculator
from .pressure_solver import MultiPhasePressureSolver
from .velocity import VelocityCalculatorWithGravity, VelocityPostProcessor
from .saturation import AdaptiveSaturationUpdater
from .boundary import BoundaryConditionLayer, WellBoundaryCondition
from ..utils import (
    mu_oil, mu_water, mu_gas,
    normalize_saturations, clamp_saturations
)


class ReservoirCalculationLayer(nn.Module):
    """
    完整的油藏物理计算层
    
    对应一个时间步或迭代步的完整物理计算过程：
    1. 计算传导率
    2. 求解压力方程
    3. 计算速度场
    4. 更新饱和度
    
    神经网络映射：
    - 输入：t时刻状态
    - 输出：t+dt时刻状态
    - 每个子操作：一个子层
    """
    
    def __init__(self, nx: int, ny: int, nz: int,
                 dx: float, dy: float, dz: float,
                 phi: torch.Tensor,
                 boundary_config: Optional[Dict] = None,
                 wells: Optional[list] = None,
                 use_gravity: bool = True,
                 adaptive_saturation: bool = True,
                 learnable_params: bool = True):
        """
        Args:
            nx, ny, nz: 网格数
            dx, dy, dz: 网格尺寸 [m]
            phi: 孔隙度场 [Nx, Ny, Nz]
            boundary_config: 边界条件配置
            wells: 井列表
            use_gravity: 是否考虑重力
            adaptive_saturation: 是否使用自适应饱和度更新
            learnable_params: 是否启用可学习参数
        """
        super().__init__()
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.dx = dx
        self.dy = dy
        self.dz = dz
        self.use_gravity = use_gravity
        self.adaptive_saturation = adaptive_saturation
        
        # 传导率计算器
        self.transmissibility_calculator = FullTransmissibilityCalculator(
            nx, ny, nz, dx, dy, dz, learnable_correction=learnable_params
        )
        
        # 压力求解器
        self.pressure_solver = MultiPhasePressureSolver(
            nx, ny, nz, phi, dx, dy, dz,
            max_iterations=50, tolerance=1e-6   # Paper: CG=50 fixed iterations
        )
        
        # 速度计算器
        if use_gravity:
            self.velocity_calculator = VelocityCalculatorWithGravity(
                nx, ny, nz, dx, dy, dz,
                g=9.81, learnable_density=learnable_params
            )
        else:
            from .velocity import VelocityConv3d
            self.velocity_calculator = VelocityConv3d(
                nx, ny, nz, dx, dy, dz,
                learnable_viscosity=learnable_params
            )
        
        # 速度后处理器
        self.velocity_postprocessor = VelocityPostProcessor(nx, ny, nz, dx, dy, dz)
        
        # 饱和度更新器
        self.saturation_updater = AdaptiveSaturationUpdater(
            nx, ny, nz, phi, dx, dy, dz,
            cfl_threshold=0.5
        )
        
        # 边界条件处理
        if boundary_config is None:
            boundary_config = {
                'x_minus': {'type': 'no_flow'},
                'x_plus': {'type': 'no_flow'},
                'y_minus': {'type': 'no_flow'},
                'y_plus': {'type': 'no_flow'},
                'z_minus': {'type': 'no_flow'},
                'z_plus': {'type': 'no_flow'}
            }

        self.boundary_handler = BoundaryConditionLayer(nx, ny, nz)
        self.boundary_config = boundary_config
        
        # 井处理
        if wells is not None:
            self.well_handler = WellBoundaryCondition(nx, ny, nz, dx, dy, dz)
            if isinstance(wells, list):
                self.register_buffer('wells', torch.tensor(wells) if len(wells) > 0 else torch.tensor([]))
            else:
                self.register_buffer('wells', wells)
        else:
            self.well_handler = None
            self.register_buffer('wells', torch.tensor([]))
        
        # 可学习的时间步长缩放因子
        if learnable_params:
            self.dt_scaling = nn.Parameter(torch.tensor(1.0))
        else:
            self.register_buffer('dt_scaling', torch.tensor(1.0))

        # ★ 论文可训练参数: 残余油/束缚水饱和度 (在传导率和速度计算中使用)
        self.Sor = nn.Parameter(torch.tensor(0.2)) if learnable_params else torch.tensor(0.2)
        self.Swir = nn.Parameter(torch.tensor(0.2)) if learnable_params else torch.tensor(0.2)
    
    def forward(self, state: dict, dt: float,
                K: torch.Tensor, phi: torch.Tensor,
                boundary_values: Optional[Dict] = None) -> dict:
        """
        执行完整的物理计算

        Args:
            state: t时刻状态 {
                'P': 压力 [Nx, Ny, Nz],
                'S_o': 油饱和度 [Nx, Ny, Nz],
                'S_w': 水饱和度 [Nx, Ny, Nz],
                'S_g': 气饱和度 [Nx, Ny, Nz],
                'q': 源汇项 [Nx, Ny, Nz] (可选)
            }
            dt: 时间步长 [day]
            K: 渗透率场 [Nx, Ny, Nz, 3] — 从外部传入（可学习参数）
            phi: 孔隙度场 [Nx, Ny, Nz] — 从外部传入（可学习参数）
            boundary_values: 边界值更新（可选）

        Returns:
            new_state: t+dt时刻状态 {
                'P', 'S_o', 'S_w', 'S_g', 'q'
            }
        """
        # 更新子模块中的 phi 引用（确保 .to(device) 后仍有效）
        self.pressure_solver.update_phi(phi)
        self.saturation_updater.update_phi(phi)

        # 提取状态变量
        P = state['P']
        S_o = state['S_o']
        S_w = state['S_w']
        S_g = state['S_g']
        q = state.get('q', torch.zeros_like(P))

        # 应用时间步长缩放
        dt_effective = dt * self.dt_scaling

        # === 步骤1：计算传导率 ===
        # 计算粘度
        mu_o = mu_oil(P)
        mu_w = mu_water(P)
        mu_g = mu_gas(P)

        # 计算传导率场（使用传入的K）
        T = self.transmissibility_calculator(
            K=K,
            mu_o=mu_o, mu_w=mu_w, mu_g=mu_g,
            S_o=S_o, S_w=S_w, S_g=S_g
        )

        # === 步骤2：施加边界条件 ===
        if boundary_values is not None:
            P, boundary_modified = self.boundary_handler(
                P, T, q, boundary_values
            )
            q = boundary_modified['q']

        # === 步骤3：求解压力方程 ===
        P_new = self.pressure_solver(
            T=T,
            P_old=P,
            dt=dt_effective,
            S_o=S_o, S_w=S_w, S_g=S_g,
            q_o=q, q_w=q, q_g=q,  # 源汇项：所有相使用总源汇
            boundary_type=self.boundary_config.get('x_minus', {}).get('type', 'no_flow')
        )

        # === 步骤4：计算速度场 ===
        # 使用传入的渗透率场 K
        if self.use_gravity:
            velocity = self.velocity_calculator(
                P=P_new,
                K=K,
                S_o=S_o, S_w=S_w, S_g=S_g
            )
        else:
            velocity = self.velocity_calculator(
                P=P_new,
                K=K,
                S_o=S_o, S_w=S_w, S_g=S_g
            )

        # 速度后处理
        velocity = self.velocity_postprocessor(velocity)

        # === 步骤5：更新饱和度 ===
        # 准备源汇项字典
        q_dict = {
            'q_o': q * S_o,  # 简化分配
            'q_w': q * S_w,
            'q_g': q * S_g
        }

        S_new = self.saturation_updater(
            S_old={'S_o': S_o, 'S_w': S_w, 'S_g': S_g},
            velocity=velocity,
            q=q_dict,
            dt=dt_effective
        )
        
        # === 步骤6：检查质量守恒 ===
        mass_balance = self._check_mass_conservation(
            {'P': P, 'S_o': S_o, 'S_w': S_w, 'S_g': S_g, 'q': q},
            {'P': P_new, 'S_o': S_new['S_o'], 'S_w': S_new['S_w'], 'S_g': S_new['S_g'], 'q': q},
            dt_effective
        )
        
        # 组装新状态
        new_state = {
            'P': P_new,
            'S_o': S_new['S_o'],
            'S_w': S_new['S_w'],
            'S_g': S_new['S_g'],
            'q': q,
            'mass_balance_error': mass_balance
        }
        
        return new_state
    
    def _check_mass_conservation(self, state_old: dict, state_new: dict, dt: float) -> float:
        """
        检查质量守恒
        
        Args:
            state_old: 旧状态
            state_new: 新状态
            dt: 时间步长
        
        Returns:
            error: 质量守恒误差
        """
        # 计算总质量
        M_old = self._compute_total_mass(state_old)
        M_new = self._compute_total_mass(state_new)
        
        # 计算注入/产出质量
        M_source = torch.sum(state_old['q']) * dt
        
        # 质量守恒误差
        error = torch.abs((M_old + M_source) - M_new) / (M_old + 1e-10)
        
        return error.item()
    
    def _compute_total_mass(self, state: dict) -> float:
        """计算总质量"""
        # 简化：假设密度为常数
        rho = 800.0  # [kg/m³]
        phi = 1.0    # 需要获取实际孔隙度
        volume = self.nx * self.dx * self.ny * self.dy * self.nz * self.dz
        
        S_total = state['S_o'] + state['S_w'] + state['S_g']
        M = rho * phi * volume * torch.mean(S_total)
        
        return M.item()


class MultiStepCalculationLayer(nn.Module):
    """
    多步计算层
    
    执行多个时间步的物理计算
    """
    
    def __init__(self, nx: int, ny: int, nz: int,
                 dx: float, dy: float, dz: float,
                 phi: torch.Tensor, K: torch.Tensor,
                 n_steps: int = 10,
                 boundary_config: Optional[Dict] = None,
                 wells: Optional[list] = None):
        """
        Args:
            nx, ny, nz: 网格数
            dx, dy, dz: 网格尺寸
            phi: 孔隙度场
            K: 渗透率场
            n_steps: 计算步数
            boundary_config: 边界条件
            wells: 井列表
        """
        super().__init__()
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.n_steps = n_steps
        
        # 创建多个计算层
        self.calculation_layers = nn.ModuleList()
        for step in range(n_steps):
            layer = ReservoirCalculationLayer(
                nx, ny, nz, dx, dy, dz,
                phi, K,
                boundary_config=boundary_config,
                wells=wells,
                use_gravity=True,
                adaptive_saturation=True
            )
            self.calculation_layers.append(layer)
    
    def forward(self, initial_state: dict, dt: float,
                K: torch.Tensor, phi: torch.Tensor,
                boundary_values: Optional[Dict] = None) -> list:
        """
        执行多步计算

        Args:
            initial_state: 初始状态
            dt: 每步时间步长
            K: 渗透率场
            phi: 孔隙度场
            boundary_values: 边界值更新

        Returns:
            history: 状态历史列表 [state_0, state_1, ..., state_n]
        """
        history = []
        current_state = initial_state

        for step, layer in enumerate(self.calculation_layers):
            # 执行单步计算
            current_state = layer(current_state, dt, K, phi, boundary_values)
            history.append(current_state)

        return history
