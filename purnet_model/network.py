"""
PUR-Net: Physics-Unfolding Reservoir Network
完整的油藏模拟神经网络
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, List

from .layers.calculation import ReservoirCalculationLayer, MultiStepCalculationLayer
from .layers.boundary import DynamicBoundaryCondition
from .utils import (
    initialize_permeability_field, initialize_porosity_field,
    initialize_pressure_field, initialize_saturation_field,
    kr_o_corey, kr_w_corey, kr_g_corey
)


class PURNetwork(nn.Module):
    """
    Physics-Unfolding Reservoir Network
    
    完整的油藏数值模拟神经网络
    
    网络结构：
    - 输入：t时刻全场状态 (P, S_o, S_w, S_g)
    - 隐藏层：N_layers个物理计算层
    - 输出：t+N*dt时刻全场状态
    
    物理映射：
    - 每层 = 一次全场有限差分计算
    - 每个卷积核 = 有限差分算子
    - 权重 = 地质参数
    """
    
    def __init__(self, nx: int, ny: int, nz: int,
                 dx: float, dy: float, dz: float,
                 n_layers: int = 10,
                 geological_params: Optional[Dict] = None,
                 boundary_config: Optional[Dict] = None,
                 wells: Optional[List] = None,
                 use_gravity: bool = True,
                 adaptive_saturation: bool = True,
                 learnable_params: bool = True):
        """
        Args:
            nx, ny, nz: 网格数
            dx, dy, dz: 网格尺寸 [m]
            n_layers: 网络层数（时间步数）
            geological_params: 地质参数 {
                'K': 渗透率场 [Nx, Ny, Nz, 3],
                'phi': 孔隙度场 [Nx, Ny, Nz]
            }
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
        self.n_layers = n_layers
        self.use_gravity = use_gravity
        self.adaptive_saturation = adaptive_saturation
        self.learnable_params = learnable_params
        
        # 初始化地质参数
        if geological_params is None:
            K_log = initialize_permeability_field(nx, ny, nz)
            phi = initialize_porosity_field(nx, ny, nz)
            geological_params = {'K_log': K_log, 'phi': phi}
        elif 'K_log' not in geological_params and 'K' in geological_params:
            # 兼容旧的线性 K 参数
            K_lin = geological_params.pop('K')
            geological_params['K_log'] = torch.log(K_lin + 1e-10)

        # ★ K 以 log 空间存储（梯度均匀，参数更新 = 乘法变化）
        self.K_log = nn.Parameter(geological_params.get('K_log',
            initialize_permeability_field(nx, ny, nz)), requires_grad=learnable_params)
        self.phi = nn.Parameter(geological_params.get('phi',
            initialize_porosity_field(nx, ny, nz)), requires_grad=learnable_params)
        
        # 边界条件
        if boundary_config is None:
            boundary_config = {
                'x_minus': {'type': 'no_flow'},
                'x_plus': {'type': 'no_flow'},
                'y_minus': {'type': 'no_flow'},
                'y_plus': {'type': 'no_flow'},
                'z_minus': {'type': 'no_flow'},
                'z_plus': {'type': 'no_flow'}
            }
        self.boundary_config = boundary_config
        
        # 井
        if wells is None:
            wells = []
        # 获取 device（从 K 参数推断）
        device = geological_params['K_log'].device if geological_params is not None else torch.device('cpu')
        if wells:
            self.register_buffer('wells', torch.tensor(wells, device=device))
        else:
            self.register_buffer('wells', torch.empty(0, device=device))
        
        # 创建物理计算层
        self.calculation_layers = nn.ModuleList()
        for layer_idx in range(n_layers):
            layer = ReservoirCalculationLayer(
                nx=nx, ny=ny, nz=nz,
                dx=dx, dy=dy, dz=dz,
                phi=self.phi,
                boundary_config=boundary_config,
                wells=wells,
                use_gravity=use_gravity,
                adaptive_saturation=adaptive_saturation,
                learnable_params=learnable_params
            )
            self.calculation_layers.append(layer)
        
        # 动态边界条件
        self.dynamic_boundary = DynamicBoundaryCondition(nx, ny, nz)
        
        # 可学习的全局参数
        if learnable_params:
            self.time_step = nn.Parameter(torch.tensor(1.0))  # [day]
        else:
            self.register_buffer('time_step', torch.tensor(1.0))
    
    def forward(self, initial_state: dict, n_steps: Optional[int] = None,
                q_time_series: Optional[torch.Tensor] = None) -> dict:
        """
        前向传播：模拟油藏流动

        Args:
            initial_state: 初始状态 {
                'P': 压力 [Nx, Ny, Nz],
                'S_o': 油饱和度 [Nx, Ny, Nz],
                'S_w': 水饱和度 [Nx, Ny, Nz],
                'S_g': 气饱和度 [Nx, Ny, Nz],
                'q': 源汇项 [Nx, Ny, Nz] (可选)
            }
            n_steps: 模拟步数（默认使用n_layers）
            q_time_series: 时间变化的源汇项 [Nx, Ny, Nz, n_steps] （可选）
               如果提供，每个时间步会用对应的 q 替代初始的 q

        Returns:
            final_state: 最终状态 {
                'P', 'S_o', 'S_w', 'S_g', 'q',
                'history': 状态历史列表
            }
        """
        if n_steps is None:
            n_steps = self.n_layers

        # 确定设备（从已有参数推断）
        device = self.K_log.device

        # 初始化状态
        current_state = {
            'P': initial_state.get('P', torch.full((self.nx, self.ny, self.nz), 25.0, device=device)),
            'S_o': initial_state.get('S_o', torch.full((self.nx, self.ny, self.nz), 0.8, device=device)),
            'S_w': initial_state.get('S_w', torch.full((self.nx, self.ny, self.nz), 0.2, device=device)),
            'S_g': initial_state.get('S_g', torch.zeros(self.nx, self.ny, self.nz, device=device)),
            'q': initial_state.get('q', torch.zeros(self.nx, self.ny, self.nz, device=device))
        }

        # 记录历史
        history = [current_state.copy()]

        # 时间步进
        dt = self.time_step

        # ★ K 从 log 空间转为线性空间
        K_linear = torch.exp(self.K_log)

        for step in range(min(n_steps, self.n_layers)):
            # ★ 更新时间变化的源汇项
            if q_time_series is not None and step < q_time_series.shape[-1]:
                current_state['q'] = q_time_series[..., step].to(device)

            # 更新动态边界条件
            t = step * dt.item()
            P_average = torch.mean(current_state['P'])
            boundary_values = self.dynamic_boundary(
                self.boundary_config, t, P_average
            )

            # 执行物理计算（传入 exp(K_log) = 线性 K 和 phi）
            current_state = self.calculation_layers[step](
                current_state, dt, K_linear, self.phi, boundary_values
            )

            # 记录历史
            history.append(current_state.copy())

        # 添加历史到最终状态
        final_state = current_state.copy()
        final_state['history'] = history

        return final_state
    
    def predict_well_production(self, state: dict, well_locations: List[tuple]) -> dict:
        """
        预测井产量
        
        Args:
            state: 当前状态
            well_locations: 井位置列表 [(i, j, k), ...]
        
        Returns:
            production: 产量字典 {
                'oil_rate': [m³/day],
                'water_rate': [m³/day],
                'gas_rate': [m³/day],
                'pressure': [MPa]
            }
        """
        production = {
            'oil_rate': [],
            'water_rate': [],
            'gas_rate': [],
            'pressure': []
        }
        
        for i, j, k in well_locations:
            # 提取井网格的饱和度
            S_o = state['S_o'][i, j, k].item()
            S_w = state['S_w'][i, j, k].item()
            S_g = state['S_g'][i, j, k].item()
            P = state['P'][i, j, k].item()
            
            # 简化的产量计算（需要更精确的井模型）
            q_total = state.get('q', torch.zeros_like(state['P']))[i, j, k].item()
            
            production['oil_rate'].append(abs(q_total) * S_o)
            production['water_rate'].append(abs(q_total) * S_w)
            production['gas_rate'].append(abs(q_total) * S_g)
            production['pressure'].append(P)
        
        return production
    
    def compute_total_mass(self, state: dict) -> float:
        """
        计算总质量（质量守恒检查）
        
        Args:
            state: 当前状态
        
        Returns:
            total_mass: 总质量 [kg]
        """
        rho_o = 800.0  # [kg/m³]
        rho_w = 1000.0  # [kg/m³]
        rho_g = 1.0     # [kg/m³]
        
        volume = self.dx * self.dy * self.dz
        
        M_o = rho_o * volume * torch.sum(self.phi * state['S_o'])
        M_w = rho_w * volume * torch.sum(self.phi * state['S_w'])
        M_g = rho_g * volume * torch.sum(self.phi * state['S_g'])
        
        total_mass = (M_o + M_w + M_g).item()
        
        return total_mass
    
    def compute_mass_balance_error(self, state_old: dict, state_new: dict, dt: float) -> float:
        """
        计算质量守恒误差
        
        Args:
            state_old: 旧状态
            state_new: 新状态
            dt: 时间步长 [day]
        
        Returns:
            error: 相对误差
        """
        M_old = self.compute_total_mass(state_old)
        M_new = self.compute_total_mass(state_new)
        
        # 源汇项
        q_total = torch.sum(state_old.get('q', torch.zeros_like(state_old['P'])))
        M_source = abs(q_total) * dt * 800.0  # 简化
        
        error = abs((M_old + M_source) - M_new) / (M_old + 1e-10)
        
        return error.item()
    
    def get_geological_parameters(self) -> dict:
        """
        获取当前地质参数
        
        Returns:
            params: {
                'K': 渗透率场,
                'phi': 孔隙度场
            }
        """
        return {
            'K': torch.exp(self.K_log).data.clone(),  # 返回线性 K
            'phi': self.phi.data.clone()
        }
    
    def set_geological_parameters(self, K: torch.Tensor, phi: torch.Tensor):
        """
        设置地质参数
        
        Args:
            K: 渗透率场 [Nx, Ny, Nz, 3]
            phi: 孔隙度场 [Nx, Ny, Nz]
        """
        with torch.no_grad():
            self.K_log.data = torch.log(K + 1e-10)  # 线性→log 空间
            self.phi.data = phi
    
    def get_layer_parameters(self, layer_idx: int) -> dict:
        """
        获取指定层的参数
        
        Args:
            layer_idx: 层索引
        
        Returns:
            params: 层参数字典
        """
        if layer_idx < 0 or layer_idx >= self.n_layers:
            raise IndexError(f"Layer index {layer_idx} out of range [0, {self.n_layers-1}]")
        
        layer = self.calculation_layers[layer_idx]
        
        params = {
            'transmissibility_params': {
                'K_correction': layer.transmissibility_calculator.trans_x.K_correction.data.clone(),
                'kr_o_end': layer.transmissibility_calculator.trans_x.kr_o_end.data.clone(),
                'kr_w_end': layer.transmissibility_calculator.trans_x.kr_w_end.data.clone(),
                'kr_g_end': layer.transmissibility_calculator.trans_x.kr_g_end.data.clone(),
            },
            'pressure_params': {
                'C': layer.pressure_solver.solver_oil.C.data.clone(),
            },
            'velocity_params': {
                'mu_o_base': layer.velocity_calculator.velocity_calculator.mu_o_base.data.clone(),
                'mu_w_base': layer.velocity_calculator.velocity_calculator.mu_w_base.data.clone(),
                'mu_g_base': layer.velocity_calculator.velocity_calculator.mu_g_base.data.clone(),
            },
            'saturation_params': {
                'artificial_diffusion': layer.saturation_updater.explicit_updater.artificial_diffusion.data.clone(),
                'dt_scaling': layer.dt_scaling.data.clone(),
            }
        }
        
        return params
    
    def compute_permeability_field(self) -> torch.Tensor:
        """
        计算等效渗透率场
        
        Returns:
            K_eff: 等效渗透率 [Nx, Ny, Nz, 3]
        """
        return torch.exp(self.K_log).data.clone()  # 返回线性 K
    
    def compute_porosity_field(self) -> torch.Tensor:
        """
        计算孔隙度场
        
        Returns:
            phi: 孔隙度场 [Nx, Ny, Nz]
        """
        return self.phi.data.clone()
    
    def compute_transmissibility_field(self, state: dict) -> dict:
        """
        计算全场传导率场
        
        Args:
            state: 当前状态
        
        Returns:
            T: 传导率场字典
        """
        P = state['P']
        S_o = state['S_o']
        S_w = state['S_w']
        S_g = state['S_g']
        
        # 计算粘度
        from .utils import mu_oil, mu_water, mu_gas
        mu_o = mu_oil(P)
        mu_w = mu_water(P)
        mu_g = mu_gas(P)
        
        # 计算传导率
        T = self.calculation_layers[0].transmissibility_calculator(
            K=torch.exp(self.K_log), mu_o=mu_o, mu_w=mu_w, mu_g=mu_g,
            S_o=S_o, S_w=S_w, S_g=S_g
        )
        
        return T


class PURNetworkEnsemble(nn.Module):
    """
    PUR-Net 集成模型
    
    使用多个PUR-Net进行不确定性量化
    """
    
    def __init__(self, n_models: int = 5, **kwargs):
        """
        Args:
            n_models: 模型数量
            **kwargs: 传递给PURNetwork的参数
        """
        super().__init__()
        self.n_models = n_models
        
        # 创建多个模型
        self.models = nn.ModuleList([
            PURNetwork(**kwargs) for _ in range(n_models)
        ])
    
    def forward(self, initial_state: dict, n_steps: Optional[int] = None) -> dict:
        """
        集成预测
        
        Returns:
            results: {
                'mean': 均值预测,
                'std': 标准差,
                'min': 最小值,
                'max': 最大值,
                'predictions': 所有模型的预测
            }
        """
        predictions = []
        
        for model in self.models:
            pred = model(initial_state, n_steps)
            predictions.append(pred)
        
        # 计算统计量
        results = self._compute_statistics(predictions)
        
        return results
    
    def _compute_statistics(self, predictions: list) -> dict:
        """计算预测统计量"""
        # 提取所有预测的压力和饱和度
        P_list = [pred['P'] for pred in predictions]
        S_o_list = [pred['S_o'] for pred in predictions]
        S_w_list = [pred['S_w'] for pred in predictions]
        S_g_list = [pred['S_g'] for pred in predictions]
        
        # 堆叠
        P_stack = torch.stack(P_list, dim=0)
        S_o_stack = torch.stack(S_o_list, dim=0)
        S_w_stack = torch.stack(S_w_list, dim=0)
        S_g_stack = torch.stack(S_g_list, dim=0)
        
        # 计算统计量
        results = {
            'mean': {
                'P': P_stack.mean(dim=0),
                'S_o': S_o_stack.mean(dim=0),
                'S_w': S_w_stack.mean(dim=0),
                'S_g': S_g_stack.mean(dim=0),
            },
            'std': {
                'P': P_stack.std(dim=0),
                'S_o': S_o_stack.std(dim=0),
                'S_w': S_w_stack.std(dim=0),
                'S_g': S_g_stack.std(dim=0),
            },
            'min': {
                'P': P_stack.min(dim=0)[0],
                'S_o': S_o_stack.min(dim=0)[0],
                'S_w': S_w_stack.min(dim=0)[0],
                'S_g': S_g_stack.min(dim=0)[0],
            },
            'max': {
                'P': P_stack.max(dim=0)[0],
                'S_o': S_o_stack.max(dim=0)[0],
                'S_w': S_w_stack.max(dim=0)[0],
                'S_g': S_g_stack.max(dim=0)[0],
            },
            'predictions': predictions
        }
        
        return results
