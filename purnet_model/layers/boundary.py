"""
边界条件处理层
施加各类边界条件
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple, List


class BoundaryConditionLayer(nn.Module):
    """
    边界条件处理层
    
    支持的边界类型：
    - no_flow: 无流边界
    - dirichlet: 定压边界
    - neumann: 定流边界
    - mixed: 混合边界
    """
    
    def __init__(self, nx: int, ny: int, nz: int):
        """
        Args:
            nx, ny, nz: 网格数
        """
        super().__init__()
        self.nx = nx
        self.ny = ny
        self.nz = nz
        
        # 预计算边界索引
        self._precompute_boundary_indices()
    
    def _precompute_boundary_indices(self):
        """预计算各面边界网格索引"""
        n_cells = self.nx * self.ny * self.nz

        # 六个面
        self.boundary_faces = {
            'x_minus': [],   # i=0
            'x_plus': [],    # i=nx-1
            'y_minus': [],   # j=0
            'y_plus': [],    # j=ny-1
            'z_minus': [],   # k=0
            'z_plus': []     # k=nz-1
        }
        
        for k in range(self.nz):
            for j in range(self.ny):
                for i in range(self.nx):
                    idx = k * self.nx * self.ny + j * self.nx + i
                    
                    if i == 0:
                        self.boundary_faces['x_minus'].append(idx)
                    if i == self.nx - 1:
                        self.boundary_faces['x_plus'].append(idx)
                    if j == 0:
                        self.boundary_faces['y_minus'].append(idx)
                    if j == self.ny - 1:
                        self.boundary_faces['y_plus'].append(idx)
                    if k == 0:
                        self.boundary_faces['z_minus'].append(idx)
                    if k == self.nz - 1:
                        self.boundary_faces['z_plus'].append(idx)
        
        # 转换为Tensor
        for face in self.boundary_faces:
            self.register_buffer(
                f'{face}_indices',
                torch.tensor(self.boundary_faces[face], dtype=torch.long)
            )
    
    def forward(self, P: torch.Tensor, T: dict, q: torch.Tensor,
                boundary_config: Dict[str, Dict]) -> Tuple[torch.Tensor, dict]:
        """
        施加边界条件
        
        Args:
            P: 压力场 [Nx, Ny, Nz]
            T: 传导率字典
            q: 源汇项 [Nx, Ny, Nz]
            boundary_config: 边界配置
                {
                    'x_minus': {'type': 'dirichlet', 'value': 25.0},
                    'x_plus': {'type': 'no_flow'},
                    ...
                }
        
        Returns:
            P_modified: 修正后的压力场
            T_modified: 修正后的传导率字典
        """
        P_modified = P.clone()
        T_modified = T.copy()
        q_modified = q.clone()
        
        # 处理每个面
        for face, config in boundary_config.items():
            boundary_type = config.get('type', 'no_flow')
            boundary_value = config.get('value', 0.0)
            
            if boundary_type == 'no_flow':
                P_modified = self._apply_no_flow(P_modified, face)
            elif boundary_type == 'dirichlet':
                P_modified = self._apply_dirichlet(P_modified, face, boundary_value)
            elif boundary_type == 'neumann':
                q_modified = self._apply_neumann(q_modified, face, boundary_value, T_modified)
            elif boundary_type == 'mixed':
                P_modified, q_modified = self._apply_mixed(P_modified, q_modified, face, config, T_modified)
        
        return P_modified, {'T': T_modified, 'q': q_modified}
    
    def _apply_no_flow(self, P: torch.Tensor, face: str) -> torch.Tensor:
        """施加无流边界"""
        P_modified = P.clone()
        indices = getattr(self, f'{face}_indices')
        
        # 无流边界不需要修改压力值
        # 传导率在边界处会自然为零
        
        return P_modified
    
    def _apply_dirichlet(self, P: torch.Tensor, face: str, value: float) -> torch.Tensor:
        """施加定压边界"""
        P_modified = P.clone()
        indices = getattr(self, f'{face}_indices')
        
        # 将边界网格压力设为定值
        P_flat = P_modified.view(-1)
        P_flat[indices] = value
        P_modified = P_flat.view(self.nx, self.ny, self.nz)
        
        return P_modified
    
    def _apply_neumann(self, q: torch.Tensor, face: str, value: float, T: dict) -> torch.Tensor:
        """施加定流边界"""
        q_modified = q.clone()
        indices = getattr(self, f'{face}_indices')
        
        # 在边界网格添加源汇项
        q_flat = q_modified.view(-1)
        q_flat[indices] = value
        q_modified = q_flat.view(self.nx, self.ny, self.nz)
        
        return q_modified
    
    def _apply_mixed(self, P: torch.Tensor, q: torch.Tensor, face: str,
                    config: Dict, T: dict) -> Tuple[torch.Tensor, torch.Tensor]:
        """施加混合边界条件（Robin边界条件）"""
        # Robin边界: a·P + b·∂P/∂n = c
        a = config.get('a', 1.0)
        b = config.get('b', 0.0)
        c = config.get('c', 0.0)
        
        P_modified = P.clone()
        q_modified = q.clone()
        indices = getattr(self, f'{face}_indices')
        
        # 简化处理：使用等效源汇项
        q_flat = q_modified.view(-1)
        q_flat[indices] = (c - a * P.view(-1)[indices]) / (b + 1e-10)
        q_modified = q_flat.view(self.nx, self.ny, self.nz)
        
        return P_modified, q_modified


class WellBoundaryCondition(nn.Module):
    """
    井边界条件 — Peaceman 等效井径模型 (Paper §3.6, Eq.18)

    q_l = WI × λ × (P_block - P_wf)
    WI = 2π × K × h / (ln(r_e/r_w) + s)
    r_e = 0.2 × sqrt(dx² + dy²)
    其中表皮系数 s 为可学习参数
    """

    def __init__(self, nx: int, ny: int, nz: int, dx: float, dy: float, dz: float,
                 learnable_skin: bool = True):
        super().__init__()
        self.nx, self.ny, self.nz = nx, ny, nz
        self.dx, self.dy, self.dz = dx, dy, dz
        self.volume = dx * dy * dz

        # 等效井半径 (Peaceman 1983)
        self.r_e = 0.2 * (self.dx**2 + self.dy**2)**0.5
        self.r_w = 0.1          # 井筒半径 (m)
        self.h = self.dz * 2.0   # 有效穿透厚度 (~2 layers)

        # ★ 可学习表皮系数 (Skin factor)
        if learnable_skin:
            self.skin = nn.Parameter(torch.tensor(2.0))
        else:
            self.register_buffer('skin', torch.tensor(2.0))

    def forward(self, q: torch.Tensor, wells: List[Dict],
                P: Optional[torch.Tensor] = None,
                K_block: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        施加井边界条件 (支持定产和定压模式)

        Args:
            q: 源汇项 [Nx, Ny, Nz]
            wells: 井列表 [{'type','i','j','k','rate'|'bhp'}]
            P: 当前压力场 [Nx, Ny, Nz] (定压模式需要)
            K_block: 渗透率 [Nx, Ny, Nz, 3] (定压模式需要)
        Returns:
            q_modified: 修正后的源汇项
        """
        q_modified = q.clone()
        for well in wells:
            w_type = well.get('type', 'production')
            i, j, k = well['i'], well['j'], well['k']

            if w_type in ('injection', 'production') and 'rate' in well:
                # 定产模式：直接设置 q
                rate = well['rate']
                q_modified[i, j, k] = rate if w_type == 'injection' else -abs(rate)

            elif 'bhp' in well and P is not None and K_block is not None:
                # 定压模式：Peaceman 井模型
                P_bhp = well['bhp']
                P_block = P[i, j, k]
                Kx = K_block[i, j, k, 0]  # mD

                # 井指数 WI = 2π·K·h / (ln(r_e/r_w) + s)
                ln_re_rw = torch.log(torch.tensor(self.r_e / self.r_w, device=q.device))
                WI = 2.0 * torch.pi * Kx * self.h / (ln_re_rw + self.skin)

                # 流度 λ ≈ K / μ (简化: 使用 Darcy 常数转换)
                mu_default = 1.0  # cP
                mobility = Kx / mu_default * 0.08528  # Darcy 常数

                # q = WI × λ × (P_block - P_bhp) [m³/day]
                q_rate = WI * mobility * (P_block - P_bhp)
                q_modified[i, j, k] = q_rate

        return q_modified


class DynamicBoundaryCondition(nn.Module):
    """
    动态边界条件
    
    边界值随时间或压力变化
    """
    
    def __init__(self, nx: int, ny: int, nz: int):
        super().__init__()
        self.nx = nx
        self.ny = ny
        self.nz = nz
        
        # 可学习的边界值参数
        self.boundary_pressure_decay = nn.Parameter(torch.tensor(0.001))  # [1/day]
        self.boundary_pressure_initial = nn.Parameter(torch.tensor(25.0))  # [MPa]
    
    def forward(self, boundary_config: Dict[str, Dict], t: float,
                P_average: Optional[float] = None) -> Dict[str, Dict]:
        """
        更新动态边界条件
        
        Args:
            boundary_config: 边界配置
            t: 时间
            P_average: 平均压力
        
        Returns:
            updated_config: 更新后的边界配置
        """
        updated_config = boundary_config.copy()
        
        for face, config in boundary_config.items():
            if config.get('type') == 'dirichlet':
                # 时间衰减
                P_boundary = self.boundary_pressure_initial * \
                            torch.exp(-self.boundary_pressure_decay * t)
                
                # 或基于压力反馈
                if P_average is not None:
                    P_boundary = 0.5 * P_boundary + 0.5 * P_average
                
                updated_config[face]['value'] = P_boundary.item()
        
        return updated_config
