"""
压力方程求解器层
求解质量守恒方程的线性方程组
"""

import torch
import torch.nn as nn
import torch.sparse
from typing import Tuple, Optional

from ..utils import mu_oil, mu_water, mu_gas


class PressureEquationSolver(nn.Module):
    """
    压力方程求解器
    
    物理意义：
    - 求解压力方程: ∇·(T·∇P) + q = φ·C·∂P/∂t
    - 离散化: Σ_j T_ij×(P_j - P_i) + q_i = φ_i·V_i·C_i×(P_i_new - P_i_old)/dt
    
    神经网络映射：
    - 权重：传导率矩阵
    - 偏置：源汇项
    - 求解：共轭梯度法（展开为网络层）
    """
    
    def __init__(self, nx: int, ny: int, nz: int, phi: torch.Tensor,
                 dx: float, dy: float, dz: float,
                 max_iterations: int = 100, tolerance: float = 1e-10,
                 learnable_compressibility: bool = True):
        """
        Args:
            nx, ny, nz: 网格数
            phi: 孔隙度场 [Nx, Ny, Nz]
            dx, dy, dz: 网格尺寸 [m]
            max_iterations: 最大迭代次数
            tolerance: 收敛容差<svg width="20" height="20" viewBox="0 0 20 20" fill="none" xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">
<rect width="20" height="20" fill="url(#pattern0)"/>
<defs>
<pattern id="pattern0" patternContentUnits="objectBoundingBox" width="1" height="1">
<use xlink:href="#image0_34_903" transform="scale(0.03125)"/>
</pattern>
<image id="image0_34_903" width="32" height="32" xlink:href="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAYAAABzenr0AAACEklEQVRYCe2T7UsUURTGz/+RFrJLpSasKKxL2WaFJRj0glJKJFGhCQkSiCAmVBBBBAX1JSjoS/QlehFEREQF6UP9EXNn9mV2dqXa0STpiRm7M4N7V06lzZcd+HFnDvc5z3PPzJD19AnChMI0d7zJevwIYUK5hw8QJpS7fw9hQubd2wgTMifGESZkjo2Cw5fXr7D6+ZPLyuICS8PpS9mRm+BgL85DXuuFAkvD6UvZ4SFwsOfnpD/WC3mWZqu+mcF+pE6dAGVuXAcHe27WD5DPszSqvumL56G3xqFFq6FFdoEyA1fBwZ6dCQSwWBqv77XL7mlFrNY1dYwllLnSBw72zLQfwLJYmnRPF4xkC7R9ezxDaSxXSvf1goM9PRUIkCuvudQDo7Mdoqm+rKk0d1ZK93aDgz016QfImSWaVNdpGMkERG0Ny1iGoFT3GXAoTr73A5impzE6jkE0N0CLVv2RsR/gbCdSDIof3gYCZKEfjkPUR/7KVJq7r8D5FzkU373xAvzQ9X82liHI6DiKLTnZBv1QM769fBEIILYxwPFWGCqOJDa+5L27XbOvz5/tTAA92YIgIh6DOBAtOWEwwM+1NXz/uFSWwsRYiV6OfPNK+sEm6IlGiNh+aL9Pu3mT8xwM4I2izI2zV9VDVSNRF2H9QjsWQJVKVcteOIflO7dYOHtVPVQ1UhX/Z60SoDKBygRCn8AvE5dlMsftgmcAAAAASUVORK5CYII="/>
</defs>
</svg>

            learnable_compressibility: 是否学习压缩系数
        """
        super().__init__()
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.n_cells = nx * ny * nz
        # phi 作为普通属性存储（与父模块共享引用），不注册为 buffer
        # 这样 .to(device) 后需确保引用仍有效
        self.phi_ref = phi
        self.dx = dx
        self.dy = dy
        self.dz = dz
        self.volume = dx * dy * dz
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        
        # 可学习的压缩系数（总压缩系数）
        if learnable_compressibility:
            self.C = nn.Parameter(torch.tensor(1e-4))  # [1/MPa]
        else:
            self.register_buffer('C', torch.tensor(1e-4))

        # 预计算网格索引（CUDA 上不可用，始终在 CPU 上）
        self.register_buffer('neighbor_offsets', torch.zeros(self.n_cells, 6, dtype=torch.long))
        self.register_buffer('valid_neighbors', torch.zeros(self.n_cells, 6, dtype=torch.bool))
        self._precompute_indices()

    def update_phi(self, phi: torch.Tensor):
        """更新 phi 引用（由父模块在 .to(device) 后调用）"""
        self.phi_ref = phi
    
    def _precompute_indices(self):
        """预计算网格索引和邻居关系（原地修改已注册的 buffer）"""
        # 每个网格的6个邻居索引
        # 格式: [grid_index, direction] -> neighbor_index
        # direction: 0=x+, 1=x-, 2=y+, 3=y-, 4=z+, 5=z-

        # 填充已注册的 buffer（不支持 CUDA，始终在 CPU 上）
        offsets = torch.zeros(self.n_cells, 6, dtype=torch.long)
        valid = torch.zeros(self.n_cells, 6, dtype=torch.bool)

        for k in range(self.nz):
            for j in range(self.ny):
                for i in range(self.nx):
                    idx = k * self.nx * self.ny + j * self.nx + i

                    # X+
                    if i < self.nx - 1:
                        offsets[idx, 0] = idx + 1
                        valid[idx, 0] = True

                    # X-
                    if i > 0:
                        offsets[idx, 1] = idx - 1
                        valid[idx, 1] = True

                    # Y+
                    if j < self.ny - 1:
                        offsets[idx, 2] = idx + self.nx
                        valid[idx, 2] = True

                    # Y-
                    if j > 0:
                        offsets[idx, 3] = idx - self.nx
                        valid[idx, 3] = True

                    # Z+
                    if k < self.nz - 1:
                        offsets[idx, 4] = idx + self.nx * self.ny
                        valid[idx, 4] = True

                    # Z-
                    if k > 0:
                        offsets[idx, 5] = idx - self.nx * self.ny
                        valid[idx, 5] = True

        # 复制到已注册的 buffer
        self.neighbor_offsets.copy_(offsets)
        self.valid_neighbors.copy_(valid)
    
    def forward(self, T: dict, P_old: torch.Tensor, q: torch.Tensor, dt: float,
                boundary_type: str = 'no_flow', boundary_values: Optional[dict] = None) -> torch.Tensor:
        """
        求解压力方程
        
        Args:
            T: 传导率字典 {
                'Tx_o', 'Tx_w', 'Tx_g',
                'Ty_o', 'Ty_w', 'Ty_g',
                'Tz_o', 'Tz_w', 'Tz_g'
            }
            P_old: 旧压力场 [Nx, Ny, Nz]
            q: 源汇项 [Nx, Ny, Nz] (正=注入, 负=生产)
            dt: 时间步长 [day]
            boundary_type: 边界类型 ('no_flow', 'dirichlet')
            boundary_values: 边界值字典
        
        Returns:
            P_new: 新压力场 [Nx, Ny, Nz]
        """
        # 计算总传导率（假设单相或等效相）
        T_total = self._compute_total_transmissibility(T)
        
        # 组装稀疏矩阵
        A, b = self._assemble_matrix(T_total, P_old, q, dt)
        
        # 施加边界条件
        A, b = self._apply_boundary_conditions(A, b, boundary_type, boundary_values, P_old)
        
        # 求解线性方程组
        P_new_flat = self._solve_conjugate_gradient(A, b)
        
        # 重塑为3D形状
        P_new = P_new_flat.view(self.nx, self.ny, self.nz)
        
        return P_new
    
    def _compute_total_transmissibility(self, T: dict) -> dict:
        """计算总传导率（各相之和），并展平为 [N_cells, 2]"""
        n_cells = self.nx * self.ny * self.nz
        T_total = {}
        
        for direction in ['Tx', 'Ty', 'Tz']:
            t = (
                T[f'{direction}_o'] +
                T[f'{direction}_w'] +
                T[f'{direction}_g']
            )
            # 展平: [Nx, Ny, Nz, 2] -> [N_cells, 2]
            T_total[direction] = t.reshape(n_cells, 2)
        
        return T_total
    
    def _assemble_matrix(self, T_total: dict, P_old: torch.Tensor, q: torch.Tensor, dt: float) -> Tuple[torch.sparse.FloatTensor, torch.Tensor]:
        """
        组装稀疏矩阵A和右端项b（保持梯度流，不使用 .item()）

        A·P_new = b

        A_ij = -T_ij (i≠j)
        A_ii = Σ_j T_ij + φ·V·C/dt
        b_i = q_i + φ·V·C·P_old_i/dt
        """
        device = P_old.device

        # 展开为1D索引
        Tx = T_total['Tx'].view(-1, 2)  # [N_cells, 2] (plus, minus)
        Ty = T_total['Ty'].view(-1, 2)
        Tz = T_total['Tz'].view(-1, 2)
        P_old_flat = P_old.view(-1)
        q_flat = q.view(-1)
        phi_flat = self.phi_ref.view(-1)

        # ---- 向量化组装对角元素 ----
        # 压力方程: (phi*V*C/dt) * P_new + sum(T_ij * (P_i_new - P_j_new)) = q + (phi*V*C/dt) * P_old
        # A_ii = phi*V*C/dt + sum(T_ij for valid neighbors)  (正定的!)
        # A_ij = -T_ij (i≠j, 负值)
        #
        # 关键: T_sum 必须只对有效邻居方向求和，忽略边界面的传导率
        # 否则边界单元格的对角线会多出无效方向的 T，破坏矩阵一致性
        n_cells = self.n_cells

        # ---- 向量化组装对角元素 ----
        # T_sum = 六个方向上有效邻居的传导率之和（排除无效边界）
        Tx_plus_valid  = Tx[:, 0] * self.valid_neighbors[:, 0].float()
        Tx_minus_valid = Tx[:, 1] * self.valid_neighbors[:, 1].float()
        Ty_plus_valid  = Ty[:, 0] * self.valid_neighbors[:, 2].float()
        Ty_minus_valid = Ty[:, 1] * self.valid_neighbors[:, 3].float()
        Tz_plus_valid  = Tz[:, 0] * self.valid_neighbors[:, 4].float()
        Tz_minus_valid = Tz[:, 1] * self.valid_neighbors[:, 5].float()
        T_sum = Tx_plus_valid + Tx_minus_valid + Ty_plus_valid + Ty_minus_valid + Tz_plus_valid + Tz_minus_valid

        storage = phi_flat * self.volume * self.C / dt
        diag_vals = T_sum + storage  # [N_cells] — 正定矩阵

        # ---- 向量化组装右端项 ----
        b_vals = q_flat + phi_flat * self.volume * self.C * P_old_flat / dt  # [N_cells]

        # ---- 稀疏矩阵索引（保持梯度） ----

        # 对角元素索引和值
        diag_rows = torch.arange(n_cells, device=device, dtype=torch.long)
        diag_cols = torch.arange(n_cells, device=device, dtype=torch.long)

        # 收集所有非对角元素
        all_rows = [diag_rows]
        all_cols = [diag_cols]
        all_vals = [diag_vals]

        # 为每个方向收集非对角元素
        # X+, X-, Y+, Y-, Z+, Z-
        dir_maps = {
            0: (Tx, 0, 1),    # X+: T[idx, 0], neighbor = idx+1
            1: (Tx, 1, -1),   # X-: T[idx, 1], neighbor = idx-1
            2: (Ty, 0, self.nx),     # Y+: T[idx, 0], neighbor = idx+nx
            3: (Ty, 1, -self.nx),    # Y-: T[idx, 1], neighbor = idx-nx
            4: (Tz, 0, self.nx * self.ny),      # Z+: T[idx, 0], neighbor = idx+nx*ny
            5: (Tz, 1, -self.nx * self.ny),     # Z-: T[idx, 1], neighbor = idx-nx*ny
        }

        for dir_idx, (T_comp, col_offset, neighbor_delta) in dir_maps.items():
            # 找出该方向上的有效邻居
            valid_mask = self.valid_neighbors[:, dir_idx]  # [N_cells]
            if valid_mask.sum().item() == 0:
                continue

            valid_indices = torch.where(valid_mask)[0]  # row indices
            neighbor_indices = self.neighbor_offsets[:, dir_idx][valid_mask]  # col indices

            # 获取对应的 T 值，取负（A_ij = -T_ij）
            t_vals = -T_comp[:, col_offset][valid_mask]

            all_rows.append(valid_indices.long())
            all_cols.append(neighbor_indices.long())
            all_vals.append(t_vals)

        # 拼接所有元素
        rows = torch.cat(all_rows)
        cols = torch.cat(all_cols)
        vals = torch.cat(all_vals)

        # 构造稀疏矩阵（保持梯度）
        indices = torch.stack([rows, cols])  # [2, nnz]
        A = torch.sparse_coo_tensor(indices, vals, (n_cells, n_cells),
                                    dtype=torch.float32, device=device).coalesce()

        return A, b_vals
    
    def _direction_to_T(self, dir_idx: int) -> str:
        """将方向索引转换为传导率字典键"""
        mapping = {0: 'Tx', 1: 'Tx', 2: 'Ty', 3: 'Ty', 4: 'Tz', 5: 'Tz'}
        return mapping[dir_idx]
    
    def _apply_boundary_conditions(self, A: torch.sparse.FloatTensor, b: torch.Tensor,
                                   boundary_type: str, boundary_values: Optional[dict],
                                   P_old: torch.Tensor) -> Tuple[torch.sparse.FloatTensor, torch.Tensor]:
        """
        施加边界条件
        
        Args:
            A: 稀疏矩阵
            b: 右端项
            boundary_type: 边界类型
            boundary_values: 边界值
        
        Returns:
            A_modified, b_modified
        """
        if boundary_type == 'no_flow':
            # 无流边界（默认已处理，不需要额外操作）
            return A, b
        
        elif boundary_type == 'dirichlet':
            if boundary_values is None:
                boundary_values = {'P': 25.0}  # 默认定压值
            
            P_boundary = boundary_values.get('P', 25.0)
            
            # 转换为密集格式修改（边界网格数通常较少）
            A_dense = A.to_dense()
            b_modified = b.clone()
            
            # 识别边界网格（简单示例：所有面边界）
            boundary_indices = self._get_boundary_indices()
            
            for idx in boundary_indices:
                # 修改矩阵行为单位向量
                A_dense[idx, :] = 0.0
                A_dense[idx, idx] = 1.0
                
                # 修改右端项
                b_modified[idx] = P_boundary
            
            # 转回稀疏格式
            A_modified = A_dense.to_sparse()
            
            return A_modified, b_modified
        
        else:
            raise ValueError(f"Unknown boundary type: {boundary_type}")
    
    def _get_boundary_indices(self) -> list:
        """获取边界网格索引"""
        boundary_indices = []
        
        for k in range(self.nz):
            for j in range(self.ny):
                for i in range(self.nx):
                    idx = k * self.nx * self.ny + j * self.nx + i
                    
                    # 边界条件
                    if i == 0 or i == self.nx - 1 or \
                       j == 0 or j == self.ny - 1 or \
                       k == 0 or k == self.nz - 1:
                        boundary_indices.append(idx)
        
        return boundary_indices
    
    def _solve_conjugate_gradient(self, A: torch.sparse.FloatTensor, b: torch.Tensor,
                                  x0: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        共轭梯度法求解 A·x = b
        
        Args:
            A: 稀疏矩阵
            b: 右端项
            x0: 初始猜测
        
        Returns:
            x: 解向量
        """
        if x0 is None:
            x = torch.zeros_like(b)
        else:
            x = x0.clone()
        
        r = b - torch.sparse.mm(A, x.unsqueeze(-1)).squeeze()
        p = r.clone()
        rsold = torch.sum(r * r)
        
        for iteration in range(self.max_iterations):
            Ap = torch.sparse.mm(A, p.unsqueeze(-1)).squeeze()
            alpha = rsold / (torch.sum(p * Ap) + 1e-10)
            
            x = x + alpha * p
            r = r - alpha * Ap
            rsnew = torch.sum(r * r)
            
            # 检查收敛
            residual_norm = torch.sqrt(rsnew)
            if residual_norm < self.tolerance:
                break
            
            p = r + (rsnew / (rsold + 1e-10)) * p
            rsold = rsnew
        
        return x


class MultiPhasePressureSolver(nn.Module):
    """
    多相压力求解器
    
    考虑多相流动的压力方程求解
    """
    
    def __init__(self, nx: int, ny: int, nz: int, phi: torch.Tensor,
                 dx: float, dy: float, dz: float,
                 max_iterations: int = 100, tolerance: float = 1e-10):
        super().__init__()
        self.nx = nx
        self.ny = ny
        self.nz = nz
        
        # 为每相创建压力求解器
        self.solver_oil = PressureEquationSolver(nx, ny, nz, phi, dx, dy, dz, max_iterations, tolerance)
        self.solver_water = PressureEquationSolver(nx, ny, nz, phi, dx, dy, dz, max_iterations, tolerance)
        self.solver_gas = PressureEquationSolver(nx, ny, nz, phi, dx, dy, dz, max_iterations, tolerance)

    def update_phi(self, phi: torch.Tensor):
        """更新所有子求解器的 phi 引用"""
        self.solver_oil.phi_ref = phi
        self.solver_water.phi_ref = phi
        self.solver_gas.phi_ref = phi
    
    def forward(self, T: dict, P_old: torch.Tensor, q_o: torch.Tensor, q_w: torch.Tensor, q_g: torch.Tensor,
                dt: float, S_o: torch.Tensor, S_w: torch.Tensor, S_g: torch.Tensor,
                boundary_type: str = 'no_flow', boundary_values: Optional[dict] = None) -> torch.Tensor:
        """
        多相压力求解
        
        Args:
            T: 传导率字典
            P_old: 旧压力场
            q_o, q_w, q_g: 各相源汇项
            dt: 时间步长
            S_o, S_w, S_g: 饱和度
            boundary_type: 边界类型
            boundary_values: 边界值
        
        Returns:
            P_new: 新压力场（单一压力场）
        """
        # 使用总传导率和总源汇项求解
        T_total = {
            'Tx': T['Tx_o'] + T['Tx_w'] + T['Tx_g'],
            'Ty': T['Ty_o'] + T['Ty_w'] + T['Ty_g'],
            'Tz': T['Tz_o'] + T['Tz_w'] + T['Tz_g'],
        }
        
        q_total = q_o + q_w + q_g
        
        P_new = self.solver_oil(T, P_old, q_total, dt, boundary_type, boundary_values)
        
        return P_new
