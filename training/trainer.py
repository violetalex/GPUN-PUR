"""
郝现河4区块 GPUN 模型训练脚本

使用真实井数据进行端到端训练：
- 模型：PURNetwork (PyTorch nn.Module)
- 数据：32口井的实测产液量/注水量/压力
- 损失：MSE(模型预测, 真实井数据)
- 优化：Adam + 学习率调度 + 早停
"""

import os
import sys
import json
import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm


# ======================================================================
# 添加项目路径
# ======================================================================
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from purnet_model.network import PURNetwork
from purnet_model.utils import initialize_permeability_field, initialize_porosity_field


class HaoheTrainer:
    """
    郝现河4区块 GPUN 训练器
    
    使用23口采油井+13口注水井的实测数据训练PURNetwork
    """
    
    def __init__(self, config_path: str, data_dir: str, device: str = 'cuda'):
        """
        Args:
            config_path: 配置文件路径
            data_dir: 数据目录
            device: 计算设备 ('cuda' 或 'cpu')
        """
        with open(config_path, 'r', encoding='utf-8') as f:

            self.cfg = json.load(f)
        
        self.data_dir = data_dir
        self.device = device if torch.cuda.is_available() else 'cpu'
        print(f"\n{'='*60}")
        print(f"计算设备: {self.device}")
        if device == 'cuda' and not torch.cuda.is_available():
            print("  ⚠️ CUDA不可用，回退到CPU（训练会非常慢）")
        print(f"{'='*60}")
        
        # 网格配置
        self.nx = self.cfg['grid']['nx']
        self.ny = self.cfg['grid']['ny']
        self.nz = self.cfg['grid']['nz']
        self.dx = self.cfg['grid']['dx']
        self.dy = self.cfg['grid']['dy']
        self.dz = self.cfg['grid']['dz']
        
        # 训练配置
        tc = self.cfg['training']
        self.n_layers = tc['n_layers']
        self.max_epochs = tc['max_epochs']
        self.lr = tc['learning_rate']
        self.gradient_clip = tc['gradient_clip']
        self.es_patience = tc['early_stopping_patience']
        self.loss_weights = tc['loss_weights']
        
        # 物理配置
        pc = self.cfg['physics']
        self.initial_p = pc['initial_pressure_MPa']
        self.initial_so = pc['initial_S_o']
        self.initial_sw = pc['initial_S_w']
        
        # 初始化
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.data = None
        
        # 输出目录
        self.save_dir = self.cfg['output']['save_dir']
        os.makedirs(self.save_dir, exist_ok=True)
    
    def load_data(self):
        """加载训练数据 (自动检测 NPZ 或 Excel 格式)"""
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

        import os as _os
        npz_path = _os.path.join(self.data_dir, 'dataset.npz')

        if _os.path.exists(npz_path):
            # ★ 合成数据 (NPZ 格式) — 推荐
            from data.load_excel import load_synthetic_data
            print(f"\n正在加载合成数据集: {npz_path}")
            data_pack = load_synthetic_data(
                npz_path,
                nx=self.nx, ny=self.ny, nz=self.nz,
                n_time_steps=self.n_layers
            )
        else:
            # 回退: 原始 Excel 格式
            from data.load_excel import load_all_data
            print("\n正在加载 Excel 数据集...")
            data_pack = load_all_data(
                self.data_dir,
                nx=self.nx, ny=self.ny, nz=self.nz,
                n_time_steps=self.n_layers
            )

        self.data = data_pack
        self.td = data_pack['training_data']

        # 提取测量噪声标准差 (用于论文损失函数的 σ 归一化)
        self._sigma_p = float(self.td.get('sigma_pressure', 0.5))
        self._sigma_q = float(self.td.get('sigma_rate', 3.0))
        print(f"  测量噪声: σ_P={self._sigma_p:.1f} MPa, σ_q={self._sigma_q:.1f} m³/day")
        print("数据加载完成。")
    
    def build_model(self):
        """构建 PURNetwork 模型"""
        print("\n正在构建 PURNetwork 模型...")
        
        # 初始化地质参数（K_log 为 log 空间，梯度更均匀）
        K_log_init = initialize_permeability_field(self.nx, self.ny, self.nz)  # 返回 log-K
        phi_init = initialize_porosity_field(self.nx, self.ny, self.nz)
        
        # 构建井位置列表
        well_tuples = []
        for w in self.td['well_list']:
            well_tuples.append((w['i'], w['j'], w['k']))
        
        self.model = PURNetwork(
            nx=self.nx, ny=self.ny, nz=self.nz,
            dx=self.dx, dy=self.dy, dz=self.dz,
            n_layers=self.n_layers,
            geological_params={'K_log': K_log_init, 'phi': phi_init},
            use_gravity=True,
            adaptive_saturation=True,
            learnable_params=True
        ).to(self.device)
        
        print(f"  模型参数量: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"  可学习参数: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):,}")
        
        # 优化器（K 使用 ×5 学习率，因为 log 空间梯度更均匀但需要更大步长）
        lr_k = self.lr * self.cfg['training'].get('K_learning_rate_multiplier', 5.0)
        lr_phi = self.lr * self.cfg['training'].get('phi_learning_rate_multiplier', 1.0)
        param_groups = [
            {'params': [self.model.K_log], 'lr': lr_k, 'name': 'K_log'},
            {'params': [self.model.phi], 'lr': lr_phi, 'name': 'phi'},
        ]
        # 其他参数（time_step, layer params等）
        other_params = [p for n, p in self.model.named_parameters()
                       if n not in ['K_log', 'phi']]
        if other_params:
            param_groups.append({'params': other_params, 'lr': self.lr, 'name': 'other'})

        self.optimizer = torch.optim.Adam(
            param_groups,
            lr=self.lr,
            weight_decay=self.cfg['training']['weight_decay']
        )
        
        # 学习率调度器
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=10,
            min_lr=1e-6
        )
    
    def _build_initial_state(self) -> Dict:
        """构建初始状态（使用时间变化源汇项的第一个时间步）"""
        # well_source_terms 现在是 [Nx, Ny, Nz, n_time_steps]
        q_full = self.td['well_source_terms']
        if q_full.dim() == 4:
            q_initial = q_full[..., 0].to(self.device)
            self._q_time_series = q_full  # 保存完整时间序列供 forward 使用
        else:
            q_initial = q_full.to(self.device)
            self._q_time_series = None

        return {
            'P': torch.ones(self.nx, self.ny, self.nz, device=self.device) * self.initial_p,
            'S_o': torch.ones(self.nx, self.ny, self.nz, device=self.device) * self.initial_so,
            'S_w': torch.ones(self.nx, self.ny, self.nz, device=self.device) * self.initial_sw,
            'S_g': torch.zeros(self.nx, self.ny, self.nz, device=self.device),
            'q': q_initial
        }
    
    def _compute_loss(self, predictions: Dict) -> Dict:
        """
        计算损失函数（修正版）

        模型核心理念：q 是给定的边界条件（输入），K/phi 是可学习参数。
        模型通过调整 K/phi 来改变压力响应和饱和度分布，从而匹配观测数据。

        1. 压力匹配损失：MSE(模型P@井点, 观测油压)  ← 核心目标
        2. 物理约束损失：饱和度归一化 + 有界约束 + 质量守恒
        3. 地质约束损失：K场光滑性（空间正则化）
        """
        device = self.device
        td = self.td
        losses = {}

        # ---- 1. 提取井点模拟压力 ----
        history = predictions.get('history', [])
        n_pred_steps = len(history)
        n_data_steps = td['n_time_steps']
        step_ratio = max(1, n_pred_steps // n_data_steps)

        sim_pressure = []
        for w in td['well_list']:
            i, j, k = w['i'], w['j'], w['k']
            well_press = []
            for t in range(0, min(n_pred_steps, (n_data_steps + 1) * step_ratio), step_ratio):
                if t >= len(history):
                    break
                state_t = history[t]
                p_val = state_t.get('P', torch.full((self.nx, self.ny, self.nz),
                                       self.initial_p, device=device))[i, j, k]
                well_press.append(p_val)
            while len(well_press) < n_data_steps:
                well_press.append(torch.tensor(self.initial_p, device=device))
            sim_pressure.append(torch.stack(well_press[:n_data_steps]))

        # ---- 2. 压力匹配损失（Paper Eq.16: σ 归一化） ----
        sigma_p = getattr(self, '_sigma_p', 0.5)   # MPa (默认 0.5 MPa 测量误差)
        sigma_q = getattr(self, '_sigma_q', 3.0)   # m³/day
        if len(sim_pressure) > 0:
            sim_p_t = torch.stack(sim_pressure).to(device)
            target_p_t = td['pressure_targets'].to(device)
            loss_pres = F.mse_loss(sim_p_t, target_p_t) / (sigma_p**2 + 1e-10)
            losses['pressure'] = loss_pres * self.loss_weights.get('pressure', 1.0)

        # ---- 2b. 产量匹配损失（恢复 Paper Eq.16 的 q 项） ----
        if hasattr(self, 'td') and 'production_targets' in self.td:
            prod_t = self.td['production_targets'].to(device)
            if prod_t.shape[0] > 0:
                # 从模拟结果提取产量 ≈ abs(q) (注水/采出总量)
                sim_q = torch.zeros_like(prod_t)
                for wi, w in enumerate(td['well_list']):
                    if w['type'] == 'production' and wi < sim_q.shape[0]:
                        i, j, k = w['i'], w['j'], w['k']
                        for t in range(min(n_data_steps, len(history)-1)):
                            st = history[t+1]
                            sim_q[wi, t] = abs(st['q'][i, j, k])
                loss_prod = F.mse_loss(sim_q, prod_t) / (sigma_q**2 + 1e-10)
                losses['production'] = loss_prod * self.loss_weights.get('liquid_production', 0.5)
            if 'injection_targets' in self.td:
                inj_t = self.td['injection_targets'].to(device)
                if inj_t.shape[0] > 0:
                    sim_inj = torch.zeros_like(inj_t)
                    for wi, w in enumerate(td['well_list']):
                        if w['type'] == 'injection':
                            inj_idx_list = [idx for idx, w2 in enumerate(td['well_list']) if w2['type'] == 'injection']
                            inj_wi = inj_idx_list.index(wi) if wi in inj_idx_list else -1
                            if inj_wi >= 0 and inj_wi < sim_inj.shape[0]:
                                i, j, k = w['i'], w['j'], w['k']
                                for t in range(min(n_data_steps, len(history)-1)):
                                    st = history[t+1]
                                    sim_inj[inj_wi, t] = abs(st['q'][i, j, k])
                    loss_inj = F.mse_loss(sim_inj, inj_t) / (sigma_q**2 + 1e-10)
                    losses['injection'] = loss_inj * self.loss_weights.get('injection', 0.5)

        # ---- 3. 物理约束损失 ----
        physics_loss = torch.tensor(0.0, device=device)
        for state_t in history[1:]:  # 跳过初始状态
            so = state_t['S_o']
            sw = state_t['S_w']
            sg = state_t['S_g']
            # 饱和度归一化
            physics_loss += torch.mean((so + sw + sg - 1.0) ** 2)
            # 有界约束
            physics_loss += torch.mean(F.relu(-sw))
            physics_loss += torch.mean(F.relu(sw - 1.0))
            physics_loss += torch.mean(F.relu(-so))
            physics_loss += torch.mean(F.relu(so - 1.0))
        losses['physics'] = physics_loss / max(len(history) - 1, 1) * self.loss_weights.get('physics', 0.1)

        # ---- 4. 地质约束损失（K_log 空间光滑性） ----
        K_log = self.model.K_log if hasattr(self.model, 'K_log') else None
        if K_log is not None and isinstance(K_log, torch.Tensor):
            if K_log.dim() == 4:
                K_log_avg = K_log.mean(dim=-1)
            else:
                K_log_avg = K_log
            # K_log 已经是 log 空间，直接算 Laplacian（不需要再取 log）
            laplacian = (
                (K_log_avg[2:, 1:-1, 1:-1] - 2 * K_log_avg[1:-1, 1:-1, 1:-1] + K_log_avg[:-2, 1:-1, 1:-1]) +
                (K_log_avg[1:-1, 2:, 1:-1] - 2 * K_log_avg[1:-1, 1:-1, 1:-1] + K_log_avg[1:-1, :-2, 1:-1]) +
                (K_log_avg[1:-1, 1:-1, 2:] - 2 * K_log_avg[1:-1, 1:-1, 1:-1] + K_log_avg[1:-1, 1:-1, :-2])
            )
            losses['geology'] = torch.mean(laplacian ** 2) * self.loss_weights.get('geology', 0.02)
        else:
            losses['geology'] = torch.tensor(0.0, device=device)

        # ---- 总损失 ----
        total_loss = sum(losses.values())
        losses['total'] = total_loss

        return losses
    
    def _extract_prediction(self, history: list, well_list: list,
                            n_data_steps: int) -> Dict:
        """提取模型预测值"""
        from data.load_excel import load_all_data
        # passive - used in plotting
        pass
    
    def train(self):
        """执行完整训练"""
        print(f"\n{'='*60}")
        print(f"开始训练 (最多 {self.max_epochs} 轮)")
        print(f"{'='*60}")
        
        model = self.model
        optimizer = self.optimizer
        scheduler = self.scheduler
        
        # 初始状态
        initial_state = self._build_initial_state()
        
        # 早停追踪
        best_loss = float('inf')
        patience_counter = 0
        best_model_path = os.path.join(self.save_dir, 'best_model.pth')
        
        # 训练历史
        history_loss = []
        
        t_start = time.time()
        
        for epoch in range(self.max_epochs):
            model.train()
            optimizer.zero_grad()
            
            # 前向传播（传入时间变化的源汇项）
            q_ts = getattr(self, '_q_time_series', None)
            if q_ts is not None:
                q_ts = q_ts.to(self.device)
            predictions = model(initial_state, n_steps=self.n_layers,
                               q_time_series=q_ts)
            
            # 计算损失
            losses = self._compute_loss(predictions)
            total_loss = losses['total']
            
            # 反向传播
            total_loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.gradient_clip)
            
            # 参数更新
            optimizer.step()
            
            # ★ 投影算子 Π_Θ: 所有可训练参数投影到物理可行域 (Paper §5, Algorithm 1)
            with torch.no_grad():
                # —— 地质属性 ——
                if hasattr(model, 'K_log') and isinstance(model.K_log, nn.Parameter):
                    model.K_log.data.clamp_(0.0, 8.52)       # K ∈ [1, 5000] mD
                if hasattr(model, 'phi') and isinstance(model.phi, nn.Parameter):
                    model.phi.data.clamp_(0.05, 0.40)
                # —— 流体属性 (Sor/Swir 在子模块 transmissibility 中) ——
                # —— 子模块中的可训练参数 ——
                for layer in model.calculation_layers:
                    # 相渗曲线参数
                    if hasattr(layer.transmissibility_calculator.trans_x, 'kr_o_end'):
                        layer.transmissibility_calculator.trans_x.kr_o_end.data.clamp_(0.0, 1.0)
                        layer.transmissibility_calculator.trans_x.kr_w_end.data.clamp_(0.0, 1.0)
                        layer.transmissibility_calculator.trans_x.kr_g_end.data.clamp_(0.0, 1.0)
                        layer.transmissibility_calculator.trans_x.no.data.clamp_(1.0, 5.0)
                        layer.transmissibility_calculator.trans_x.nw.data.clamp_(1.0, 5.0)
                        layer.transmissibility_calculator.trans_x.ng.data.clamp_(1.0, 5.0)
                        layer.transmissibility_calculator.trans_x.Sor.data.clamp_(0.0, 0.30)
                        layer.transmissibility_calculator.trans_x.Swir.data.clamp_(0.05, 0.30)
                    # 黏度参数 (>0)
                    vc = layer.velocity_calculator
                    if hasattr(vc, 'velocity_calculator'):
                        vc = vc.velocity_calculator
                    if hasattr(vc, 'mu_o_base'):
                        vc.mu_o_base.data.clamp_(min=0.01)
                        vc.mu_w_base.data.clamp_(min=0.01)
                        vc.mu_g_base.data.clamp_(min=0.001)
                    # 表皮系数
                    if hasattr(layer, 'well_handler') and layer.well_handler is not None:
                        if hasattr(layer.well_handler, 'skin') and isinstance(layer.well_handler.skin, nn.Parameter):
                            layer.well_handler.skin.data.clamp_(-5.0, 20.0)
                # —— 饱和度约束: Swir + Sor < 1 ——
                for layer in model.calculation_layers:
                    t = layer.transmissibility_calculator.trans_x
                    swir = t.Swir.data.item()
                    sor = t.Sor.data.item()
                    if swir + sor >= 0.95:
                        excess = swir + sor - 0.90
                        t.Swir.data = t.Swir.data - excess * 0.5
                        t.Sor.data = t.Sor.data - excess * 0.5
            
            # 记录损失
            loss_val = total_loss.item()
            history_loss.append(loss_val)
            
            # 学习率调度
            scheduler.step(loss_val)
            current_lr = optimizer.param_groups[0]['lr']
            
            # 早停检查
            if loss_val < best_loss - 1e-6:
                best_loss = loss_val
                patience_counter = 0
                torch.save(model.state_dict(), best_model_path)
            else:
                patience_counter += 1
            
            # 日志输出
            if epoch % 10 == 0 or epoch == self.max_epochs - 1:
                elapsed = time.time() - t_start
                loss_detail = ', '.join([f"{k}={v.item():.4f}" for k, v in losses.items() if k != 'total'])
                print(f"  Epoch {epoch:4d}/{self.max_epochs} | "
                      f"loss={loss_val:.6f} | "
                      f"lr={current_lr:.2e} | "
                      f"time={elapsed:.0f}s")
                print(f"         [{loss_detail}]")
            
            # 生成样本图
            if epoch % 50 == 0 or epoch == 0:
                self._plot_fitting(epoch, predictions)
            
            # 早停
            if patience_counter >= self.es_patience:
                print(f"\n  早停触发: {epoch} 轮 (最佳损失={best_loss:.6f})")
                break
        
        # 加载最佳模型
        if os.path.exists(best_model_path):
            model.load_state_dict(torch.load(best_model_path))
            print(f"\n  已加载最佳模型: {best_model_path}")
        
        # 保存最终结果
        self._save_results(history_loss)
        
        return model
    
    def _plot_fitting(self, epoch: int, predictions: Dict):
        """绘制拟合效果图"""
        td = self.td
        history = predictions.get('history', [])
        n_data_steps = td['n_time_steps']
        n_pred_steps = len(history)
        step_ratio = max(1, n_pred_steps // n_data_steps)
        
        # 提取产液量并对比
        fig, axes = plt.subplots(3, 1, figsize=(14, 10))
        
        # 子图1：产液量拟合（仅展示前6口井）
        prod_wells = [w for w in td['well_list'] if w['type'] == 'production'][:6]
        n_prod_show = len(prod_wells)
        
        ax1 = axes[0]
        colors = plt.cm.tab10(np.linspace(0, 1, max(n_prod_show, 1)))
        
        for idx, w in enumerate(prod_wells):
            i, j, k = w['i'], w['j'], w['k']
            sim_vals = []
            for t in range(0, n_pred_steps, step_ratio):
                if t >= n_pred_steps:
                    break
                q_well = history[t]['q'][i, j, k].item() if 'q' in history[t] else 0.0
                if 'S_o' in history[t]:
                    so_well = history[t]['S_o'][i, j, k].item()
                else:
                    so_well = 0.5
                sim_vals.append(abs(q_well) * so_well)
            
            # 补齐
            while len(sim_vals) < n_data_steps:
                sim_vals.append(0.0)
            sim_vals = sim_vals[:n_data_steps]
            
            real_vals = td['production_targets'][idx].cpu().numpy()[:n_data_steps] if idx < td['production_targets'].shape[0] else np.zeros(n_data_steps)
            
            ax1.plot(sim_vals, '--', color=colors[idx], linewidth=1.5, label=f"{w['name']} (sim)")
            ax1.plot(real_vals, '-', color=colors[idx], linewidth=1, alpha=0.5, label=f"{w['name']} (real)")
        
        ax1.set_title(f'Epoch {epoch}: 产液量拟合（前6口井）', fontsize=12)
        ax1.set_xlabel('时间步')
        ax1.set_ylabel('产液量 (t/d)')
        ax1.legend(fontsize=8)
        ax1.grid(True, alpha=0.3)
        
        # 子图2：反演的K场（第1层）
        ax2 = axes[1]
        with torch.no_grad():
            K_display = torch.exp(self.model.K_log).detach()
            K_slice = K_display[:, :, 0, 0].cpu().numpy()
            im = ax2.imshow(K_slice.T, cmap='viridis', origin='lower', aspect='auto')
            plt.colorbar(im, ax=ax2, label='K (mD)')
        ax2.set_title(f'Epoch {epoch}: 反演渗透率场 K (第1层)', fontsize=12)
        ax2.set_xlabel('X 网格')
        ax2.set_ylabel('Y 网格')
        
        # 子图3：损失曲线
        ax3 = axes[2]
        ax3.plot([], [])  # placeholder - will be filled at end
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.save_dir, f'fitting_epoch_{epoch:04d}.png'), dpi=150)
        plt.close()
    
    def _save_results(self, loss_history: list):
        """保存最终结果"""
        results = {
            'final_loss': loss_history[-1] if loss_history else None,
            'best_loss': min(loss_history) if loss_history else None,
            'n_epochs': len(loss_history),
            'config': self.cfg,
            'n_wells': self.td['n_wells'],
            'n_production_wells': len(self.td['well_list']) if self.td['well_list'] else 0,
        }
        
        # 保存指标
        with open(os.path.join(self.save_dir, 'training_results.json'), 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        # 保存最终模型
        torch.save(self.model.state_dict(), os.path.join(self.save_dir, 'final_model.pth'))
        
        # 保存反演参数场（exp 还原为线性 K）
        with torch.no_grad():
            K_final = torch.exp(self.model.K_log).detach().cpu().numpy()
            phi_final = self.model.phi.cpu().numpy()
            np.save(os.path.join(self.save_dir, 'K_inverted.npy'), K_final)
            np.save(os.path.join(self.save_dir, 'phi_inverted.npy'), phi_final)
        
        print(f"\n{'='*60}")
        print(f"训练完成！结果保存在 {self.save_dir}/")
        print(f"  - 最终模型: final_model.pth")
        print(f"  - 最佳模型: best_model.pth")
        print(f"  - 反演K场: K_inverted.npy ({K_final.shape})")
        print(f"  - 反演φ场: phi_inverted.npy ({phi_final.shape})")
        print(f"  - 训练指标: training_results.json")
        print(f"{'='*60}")


# ======================================================================
# 主入口
# ======================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='郝现河4区块 GPUN 模型训练')
    parser.add_argument('--config', type=str, default='config/haohe_config.json',
                        help='配置文件路径')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='数据目录（包含Excel文件的assets目录）')
    parser.add_argument('--device', type=str, default='cuda',
                        help='计算设备 (cuda/cpu)')
    parser.add_argument('--epochs', type=int, default=None,
                        help='训练轮数（覆盖配置文件）')
    parser.add_argument('--quick_test', action='store_true',
                        help='快速测试模式（只跑5轮）')
    
    args = parser.parse_args()
    
    # 创建训练器
    trainer = HaoheTrainer(args.config, args.data_dir, args.device)
    
    # 覆盖训练轮数
    if args.epochs is not None:
        trainer.max_epochs = args.epochs
    if args.quick_test:
        trainer.max_epochs = 5
        trainer.cfg['training']['n_layers'] = 10  # 减少时间步加速
    
    # 加载数据
    trainer.load_data()
    
    # 构建模型
    trainer.build_model()
    
    # 训练
    model = trainer.train()
    
    print("\n✅ 训练完成！")


if __name__ == '__main__':
    main()