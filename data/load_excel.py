"""
郝现河4区块 真实井数据加载器

从Excel文件读取32口井（23采油+13注水）的实测生产数据
"""

import os
import re
import glob
import json
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import openpyxl
import torch
from torch.utils.data import Dataset


# ======================================================================
# 井名映射表：Excel文件名 → 坐标表中的井名
# ======================================================================
# Excel文件名中的井号带"HJH4-"前缀，坐标表中的井号带"河4-"前缀
# X → 斜, P → 平, C → 丛, XN → 斜更, CX → 丛斜
_WELL_SUBSTITUTIONS = {
    'X': '斜',
    'P': '平',
    'C': '丛',
    'XN': '斜更',
}


def _build_name_mapping(excel_wells: List[str], location_wells: List[str]) -> Dict[str, str]:
    """
    构建 Excel 井名 → 坐标表井名的映射

    例如：HJH4-X87 → 河4-斜87, HJH4-C27 → 河4-丛27
    """
    import re

    def _clean(s):
        return s.replace(' ', '').replace('　', '').replace('\xa0', '')

    mapping = {}
    for e_name in excel_wells:
        short = e_name.replace('HJH4-', '')
        candidates = [f'河4-{short}']

        # 尝试替换前缀 (X→斜, P→平, C→丛, XN→斜更, CX→丛斜)
        for prefix, cn_prefix in _WELL_SUBSTITUTIONS.items():
            if short.startswith(prefix):
                suffix = short[len(prefix):]
                candidates.append(f'河4-{cn_prefix}{suffix}')
            elif short.startswith('C' + prefix):
                suffix = short[len('C' + prefix):]
                candidates.append(f'河4-丛{cn_prefix}{suffix}')

        found = False
        for c in candidates:
            c_clean = _clean(c)
            for l_name in location_wells:
                if _clean(l_name) == c_clean:
                    mapping[e_name] = l_name
                    found = True
                    break
            if found:
                break

        if not found:
            # 纯数字匹配：取 Excel 和坐标表中数字最多的部分进行比较
            e_num = re.findall(r'\d+', e_name)
            for l_name in location_wells:
                l_num = re.findall(r'\d+', l_name)
                if e_num and l_num:
                    e_main = e_num[-1]
                    l_main = l_num[-1]
                    # 主数字匹配 且 前缀字符大致匹配
                    if e_main == l_main:
                        e_prefix = e_name.replace(e_main, '').replace('HJH4-', '').replace('-', '')
                        l_prefix = l_name.replace(l_main, '').replace('河4-', '').replace('-', '')
                        if e_prefix.replace('X','斜').replace('C','丛').replace('P','平') == _clean(l_prefix):
                            mapping[e_name] = l_name
                            found = True
                            break
                        # 最后手段：仅主数字匹配
                        if e_main == l_main and e_main not in [m[0] for m in [(w, n) for w, n in [(mapping.get(ew, ''), '') for ew in excel_wells]]]:
                            mapping[e_name] = l_name
                            found = True
                            break

        if not found:
            print(f"  ⚠️ 未找到井 '{e_name}' 的坐标信息")

    return mapping


def load_well_locations(data_dir: str) -> Dict[str, Dict]:
    """
    加载所有井口坐标信息
    
    Returns:
        {well_name: {'x': float, 'y': float, 'z': float, 'type': str}}
    """
    locations = {}
    
    # 油井位置
    oil_file = os.path.join(data_dir, '河4油井井口位置信息.xlsx')
    if os.path.exists(oil_file):
        df_oil = pd.read_excel(oil_file, skiprows=2)
        for _, row in df_oil.iterrows():
            name = str(row.iloc[0]).strip()
            if name and name != 'nan':
                x = float(row.iloc[4])
                y = float(row.iloc[5])
                locations[name] = {'x': x, 'y': y, 'z': 0.0, 'type': 'oil'}
    
    # 水井位置
    water_file = os.path.join(data_dir, '河4水井井口位置信息.xlsx')
    if os.path.exists(water_file):
        df_water = pd.read_excel(water_file, skiprows=2)
        for _, row in df_water.iterrows():
            name = str(row.iloc[0]).strip()
            if name and name != 'nan':
                x = float(row.iloc[4])
                y = float(row.iloc[5])
                if name in locations:
                    locations[name]['type'] = 'water'
                else:
                    locations[name] = {'x': x, 'y': y, 'z': 0.0, 'type': 'water'}
    
    return locations


def load_production_wells(data_dir: str) -> Dict[str, pd.DataFrame]:
    """
    加载所有采油井数据
    
    Returns:
        {well_name: DataFrame(日期, 油压, 套压, 产液量, ...)}
    """
    wells = {}
    pattern = os.path.join(data_dir, '郝现河4区块*/HJH4-*采油井.xlsx')
    
    for f in sorted(glob.glob(pattern)):
        df = pd.read_excel(f, skiprows=3)
        well_name = str(df.iloc[0, 0]).strip()
        df.columns = ['井号', '日期', '油压', '套压', '表套压', '回压',
                      '井口温度', '产液量', '产二氧化碳量', '电压', '电流',
                      '上行电流', '下行电流', '耗电量', '产出液浓度',
                      '冲程', '冲次', '应开时间', '转速', '是否汽窜',
                      '汽窜对应注汽井', '备注', '备注代码', '备注代码1',
                      '体积产液量', '进站压力', '掺液介质', '掺液量',
                      '掺液温度', '掺液压力', '扣液量', '扣油量',
                      '扣水量', '主机电压', '非停关井说明', '大事纪要', '日历时间']
        df = df[df['井号'].notna()].copy()
        df['日期'] = pd.to_datetime(df['日期'])
        df['产液量'] = pd.to_numeric(df['产液量'], errors='coerce').fillna(0)
        df['油压'] = pd.to_numeric(df['油压'], errors='coerce').fillna(0)
        df['套压'] = pd.to_numeric(df['套压'], errors='coerce').fillna(0)
        df['体积产液量'] = pd.to_numeric(df['体积产液量'], errors='coerce').fillna(0)
        df.sort_values('日期', inplace=True)
        wells[well_name] = df
    
    return wells


def load_injection_wells(data_dir: str) -> Dict[str, pd.DataFrame]:
    """
    加载所有注水井数据
    
    Returns:
        {well_name: DataFrame(日期, 油压, 注水量, ...)}
    """
    wells = {}
    pattern = os.path.join(data_dir, '郝现河4区块*/HJH4-*注水井.xlsx')
    
    for f in sorted(glob.glob(pattern)):
        df = pd.read_excel(f, skiprows=3)
        well_name = str(df.iloc[0, 0]).strip()
        
        # 动态获取列数并命名
        n_cols = df.shape[1]
        col_names = ['井号', '日期', '油压', '套压', '泵压', '干压',
                     '注水量', '溢流量']
        # 补充剩余列（各层段数据等）
        for i in range(n_cols - len(col_names)):
            col_names.append(f'col_{i}')
        df.columns = col_names[:n_cols]
        
        df = df[df['井号'].notna()].copy()
        df['日期'] = pd.to_datetime(df['日期'])
        df['注水量'] = pd.to_numeric(df['注水量'], errors='coerce').fillna(0)
        df['油压'] = pd.to_numeric(df['油压'], errors='coerce').fillna(0)
        df.sort_values('日期', inplace=True)
        wells[well_name] = df
    
    return wells


class HaoheDataLoader:
    """
    郝现河4区块井数据加载器
    
    负责：
    1. 读取所有Excel文件
    2. 建立井名→坐标映射
    3. 坐标→网格索引映射
    4. 构建训练数据集
    """
    
    def __init__(self, data_dir: str):
        """
        Args:
            data_dir: 数据目录，包含 Excel 文件
        """
        self.data_dir = data_dir
        
        # 加载原始数据
        print("=" * 60)
        print("加载郝现河4区块真实井数据...")
        print("=" * 60)
        
        self.locations = load_well_locations(data_dir)
        print(f"  井口坐标信息: {len(self.locations)} 条")
        
        self.production_wells = load_production_wells(data_dir)
        print(f"  采油井: {len(self.production_wells)} 口")
        
        self.injection_wells = load_injection_wells(data_dir)
        print(f"  注水井: {len(self.injection_wells)} 口")
        
        # 建立井名映射
        excel_names = list(self.production_wells.keys()) + list(self.injection_wells.keys())
        loc_names = list(self.locations.keys())
        self.name_mapping = _build_name_mapping(excel_names, loc_names)
        
        # 建立坐标范围
        all_x = [v['x'] for v in self.locations.values()]
        all_y = [v['y'] for v in self.locations.values()]
        self.x_min, self.x_max = min(all_x), max(all_x)
        self.y_min, self.y_max = min(all_y), max(all_y)
        self.x_range = self.x_max - self.x_min
        self.y_range = self.y_max - self.y_min
        print(f"  坐标范围: X[{self.x_min:.1f}, {self.x_max:.1f}] ({self.x_range:.0f}m)")
        print(f"             Y[{self.y_min:.1f}, {self.y_max:.1f}] ({self.y_range:.0f}m)")
    
    def coordinate_to_grid(self, x: float, y: float, nx: int, ny: int) -> Tuple[int, int]:
        """
        北京54坐标 → 网格索引
        
        Returns:
            (i, j): 网格索引
        """
        # 添加边界缓冲 (5%)
        margin_x = self.x_range * 0.05
        margin_y = self.y_range * 0.05
        
        xi = (x - self.x_min + margin_x) / (self.x_range + 2 * margin_x) * nx
        yj = (y - self.y_min + margin_y) / (self.y_range + 2 * margin_y) * ny
        
        i = int(np.clip(xi, 0, nx - 1))
        j = int(np.clip(yj, 0, ny - 1))
        
        return (i, j)
    
    def build_well_grid_mapping(self, nx: int, ny: int) -> Dict[str, Dict]:
        """
        构建所有井的网格索引映射
        
        Returns:
            {excel_name: {
                'grid_i': int, 'grid_j': int, 'grid_k': int,
                'type': 'production'|'injection',
                'loc_name': str
            }}
        """
        mapping = {}
        
        for excel_name in self.production_wells:
            loc_name = self.name_mapping.get(excel_name, excel_name)
            if loc_name not in self.locations:
                print(f"  ⚠️ 采油井 {excel_name} 无坐标信息")
                continue
            
            loc = self.locations[loc_name]
            i, j = self.coordinate_to_grid(loc['x'], loc['y'], nx, ny)
            mapping[excel_name] = {
                'grid_i': i, 'grid_j': j, 'grid_k': 0,
                'type': 'production',
                'loc_name': loc_name
            }
        
        for excel_name in self.injection_wells:
            loc_name = self.name_mapping.get(excel_name, excel_name)
            if loc_name not in self.locations:
                print(f"  ⚠️ 注水井 {excel_name} 无坐标信息")
                continue
            
            loc = self.locations[loc_name]
            i, j = self.coordinate_to_grid(loc['x'], loc['y'], nx, ny)
            mapping[excel_name] = {
                'grid_i': i, 'grid_j': j, 'grid_k': 0,
                'type': 'injection',
                'loc_name': loc_name
            }
        
        n_prod = sum(1 for v in mapping.values() if v['type'] == 'production')
        n_inj = sum(1 for v in mapping.values() if v['type'] == 'injection')
        print(f"\n  网格映射: {n_prod}口采油井 + {n_inj}口注水井 = {len(mapping)}口")
        
        return mapping
    
    def build_training_tensors(self, well_grid_map: Dict[str, Dict],
                                nx: int, ny: int, nz: int,
                                n_time_steps: int = 120) -> Dict:
        """
        构建训练张量
        
        Returns:
            {
                'well_source_terms': [Nx, Ny, Nz] 每个时间步的源汇项
                'production_targets': [n_prod_wells, n_time_steps] 产液量目标
                'injection_targets': [n_inj_wells, n_time_steps] 注水量目标
                'pressure_targets': [n_wells, n_time_steps] 压力目标
                'well_indices': [(i,j,k), ...]
                'well_types': ['production', 'injection', ...]
                'well_names': [...]
                'n_wells': int
            }
        """
        # 确定时间范围和公共时间点
        # 所有井的时间范围应大致相同，取交集
        common_dates = None
        for name, df in self.production_wells.items():
            dates = set(df['日期'].dt.strftime('%Y-%m-%d'))
            if common_dates is None:
                common_dates = dates
            else:
                common_dates = common_dates & dates
        for name, df in self.injection_wells.items():
            dates = set(df['日期'].dt.strftime('%Y-%m-%d'))
            if common_dates is None:
                common_dates = dates
            else:
                common_dates = common_dates & dates
        
        common_dates = sorted(common_dates) if common_dates else []
        print(f"\n  公共时间点: {len(common_dates)} 天")
        print(f"  时间范围: {common_dates[0]} ~ {common_dates[-1]}")
        
        # 重采样到 n_time_steps
        step = max(1, len(common_dates) // n_time_steps)
        sampled_dates = common_dates[::step][:n_time_steps]
        n_actual = len(sampled_dates)
        print(f"  重采样: {len(common_dates)} → {n_actual} 个时间步")
        
        # 构建井列表
        well_list = []
        for name, info in well_grid_map.items():
            well_list.append({
                'name': name,
                'i': info['grid_i'],
                'j': info['grid_j'],
                'k': info['grid_k'],
                'type': info['type']
            })
        n_wells = len(well_list)
        
        # 初始化张量
        source_terms_time = torch.zeros(nx, ny, nz, n_actual)  # ★ 时间变化的源汇项 [Nx, Ny, Nz, n_timesteps]
        prod_targets = torch.zeros(sum(1 for w in well_list if w['type'] == 'production'), n_actual)
        inj_targets = torch.zeros(sum(1 for w in well_list if w['type'] == 'injection'), n_actual)
        pressure_targets = torch.zeros(n_wells, n_actual)
        
        # 填充数据
        prod_idx = 0
        inj_idx = 0
        for w_idx, w in enumerate(well_list):
            dates_set = set(sampled_dates)
            
            if w['type'] == 'production':
                df = self.production_wells[w['name']]
                df['date_str'] = df['日期'].dt.strftime('%Y-%m-%d')
                df_subset = df[df['date_str'].isin(dates_set)].copy()

                # 优用体积产液量 (m³/d)，回退到质量产液量 / 油密度
                if '体积产液量' in df.columns and df['体积产液量'].mean() > 0.01:
                    prod_col = '体积产液量'
                    oil_density = 1.0  # 体积产液量已经是 m³/d
                else:
                    prod_col = '产液量'
                    oil_density = 0.8  # t/m³, 用于 t/d → m³/d 转换

                i, j, k = w['i'], w['j'], w['k']
                for t, date_str in enumerate(sampled_dates):
                    row = df_subset[df_subset['date_str'] == date_str]
                    if len(row) > 0:
                        prod_rate = row[prod_col].values[0] / oil_density
                        prod_targets[prod_idx, t] = prod_rate
                        pressure_targets[w_idx, t] = row['油压'].values[0]
                        source_terms_time[i, j, k, t] = -prod_rate  # 负值：采出

                prod_idx += 1

            elif w['type'] == 'injection':
                df = self.injection_wells[w['name']]
                df['date_str'] = df['日期'].dt.strftime('%Y-%m-%d')
                df_subset = df[df['date_str'].isin(dates_set)].copy()

                i, j, k = w['i'], w['j'], w['k']
                for t, date_str in enumerate(sampled_dates):
                    row = df_subset[df_subset['date_str'] == date_str]
                    if len(row) > 0:
                        inj_rate = row['注水量'].values[0]
                        inj_targets[inj_idx, t] = inj_rate
                        pressure_targets[w_idx, t] = row['油压'].values[0]
                        source_terms_time[i, j, k, t] = inj_rate  # 正值：注入

                inj_idx += 1
        
        print(f"  采油井训练目标: {prod_targets.shape}")
        print(f"  注水井训练目标: {inj_targets.shape}")
        print(f"  时间变化源汇项: {source_terms_time.shape}")

        return {
            'well_source_terms': source_terms_time,  # ★ [Nx, Ny, Nz, n_time_steps]
            'production_targets': prod_targets,
            'injection_targets': inj_targets,
            'pressure_targets': pressure_targets,
            'well_list': well_list,
            'n_wells': n_wells,
            'n_time_steps': n_actual,
            'dates': sampled_dates
        }


# ======================================================================
# 便捷函数：单次调用加载所有数据
# ======================================================================

def load_all_data(data_dir: str, nx: int = 30, ny: int = 30, nz: int = 5,
                  n_time_steps: int = 120) -> Dict:
    """
    一站式数据加载 (原始 Excel 格式 — 已弃用，保留兼容性)

    Returns:
        包含 loader、grid_mapping、training_tensors 的字典
    """
    loader = HaoheDataLoader(data_dir)
    grid_mapping = loader.build_well_grid_mapping(nx, ny)
    training_data = loader.build_training_tensors(
        grid_mapping, nx, ny, nz, n_time_steps
    )
    return {
        'loader': loader,
        'grid_mapping': grid_mapping,
        'training_data': training_data
    }


def load_synthetic_data(npz_path: str, nx: int = 24, ny: int = 24, nz: int = 5,
                        n_time_steps: int = 120) -> Dict:
    """
    加载合成浊积水道数据集 (NPZ 格式)

    Args:
        npz_path: NPZ 文件路径 (e.g., 'data/synthetic_channel/dataset.npz')
        nx, ny, nz: 网格尺寸
        n_time_steps: 时间步数

    Returns:
        {
            'training_data': {
                'well_source_terms': [Nx, Ny, Nz, n_t],
                'production_targets': [n_prod, n_t],
                'injection_targets': [n_inj, n_t],
                'pressure_targets': [n_wells, n_t],
                'well_list': [{name, i, j, k, type, bhp}],
                'n_wells': int,
                'n_time_steps': int,
            },
            'K_true': [Nx, Ny, Nz, 3],   # 真实渗透率 (用于评估)
            'phi_true': [Nx, Ny, Nz],     # 真实孔隙度
        }
    """
    data = np.load(npz_path, allow_pickle=True)

    # 加载场数据
    K_true = torch.from_numpy(data['K']).float()
    phi_true = torch.from_numpy(data['phi']).float()
    source_terms = torch.from_numpy(data['source_terms']).float()
    prod_targets = torch.from_numpy(data['production_targets']).float()
    inj_targets = torch.from_numpy(data['injection_targets']).float()
    pres_targets = torch.from_numpy(data['pressure_targets']).float()

    # 解析井列表
    well_strs = data['well_list']
    well_list = []
    for ws in well_strs:
        parts = str(ws).split(':')
        # format: name:type:i:j:k:bhp
        if len(parts) >= 6:
            well_list.append({
                'name': parts[0],
                'type': parts[1],
                'i': int(parts[2]),
                'j': int(parts[3]),
                'k': int(parts[4]),
                'bhp': float(parts[5]),
            })

    # 截断时间步
    n_t = min(source_terms.shape[-1], n_time_steps)
    source_terms = source_terms[..., :n_t]
    prod_targets = prod_targets[:, :n_t]
    inj_targets = inj_targets[:, :n_t]
    pres_targets = pres_targets[:, :n_t]

    n_prod = sum(1 for w in well_list if w['type'] == 'production')
    n_inj = sum(1 for w in well_list if w['type'] == 'injection')

    print(f"\n合成数据加载完成:")
    print(f"  网格: {nx}×{ny}×{nz}")
    print(f"  井数: {len(well_list)} ({n_prod}P + {n_inj}I)")
    print(f"  时间步: {n_t}")
    print(f"  K_true 范围: [{K_true.min():.0f}, {K_true.max():.0f}] mD")

    # 提取 sigma 值
    sigma_p = float(data.get('sigma_pressure', np.array(0.5)))
    sigma_q = float(data.get('sigma_rate', np.array(3.0)))

    training_data = {
        'well_source_terms': source_terms,
        'production_targets': prod_targets,
        'injection_targets': inj_targets,
        'pressure_targets': pres_targets,
        'well_list': well_list,
        'n_wells': len(well_list),
        'n_time_steps': n_t,
        'sigma_pressure': sigma_p,
        'sigma_rate': sigma_q,
    }

    return {
        'training_data': training_data,
        'K_true': K_true,
        'phi_true': phi_true,
    }