"""
数据验证脚本
检查shuju目录中HFSS仿真数据的质量
"""

import os
import numpy as np
import pandas as pd

# 路径配置
PROJECT_DIR = r'E:\Tian  Xian\BISHE\新建文件夹 (2)'
DATA_DIR = os.path.join(PROJECT_DIR, 'shuju')
OUTPUT_DIR = os.path.join(PROJECT_DIR, '筛选')

print("=" * 60)
print("HFSS仿真数据验证报告")
print("=" * 60)

# ============================================================
# 1. 加载LHS特征矩阵（设计参数）
# ============================================================
print("\n【1. LHS特征矩阵】")
lhs_file = os.path.join(DATA_DIR, 'LHS_Features_X.csv')
if os.path.exists(lhs_file):
    df_lhs = pd.read_csv(lhs_file)
    print(f"  文件: LHS_Features_X.csv")
    print(f"  样本数: {len(df_lhs)}")
    print(f"  参数: {list(df_lhs.columns)}")
    
    # 参数边界
    bounds = {
        'Length1': [2.0, 3.0],
        'Length2': [0.5, 1.1],
        'Antenna_Trace_Width': [0.1, 0.25],
        'Antenna_Offset': [0.2, 0.7],
        'Feed_Offset': [-0.7, -0.2]
    }
    
    print("\n  参数边界验证:")
    for param, (low, high) in bounds.items():
        if param in df_lhs.columns:
            min_val = df_lhs[param].min()
            max_val = df_lhs[param].max()
            in_range = all((df_lhs[param] >= low) & (df_lhs[param] <= high))
            status = "✓" if in_range else "✗"
            print(f"    {param}: [{min_val:.4f}, {max_val:.4f}] 边界[{low},{high}] {status}")
else:
    print(f"  警告: 未找到 {lhs_file}")
    df_lhs = None

# ============================================================
# 2. 统计Sample文件
# ============================================================
print("\n【2. Sample文件统计】")
sample_files = sorted([f for f in os.listdir(DATA_DIR) 
                       if f.startswith('Sample_') and f.endswith('.csv')])
print(f"  Sample文件总数: {len(sample_files)}")

# ============================================================
# 3. 加载并验证每个Sample文件
# ============================================================
print("\n【3. Sample文件质量检查】")

valid_samples = []
invalid_samples = []
s11_stats = {'min': [], 'max': [], 'mean': [], 'resonance': []}

for i, fname in enumerate(sample_files):
    fpath = os.path.join(DATA_DIR, fname)
    try:
        df = pd.read_csv(fpath)
        
        # 检查必需列
        if 'Frequency' not in df.columns or 'S11_dB' not in df.columns:
            invalid_samples.append((fname, '缺少必需列'))
            continue
        
        freq = df['Frequency'].values
        s11 = df['S11_dB'].values
        
        # 检查频点数量
        if len(freq) != 100:
            invalid_samples.append((fname, f'频点数异常: {len(freq)}'))
            continue
        
        # 检查频率范围
        if freq[0] < 1.0 or freq[-1] > 4.0:
            invalid_samples.append((fname, f'频率范围异常: {freq[0]:.2f}-{freq[-1]:.2f}'))
            continue
        
        # 检查S11值
        if np.isnan(s11).any() or np.isinf(s11).any():
            invalid_samples.append((fname, '包含NaN/Inf'))
            continue
        
        valid_samples.append(fname)
        s11_stats['min'].append(s11.min())
        s11_stats['max'].append(s11.max())
        s11_stats['mean'].append(s11.mean())
        
        # 谐振点检查 (S11 < -10dB)
        resonance_count = np.sum(s11 < -10)
        s11_stats['resonance'].append(resonance_count)
        
    except Exception as e:
        invalid_samples.append((fname, str(e)))

print(f"  有效样本: {len(valid_samples)}")
print(f"  无效样本: {len(invalid_samples)}")

# S11统计
if s11_stats['min']:
    print(f"\n  S11统计:")
    print(f"    S11最小值范围: [{min(s11_stats['min']):.2f}, {max(s11_stats['min']):.2f}] dB")
    print(f"    S11最大值范围: [{min(s11_stats['max']):.2f}, {max(s11_stats['max']):.2f}] dB")
    print(f"    S11均值范围: [{min(s11_stats['mean']):.2f}, {max(s11_stats['mean']):.2f}] dB")
    
    # 谐振点统计
    min_res = min(s11_stats['resonance'])
    max_res = max(s11_stats['resonance'])
    avg_res = np.mean(s11_stats['resonance'])
    print(f"    谐振点数(S11<-10dB): [{min_res}, {max_res}], 平均{avg_res:.1f}")

# ============================================================
# 4. 无效样本详情
# ============================================================
if invalid_samples:
    print(f"\n【4. 无效样本详情】")
    invalid_df = pd.DataFrame(invalid_samples, columns=['文件名', '原因'])
    print(invalid_df.to_string(index=False))
    
    # 保存无效样本列表
    invalid_df.to_csv(os.path.join(OUTPUT_DIR, 'invalid_samples_check.csv'), index=False)
    print(f"\n  已保存: invalid_samples_check.csv")

# ============================================================
# 5. 数据完整性检查
# ============================================================
print("\n【5. 数据完整性】")
if df_lhs is not None:
    lhs_count = len(df_lhs)
    sample_count = len(sample_files)
    valid_count = len(valid_samples)
    
    print(f"  LHS设计参数: {lhs_count} 个")
    print(f"  Sample文件: {sample_count} 个")
    print(f"  有效样本: {valid_count} 个")
    print(f"  缺失率: {(lhs_count - sample_count)/lhs_count*100:.1f}%")
    print(f"  失败率: {(sample_count - valid_count)/sample_count*100:.1f}%")

# ============================================================
# 6. WiFi频段(2.4-2.5GHz)谐振检查
# ============================================================
print("\n【6. WiFi频段(2.4-2.5GHz)谐振检查】")

wifi_valid_count = 0
wifi_invalid_count = 0

for fname in valid_samples[:100]:  # 抽样100个检查
    fpath = os.path.join(DATA_DIR, fname)
    df = pd.read_csv(fpath)
    freq = df['Frequency'].values
    s11 = df['S11_dB'].values
    
    # WiFi频段索引
    wifi_mask = (freq >= 2.4) & (freq <= 2.5)
    if wifi_mask.any() and np.any(s11[wifi_mask] < -10):
        wifi_valid_count += 1
    else:
        wifi_invalid_count += 1

print(f"  抽样{wifi_valid_count + wifi_invalid_count}个样本中:")
print(f"    WiFi频段有谐振: {wifi_valid_count}")
print(f"    WiFi频段无谐振: {wifi_invalid_count}")

print("\n" + "=" * 60)
print("验证完成")
print("=" * 60)
