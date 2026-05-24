# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# 路径配置
PROJECT_DIR = r'E:\Tian  Xian\BISHE\新建文件夹 (2)'
DATA_DIR = os.path.join(PROJECT_DIR, 'shuju')
OUTPUT_DIR = os.path.join(PROJECT_DIR, '筛选')

print('=' * 60)
print('数据筛选 - 重新执行')
print('=' * 60)

# 1. 加载几何参数 (Y)
params_df = pd.read_csv(os.path.join(DATA_DIR, 'LHS_Features_X.csv'))
print(f'参数文件: {len(params_df)} 组参数')
print(f'参数列: {list(params_df.columns)}')

# 2. 加载所有S11数据 (X)
sample_files = sorted([f for f in os.listdir(DATA_DIR) if f.startswith('Sample_') and f.endswith('.csv')])
print(f'Sample文件: {len(sample_files)} 个')

all_s11 = []
for fname in sample_files:
    fpath = os.path.join(DATA_DIR, fname)
    df = pd.read_csv(fpath)
    s11 = df['S11_dB'].values
    all_s11.append(s11)

all_s11 = np.array(all_s11)  # (N, 100)
n_samples, n_freqs = all_s11.shape
print(f'数据形状: {n_samples} 样本 x {n_freqs} 频点')

# 3. 频率范围
freq_start = 1.2  # GHz
freq_end = 3.6    # GHz
freq_points = np.linspace(freq_start, freq_end, n_freqs)

# 目标频段 (WiFi频段 2.4-2.5 GHz)
target_low, target_high = 2.4, 2.5
target_idx_start = np.argmin(np.abs(freq_points - target_low))
target_idx_end = np.argmin(np.abs(freq_points - target_high))
print(f'目标频段: {target_low}-{target_high} GHz, 索引 [{target_idx_start}, {target_idx_end}]')

# 4. 筛选条件
print()
print('=' * 60)
print('筛选条件')
print('=' * 60)

# 条件: S11 min < -10dB (只要有明显谐振即可)
valid_mask = all_s11.min(axis=1) < -10
print(f'条件 (S11 min < -10dB): {valid_mask.sum()} 样本 ({100*valid_mask.sum()/n_samples:.1f}%)')

# 5. 提取有效数据
X_valid = all_s11[valid_mask]  # S11数据
Y_valid = params_df[params_df.columns[1:]].values[valid_mask]  # 几何参数
valid_indices = np.where(valid_mask)[0]

print()
print(f'有效样本数: {len(X_valid)}')
print(f'S11形状: {X_valid.shape}')
print(f'Y参数形状: {Y_valid.shape}')

# 6. 划分数据集 (80% 训练, 20% 测试)
X_train, X_test, Y_train, Y_test, idx_train, idx_test = train_test_split(
    X_valid, Y_valid, valid_indices, test_size=0.2, random_state=42
)

print()
print('=' * 60)
print('数据集划分')
print('=' * 60)
print(f'训练集: {len(X_train)} 样本')
print(f'测试集: {len(X_test)} 样本')

# 7. 保存数据
np.save(os.path.join(OUTPUT_DIR, 'X_s11_valid.npy'), X_valid)
np.save(os.path.join(OUTPUT_DIR, 'X_train.npy'), X_train)
np.save(os.path.join(OUTPUT_DIR, 'X_test.npy'), X_test)
np.save(os.path.join(OUTPUT_DIR, 'Y_train.npy'), Y_train)
np.save(os.path.join(OUTPUT_DIR, 'Y_test.npy'), Y_test)
np.save(os.path.join(OUTPUT_DIR, 'valid_indices.npy'), valid_indices)

print()
print('=' * 60)
print('保存完成')
print('=' * 60)
print('文件列表:')
for f in ['X_s11_valid.npy', 'X_train.npy', 'X_test.npy', 'Y_train.npy', 'Y_test.npy', 'valid_indices.npy']:
    fpath = os.path.join(OUTPUT_DIR, f)
    if os.path.exists(fpath):
        size = os.path.getsize(fpath)
        print(f'  [OK] {f}: {size/1024:.1f} KB')

# 8. S11统计
print()
print('=' * 60)
print('S11数据统计')
print('=' * 60)
print(f'S11 min范围: [{X_valid.min(axis=1).min():.2f}, {X_valid.min(axis=1).max():.2f}] dB')
print(f'S11 mean min: {X_valid.min(axis=1).mean():.2f} dB')

# 9. WiFi频段谐振点统计
wifi_min = X_valid[:, target_idx_start:target_idx_end+1].min(axis=1)
print(f'WiFi频段S11 min: [{wifi_min.min():.2f}, {wifi_min.max():.2f}] dB')

print()
print('=== 筛选完成 ===')
