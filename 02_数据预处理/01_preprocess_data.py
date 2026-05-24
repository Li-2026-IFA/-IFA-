# -*- coding: utf-8 -*-
"""
IFA天线数据预处理脚本
对应论文2.3节：数据集构建与多维特征数据预处理

功能：
1. 读取HFSS仿真样本数据
2. 清洗未谐振样本（全频段S11 > -10dB）
3. 构建特征矩阵X（几何参数）和标签矩阵Y（S11频响）
4. StandardScaler标准化
5. 划分训练集/测试集

Author: WorkBuddy
Date: 2026-04-28
"""

import os
import numpy as np
import pandas as pd
import glob
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# 路径配置
# ==========================================
DATA_DIR = r"E:\Tian  Xian\BISHE\新建文件夹 (2)\shuju"
OUTPUT_DIR = r"E:\Tian  Xian\BISHE\新建文件夹 (2)\筛选"
LHS_FILE = os.path.join(DATA_DIR, "LHS_Features_X.csv")

# 谐振判定阈值
RESONANCE_THRESHOLD = -10.0  # dB

# 数据集划分比例
TEST_SIZE = 0.2
RANDOM_STATE = 42

# ==========================================
# 模块一：读取LHS设计矩阵
# ==========================================
def load_lhs_features(lhs_file):
    """读取拉丁超立方抽样生成的几何参数矩阵"""
    df_lhs = pd.read_csv(lhs_file, index_col='Sample_ID')
    print(f"[数据加载] LHS设计矩阵: {df_lhs.shape[0]} x {df_lhs.shape[1]}")
    print(f"  特征列: {list(df_lhs.columns)}")
    return df_lhs

# ==========================================
# 模块二：读取S11频响数据
# ==========================================
def load_s11_responses(data_dir, sample_ids):
    """读取所有样本的S11频响曲线"""
    s11_data = {}
    missing_count = 0
    
    for sid in sample_ids:
        csv_file = os.path.join(data_dir, f"Sample_{sid:04d}.csv")
        if os.path.exists(csv_file):
            try:
                df = pd.read_csv(csv_file)
                s11_data[sid] = df['S11_dB'].values
            except Exception as e:
                print(f"  [警告] Sample_{sid:04d} 读取失败: {e}")
                missing_count += 1
        else:
            missing_count += 1
    
    print(f"[数据加载] S11频响数据: {len(s11_data)} 个有效样本")
    if missing_count > 0:
        print(f"  [警告] 缺失样本数: {missing_count}")
    
    return s11_data

# ==========================================
# 模块三：样本有效性筛选
# ==========================================
def filter_valid_samples(s11_data, threshold=RESONANCE_THRESHOLD):
    """
    筛选有效样本：至少有一个频点S11 < threshold
    
    论文依据：
    - 未谐振样本（全频段S11 > -5dB）不具有天线特性
    - 更严格的-10dB阈值确保阻抗匹配质量
    """
    valid_samples = []
    invalid_samples = []
    
    for sid, s11_values in s11_data.items():
        min_s11 = np.min(s11_values)
        if min_s11 < threshold:
            valid_samples.append(sid)
        else:
            invalid_samples.append(sid)
    
    print(f"\n[样本筛选] 谐振阈值: S11 < {threshold} dB")
    print(f"  有效样本: {len(valid_samples)}")
    print(f"  无效样本: {len(invalid_samples)}")
    print(f"  保留率: {len(valid_samples)/len(s11_data)*100:.1f}%")
    
    return valid_samples, invalid_samples

# ==========================================
# 模块四：构建特征矩阵与标签矩阵
# ==========================================
def build_feature_label_matrices(df_lhs, valid_samples):
    """
    构建机器学习数据集
    - X: 5维几何参数 (Length1, Length2, Antenna_Trace_Width, Antenna_Offset, Feed_Offset)
    - Y: 100维S11频响曲线
    """
    # 筛选有效样本的参数
    df_valid = df_lhs.loc[valid_samples].copy()
    
    # 特征矩阵 X (几何参数)
    X = df_valid.values
    feature_names = list(df_valid.columns)
    
    # 标签矩阵 Y (频响曲线)
    Y = []
    for sid in valid_samples:
        csv_file = os.path.join(DATA_DIR, f"Sample_{sid:04d}.csv")
        df_s11 = pd.read_csv(csv_file)
        Y.append(df_s11['S11_dB'].values)
    Y = np.array(Y)
    
    print(f"\n[数据集构建]")
    print(f"  特征矩阵 X: {X.shape} (样本数 x 参数维度)")
    print(f"  标签矩阵 Y: {Y.shape} (样本数 x 频点数)")
    print(f"  频点范围: 1.2 ~ 3.6 GHz, 共{Y.shape[1]}个频点")
    
    return X, Y, feature_names, df_valid.index.tolist()

# ==========================================
# 模块五：数据标准化
# ==========================================
def standardize_data(X, Y):
    """
    StandardScaler标准化
    
    论文依据：
    - 消除多维数据间的量纲差异
    - 保障后续梯度下降寻优过程的平滑性与收敛速度
    """
    scaler_X = StandardScaler()
    scaler_Y = StandardScaler()
    
    X_scaled = scaler_X.fit_transform(X)
    Y_scaled = scaler_Y.fit_transform(Y)
    
    print(f"\n[数据标准化] StandardScaler")
    print(f"  X均值: {scaler_X.mean_}")
    print(f"  X标准差: {scaler_X.scale_}")
    print(f"  Y均值范围: [{scaler_Y.mean_.min():.4f}, {scaler_Y.mean_.max():.4f}]")
    print(f"  Y标准差范围: [{scaler_Y.scale_.min():.4f}, {scaler_Y.scale_.max():.4f}]")
    
    return X_scaled, Y_scaled, scaler_X, scaler_Y

# ==========================================
# 模块六：训练集/测试集划分
# ==========================================
def split_dataset(X, Y, sample_ids, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """划分训练集和测试集"""
    X_train, X_test, Y_train, Y_test, idx_train, idx_test = train_test_split(
        X, Y, sample_ids, 
        test_size=test_size, 
        random_state=random_state
    )
    
    print(f"\n[数据集划分] test_size={test_size*100:.0f}%")
    print(f"  训练集: {X_train.shape[0]} 样本")
    print(f"  测试集: {X_test.shape[0]} 样本")
    
    return X_train, X_test, Y_train, Y_test, idx_train, idx_test

# ==========================================
# 模块七：保存结果
# ==========================================
def save_results(X_train, X_test, Y_train, Y_test, 
                 idx_train, idx_test,
                 scaler_X, scaler_Y,
                 feature_names,
                 invalid_samples):
    """保存所有处理结果到输出目录"""
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. 原始特征数据
    np.save(os.path.join(OUTPUT_DIR, "X_train_raw.npy"), X_train)
    np.save(os.path.join(OUTPUT_DIR, "X_test_raw.npy"), X_test)
    
    # 2. 标准化特征数据
    np.save(os.path.join(OUTPUT_DIR, "X_train_scaled.npy"), X_train)
    np.save(os.path.join(OUTPUT_DIR, "X_test_scaled.npy"), X_test)
    
    # 3. 标签数据（已标准化）
    np.save(os.path.join(OUTPUT_DIR, "Y_train.npy"), Y_train)
    np.save(os.path.join(OUTPUT_DIR, "Y_test.npy"), Y_test)
    
    # 4. 样本索引
    pd.DataFrame({'Sample_ID': idx_train}).to_csv(
        os.path.join(OUTPUT_DIR, "train_indices.csv"), index=False)
    pd.DataFrame({'Sample_ID': idx_test}).to_csv(
        os.path.join(OUTPUT_DIR, "test_indices.csv"), index=False)
    
    # 5. 特征名称
    pd.DataFrame({'Feature': feature_names}).to_csv(
        os.path.join(OUTPUT_DIR, "feature_names.csv"), index=False)
    
    # 6. 标准化参数
    scaler_params = pd.DataFrame({
        'feature': feature_names,
        'mean': scaler_X.mean_,
        'scale': scaler_X.scale_
    })
    scaler_params.to_csv(os.path.join(OUTPUT_DIR, "scaler_X_params.csv"), index=False)
    
    # 7. Y的标准化参数（频点）
    freq_points = np.linspace(1.2, 3.6, Y_train.shape[1])
    scaler_Y_params = pd.DataFrame({
        'freq_GHz': freq_points,
        'mean': scaler_Y.mean_,
        'scale': scaler_Y.scale_
    })
    scaler_Y_params.to_csv(os.path.join(OUTPUT_DIR, "scaler_Y_params.csv"), index=False)
    
    # 8. 被剔除的无效样本
    pd.DataFrame({'Invalid_Sample_ID': invalid_samples}).to_csv(
        os.path.join(OUTPUT_DIR, "invalid_samples.csv"), index=False)
    
    # 9. 处理报告
    report = f"""
================================================================================
IFA天线数据预处理报告
================================================================================
处理时间: {pd.Timestamp.now()}
谐振阈值: S11 < {RESONANCE_THRESHOLD} dB

【数据集统计】
- 原始样本总数: 1150
- 有效样本数: {len(idx_train) + len(idx_test)}
- 无效样本数: {len(invalid_samples)}
- 保留率: {(len(idx_train) + len(idx_test))/1150*100:.1f}%

【特征矩阵 X】
- 维度: {X_train.shape[1]} 维几何参数
- 参数: {', '.join(feature_names)}

【标签矩阵 Y】
- 维度: {Y_train.shape[1]} 维频响
- 频率范围: 1.2 ~ 3.6 GHz

【数据集划分】
- 训练集: {X_train.shape[0]} 样本 ({1-TEST_SIZE*100:.0f}%)
- 测试集: {X_test.shape[0]} 样本 ({TEST_SIZE*100:.0f}%)
- 随机种子: {RANDOM_STATE}

【输出文件】
- X_train_raw.npy / X_test_raw.npy: 原始特征
- X_train_scaled.npy / X_test_scaled.npy: 标准化特征
- Y_train.npy / Y_test.npy: 标准化标签
- scaler_X_params.csv: X标准化参数
- scaler_Y_params.csv: Y标准化参数
- train_indices.csv / test_indices.csv: 样本索引
- invalid_samples.csv: 无效样本列表
================================================================================
"""
    with open(os.path.join(OUTPUT_DIR, "processing_report.txt"), 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"\n[结果保存] 输出目录: {OUTPUT_DIR}")
    print(report)

# ==========================================
# 主程序
# ==========================================
def main():
    print("=" * 70)
    print("IFA天线数据预处理")
    print("论文2.3节：数据集构建与多维特征数据预处理")
    print("=" * 70)
    
    # Step 1: 读取LHS设计矩阵
    print("\n>>> Step 1: 读取LHS设计矩阵")
    df_lhs = load_lhs_features(LHS_FILE)
    
    # Step 2: 读取S11频响数据
    print("\n>>> Step 2: 读取S11频响数据")
    sample_ids = df_lhs.index.tolist()
    s11_data = load_s11_responses(DATA_DIR, sample_ids)
    
    # Step 3: 筛选有效样本
    print("\n>>> Step 3: 筛选有效样本")
    valid_samples, invalid_samples = filter_valid_samples(s11_data, RESONANCE_THRESHOLD)
    
    # Step 4: 构建特征矩阵与标签矩阵
    print("\n>>> Step 4: 构建特征矩阵与标签矩阵")
    X, Y, feature_names, sample_order = build_feature_label_matrices(df_lhs, valid_samples)
    
    # Step 5: 数据标准化
    print("\n>>> Step 5: 数据标准化")
    X_scaled, Y_scaled, scaler_X, scaler_Y = standardize_data(X, Y)
    
    # Step 6: 划分训练集/测试集
    print("\n>>> Step 6: 划分数据集")
    X_train, X_test, Y_train, Y_test, idx_train, idx_test = split_dataset(
        X_scaled, Y_scaled, sample_order)
    
    # Step 7: 保存结果
    print("\n>>> Step 7: 保存结果")
    save_results(X_train, X_test, Y_train, Y_test,
                 idx_train, idx_test,
                 scaler_X, scaler_Y,
                 feature_names,
                 invalid_samples)
    
    print("\n" + "=" * 70)
    print("预处理完成！")
    print("=" * 70)

if __name__ == "__main__":
    main()
