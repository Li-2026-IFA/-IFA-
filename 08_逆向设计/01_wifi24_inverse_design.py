# -*- coding: utf-8 -*-
"""
5.1 典型通信频段的逆向需求输入
================================
Wi-Fi 2.4/5.8GHz双频天线逆向设计
输入目标S11曲线 → Stacking集成逆向推理 → 输出几何参数

功能：
1. 创建Wi-Fi 2.4GHz目标S11曲线
2. 使用Stacking模型进行逆向推理
3. 输出几何参数 (L1, L2, W, AO, FO)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import joblib
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# 路径定义
# ==========================================
BASE_DIR = r"E:\Tian  Xian\BISHE\新建文件夹 (2)"
DATA_DIR = os.path.join(BASE_DIR, "筛选")
MODEL_DIR = os.path.join(BASE_DIR, "基学习器")
META_DIR = os.path.join(BASE_DIR, "Stacking", "4.3_Meta_Learner")
OOF_DIR = os.path.join(BASE_DIR, "Stacking", "OOF")
OUTPUT_DIR = os.path.join(BASE_DIR, "Stacking", "5.1_WiFi24_Inverse_Design")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# 参数定义
PARAM_NAMES = ['Length1', 'Length2', 'Antenna_Trace_Width', 'Antenna_Offset', 'Feed_Offset']
PARAM_UNITS = ['cm', 'cm', 'cm', 'cm', 'cm']
MODEL_NAMES = ['BPNN', 'SVR', 'RF']
BEST_ALPHA = 1000.0

# 频点定义
FREQ_START = 1.2  # GHz
FREQ_END = 3.6    # GHz
N_FREQ = 100
FREQ = np.linspace(FREQ_START, FREQ_END, N_FREQ)

print("=" * 70)
print("5.1 Wi-Fi 2.4GHz 逆向设计")
print("目标频段: 2.4-2.485 GHz")
print("=" * 70)

# ==========================================
# Step 1: 加载训练数据 (获取参数范围)
# ==========================================
print("\n[Step 1] 加载训练数据获取参数范围...")

Y_train = np.load(os.path.join(DATA_DIR, "Y_train.npy"))
X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))

print(f"  训练集参数范围:")
for i, param in enumerate(PARAM_NAMES):
    print(f"    {param}: [{Y_train[:, i].min():.4f}, {Y_train[:, i].max():.4f}] {PARAM_UNITS[i]}")

# ==========================================
# Step 2: 定义Wi-Fi 2.4GHz目标S11曲线
# ==========================================
print("\n[Step 2] 创建Wi-Fi 2.4GHz目标S11曲线...")

def create_wifi24_s11(freq, target_freq=2.45, bandwidth=0.15, min_s11=-25):
    """
    创建Wi-Fi 2.4GHz目标S11曲线
    
    参数:
    - freq: 频率数组 (GHz)
    - target_freq: 目标谐振频率 (GHz)
    - bandwidth: -10dB带宽 (GHz)
    - min_s11: 最小S11值 (dB)
    
    返回:
    - S11目标曲线
    """
    # 高斯型谐振曲线
    s11 = min_s11 * np.exp(-((freq - target_freq) ** 2) / (2 * (bandwidth / 2.355) ** 2))
    return s11

# 创建2.4GHz目标曲线
TARGET_FREQ = 2.45  # Wi-Fi 2.4GHz中心频率
BANDWIDTH = 0.15    # 带宽
MIN_S11 = -25       # 最小S11

wifi24_s11 = create_wifi24_s11(FREQ, TARGET_FREQ, BANDWIDTH, MIN_S11)

print(f"  目标频段: 2.4-2.485 GHz")
print(f"  目标谐振频率: {TARGET_FREQ} GHz")
print(f"  目标S11最小值: {MIN_S11} dB")
print(f"  目标带宽: {BANDWIDTH} GHz")

# ==========================================
# Step 3: 加载基学习器模型
# ==========================================
print("\n[Step 3] 加载Stacking模型...")

def load_base_model(model_name):
    """加载单个基学习器模型和scaler"""
    if model_name == 'RF':
        model_subdir = 'RandomForest'
        model_file = 'rf_model.pkl'
    elif model_name == 'SVR':
        model_subdir = 'SVR'
        model_file = 'svr_model.pkl'
    else:  # BPNN
        model_subdir = 'BPNN'
        model_file = 'bpnn_model.pkl'
    
    model_path = os.path.join(MODEL_DIR, model_subdir, model_file)
    scaler_X_path = os.path.join(MODEL_DIR, model_subdir, 'scaler_X.pkl')
    scaler_Y_path = os.path.join(MODEL_DIR, model_subdir, 'scaler_Y.pkl')
    
    model = joblib.load(model_path)
    scaler_X = joblib.load(scaler_X_path)
    scaler_Y = joblib.load(scaler_Y_path)
    
    return model, scaler_X, scaler_Y

# 加载所有基学习器
base_models = {}
for name in MODEL_NAMES:
    model, scaler_X, scaler_Y = load_base_model(name)
    base_models[name] = {'model': model, 'scaler_X': scaler_X, 'scaler_Y': scaler_Y}
    print(f"  {name} 模型加载完成")

# ==========================================
# Step 4: 加载Ridge元学习器
# ==========================================
print("\n[Step 4] 加载Ridge元学习器...")

# 加载Ridge元学习器预测结果和scaler
# 从训练数据拟合P_OOF的scaler
P_OOF_train = np.load(os.path.join(OOF_DIR, "P_OOF_train.npy"))
from sklearn.preprocessing import StandardScaler
scaler_P = StandardScaler()
scaler_P.fit(P_OOF_train)

# Ridge元学习器使用Y的scaler
scaler_Y_master = StandardScaler()
scaler_Y_master.fit(Y_train)

# 创建Ridge模型
from sklearn.linear_model import Ridge
ridge_final = Ridge(alpha=BEST_ALPHA)
ridge_final.fit(scaler_P.transform(P_OOF_train), Y_train)

print(f"  Ridge元学习器加载完成 (alpha={BEST_ALPHA})")

# ==========================================
# Step 5: 执行逆向推理
# ==========================================
print("\n[Step 5] 执行Wi-Fi 2.4GHz逆向推理...")
print("-" * 70)

def inverse_design(s11_input, verbose=True):
    """
    逆向设计主函数
    输入: S11频响曲线 (100,)
    输出: 几何参数预测 (5,)
    """
    if s11_input.ndim == 1:
        s11_input = s11_input.reshape(1, -1)
    
    base_predictions = {}
    
    # Step 1: 各基学习器独立预测
    for name in MODEL_NAMES:
        model = base_models[name]['model']
        scaler_X = base_models[name]['scaler_X']
        scaler_Y = base_models[name]['scaler_Y']
        
        X_scaled = scaler_X.transform(s11_input)
        pred_scaled = model.predict(X_scaled)
        pred_physical = scaler_Y.inverse_transform(pred_scaled)
        base_predictions[name] = pred_physical[0]
    
    # Step 2: 构建次级特征P_OOF
    p_oof = np.concatenate([
        base_predictions['BPNN'],
        base_predictions['SVR'],
        base_predictions['RF']
    ]).reshape(1, -1)
    
    # Step 3: Ridge元学习器集成预测
    p_oof_scaled = scaler_P.transform(p_oof)
    pred_scaled = ridge_final.predict(p_oof_scaled)
    pred_final = scaler_Y_master.inverse_transform(pred_scaled)
    
    return pred_final[0], base_predictions

# 执行推理
pred_ensemble, base_preds = inverse_design(wifi24_s11)

# 输出结果
print(f"\n{'='*70}")
print(f"Wi-Fi 2.4GHz 逆向设计结果")
print(f"{'='*70}")
print(f"\n输入目标:")
print(f"  目标频段: 2.4-2.485 GHz")
print(f"  目标谐振频率: {TARGET_FREQ} GHz")
print(f"  目标S11最小值: {MIN_S11} dB")
print(f"\n几何参数预测结果:")
print(f"-" * 70)
print(f"  {'参数':<25} | {'Ensemble预测':>12} | {'BPNN':>10} | {'SVR':>10} | {'RF':>10}")
print(f"-" * 70)

for i, param in enumerate(PARAM_NAMES):
    print(f"  {param:<25} | {pred_ensemble[i]:>12.4f} | "
          f"{base_preds['BPNN'][i]:>10.4f} | {base_preds['SVR'][i]:>10.4f} | {base_preds['RF'][i]:>10.4f}")
print(f"-" * 70)

# 参数合理性检查
print(f"\n参数合理性检查:")
for i, param in enumerate(PARAM_NAMES):
    min_val = Y_train[:, i].min()
    max_val = Y_train[:, i].max()
    val = pred_ensemble[i]
    if val < min_val or val > max_val:
        status = "⚠️ 超出训练范围"
    else:
        status = "✓ 范围内"
    print(f"  {param}: {val:.4f} [{min_val:.4f}, {max_val:.4f}] {status}")

# ==========================================
# Step 6: 可视化
# ==========================================
print("\n[Step 6] 生成可视化...")

fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# 图1: 目标S11曲线
ax1 = axes[0, 0]
ax1.fill_between(FREQ, wifi24_s11, -60, alpha=0.3, color='green', label='S11 < -10dB区域')
ax1.plot(FREQ, wifi24_s11, 'b-', linewidth=2, label='Wi-Fi 2.4GHz 目标S11')
ax1.axhline(y=-10, color='r', linestyle='--', linewidth=1, label='-10dB阈值')
ax1.axvspan(2.4, 2.485, alpha=0.2, color='yellow', label='Wi-Fi 2.4GHz频段')
ax1.set_xlabel('Frequency (GHz)', fontsize=11)
ax1.set_ylabel('S11 (dB)', fontsize=11)
ax1.set_title('Wi-Fi 2.4GHz 目标S11曲线', fontsize=12, fontweight='bold')
ax1.legend(loc='lower right')
ax1.grid(True, alpha=0.3)
ax1.set_ylim([-60, 0])
ax1.set_xlim([1.2, 3.6])

# 图2: 几何参数预测柱状图
ax2 = axes[0, 1]
x = np.arange(len(PARAM_NAMES))
width = 0.2

# 绘制训练数据范围
for i, param in enumerate(PARAM_NAMES):
    min_val = Y_train[:, i].min()
    max_val = Y_train[:, i].max()
    ax2.barh(i, max_val - min_val, left=min_val, height=0.3, 
             color='lightgray', alpha=0.5, label='训练范围' if i == 0 else '')

# 绘制各模型预测
colors = {'BPNN': '#4ECDC4', 'SVR': '#95E86D', 'RF': '#FFD166'}
for idx, name in enumerate(MODEL_NAMES):
    ax2.barh(x + (idx-0.5)*width, base_preds[name], width, label=f'{name}预测', 
             color=colors[name], alpha=0.8)
ax2.barh(x + 1.5*width, pred_ensemble, width, label='Ensemble预测', color='#06D6A0', linewidth=2)

ax2.set_yticks(x)
ax2.set_yticklabels(PARAM_NAMES)
ax2.set_xlabel('参数值 (cm)', fontsize=11)
ax2.set_title('几何参数预测结果', fontsize=12, fontweight='bold')
ax2.legend(loc='lower right')
ax2.grid(True, alpha=0.3, axis='x')

# 图3: 模型对比雷达图
ax3 = axes[1, 0]
# 归一化各参数到0-1范围
normalized_preds = {}
for name in MODEL_NAMES + ['Ensemble']:
    if name == 'Ensemble':
        vals = pred_ensemble
    else:
        vals = base_preds[name]
    normalized = [(vals[i] - Y_train[:, i].min()) / (Y_train[:, i].max() - Y_train[:, i].min()) 
                 for i in range(len(PARAM_NAMES))]
    normalized_preds[name] = normalized

# 简化为柱状图对比
angles = np.linspace(0, 2*np.pi, len(PARAM_NAMES), endpoint=False).tolist()
angles += angles[:1]

ax3.axis('off')
ax3.set_title('各模型预测值对比', fontsize=12, fontweight='bold')

# 创建表格
table_data = []
for i, param in enumerate(PARAM_NAMES):
    row = [param]
    for name in MODEL_NAMES + ['Ensemble']:
        row.append(f"{normalized_preds[name][i]:.3f}")
    table_data.append(row)

col_labels = ['参数'] + MODEL_NAMES + ['Ensemble']
table = ax3.table(cellText=table_data, colLabels=col_labels, loc='center',
                  cellLoc='center', colColours=['lightblue']*6)
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 1.8)

# 图4: 输出几何参数详细信息
ax4 = axes[1, 1]
ax4.axis('off')

# 创建结果文本
result_text = f"""
┌────────────────────────────────────────────────────────────────┐
│           Wi-Fi 2.4GHz 逆向设计几何参数                         │
├────────────────────────────────────────────────────────────────┤
│                                                                │
│   📡 天线长度1 (Length1):     {pred_ensemble[0]:>8.4f} cm                     │
│                                                                │
│   📏 天线长度2 (Length2):     {pred_ensemble[1]:>8.4f} cm                     │
│                                                                │
│   ▭ 走线宽度 (Trace_W):       {pred_ensemble[2]:>8.4f} cm                     │
│                                                                │
│   ↔ 天线偏移 (Antenna_Off):   {pred_ensemble[3]:>8.4f} cm                     │
│                                                                │
│   ⚡ 馈电偏移 (Feed_Off):     {pred_ensemble[4]:>8.4f} cm                     │
│                                                                │
├────────────────────────────────────────────────────────────────┤
│   模型集成: Stacking (BPNN + SVR + RF → Ridge)                 │
│   测试集性能: R² ≈ 0.9688, RMSE ≈ 0.1787 cm                    │
└────────────────────────────────────────────────────────────────┘
"""

ax4.text(0.5, 0.5, result_text, fontsize=11, ha='center', va='center',
         family='monospace', transform=ax4.transAxes,
         bbox=dict(boxstyle='round', facecolor='lightyellow', edgecolor='orange', linewidth=2))

plt.suptitle('5.1 Wi-Fi 2.4GHz 逆向设计结果', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '5.1_WiFi24_inverse_design.png'), dpi=150, bbox_inches='tight')
plt.close()
print(f"  5.1_WiFi24_inverse_design.png 已保存")

# ==========================================
# Step 7: 保存结果
# ==========================================
print("\n[Step 7] 保存结果...")

# 保存预测的几何参数
import pandas as pd

result_df = pd.DataFrame({
    '参数名称': PARAM_NAMES,
    '参数说明': ['天线长度1', '天线长度2', '走线宽度', '天线偏移', '馈电偏移'],
    '单位': PARAM_UNITS,
    'Ensemble预测': pred_ensemble,
    'BPNN预测': [base_preds['BPNN'][i] for i in range(5)],
    'SVR预测': [base_preds['SVR'][i] for i in range(5)],
    'RF预测': [base_preds['RF'][i] for i in range(5)],
    '训练最小值': [Y_train[:, i].min() for i in range(5)],
    '训练最大值': [Y_train[:, i].max() for i in range(5)]
})
result_df.to_csv(os.path.join(OUTPUT_DIR, '5.1_WiFi24_geometry_parameters.csv'), index=False, encoding='utf-8-sig')
print(f"  5.1_WiFi24_geometry_parameters.csv 已保存")

# 保存目标S11曲线
np.save(os.path.join(OUTPUT_DIR, '5.1_WiFi24_target_S11.npy'), wifi24_s11)

# 保存HFSS导入格式
hfss_params = pd.DataFrame({
    'Length1': [pred_ensemble[0]],
    'Length2': [pred_ensemble[1]],
    'Antenna_Trace_Width': [pred_ensemble[2]],
    'Antenna_Offset': [pred_ensemble[3]],
    'Feed_Offset': [pred_ensemble[4]]
})
hfss_params.to_csv(os.path.join(OUTPUT_DIR, '5.1_HFSS_geometry_parameters.csv'), index=False)
print(f"  5.1_HFSS_geometry_parameters.csv 已保存 (可用于HFSS导入)")

# 保存完整报告
report = f"""
================================================================================
5.1 Wi-Fi 2.4GHz 逆向设计结果报告
================================================================================
生成时间: {pd.Timestamp.now()}

【设计目标】
--------------------------------------------------------------------------------
目标频段: Wi-Fi 2.4GHz (2.4-2.485 GHz)
目标谐振频率: {TARGET_FREQ} GHz
目标S11最小值: {MIN_S11} dB
目标带宽: {BANDWIDTH} GHz

【输入数据】
--------------------------------------------------------------------------------
频率范围: {FREQ_START} - {FREQ_END} GHz
频点数量: {N_FREQ}
频点间隔: {(FREQ_END - FREQ_START) / (N_FREQ - 1):.4f} GHz

【几何参数预测结果】
--------------------------------------------------------------------------------
参数名称              | Ensemble预测  | BPNN       | SVR        | RF         | 单位
--------------------------------------------------------------------------------
Length1              | {pred_ensemble[0]:>12.4f} | {base_preds['BPNN'][0]:>10.4f} | {base_preds['SVR'][0]:>10.4f} | {base_preds['RF'][0]:>10.4f} | cm
Length2              | {pred_ensemble[1]:>12.4f} | {base_preds['BPNN'][1]:>10.4f} | {base_preds['SVR'][1]:>10.4f} | {base_preds['RF'][1]:>10.4f} | cm
Antenna_Trace_Width  | {pred_ensemble[2]:>12.4f} | {base_preds['BPNN'][2]:>10.4f} | {base_preds['SVR'][2]:>10.4f} | {base_preds['RF'][2]:>10.4f} | cm
Antenna_Offset       | {pred_ensemble[3]:>12.4f} | {base_preds['BPNN'][3]:>10.4f} | {base_preds['SVR'][3]:>10.4f} | {base_preds['RF'][3]:>10.4f} | cm
Feed_Offset          | {pred_ensemble[4]:>12.4f} | {base_preds['BPNN'][4]:>10.4f} | {base_preds['SVR'][4]:>10.4f} | {base_preds['RF'][4]:>10.4f} | cm

【训练数据参数范围】
--------------------------------------------------------------------------------
参数名称              | 最小值        | 最大值        | 单位
--------------------------------------------------------------------------------
Length1              | {Y_train[:, 0].min():>12.4f} | {Y_train[:, 0].max():>12.4f} | cm
Length2              | {Y_train[:, 1].min():>12.4f} | {Y_train[:, 1].max():>12.4f} | cm
Antenna_Trace_Width  | {Y_train[:, 2].min():>12.4f} | {Y_train[:, 2].max():>12.4f} | cm
Antenna_Offset       | {Y_train[:, 3].min():>12.4f} | {Y_train[:, 3].max():>12.4f} | cm
Feed_Offset          | {Y_train[:, 4].min():>12.4f} | {Y_train[:, 4].max():>12.4f} | cm

【下一步: HFSS验证】
--------------------------------------------------------------------------------
将上述几何参数导入HFSS进行全波电磁仿真，验证S11曲线是否满足目标要求。

HFSS导入文件: 5.1_HFSS_geometry_parameters.csv

================================================================================
"""

with open(os.path.join(OUTPUT_DIR, '5.1_inverse_design_report.txt'), 'w', encoding='utf-8') as f:
    f.write(report)
print(f"  5.1_inverse_design_report.txt 已保存")

# ==========================================
# 完成
# ==========================================
print("\n" + "=" * 70)
print("5.1 Wi-Fi 2.4GHz 逆向设计完成!")
print("=" * 70)
print(f"\n几何参数预测结果:")
for i, param in enumerate(PARAM_NAMES):
    print(f"  {param}: {pred_ensemble[i]:.4f} {PARAM_UNITS[i]}")
print(f"\n结果已保存至: {OUTPUT_DIR}")
print("=" * 70)
