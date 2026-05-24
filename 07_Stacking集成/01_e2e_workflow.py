# -*- coding: utf-8 -*-
"""
4.4 逆向设计端到端工作流 (修正版)
============================
输入S11 → 基模型推理 → 元学习器集成 → 输出几何参数

修复: 使用OOF目录中已有的物理空间test predictions
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# 路径定义
# ==========================================
BASE_DIR = r"E:\Tian  Xian\BISHE\新建文件夹 (2)"
DATA_DIR = os.path.join(BASE_DIR, "筛选")
OOF_DIR = os.path.join(BASE_DIR, "Stacking", "OOF")
META_DIR = os.path.join(BASE_DIR, "Stacking", "4.3_Meta_Learner")
SCRIPT_DIR = os.path.join(BASE_DIR, "脚本")
OUTPUT_DIR = os.path.join(BASE_DIR, "Stacking", "4.4_E2E_Workflow")
MODEL_DIR = os.path.join(BASE_DIR, "基学习器")

os.makedirs(OUTPUT_DIR, exist_ok=True)

PARAM_NAMES = ['Length1', 'Length2', 'Antenna_Trace_Width', 'Antenna_Offset', 'Feed_Offset']
PARAM_UNITS = ['cm', 'cm', 'cm', 'cm', 'cm']
MODEL_NAMES = ['BPNN', 'SVR', 'RF']
BEST_ALPHA = 1000.0  # 从4.3训练结果获得

print("=" * 70)
print("4.4 逆向设计端到端工作流 (修正版)")
print("输入S11 → 基模型推理 → 元学习器集成 → 输出几何参数")
print("=" * 70)

# ==========================================
# Step 1: 加载数据
# ==========================================
print("\n[Step 1] 加载数据...")

# 加载训练和测试数据
X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
Y_train = np.load(os.path.join(DATA_DIR, "Y_train.npy"))
X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
Y_test = np.load(os.path.join(DATA_DIR, "Y_test.npy"))

# 加载P_OOF特征矩阵
P_OOF_train = np.load(os.path.join(OOF_DIR, "P_OOF_train.npy"))
P_OOF_test = np.load(os.path.join(OOF_DIR, "P_OOF_test.npy"))
Y_train_original = np.load(os.path.join(OOF_DIR, "Y_train_original.npy"))

print(f"  训练集: X={X_train.shape}, Y={Y_train.shape}")
print(f"  测试集: X={X_test.shape}, Y={Y_test.shape}")
print(f"  P_OOF训练: {P_OOF_train.shape}")
print(f"  P_OOF测试: {P_OOF_test.shape}")

# 加载基学习器的物理空间test predictions (已反标准化)
test_preds = {}
for name in MODEL_NAMES:
    # 从step3加载物理空间的预测
    preds_physical = np.load(os.path.join(OOF_DIR, f"test_predictions_{name.lower()}.npy"))
    # 需要反标准化
    scaler_Y = StandardScaler()
    scaler_Y.fit(Y_train)
    test_preds[name] = scaler_Y.inverse_transform(preds_physical)
    print(f"  {name} test predictions: {test_preds[name].shape} (物理空间)")

# 加载Ridge元学习器的测试预测 (step3生成)
Y_pred_ridge = np.load(os.path.join(META_DIR, "Y_pred_test_ridge.npy"))
print(f"  Ridge集成预测: {Y_pred_ridge.shape}")

# ==========================================
# Step 2: 构建P_OOF测试集
# ==========================================
print("\n[Step 2] 构建P_OOF测试集...")

# 构建P_OOF_test (使用物理空间预测)
P_OOF_test_physical = np.column_stack([
    test_preds['BPNN'],
    test_preds['SVR'],
    test_preds['RF']
])
print(f"  P_OOF_test (物理空间): {P_OOF_test_physical.shape}")

# ==========================================
# Step 3: 加载Ridge元学习器预测
# ==========================================
print("\n[Step 3] 加载Ridge元学习器预测...")

# 直接使用step3生成的Ridge预测结果
Y_pred_ensemble = Y_pred_ridge.copy()
print(f"  Ridge预测: {Y_pred_ensemble.shape}")
print(f"  预测均值: {Y_pred_ensemble.mean(axis=0)}")
print(f"  预测标准差: {Y_pred_ensemble.std(axis=0)}")

# ==========================================
# Step 4: 评估结果
# ==========================================
print("\n[Step 4] 评估结果...")

print("\n  测试集性能对比:")
print("-" * 70)
print(f"  {'模型':<15} | {'整体R²':>12} | {'整体RMSE':>12}")
print("-" * 70)

all_r2 = {}
all_rmse = {}

for name in MODEL_NAMES:
    r2 = r2_score(Y_test.flatten(), test_preds[name].flatten())
    rmse = np.sqrt(mean_squared_error(Y_test, test_preds[name]))
    all_r2[name] = r2
    all_rmse[name] = rmse
    print(f"  {name:<15} | {r2:>12.6f} | {rmse:>12.6f}")

ensemble_r2 = r2_score(Y_test.flatten(), Y_pred_ensemble.flatten())
ensemble_rmse = np.sqrt(mean_squared_error(Y_test, Y_pred_ensemble))
all_r2['Ridge_Ensemble'] = ensemble_r2
all_rmse['Ridge_Ensemble'] = ensemble_rmse
print("-" * 70)
print(f"  {'Ridge_Ensemble':<15} | {ensemble_r2:>12.6f} | {ensemble_rmse:>12.6f}")
print("-" * 70)

# 分参数R²
print("\n  分参数R²对比:")
print("-" * 85)
header = "  " + "参数".ljust(20) + " | " + " | ".join([n.center(10) for n in MODEL_NAMES]) + " | " + "Ensemble".center(12)
print(header)
print("-" * 85)

param_r2 = {name: [] for name in MODEL_NAMES}
param_r2['Ensemble'] = []

for i, param in enumerate(PARAM_NAMES):
    row = f"  {param:<20} |"
    for name in MODEL_NAMES:
        r2_i = r2_score(Y_test[:, i], test_preds[name][:, i])
        param_r2[name].append(r2_i)
        row += f" {r2_i:>10.6f} |"
    r2_e = r2_score(Y_test[:, i], Y_pred_ensemble[:, i])
    param_r2['Ensemble'].append(r2_e)
    row += f" {r2_e:>12.6f}"
    print(row)

print("-" * 85)

# ==========================================
# Step 5: 定义推理函数
# ==========================================
print("\n[Step 5] 定义推理函数...")

def ensemble_predict_ridge(s11_input, alpha=BEST_ALPHA):
    """
    使用Ridge元学习器进行集成预测
    输入: 原始S11数据 (100,) 或 (1, 100)
    输出: 几何参数预测 (5,) + 各基学习器预测 (dict)
    """
    # 预处理
    if s11_input.ndim == 1:
        s11_input = s11_input.reshape(1, -1)
    
    # Step 1: 各基学习器独立预测
    base_predictions = {}
    for name in MODEL_NAMES:
        # 加载模型和scaler
        model_path = os.path.join(MODEL_DIR, name if name != 'RF' else 'RandomForest', 
                                  f"{name.lower()}_model.pkl")
        scaler_X_path = os.path.join(MODEL_DIR, name if name != 'RF' else 'RandomForest', 
                                      "scaler_X.pkl")
        scaler_Y_path = os.path.join(MODEL_DIR, name if name != 'RF' else 'RandomForest', 
                                      "scaler_Y.pkl")
        
        model = joblib.load(model_path)
        scaler_X = joblib.load(scaler_X_path)
        scaler_Y = joblib.load(scaler_Y_path)
        
        # 推理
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
    
    # Step 3: Ridge元学习器预测
    p_oof_scaled = scaler_P.transform(p_oof)
    pred_scaled = ridge_final.predict(p_oof_scaled)
    pred_final = scaler_Y_master.inverse_transform(pred_scaled)
    
    return pred_final[0], base_predictions

print("  推理函数定义完成!")

# ==========================================
# Step 6: 可视化
# ==========================================
print("\n[Step 6] 生成可视化...")

colors = {'BPNN': '#4ECDC4', 'SVR': '#95E86D', 'RF': '#FFD166'}

# 图1: 端到端流程架构图
fig1, ax1 = plt.subplots(figsize=(16, 10))
ax1.axis('off')
ax1.text(0.5, 0.95, '4.4 逆向设计端到端工作流', fontsize=18, fontweight='bold',
         ha='center', va='top', transform=ax1.transAxes)

# 第一层: S11输入
ax1.add_patch(plt.Rectangle((0.05, 0.7), 0.12, 0.15, fill=True, 
                              facecolor='lightblue', edgecolor='navy', linewidth=2))
ax1.text(0.11, 0.775, 'S11频响\n(100频点)\n1.2-3.6 GHz', fontsize=9, ha='center', va='center', transform=ax1.transAxes)

for idx, (name, y_pos) in enumerate(zip(MODEL_NAMES, [0.85, 0.775, 0.70])):
    ax1.add_patch(plt.Rectangle((0.22, y_pos-0.04), 0.14, 0.1, fill=True,
                                  facecolor=colors[name], edgecolor='black', linewidth=1.5))
    ax1.text(0.29, y_pos, f'{name}\nR2={all_r2[name]:.4f}', fontsize=8, 
             ha='center', va='center', transform=ax1.transAxes, fontweight='bold')

ax1.add_patch(plt.Rectangle((0.40, 0.68), 0.14, 0.19, fill=True,
                              facecolor='lavender', edgecolor='purple', linewidth=2))
ax1.text(0.47, 0.775, 'P_OOF\n次级特征\n(15维)\n[BPNN|SVR|RF]', 
         fontsize=8, ha='center', va='center', transform=ax1.transAxes)

ax1.add_patch(plt.Rectangle((0.58, 0.68), 0.14, 0.19, fill=True,
                              facecolor='lightgreen', edgecolor='darkgreen', linewidth=2))
ax1.text(0.65, 0.775, f'Ridge\nalpha={BEST_ALPHA}\nL2正则化\n集成学习', 
         fontsize=8, ha='center', va='center', transform=ax1.transAxes)

ax1.add_patch(plt.Rectangle((0.76, 0.65), 0.18, 0.25, fill=True,
                              facecolor='lightyellow', edgecolor='orange', linewidth=2))
ax1.text(0.85, 0.775, '几何参数预测\n(5个参数)', fontsize=9, ha='center', va='center', 
         transform=ax1.transAxes)

ax1.text(0.5, 0.45, 
         f'端到端工作流性能统计\n'
         f'{"━"*50}\n'
         f'测试集 R2 = {ensemble_r2:.6f}  |  RMSE = {ensemble_rmse:.6f}\n'
         f'相对于最佳基学习器提升: {(ensemble_r2 - max(all_r2.values())):+.6f}',
         fontsize=10, ha='center', va='center', transform=ax1.transAxes,
         bbox=dict(boxstyle='round', facecolor='lightyellow', edgecolor='orange', linewidth=2))

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '4.4_E2E_architecture.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  4.4_E2E_architecture.png 已保存")

# 图2: 模型性能对比柱状图
fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))

ax2a = axes2[0]
model_names_plot = MODEL_NAMES + ['Ridge\nEnsemble']
r2_values = [all_r2[name] for name in MODEL_NAMES] + [all_r2['Ridge_Ensemble']]
colors_list = ['#4ECDC4', '#95E86D', '#FFD166', '#06D6A0']
bars = ax2a.bar(model_names_plot, r2_values, color=colors_list, edgecolor='black')
ax2a.set_ylabel('测试集 R2', fontsize=11)
ax2a.set_title('各模型测试集R2对比', fontsize=12, fontweight='bold')
ax2a.set_ylim([min(r2_values)-0.01, max(r2_values)+0.01])
ax2a.grid(True, alpha=0.3, axis='y')
for bar, r2 in zip(bars, r2_values):
    ax2a.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002, 
              f'{r2:.4f}', ha='center', va='bottom', fontsize=10)

ax2b = axes2[1]
x = np.arange(len(PARAM_NAMES))
width = 0.2
for idx, name in enumerate(MODEL_NAMES):
    ax2b.bar(x - 0.3 + idx*width, param_r2[name], width, label=name, color=colors[name])
ax2b.bar(x + 0.3, param_r2['Ensemble'], width, label='Ensemble', color='#06D6A0')
ax2b.set_xlabel('几何参数', fontsize=11)
ax2b.set_ylabel('测试集 R2', fontsize=11)
ax2b.set_title('分参数测试集R2对比', fontsize=12, fontweight='bold')
ax2b.set_xticks(x)
ax2b.set_xticklabels(['Length1', 'Length2', 'Trace_W', 'Offset', 'Feed_Off'], rotation=15)
ax2b.legend(loc='lower right')
ax2b.grid(True, alpha=0.3, axis='y')

plt.suptitle('4.4 端到端工作流性能评估', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '4.4_performance_comparison.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  4.4_performance_comparison.png 已保存")

# 图3: 预测散点图
fig3, axes3 = plt.subplots(2, 3, figsize=(15, 10))
for i, param in enumerate(PARAM_NAMES):
    ax = axes3[i // 3, i % 3]
    ax.scatter(Y_test[:, i], Y_pred_ensemble[:, i], alpha=0.5, s=20, c='#06D6A0', edgecolors='none')
    min_val = min(Y_test[:, i].min(), Y_pred_ensemble[:, i].min())
    max_val = max(Y_test[:, i].max(), Y_pred_ensemble[:, i].max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Ideal')
    r2_i = r2_score(Y_test[:, i], Y_pred_ensemble[:, i])
    rmse_i = np.sqrt(mean_squared_error(Y_test[:, i], Y_pred_ensemble[:, i]))
    ax.set_title(f'{param}\nR2={r2_i:.4f}, RMSE={rmse_i:.4f}', fontsize=10)
    ax.set_xlabel('True (cm)')
    ax.set_ylabel('Predicted (cm)')
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)

axes3[1, 2].axis('off')
stats_text = f'E2E Workflow Stats\n{"-"*25}\n'
stats_text += f'Samples: {len(Y_test)}\n'
stats_text += f'Overall R2: {ensemble_r2:.6f}\n'
stats_text += f'Overall RMSE: {ensemble_rmse:.6f}\n\n'
stats_text += 'Per-Parameter R2:\n'
for i, p in enumerate(PARAM_NAMES):
    stats_text += f'  {p}: {param_r2["Ensemble"][i]:.4f}\n'
axes3[1, 2].text(0.5, 0.5, stats_text, fontsize=10, ha='center', va='center',
                 transform=axes3[1, 2].transAxes, family='monospace',
                 bbox=dict(boxstyle='round', facecolor='lightyellow', edgecolor='orange'))

plt.suptitle('4.4 Ridge Ensemble - Test Set Prediction vs True', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '4.4_test_scatter.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  4.4_test_scatter.png 已保存")

# 图4: 单样本推理演示
fig4, axes4 = plt.subplots(1, 2, figsize=(14, 6))

sample_idx = 50
sample_s11 = X_test[sample_idx]
sample_true = Y_test[sample_idx]
pred_final, base_preds = ensemble_predict_ridge(sample_s11)

ax4a = axes4[0]
freq = np.linspace(1.2, 3.6, 100)
ax4a.plot(freq, sample_s11, 'b-', linewidth=2, label='S11')
ax4a.axhline(y=-10, color='r', linestyle='--', linewidth=1, label='-10dB threshold')
ax4a.fill_between(freq, sample_s11, -60, where=(sample_s11 < -10), 
                  alpha=0.3, color='green', label='Resonance region')
ax4a.set_xlabel('Frequency (GHz)', fontsize=11)
ax4a.set_ylabel('S11 (dB)', fontsize=11)
ax4a.set_title(f'Test Sample #{sample_idx} S11 Response', fontsize=12, fontweight='bold')
ax4a.legend(loc='lower right')
ax4a.grid(True, alpha=0.3)
ax4a.set_ylim([-60, 0])

ax4b = axes4[1]
x = np.arange(len(PARAM_NAMES))
width = 0.12
ax4b.barh(x - 1.5*width, sample_true, width, label='True', color='steelblue')
for idx, name in enumerate(MODEL_NAMES):
    ax4b.barh(x + (idx-0.5)*width, base_preds[name], width, label=f'{name} pred', 
              color=colors[name], alpha=0.8)
ax4b.barh(x + 1.5*width, pred_final, width, label='Ensemble pred', color='#06D6A0', linewidth=2)
ax4b.set_yticks(x)
ax4b.set_yticklabels(PARAM_NAMES)
ax4b.set_xlabel('Parameter value (cm)', fontsize=11)
ax4b.set_title(f'Sample #{sample_idx} Geometry Prediction', fontsize=12, fontweight='bold')
ax4b.legend(loc='lower right')
ax4b.grid(True, alpha=0.3, axis='x')

error_text = f'Prediction Error (RMSE):\n'
for name in MODEL_NAMES + ['Ensemble']:
    if name == 'Ensemble':
        rmse = np.sqrt(mean_squared_error(sample_true, pred_final))
    else:
        rmse = np.sqrt(mean_squared_error(sample_true, base_preds[name]))
    error_text += f'{name}: {rmse:.4f}\n'
ax4b.text(0.02, 0.98, error_text, fontsize=8, transform=ax4b.transAxes,
          verticalalignment='top', family='monospace',
          bbox=dict(boxstyle='round', facecolor='white', edgecolor='gray'))

plt.suptitle('4.4 Single Sample Inverse Design Demo', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '4.4_single_sample_demo.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  4.4_single_sample_demo.png 已保存")

# ==========================================
# Step 7: 保存结果
# ==========================================
print("\n[Step 7] 保存结果...")

# 保存预测结果
np.save(os.path.join(OUTPUT_DIR, 'Y_pred_e2e.npy'), Y_pred_ensemble)
np.save(os.path.join(OUTPUT_DIR, 'Y_true_test.npy'), Y_test)
np.save(os.path.join(OUTPUT_DIR, 'P_OOF_test.npy'), P_OOF_test_physical)

for name in MODEL_NAMES:
    np.save(os.path.join(OUTPUT_DIR, f'Y_pred_{name.lower()}.npy'), test_preds[name])

# 保存性能汇总
summary_df = pd.DataFrame({
    'Parameter': PARAM_NAMES,
    'True_Mean': Y_test.mean(axis=0),
    'True_Std': Y_test.std(axis=0),
    'Pred_Mean': Y_pred_ensemble.mean(axis=0),
    'Pred_Std': Y_pred_ensemble.std(axis=0),
    'R2_BPNN': param_r2['BPNN'],
    'R2_SVR': param_r2['SVR'],
    'R2_RF': param_r2['RF'],
    'R2_Ensemble': param_r2['Ensemble']
})
summary_df.to_csv(os.path.join(OUTPUT_DIR, '4.4_performance_summary.csv'), index=False)
print("  4.4_performance_summary.csv 已保存")

# 保存完整报告
report = f"""
================================================================================
4.4 逆向设计端到端工作流 - 完整报告
================================================================================
生成时间: {pd.Timestamp.now()}

【工作流概述】
--------------------------------------------------------------------------------
本工作流实现从S11频响数据到几何参数的端到端逆向设计预测。
采用Stacking集成学习策略，结合多个基学习器和一个Ridge元学习器。

【网络架构】
--------------------------------------------------------------------------------
输入层: S11频响 (100个频点, 1.2-3.6 GHz)
  |
基学习器层:
  |- BPNN (反向传播神经网络): R2 = {all_r2['BPNN']:.6f}
  |- SVR (支持向量回归): R2 = {all_r2['SVR']:.6f}
  |- RF (随机森林): R2 = {all_r2['RF']:.6f}
  |
次级特征构建: P_OOF (15维) = [BPNN预测 | SVR预测 | RF预测]
  |
元学习器层:
  |- Ridge回归 (alpha={BEST_ALPHA}, L2正则化)
  |
输出层: 5个几何参数预测

【整体性能】
--------------------------------------------------------------------------------
测试集样本数: {len(Y_test)}
测试集 R2: {ensemble_r2:.6f}
测试集 RMSE: {ensemble_rmse:.6f}

相对于最佳基学习器的提升:
  - vs BPNN: {(ensemble_r2 - all_r2['BPNN']):+.6f}
  - vs SVR: {(ensemble_r2 - all_r2['SVR']):+.6f}
  - vs RF: {(ensemble_r2 - all_r2['RF']):+.6f}

【分参数性能】
--------------------------------------------------------------------------------
{summary_df.to_string(index=False)}

【各模型分参数R2】
--------------------------------------------------------------------------------
参数             | BPNN      | SVR       | RF        | Ensemble
Length1          | {param_r2['BPNN'][0]:>9.6f} | {param_r2['SVR'][0]:>9.6f} | {param_r2['RF'][0]:>9.6f} | {param_r2['Ensemble'][0]:>9.6f}
Length2          | {param_r2['BPNN'][1]:>9.6f} | {param_r2['SVR'][1]:>9.6f} | {param_r2['RF'][1]:>9.6f} | {param_r2['Ensemble'][1]:>9.6f}
Antenna_Trace_W | {param_r2['BPNN'][2]:>9.6f} | {param_r2['SVR'][2]:>9.6f} | {param_r2['RF'][2]:>9.6f} | {param_r2['Ensemble'][2]:>9.6f}
Antenna_Offset  | {param_r2['BPNN'][3]:>9.6f} | {param_r2['SVR'][3]:>9.6f} | {param_r2['RF'][3]:>9.6f} | {param_r2['Ensemble'][3]:>9.6f}
Feed_Offset     | {param_r2['BPNN'][4]:>9.6f} | {param_r2['SVR'][4]:>9.6f} | {param_r2['RF'][4]:>9.6f} | {param_r2['Ensemble'][4]:>9.6f}

【推理示例】(样本 #{sample_idx})
--------------------------------------------------------------------------------
输入S11最小值: {sample_s11.min():.2f} dB
几何参数对比:
  Length1             : 真实值={sample_true[0]:>8.4f} | 预测值={pred_final[0]:>8.4f} | 误差={abs(sample_true[0]-pred_final[0]):>8.4f}
  Length2             : 真实值={sample_true[1]:>8.4f} | 预测值={pred_final[1]:>8.4f} | 误差={abs(sample_true[1]-pred_final[1]):>8.4f}
  Antenna_Trace_Width : 真实值={sample_true[2]:>8.4f} | 预测值={pred_final[2]:>8.4f} | 误差={abs(sample_true[2]-pred_final[2]):>8.4f}
  Antenna_Offset      : 真实值={sample_true[3]:>8.4f} | 预测值={pred_final[3]:>8.4f} | 误差={abs(sample_true[3]-pred_final[3]):>8.4f}
  Feed_Offset         : 真实值={sample_true[4]:>8.4f} | 预测值={pred_final[4]:>8.4f} | 误差={abs(sample_true[4]-pred_final[4]):>8.4f}

【使用方法】
--------------------------------------------------------------------------------
# 加载模型和执行推理
from step4_e2e_workflow import ensemble_predict_ridge
import numpy as np

# 输入: S11频响数据 (100,)
s11_input = np.array([...])  # 100个频点的S11值

# 预测
pred_final, base_preds = ensemble_predict_ridge(s11_input)
print(f"预测的几何参数: {pred_final}")

【输出文件列表】
--------------------------------------------------------------------------------
{OUTPUT_DIR}/:
  4.4_E2E_architecture.png     - 端到端架构图
  4.4_performance_comparison.png - 性能对比图
  4.4_test_scatter.png         - 测试集散点图
  4.4_single_sample_demo.png   - 单样本演示图
  
  Y_pred_e2e.npy               - Ridge集成模型预测
  Y_pred_bpnn.npy             - BPNN预测
  Y_pred_svr.npy              - SVR预测
  Y_pred_rf.npy               - RF预测
  Y_true_test.npy              - 测试集真实值
  P_OOF_test.npy              - 测试集次级特征
  
  4.4_performance_summary.csv   - 性能汇总
  4.4_E2E_report.txt            - 本报告

================================================================================
"""

with open(os.path.join(OUTPUT_DIR, '4.4_E2E_report.txt'), 'w', encoding='utf-8') as f:
    f.write(report)
print("  4.4_E2E_report.txt 已保存")

# ==========================================
# 完成
# ==========================================
print("\n" + "=" * 70)
print("4.4 逆向设计端到端工作流完成!")
print("=" * 70)
print(f"\n整体性能:")
print(f"  测试集 R2: {ensemble_r2:.6f}")
print(f"  测试集 RMSE: {ensemble_rmse:.6f}")
print(f"\n结果已保存至: {OUTPUT_DIR}")
print("=" * 70)
