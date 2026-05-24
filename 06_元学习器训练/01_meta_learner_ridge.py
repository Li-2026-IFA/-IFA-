# -*- coding: utf-8 -*-
"""
4.3 元学习器(Meta-Learner): Ridge岭回归 (修正版)
=====================================
修复: 基学习器测试预测需要反标准化到物理空间后再评估
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = r"E:\Tian  Xian\BISHE\新建文件夹 (2)"
DATA_DIR = os.path.join(BASE_DIR, "筛选")
OOF_DIR = os.path.join(BASE_DIR, "Stacking", "OOF")
META_DIR = os.path.join(BASE_DIR, "Stacking", "4.3_Meta_Learner")
os.makedirs(META_DIR, exist_ok=True)

PARAM_NAMES = ['Length1', 'Length2', 'Antenna_Trace_Width', 'Antenna_Offset', 'Feed_Offset']
MODEL_NAMES = ['BPNN', 'SVR', 'RF']
N_FOLDS = 5
RANDOM_STATE = 42

print("=" * 70)
print("4.3 元学习器(Meta-Learner): Ridge岭回归 - L2正则化防止过拟合")
print("=" * 70)

# ==========================================
# 数据加载
# ==========================================
print("\n[Step 1] 数据加载...")

P_OOF_train_scaled = np.load(os.path.join(OOF_DIR, "P_OOF_train.npy"))
P_OOF_test_scaled = np.load(os.path.join(OOF_DIR, "P_OOF_test.npy"))
Y_train_original = np.load(os.path.join(OOF_DIR, "Y_train_original.npy"))
Y_test_original = np.load(os.path.join(DATA_DIR, "Y_test.npy"))
Y_train_raw = np.load(os.path.join(DATA_DIR, "Y_train.npy"))

# 创建scaler用于反标准化
scaler_Y = StandardScaler()
scaler_Y.fit(Y_train_raw)

print(f"  P_OOF训练集: {P_OOF_train_scaled.shape}")
print(f"  P_OOF测试集: {P_OOF_test_scaled.shape}")
print(f"  Y训练集(物理): {Y_train_original.shape}")
print(f"  Y测试集(物理): {Y_test_original.shape}")

# ==========================================
# 加载并反标准化基学习器测试预测
# ==========================================
print("\n[Step 2] 加载基学习器测试预测(反标准化到物理空间)...")

test_preds = {}
for name in MODEL_NAMES:
    preds_scaled = np.load(os.path.join(OOF_DIR, f"test_predictions_{name.lower()}.npy"))
    # 反标准化到物理空间
    test_preds[name] = scaler_Y.inverse_transform(preds_scaled)
    print(f"  {name}: {test_preds[name].shape} (物理空间)")

# ==========================================
# 标准化P_OOF用于Ridge训练
# ==========================================
print("\n[Step 3] 标准化P_OOF...")

scaler_P = StandardScaler()
P_OOF_train = scaler_P.fit_transform(P_OOF_train_scaled)
P_OOF_test = scaler_P.transform(P_OOF_test_scaled)

# 标准化Y用于Ridge训练
Y_train_scaled = scaler_Y.transform(Y_train_original)

# ==========================================
# Ridge元学习器训练
# ==========================================
print("\n[Step 4] Ridge元学习器训练...")

alphas = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
best_alpha = None
best_cv_score = -np.inf

print(f"\n  测试Ridge正则化参数 alpha...")
print("-" * 55)

alpha_results = []

for alpha in alphas:
    ridge = Ridge(alpha=alpha, random_state=RANDOM_STATE)
    kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    fold_r2_scores = []
    
    for train_idx, val_idx in kfold.split(P_OOF_train):
        ridge_fold = Ridge(alpha=alpha, random_state=RANDOM_STATE)
        ridge_fold.fit(P_OOF_train[train_idx], Y_train_scaled[train_idx])
        y_pred = ridge_fold.predict(P_OOF_train[val_idx])
        r2 = r2_score(Y_train_scaled[val_idx].flatten(), y_pred.flatten())
        fold_r2_scores.append(r2)
    
    mean_cv = np.mean(fold_r2_scores)
    std_cv = np.std(fold_r2_scores)
    
    alpha_results.append({'alpha': alpha, 'cv_r2_mean': mean_cv, 'cv_r2_std': std_cv})
    print(f"  alpha={alpha:>8.3f}: CV R² = {mean_cv:.6f} ± {std_cv:.6f}")
    
    if mean_cv > best_cv_score:
        best_cv_score = mean_cv
        best_alpha = alpha

print("-" * 55)
print(f"\n  最佳 alpha: {best_alpha} (CV R² = {best_cv_score:.6f})")

# ==========================================
# 训练最终模型
# ==========================================
print("\n[Step 5] 训练最终Ridge元学习器...")

meta_learner = Ridge(alpha=best_alpha, random_state=RANDOM_STATE)
meta_learner.fit(P_OOF_train, Y_train_scaled)
print(f"  Ridge(alpha={best_alpha}) 训练完成!")

# ==========================================
# 系数分析
# ==========================================
print("\n[Step 6] 元学习器系数分析...")

coefficients = meta_learner.coef_

coef_df_data = []
print("\n  各几何参数的基学习器权重贡献:")
print("-" * 70)

for i, param_name in enumerate(PARAM_NAMES):
    w_bpnn = np.sum(coefficients[i, 0:5]**2)
    w_svr = np.sum(coefficients[i, 5:10]**2)
    w_rf = np.sum(coefficients[i, 10:15]**2)
    
    total_w = w_bpnn + w_svr + w_rf
    w_bpnn_norm = w_bpnn / total_w * 100
    w_svr_norm = w_svr / total_w * 100
    w_rf_norm = w_rf / total_w * 100
    
    contrib = 'BPNN' if w_bpnn_norm > w_svr_norm and w_bpnn_norm > w_rf_norm else \
              ('SVR' if w_svr_norm > w_rf_norm else 'RF')
    
    print(f"  {param_name:<20} | BPNN:{w_bpnn_norm:>5.1f}% | SVR:{w_svr_norm:>5.1f}% | RF:{w_rf_norm:>5.1f}% | -> {contrib}")
    
    coef_df_data.append({
        'Parameter': param_name,
        'BPNN_Weight%': round(w_bpnn_norm, 2),
        'SVR_Weight%': round(w_svr_norm, 2),
        'RF_Weight%': round(w_rf_norm, 2),
        'Primary_Contributor': contrib
    })

coef_df = pd.DataFrame(coef_df_data)
coef_df.to_csv(os.path.join(META_DIR, '4.3_coefficient_analysis.csv'), index=False)

# ==========================================
# OOF预测评估
# ==========================================
print("\n[Step 7] OOF预测评估...")

kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
oof_scaled_pred = np.zeros_like(Y_train_scaled)

for fold, (train_idx, val_idx) in enumerate(kfold.split(P_OOF_train)):
    ridge_fold = Ridge(alpha=best_alpha, random_state=RANDOM_STATE)
    ridge_fold.fit(P_OOF_train[train_idx], Y_train_scaled[train_idx])
    oof_scaled_pred[val_idx] = ridge_fold.predict(P_OOF_train[val_idx])

# 反标准化到物理空间
oof_meta_pred = scaler_Y.inverse_transform(oof_scaled_pred)

# 物理空间评估
meta_oof_r2 = r2_score(Y_train_original.flatten(), oof_meta_pred.flatten())
meta_oof_rmse = np.sqrt(mean_squared_error(Y_train_original, oof_meta_pred))

print(f"\n  Ridge元学习器 OOF评估 (物理空间):")
print(f"    整体 R²: {meta_oof_r2:.6f}")
print(f"    整体 RMSE: {meta_oof_rmse:.6f}")

print(f"\n  分参数 OOF R²:")
for i, param_name in enumerate(PARAM_NAMES):
    r2_i = r2_score(Y_train_original[:, i], oof_meta_pred[:, i])
    print(f"    {param_name}: R²={r2_i:.6f}")

# ==========================================
# 测试集预测
# ==========================================
print("\n[Step 8] 测试集预测...")

Y_pred_scaled = meta_learner.predict(P_OOF_test)
Y_pred_test = scaler_Y.inverse_transform(Y_pred_scaled)

test_r2 = r2_score(Y_test_original.flatten(), Y_pred_test.flatten())
test_rmse = np.sqrt(mean_squared_error(Y_test_original, Y_pred_test))

print(f"\n  Ridge元学习器 测试集评估 (物理空间):")
print(f"    整体 R²: {test_r2:.6f}")
print(f"    整体 RMSE: {test_rmse:.6f}")

print(f"\n  分参数 测试集 R²:")
test_r2_per_param = []
for i, param_name in enumerate(PARAM_NAMES):
    r2_i = r2_score(Y_test_original[:, i], Y_pred_test[:, i])
    print(f"    {param_name}: R²={r2_i:.6f}")
    test_r2_per_param.append(r2_i)

# ==========================================
# 与基学习器对比 (物理空间)
# ==========================================
print("\n[Step 9] 与基学习器对比(物理空间)...")

print("\n  测试集R²对比:")
print("-" * 60)
print(f"  {'模型':<15} | {'测试R²':>12} | {'RMSE':>12}")
print("-" * 60)

baseline_test_r2 = {}
baseline_test_rmse = {}
for name in MODEL_NAMES:
    r2 = r2_score(Y_test_original.flatten(), test_preds[name].flatten())
    rmse = np.sqrt(mean_squared_error(Y_test_original, test_preds[name]))
    baseline_test_r2[name] = r2
    baseline_test_rmse[name] = rmse
    print(f"  {name:<15} | {r2:>12.6f} | {rmse:>12.6f}")

print("-" * 60)
print(f"  {'Ridge Meta':<15} | {test_r2:>12.6f} | {test_rmse:>12.6f}")
print("-" * 60)

improvement = test_r2 - max(baseline_test_r2.values())
print(f"\n  相对于最佳基学习器的R²提升: {improvement:+.6f}")

# ==========================================
# 可视化
# ==========================================
print("\n[Step 10] 可视化...")

# 图1: Alpha参数选择 & 权重分析
fig1, axes1 = plt.subplots(1, 2, figsize=(14, 5))

ax1 = axes1[0]
alphas_plot = [r['alpha'] for r in alpha_results]
cv_means = [r['cv_r2_mean'] for r in alpha_results]
cv_stds = [r['cv_r2_std'] for r in alpha_results]
ax1.errorbar(range(len(alphas_plot)), cv_means, yerr=cv_stds, 
             fmt='o-', capsize=5, capthick=2, markersize=8, color='steelblue')
ax1.axvline(x=alphas_plot.index(best_alpha), color='red', linestyle='--', label=f'Best α={best_alpha}')
ax1.set_xticks(range(len(alphas_plot)))
ax1.set_xticklabels([str(a) for a in alphas_plot])
ax1.set_xlabel('Alpha (正则化强度)')
ax1.set_ylabel('CV R²')
ax1.set_title('Ridge正则化参数选择')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2 = axes1[1]
x = np.arange(len(PARAM_NAMES))
width = 0.25
weights = coef_df[['BPNN_Weight%', 'SVR_Weight%', 'RF_Weight%']].values.T
ax2.bar(x - width, weights[0], width, label='BPNN', color='steelblue')
ax2.bar(x, weights[1], width, label='SVR', color='forestgreen')
ax2.bar(x + width, weights[2], width, label='RF', color='coral')
ax2.set_xlabel('几何参数')
ax2.set_ylabel('权重贡献 (%)')
ax2.set_title('Ridge对各基学习器的依赖程度')
ax2.set_xticks(x)
ax2.set_xticklabels(['Length1', 'Length2', 'Trace_W', 'Offset', 'Feed_Off'], rotation=15)
ax2.legend()
ax2.grid(True, alpha=0.3, axis='y')

plt.suptitle('4.3 Ridge元学习器参数分析', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(META_DIR, '4.3_alpha_selection.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  4.3_alpha_selection.png 已保存")

# 图2: OOF散点图
fig2, axes2 = plt.subplots(2, 3, figsize=(15, 10))
for i, param_name in enumerate(PARAM_NAMES):
    ax = axes2[i // 3, i % 3]
    ax.scatter(Y_train_original[:, i], oof_meta_pred[:, i], alpha=0.5, s=15, c='steelblue')
    min_val = min(Y_train_original[:, i].min(), oof_meta_pred[:, i].min())
    max_val = max(Y_train_original[:, i].max(), oof_meta_pred[:, i].max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
    r2 = r2_score(Y_train_original[:, i], oof_meta_pred[:, i])
    ax.set_title(f'{param_name}\nR² = {r2:.4f}', fontsize=11)
    ax.set_xlabel('真实值')
    ax.set_ylabel('OOF预测')
    ax.grid(True, alpha=0.3)
axes2[1, 2].axis('off')
plt.suptitle('4.3 Ridge元学习器 OOF预测 vs 真实值', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(META_DIR, '4.3_OOF_scatter.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  4.3_OOF_scatter.png 已保存")

# 图3: 测试集散点图
fig3, axes3 = plt.subplots(2, 3, figsize=(15, 10))
for i, param_name in enumerate(PARAM_NAMES):
    ax = axes3[i // 3, i % 3]
    ax.scatter(Y_test_original[:, i], Y_pred_test[:, i], alpha=0.5, s=15, c='darkgreen')
    min_val = min(Y_test_original[:, i].min(), Y_pred_test[:, i].min())
    max_val = max(Y_test_original[:, i].max(), Y_pred_test[:, i].max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
    r2 = r2_score(Y_test_original[:, i], Y_pred_test[:, i])
    ax.set_title(f'{param_name}\nR² = {r2:.4f}', fontsize=11)
    ax.set_xlabel('真实值')
    ax.set_ylabel('测试预测')
    ax.grid(True, alpha=0.3)
axes3[1, 2].axis('off')
plt.suptitle('4.3 Ridge元学习器 测试集预测 vs 真实值', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(META_DIR, '4.3_Test_scatter.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  4.3_Test_scatter.png 已保存")

# 图4: Stacking架构图
fig4, ax4 = plt.subplots(figsize=(14, 8))
ax4.axis('off')
ax4.text(0.12, 0.8, 'S11频响\n(100频点)', fontsize=10, ha='center', va='center', 
         bbox=dict(boxstyle='round', facecolor='lightgray', edgecolor='gray'))
for i, (y, name) in enumerate(zip([0.65, 0.5, 0.35], 
                                    ['BPNN\n(R²=0.968)', 'SVR\n(R²=0.966)', 'RF\n(R²=0.967)'])):
    ax4.text(0.35, y, name, fontsize=9, ha='center', va='center', 
             bbox=dict(boxstyle='round', facecolor='lightblue', edgecolor='navy'))
ax4.text(0.55, 0.5, 'P_OOF\n(869×15)\n次级特征', fontsize=9, ha='center', va='center',
         bbox=dict(boxstyle='round', facecolor='lavender', edgecolor='purple'))
ax4.text(0.75, 0.5, f'Ridge回归\nα={best_alpha}\nL2正则化', fontsize=9, ha='center', va='center',
         bbox=dict(boxstyle='round', facecolor='lightgreen', edgecolor='darkgreen'))
ax4.text(0.9, 0.5, '几何参数\n预测', fontsize=9, ha='center', va='center',
         bbox=dict(boxstyle='round', facecolor='lightyellow', edgecolor='orange'))
ax4.text(0.5, 0.15, 
         f'Ridge元学习器: L2正则化防止过拟合\n'
         f'OOF R²: {meta_oof_r2:.4f} | 测试R²: {test_r2:.4f} | RMSE: {test_rmse:.4f}',
         fontsize=10, ha='center', va='center', bbox=dict(boxstyle='round', facecolor='lightyellow', edgecolor='orange'))
ax4.set_title('4.3 Stacking堆叠泛化完整架构', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(META_DIR, '4.3_Stacking_architecture.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  4.3_Stacking_architecture.png 已保存")

# 图5: 综合对比图
fig5, axes5 = plt.subplots(1, 2, figsize=(14, 5))

ax5a = axes5[0]
model_names_plot = MODEL_NAMES + ['Ridge\nMeta']
r2_values = [baseline_test_r2[name] for name in MODEL_NAMES] + [test_r2]
colors = ['steelblue', 'forestgreen', 'coral', 'darkgreen']
bars = ax5a.bar(model_names_plot, r2_values, color=colors, edgecolor='black')
ax5a.set_ylabel('测试集 R²')
ax5a.set_title('各模型测试集R²对比')
ax5a.set_ylim([min(r2_values)-0.05, max(r2_values)+0.05])
ax5a.grid(True, alpha=0.3, axis='y')
for bar, r2 in zip(bars, r2_values):
    ax5a.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
              f'{r2:.4f}', ha='center', va='bottom', fontsize=10)

ax5b = axes5[1]
x = np.arange(len(PARAM_NAMES))
width = 0.2
bpnn_r2 = [r2_score(Y_test_original[:, i], test_preds['BPNN'][:, i]) for i in range(5)]
svr_r2 = [r2_score(Y_test_original[:, i], test_preds['SVR'][:, i]) for i in range(5)]
rf_r2 = [r2_score(Y_test_original[:, i], test_preds['RF'][:, i]) for i in range(5)]
ax5b.bar(x - 1.5*width, bpnn_r2, width, label='BPNN', color='steelblue')
ax5b.bar(x - 0.5*width, svr_r2, width, label='SVR', color='forestgreen')
ax5b.bar(x + 0.5*width, rf_r2, width, label='RF', color='coral')
ax5b.bar(x + 1.5*width, test_r2_per_param, width, label='Ridge', color='darkgreen')
ax5b.set_xlabel('几何参数')
ax5b.set_ylabel('测试集 R²')
ax5b.set_title('分参数测试集R²对比')
ax5b.set_xticks(x)
ax5b.set_xticklabels(['Length1', 'Length2', 'Trace_W', 'Offset', 'Feed_Off'], rotation=15)
ax5b.legend(loc='lower right')
ax5b.grid(True, alpha=0.3, axis='y')
plt.suptitle('4.3 Stacking集成效果综合评估', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(META_DIR, '4.3_comparison.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  4.3_comparison.png 已保存")

# ==========================================
# 保存结果
# ==========================================
print("\n[Step 11] 保存结果...")

np.save(os.path.join(META_DIR, 'Y_pred_test_ridge.npy'), Y_pred_test)
np.save(os.path.join(META_DIR, 'oof_meta_pred.npy'), oof_meta_pred)

summary_df = pd.DataFrame({
    'Model': MODEL_NAMES + ['Ridge_Meta'],
    'Test_R2': [baseline_test_r2[name] for name in MODEL_NAMES] + [test_r2],
    'Test_RMSE': [baseline_test_rmse[name] for name in MODEL_NAMES] + [test_rmse]
})
summary_df.to_csv(os.path.join(META_DIR, '4.3_model_comparison.csv'), index=False)

# 报告
report = f"""
================================================================================
4.3 元学习器(Meta-Learner): Ridge岭回归报告
================================================================================
生成时间: {pd.Timestamp.now()}

【Ridge回归原理】
--------------------------------------------------------------------------------
Ridge回归是添加L2正则化的线性回归，损失函数:
  Loss = ||Y - XW||² + α||W||²
其中:
  - ||Y - XW||²: 最小二乘损失 (拟合误差)
  - α||W||²: L2正则化项 (防止过拟合)
  - α: 正则化强度超参数

【Stacking中的Ridge元学习器】
--------------------------------------------------------------------------------
输入: P_OOF次级特征矩阵 (N × 15) = N样本 × (3模型 × 5参数)
  - 列 0-4:  BPNN的OOF预测
  - 列 5-9: SVR的OOF预测  
  - 列10-14: RF的OOF预测
输出: 几何参数预测 (N × 5)
作用: 学习如何最优组合基学习器的预测

【正则化参数选择】
--------------------------------------------------------------------------------
测试的alpha值: {alphas}
最佳alpha: {best_alpha}

各alpha对应的CV R²:
{chr(10).join([f'  alpha={r["alpha"]:.3f}: R²={r["cv_r2_mean"]:.6f} ± {r["cv_r2_std"]:.6f}' for r in alpha_results])}

【基学习器权重分析】
--------------------------------------------------------------------------------
{coef_df.to_string(index=False)}

【OOF评估结果】
--------------------------------------------------------------------------------
整体 OOF R²: {meta_oof_r2:.6f}
整体 OOF RMSE: {meta_oof_rmse:.6f}

分参数OOF R²:
{chr(10).join([f'  {p}: R²={r2_score(Y_train_original[:, i], oof_meta_pred[:, i]):.6f}' for i, p in enumerate(PARAM_NAMES)])}

【测试集评估结果】
--------------------------------------------------------------------------------
整体 Test R²: {test_r2:.6f}
整体 Test RMSE: {test_rmse:.6f}

分参数测试R²:
{chr(10).join([f'  {p}: R²={r2_score(Y_test_original[:, i], Y_pred_test[:, i]):.6f}' for i, p in enumerate(PARAM_NAMES)])}

【与基学习器对比】
--------------------------------------------------------------------------------
{'模型':<15} | {'测试R²':>12} | {'RMSE':>12}
{'-' * 45}
{chr(10).join([f'{name:<15} | {baseline_test_r2[name]:>12.6f} | {baseline_test_rmse[name]:>12.6f}' for name in MODEL_NAMES])}
{'-' * 45}
{'Ridge Meta':<15} | {test_r2:>12.6f} | {test_rmse:>12.6f}
{'-' * 45}

Ridge相对于最佳基学习器的R²提升: {improvement:+.6f}

【输出文件】
--------------------------------------------------------------------------------
{META_DIR}/:
  Y_pred_test_ridge.npy      - Ridge测试集预测
  oof_meta_pred.npy          - OOF预测结果
  4.3_coefficient_analysis.csv - 系数分析
  4.3_model_comparison.csv    - 模型对比汇总
  
  4.3_alpha_selection.png    - Alpha参数选择
  4.3_OOF_scatter.png        - OOF散点图
  4.3_Test_scatter.png       - 测试集散点图
  4.3_Stacking_architecture.png - Stacking架构图
  4.3_comparison.png         - 综合对比图
  4.3_Meta_Learner_report.txt - 本报告

================================================================================
"""

with open(os.path.join(META_DIR, '4.3_Meta_Learner_report.txt'), 'w', encoding='utf-8') as f:
    f.write(report)
print("  报告已保存: 4.3_Meta_Learner_report.txt")

print("\n" + "=" * 70)
print("4.3 Ridge元学习器训练完成!")
print(f"最佳alpha={best_alpha}, 测试R²={test_r2:.4f}")
print("=" * 70)
