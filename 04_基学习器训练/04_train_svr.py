# -*- coding: utf-8 -*-
"""
SVR (支持向量回归) 基学习器训练脚本
====================================
独立训练SVR模型，用于IFA天线逆向设计
核函数: RBF (径向基函数)
多输出: MultiOutputRegressor封装

输出:
  - 基学习器/SVR/: SVR模型、标准化器、预测结果、CV报告
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# 路径配置
# ==========================================
BASE_DIR = r"E:\Tian  Xian\BISHE\新建文件夹 (2)"
DATA_DIR = os.path.join(BASE_DIR, "筛选")
SVR_DIR = os.path.join(BASE_DIR, "基学习器", "SVR")
os.makedirs(SVR_DIR, exist_ok=True)

# 参数名称
PARAM_NAMES = ['Length1', 'Length2', 'Antenna_Trace_Width', 'Antenna_Offset', 'Feed_Offset']

# 训练配置
N_FOLDS = 5
RANDOM_STATE = 42

# SVR超参数
SVR_KERNEL = 'rbf'
SVR_C = 1.0
SVR_EPSILON = 0.1
SVR_GAMMA = 'scale'

print("=" * 70)
print("SVR (支持向量回归) 基学习器训练")
print("=" * 70)

# ==========================================
# 数据加载
# ==========================================
print("\n[Step 1] 数据加载...")

X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
Y_train = np.load(os.path.join(DATA_DIR, "Y_train.npy"))
X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
Y_test = np.load(os.path.join(DATA_DIR, "Y_test.npy"))

print(f"  训练集: X={X_train.shape}, Y={Y_train.shape}")
print(f"  测试集: X={X_test.shape}, Y={Y_test.shape}")

# 标准化
scaler_X = StandardScaler()
scaler_Y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

Y_train_scaled = scaler_Y.fit_transform(Y_train)
Y_test_scaled = scaler_Y.transform(Y_test)

print("  数据标准化完成!")

# ==========================================
# K-Fold 交叉验证
# ==========================================
print("\n[Step 2] K-Fold交叉验证...")

kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

svr_fold_results = []
for fold, (train_idx, val_idx) in enumerate(kfold.split(X_train_scaled)):
    print(f"\n  Fold {fold+1}/{N_FOLDS}:")
    X_fold_train, X_fold_val = X_train_scaled[train_idx], X_train_scaled[val_idx]
    Y_fold_train, Y_fold_val = Y_train_scaled[train_idx], Y_train_scaled[val_idx]

    svr = MultiOutputRegressor(
        SVR(kernel=SVR_KERNEL, C=SVR_C, epsilon=SVR_EPSILON, gamma=SVR_GAMMA),
        n_jobs=-1
    )

    print("    训练中...")
    svr.fit(X_fold_train, Y_fold_train)

    # 评估
    Y_pred_scaled = svr.predict(X_fold_val)
    Y_val_original = scaler_Y.inverse_transform(Y_fold_val)
    Y_pred_original = scaler_Y.inverse_transform(Y_pred_scaled)

    rmse_phys = np.sqrt(mean_squared_error(Y_val_original, Y_pred_original))
    r2_phys = r2_score(Y_val_original.flatten(), Y_pred_original.flatten())

    print(f"    物理空间: RMSE={rmse_phys:.6f}, R2={r2_phys:.6f}")
    svr_fold_results.append({'r2': r2_phys, 'rmse': rmse_phys})

# CV汇总
svr_cv_r2 = np.mean([r['r2'] for r in svr_fold_results])
svr_cv_std = np.std([r['r2'] for r in svr_fold_results])
print(f"\n  SVR K-Fold CV汇总:")
print(f"    平均 R2: {svr_cv_r2:.6f} +/- {svr_cv_std:.6f}")

# ==========================================
# 训练最终SVR模型
# ==========================================
print("\n[Step 3] 训练最终SVR模型...")

svr_final = MultiOutputRegressor(
    SVR(kernel=SVR_KERNEL, C=SVR_C, epsilon=SVR_EPSILON, gamma=SVR_GAMMA),
    n_jobs=-1
)
svr_final.fit(X_train_scaled, Y_train_scaled)

# 保存模型和标准化器
joblib.dump(svr_final, os.path.join(SVR_DIR, "svr_model.pkl"))
joblib.dump(scaler_X, os.path.join(SVR_DIR, "scaler_X.pkl"))
joblib.dump(scaler_Y, os.path.join(SVR_DIR, "scaler_Y.pkl"))

print("  模型已保存!")

# ==========================================
# 测试集评估
# ==========================================
print("\n[Step 4] 测试集评估...")

Y_pred_scaled = svr_final.predict(X_test_scaled)
Y_pred_original = scaler_Y.inverse_transform(Y_pred_scaled)
Y_test_original = scaler_Y.inverse_transform(Y_test_scaled)

# 整体指标
rmse_overall = np.sqrt(mean_squared_error(Y_test_original, Y_pred_original))
r2_overall = r2_score(Y_test_original.flatten(), Y_pred_original.flatten())

print(f"\n  整体: R2={r2_overall:.6f}, RMSE={rmse_overall:.6f}")

# 逐参数指标
print(f"\n  逐参数评估:")
param_r2 = []
param_rmse = []
for i, name in enumerate(PARAM_NAMES):
    r2_i = r2_score(Y_test_original[:, i], Y_pred_original[:, i])
    rmse_i = np.sqrt(mean_squared_error(Y_test_original[:, i], Y_pred_original[:, i]))
    param_r2.append(r2_i)
    param_rmse.append(rmse_i)
    print(f"    {name:25s}: R2={r2_i:.6f}, RMSE={rmse_i:.6f}")

# 保存预测结果
np.save(os.path.join(SVR_DIR, "Y_test_pred.npy"), Y_pred_original)

# ==========================================
# 可视化
# ==========================================
print("\n[Step 5] 可视化...")

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
for i, name in enumerate(PARAM_NAMES):
    ax = axes[i // 3, i % 3]
    ax.scatter(Y_test_original[:, i], Y_pred_original[:, i], alpha=0.5, s=20, c='forestgreen')
    min_val = min(Y_test_original[:, i].min(), Y_pred_original[:, i].min())
    max_val = max(Y_test_original[:, i].max(), Y_pred_original[:, i].max())
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=1.5)
    ax.set_title(f'{name}\nR²={param_r2[i]:.4f}, RMSE={param_rmse[i]:.4f}')
    ax.set_xlabel('True')
    ax.set_ylabel('Predicted')
    ax.grid(True, alpha=0.3)

axes[1, 2].axis('off')
plt.suptitle('SVR基学习器 - 逐参数预测散点图', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(SVR_DIR, "svr_scatter.png"), dpi=150, bbox_inches='tight')
plt.close()
print("  散点图已保存: svr_scatter.png")

# ==========================================
# 保存CV结果
# ==========================================
pd.DataFrame(svr_fold_results).to_csv(os.path.join(SVR_DIR, "cv_results.csv"), index=False)

# ==========================================
# 生成报告
# ==========================================
report = f"""
================================================================================
SVR (支持向量回归) 基学习器训练报告
================================================================================
训练时间: {pd.Timestamp.now()}

【数据集信息】
  训练集样本数: {len(X_train)}
  测试集样本数: {len(X_test)}
  输入特征: {X_train.shape[1]}维S11频响 (1.2-3.6 GHz)
  输出目标: {len(PARAM_NAMES)}维几何参数

【SVR超参数】
  核函数: {SVR_KERNEL} (径向基函数)
  正则化 C: {SVR_C}
  容差 epsilon: {SVR_EPSILON}
  核宽度 gamma: {SVR_GAMMA}
  多输出封装: MultiOutputRegressor

【K-Fold CV ({N_FOLDS}折)】
  平均 R2: {svr_cv_r2:.6f} +/- {svr_cv_std:.6f}

【测试集评估】
  整体 R2: {r2_overall:.6f}
  整体 RMSE: {rmse_overall:.6f}

  逐参数:
"""
for i, name in enumerate(PARAM_NAMES):
    report += f"    {name}: R2={param_r2[i]:.4f}, RMSE={param_rmse[i]:.4f}\n"

report += f"""
【输出文件】
  基学习器/SVR/svr_model.pkl     - SVR模型
  基学习器/SVR/scaler_X.pkl      - 输入标准化器
  基学习器/SVR/scaler_Y.pkl      - 输出标准化器
  基学习器/SVR/Y_test_pred.npy   - 测试集预测
  基学习器/SVR/cv_results.csv    - CV结果
  基学习器/SVR/svr_scatter.png   - 散点图

================================================================================
"""

with open(os.path.join(SVR_DIR, "svr_training_report.txt"), 'w', encoding='utf-8') as f:
    f.write(report)
print("\n  报告已保存: svr_training_report.txt")

print("\n" + "=" * 70)
print("SVR基学习器训练完成!")
print("=" * 70)
