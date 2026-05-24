# -*- coding: utf-8 -*-
"""
4.1 Level-0 基学习器训练脚本
================================
训练三个异质基学习器: BPNN, SVR, RandomForest
用于IFA天线逆向设计 - S11频响预测几何参数

输出:
  - 基学习器/BPNN/: BPNN模型和结果
  - 基学习器/SVR/: SVR模型和结果
  - 基学习器/RandomForest/: RF模型和结果
  - Stacking/: 模型对比可视化
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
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
BASELEARNER_DIR = os.path.join(BASE_DIR, "基学习器")
STACKING_DIR = os.path.join(BASE_DIR, "Stacking")
os.makedirs(BASELEARNER_DIR, exist_ok=True)
os.makedirs(STACKING_DIR, exist_ok=True)

# 参数名称
PARAM_NAMES = ['Length1', 'Length2', 'Antenna_Trace_Width', 'Antenna_Offset', 'Feed_Offset']

# 训练配置
N_FOLDS = 5
RANDOM_STATE = 42

print("=" * 70)
print("4.1 Level-0 初级基学习器训练")
print("堆叠泛化集成架构 - BPNN/SVR/RandomForest")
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
print(f"  目标参数: {PARAM_NAMES}")

# 标准化
scaler_X = StandardScaler()
scaler_Y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)

Y_train_scaled = scaler_Y.fit_transform(Y_train)
Y_test_scaled = scaler_Y.transform(Y_test)

print("  数据标准化完成!")

# ==========================================
# 辅助函数
# ==========================================
def evaluate_model(model, X_test, Y_test, scaler_Y, model_name=""):
    """评估模型"""
    Y_pred_scaled = model.predict(X_test)
    
    # 标准化空间指标
    rmse_scaled = np.sqrt(mean_squared_error(Y_test, Y_pred_scaled))
    r2_scaled = r2_score(Y_test.flatten(), Y_pred_scaled.flatten())
    
    # 物理空间指标
    Y_test_original = scaler_Y.inverse_transform(Y_test)
    Y_pred_original = scaler_Y.inverse_transform(Y_pred_scaled)
    
    rmse_phys = np.sqrt(mean_squared_error(Y_test_original, Y_pred_original))
    r2_phys = r2_score(Y_test_original.flatten(), Y_pred_original.flatten())
    
    # 逐参数分析
    param_r2 = []
    param_rmse = []
    for i, name in enumerate(PARAM_NAMES):
        r2_i = r2_score(Y_test_original[:, i], Y_pred_original[:, i])
        rmse_i = np.sqrt(mean_squared_error(Y_test_original[:, i], Y_pred_original[:, i]))
        param_r2.append(r2_i)
        param_rmse.append(rmse_i)
    
    return Y_pred_original, Y_test_original, {
        'r2_scaled': r2_scaled, 'rmse_scaled': rmse_scaled,
        'r2_phys': r2_phys, 'rmse_phys': rmse_phys,
        'param_r2': param_r2, 'param_rmse': param_rmse
    }

# ==========================================
# BPNN 训练
# ==========================================
print("\n" + "=" * 70)
print("[Step 2] BPNN (反向传播神经网络) 训练")
print("=" * 70)

os.makedirs(os.path.join(BASELEARNER_DIR, "BPNN"), exist_ok=True)

# K-Fold CV for BPNN
print("\n  K-Fold交叉验证...")
kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

bpnn_fold_results = []
for fold, (train_idx, val_idx) in enumerate(kfold.split(X_train_scaled)):
    print(f"\n  Fold {fold+1}/{N_FOLDS}:")
    X_fold_train, X_fold_val = X_train_scaled[train_idx], X_train_scaled[val_idx]
    Y_fold_train, Y_fold_val = Y_train_scaled[train_idx], Y_train_scaled[val_idx]
    
    model = MLPRegressor(
        hidden_layer_sizes=(128, 64, 32),
        activation='relu',
        solver='adam',
        alpha=0.001,
        batch_size=32,
        learning_rate='adaptive',
        learning_rate_init=0.001,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=RANDOM_STATE,
        verbose=False
    )
    
    print("    训练中...")
    model.fit(X_fold_train, Y_fold_train)
    
    # 评估
    Y_pred_scaled = model.predict(X_fold_val)
    Y_val_original = scaler_Y.inverse_transform(Y_fold_val)
    Y_pred_original = scaler_Y.inverse_transform(Y_pred_scaled)
    
    rmse_phys = np.sqrt(mean_squared_error(Y_val_original, Y_pred_original))
    r2_phys = r2_score(Y_val_original.flatten(), Y_pred_original.flatten())
    
    print(f"    物理空间: RMSE={rmse_phys:.6f}, R2={r2_phys:.6f}")
    bpnn_fold_results.append({'r2': r2_phys, 'rmse': rmse_phys})

# BPNN汇总
print("\n  BPNN K-Fold CV汇总:")
bpnn_cv_r2 = np.mean([r['r2'] for r in bpnn_fold_results])
bpnn_cv_std = np.std([r['r2'] for r in bpnn_fold_results])
print(f"    平均 R2: {bpnn_cv_r2:.6f} +/- {bpnn_cv_std:.6f}")

# 训练最终BPNN模型
print("\n  训练最终BPNN模型...")
bpnn_final = MLPRegressor(
    hidden_layer_sizes=(128, 64, 32),
    activation='relu',
    solver='adam',
    alpha=0.001,
    batch_size=32,
    learning_rate='adaptive',
    learning_rate_init=0.001,
    max_iter=500,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=20,
    random_state=RANDOM_STATE,
    verbose=False
)
bpnn_final.fit(X_train_scaled, Y_train_scaled)

# 保存BPNN
joblib.dump(bpnn_final, os.path.join(BASELEARNER_DIR, "BPNN", "bpnn_model.pkl"))
joblib.dump(scaler_X, os.path.join(BASELEARNER_DIR, "BPNN", "scaler_X.pkl"))
joblib.dump(scaler_Y, os.path.join(BASELEARNER_DIR, "BPNN", "scaler_Y.pkl"))

# BPNN测试集评估
Y_bpnn_pred, _, bpnn_metrics = evaluate_model(
    bpnn_final, X_test_scaled, Y_test_scaled, scaler_Y, "BPNN"
)
np.save(os.path.join(BASELEARNER_DIR, "BPNN", "Y_test_pred.npy"), Y_bpnn_pred)

print(f"\n  BPNN测试集:")
print(f"    R2: {bpnn_metrics['r2_phys']:.6f}")
print(f"    RMSE: {bpnn_metrics['rmse_phys']:.6f}")

# ==========================================
# SVR 训练
# ==========================================
print("\n" + "=" * 70)
print("[Step 3] SVR (支持向量回归) 训练")
print("=" * 70)

os.makedirs(os.path.join(BASELEARNER_DIR, "SVR"), exist_ok=True)

# K-Fold CV for SVR
print("\n  K-Fold交叉验证...")
svr_fold_results = []
for fold, (train_idx, val_idx) in enumerate(kfold.split(X_train_scaled)):
    print(f"\n  Fold {fold+1}/{N_FOLDS}:")
    X_fold_train, X_fold_val = X_train_scaled[train_idx], X_train_scaled[val_idx]
    Y_fold_train, Y_fold_val = Y_train_scaled[train_idx], Y_train_scaled[val_idx]
    
    svr = MultiOutputRegressor(
        SVR(kernel='rbf', C=1.0, epsilon=0.1, gamma='scale'),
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

# SVR汇总
print("\n  SVR K-Fold CV汇总:")
svr_cv_r2 = np.mean([r['r2'] for r in svr_fold_results])
svr_cv_std = np.std([r['r2'] for r in svr_fold_results])
print(f"    平均 R2: {svr_cv_r2:.6f} +/- {svr_cv_std:.6f}")

# 训练最终SVR模型
print("\n  训练最终SVR模型...")
svr_final = MultiOutputRegressor(
    SVR(kernel='rbf', C=1.0, epsilon=0.1, gamma='scale'),
    n_jobs=-1
)
svr_final.fit(X_train_scaled, Y_train_scaled)

# 保存SVR
joblib.dump(svr_final, os.path.join(BASELEARNER_DIR, "SVR", "svr_model.pkl"))
joblib.dump(scaler_X, os.path.join(BASELEARNER_DIR, "SVR", "scaler_X.pkl"))
joblib.dump(scaler_Y, os.path.join(BASELEARNER_DIR, "SVR", "scaler_Y.pkl"))

# SVR测试集评估
Y_svr_pred, _, svr_metrics = evaluate_model(
    svr_final, X_test_scaled, Y_test_scaled, scaler_Y, "SVR"
)
np.save(os.path.join(BASELEARNER_DIR, "SVR", "Y_test_pred.npy"), Y_svr_pred)

print(f"\n  SVR测试集:")
print(f"    R2: {svr_metrics['r2_phys']:.6f}")
print(f"    RMSE: {svr_metrics['rmse_phys']:.6f}")

# ==========================================
# RandomForest 训练
# ==========================================
print("\n" + "=" * 70)
print("[Step 4] RandomForest (随机森林) 训练")
print("=" * 70)

os.makedirs(os.path.join(BASELEARNER_DIR, "RandomForest"), exist_ok=True)

# K-Fold CV for RF
print("\n  K-Fold交叉验证...")
rf_fold_results = []
for fold, (train_idx, val_idx) in enumerate(kfold.split(X_train_scaled)):
    print(f"\n  Fold {fold+1}/{N_FOLDS}:")
    X_fold_train, X_fold_val = X_train_scaled[train_idx], X_train_scaled[val_idx]
    Y_fold_train, Y_fold_val = Y_train_scaled[train_idx], Y_train_scaled[val_idx]
    
    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    
    print("    训练中...")
    rf.fit(X_fold_train, Y_fold_train)
    
    # 评估
    Y_pred_scaled = rf.predict(X_fold_val)
    Y_val_original = scaler_Y.inverse_transform(Y_fold_val)
    Y_pred_original = scaler_Y.inverse_transform(Y_pred_scaled)
    
    rmse_phys = np.sqrt(mean_squared_error(Y_val_original, Y_pred_original))
    r2_phys = r2_score(Y_val_original.flatten(), Y_pred_original.flatten())
    
    print(f"    物理空间: RMSE={rmse_phys:.6f}, R2={r2_phys:.6f}")
    rf_fold_results.append({'r2': r2_phys, 'rmse': rmse_phys})

# RF汇总
print("\n  RF K-Fold CV汇总:")
rf_cv_r2 = np.mean([r['r2'] for r in rf_fold_results])
rf_cv_std = np.std([r['r2'] for r in rf_fold_results])
print(f"    平均 R2: {rf_cv_r2:.6f} +/- {rf_cv_std:.6f}")

# 训练最终RF模型
print("\n  训练最终RF模型...")
rf_final = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=RANDOM_STATE,
    n_jobs=-1
)
rf_final.fit(X_train_scaled, Y_train_scaled)

# 保存RF
joblib.dump(rf_final, os.path.join(BASELEARNER_DIR, "RandomForest", "rf_model.pkl"))
joblib.dump(scaler_X, os.path.join(BASELEARNER_DIR, "RandomForest", "scaler_X.pkl"))
joblib.dump(scaler_Y, os.path.join(BASELEARNER_DIR, "RandomForest", "scaler_Y.pkl"))

# RF测试集评估
Y_rf_pred, Y_test_orig, rf_metrics = evaluate_model(
    rf_final, X_test_scaled, Y_test_scaled, scaler_Y, "RF"
)
np.save(os.path.join(BASELEARNER_DIR, "RandomForest", "Y_test_pred.npy"), Y_rf_pred)

print(f"\n  RF测试集:")
print(f"    R2: {rf_metrics['r2_phys']:.6f}")
print(f"    RMSE: {rf_metrics['rmse_phys']:.6f}")

# ==========================================
# 可视化对比
# ==========================================
print("\n" + "=" * 70)
print("[Step 5] 结果可视化对比")
print("=" * 70)

# 图1: 三模型逐参数预测散点图
fig1, axes1 = plt.subplots(2, 3, figsize=(15, 10))
for i, name in enumerate(PARAM_NAMES):
    ax = axes1[i // 3, i % 3]
    ax.scatter(Y_test_orig[:, i], Y_bpnn_pred[:, i], alpha=0.5, s=20, label='BPNN', c='steelblue')
    ax.scatter(Y_test_orig[:, i], Y_svr_pred[:, i], alpha=0.5, s=20, label='SVR', c='forestgreen', marker='^')
    ax.scatter(Y_test_orig[:, i], Y_rf_pred[:, i], alpha=0.5, s=20, label='RF', c='coral', marker='x')
    
    min_val = min(Y_test_orig[:, i].min(), Y_bpnn_pred[:, i].min())
    max_val = max(Y_test_orig[:, i].max(), Y_bpnn_pred[:, i].max())
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=1.5)
    
    r2_bpnn = bpnn_metrics['param_r2'][i]
    r2_svr = svr_metrics['param_r2'][i]
    r2_rf = rf_metrics['param_r2'][i]
    ax.set_title(f'{name}\nBPNN:{r2_bpnn:.3f} SVR:{r2_svr:.3f} RF:{r2_rf:.3f}')
    ax.grid(True, alpha=0.3)
    if i == 0:
        ax.legend(loc='lower right', fontsize=8)

# 留空第六个位置
axes1[1, 2].axis('off')

plt.suptitle('4.1 Level-0 基学习器 - 逐参数预测对比', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(STACKING_DIR, '4.1_baselearners_comparison.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  对比图已保存: 4.1_baselearners_comparison.png")

# 图2: 模型性能柱状图
fig2, ax_compare = plt.subplots(figsize=(10, 6))
models = ['BPNN', 'SVR', 'RandomForest']
r2_values = [bpnn_metrics['r2_phys'], svr_metrics['r2_phys'], rf_metrics['r2_phys']]
cv_r2_values = [bpnn_cv_r2, svr_cv_r2, rf_cv_r2]
colors = ['steelblue', 'forestgreen', 'coral']

x = np.arange(len(models))
width = 0.35

bars1 = ax_compare.bar(x - width/2, cv_r2_values, width, label='K-Fold CV R²', color=colors, alpha=0.7)
bars2 = ax_compare.bar(x + width/2, r2_values, width, label='Test R²', color=colors, alpha=0.4, hatch='//')

ax_compare.set_ylabel('R²')
ax_compare.set_title('4.1 Level-0 基学习器性能对比')
ax_compare.set_xticks(x)
ax_compare.set_xticklabels(models)
ax_compare.legend()
ax_compare.set_ylim([0.95, 1.0])
ax_compare.axhline(y=0.967, color='red', linestyle='--', alpha=0.5, label='基准线')

for bar, val in zip(bars1, cv_r2_values):
    ax_compare.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, 
                    f'{val:.4f}', ha='center', va='bottom', fontsize=9)
for bar, val in zip(bars2, r2_values):
    ax_compare.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, 
                    f'{val:.4f}', ha='center', va='bottom', fontsize=9)

ax_compare.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig(os.path.join(STACKING_DIR, '4.1_performance_comparison.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  性能对比图已保存: 4.1_performance_comparison.png")

# ==========================================
# 保存CV结果
# ==========================================
pd.DataFrame(bpnn_fold_results).to_csv(os.path.join(BASELEARNER_DIR, "BPNN", "cv_results.csv"), index=False)
pd.DataFrame(svr_fold_results).to_csv(os.path.join(BASELEARNER_DIR, "SVR", "cv_results.csv"), index=False)
pd.DataFrame(rf_fold_results).to_csv(os.path.join(BASELEARNER_DIR, "RandomForest", "cv_results.csv"), index=False)

# ==========================================
# 生成报告
# ==========================================
report = f"""
================================================================================
4.1 Level-0 初级基学习器训练报告
堆叠泛化集成架构
================================================================================
训练时间: {pd.Timestamp.now()}

【数据集信息】
  训练集样本数: {len(X_train)}
  测试集样本数: {len(X_test)}
  输入特征: {X_train.shape[1]}维S11频响 (1.2-3.6 GHz)
  输出目标: {len(PARAM_NAMES)}维几何参数
  {PARAM_NAMES}

================================================================================
【BPNN (反向传播神经网络)】
================================================================================
网络架构: (100) -> (128) -> (64) -> (32) -> (5)
激活函数: ReLU
优化器: Adam (lr=0.001)
正则化: alpha=0.001

K-Fold CV ({N_FOLDS}折):
  平均 R2: {bpnn_cv_r2:.6f} +/- {bpnn_cv_std:.6f}

测试集评估:
  R2: {bpnn_metrics['r2_phys']:.6f}
  RMSE: {bpnn_metrics['rmse_phys']:.6f}

逐参数R2:
"""
for i, name in enumerate(PARAM_NAMES):
    report += f"  {name}: {bpnn_metrics['param_r2'][i]:.4f}\n"

report += f"""
================================================================================
【SVR (支持向量回归)】
================================================================================
核函数: RBF (径向基函数)
正则化 C: 1.0
容差 epsilon: 0.1

K-Fold CV ({N_FOLDS}折):
  平均 R2: {svr_cv_r2:.6f} +/- {svr_cv_std:.6f}

测试集评估:
  R2: {svr_metrics['r2_phys']:.6f}
  RMSE: {svr_metrics['rmse_phys']:.6f}

逐参数R2:
"""
for i, name in enumerate(PARAM_NAMES):
    report += f"  {name}: {svr_metrics['param_r2'][i]:.4f}\n"

report += f"""
================================================================================
【RandomForest (随机森林)】
================================================================================
树数量: 200
最大深度: 15
最小分裂样本: 5
最小叶节点: 2

K-Fold CV ({N_FOLDS}折):
  平均 R2: {rf_cv_r2:.6f} +/- {rf_cv_std:.6f}

测试集评估:
  R2: {rf_metrics['r2_phys']:.6f}
  RMSE: {rf_metrics['rmse_phys']:.6f}

逐参数R2:
"""
for i, name in enumerate(PARAM_NAMES):
    report += f"  {name}: {rf_metrics['param_r2'][i]:.4f}\n"

report += f"""
================================================================================
【模型对比汇总】
================================================================================
           K-Fold CV R2       测试集 R2    RMSE
BPNN:      {bpnn_cv_r2:.6f}           {bpnn_metrics['r2_phys']:.6f}     {bpnn_metrics['rmse_phys']:.6f}
SVR:       {svr_cv_r2:.6f}           {svr_metrics['r2_phys']:.6f}     {svr_metrics['rmse_phys']:.6f}
RF:        {rf_cv_r2:.6f}           {rf_metrics['r2_phys']:.6f}     {rf_metrics['rmse_phys']:.6f}

【设计理念】
三个模型具有不同数学假设空间:
  - BPNN: 非线性映射 (梯度下降优化)
  - SVR: 结构风险控制 (核方法高维映射)
  - RF: 抗噪寻优 (决策树集成)

→ 误差互补，为Stacking集成提供基础

【输出文件】
基学习器/BPNN/:
  bpnn_model.pkl, scaler_X.pkl, scaler_Y.pkl
  cv_results.csv, Y_test_pred.npy

基学习器/SVR/:
  svr_model.pkl, scaler_X.pkl, scaler_Y.pkl
  cv_results.csv, Y_test_pred.npy

基学习器/RandomForest/:
  rf_model.pkl, scaler_X.pkl, scaler_Y.pkl
  cv_results.csv, Y_test_pred.npy

Stacking/:
  4.1_baselearners_comparison.png
  4.1_performance_comparison.png
  4.1_training_report.txt

================================================================================
"""

with open(os.path.join(STACKING_DIR, "4.1_training_report.txt"), 'w', encoding='utf-8') as f:
    f.write(report)
print("\n  报告已保存: 4.1_training_report.txt")

print("\n" + "=" * 70)
print("4.1 Level-0 基学习器训练完成!")
print("=" * 70)
