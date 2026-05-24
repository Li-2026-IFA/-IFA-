# -*- coding: utf-8 -*-
"""
BPNN(反向传播神经网络)基学习器训练脚本 - 使用sklearn MLPRegressor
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
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# 路径配置
# ==========================================
DATA_DIR = r"E:\Tian  Xian\BISHE\新建文件夹 (2)\筛选"
OUTPUT_DIR = r"E:\Tian  Xian\BISHE\新建文件夹 (2)\基学习器\BPNN"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 参数名称
PARAM_NAMES = ['Length1', 'Length2', 'Antenna_Trace_Width', 'Antenna_Offset', 'Feed_Offset']

# 训练配置
N_FOLDS = 5
RANDOM_STATE = 42

print("=" * 60)
print("BPNN(反向传播神经网络)基学习器训练")
print("=" * 60)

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

# 保存scaler
joblib.dump(scaler_X, os.path.join(OUTPUT_DIR, "scaler_X.pkl"))
joblib.dump(scaler_Y, os.path.join(OUTPUT_DIR, "scaler_Y.pkl"))
print("  数据标准化完成!")

# ==========================================
# K-Fold交叉验证
# ==========================================
print("\n[Step 2] K-Fold交叉验证...")
print(f"  折数: {N_FOLDS}")

kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

fold_results = []
fold_models = []

for fold, (train_idx, val_idx) in enumerate(kfold.split(X_train_scaled)):
    print(f"\n  Fold {fold+1}/{N_FOLDS}:")
    X_fold_train, X_fold_val = X_train_scaled[train_idx], X_train_scaled[val_idx]
    Y_fold_train, Y_fold_val = Y_train_scaled[train_idx], Y_train_scaled[val_idx]
    
    # 创建BPNN模型
    model = MLPRegressor(
        hidden_layer_sizes=(128, 64, 32),
        activation='relu',
        solver='adam',
        alpha=0.001,  # L2正则化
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
    
    # 训练
    print("    训练中...")
    model.fit(X_fold_train, Y_fold_train)
    
    # 预测
    Y_pred_scaled = model.predict(X_fold_val)
    
    # 计算指标（标准化空间）
    rmse_scaled = np.sqrt(mean_squared_error(Y_fold_val, Y_pred_scaled))
    r2_scaled = r2_score(Y_fold_val.flatten(), Y_pred_scaled.flatten())
    
    # 反标准化后计算物理空间指标
    Y_val_original = scaler_Y.inverse_transform(Y_fold_val)
    Y_pred_original = scaler_Y.inverse_transform(Y_pred_scaled)
    rmse_phys = np.sqrt(mean_squared_error(Y_val_original, Y_pred_original))
    r2_phys = r2_score(Y_val_original.flatten(), Y_pred_original.flatten())
    
    print(f"    标准化空间: RMSE={rmse_scaled:.6f}, R²={r2_scaled:.6f}")
    print(f"    物理空间:   RMSE={rmse_phys:.6f}, R²={r2_phys:.6f}")
    
    fold_results.append({
        'fold': fold + 1,
        'rmse_scaled': rmse_scaled,
        'r2_scaled': r2_scaled,
        'rmse_phys': rmse_phys,
        'r2_phys': r2_phys
    })
    fold_models.append(model)

# 汇总
print("\n  " + "=" * 50)
print("  K-Fold交叉验证汇总:")
print(f"    标准化空间 R²: {np.mean([r['r2_scaled'] for r in fold_results]):.6f} +/- {np.std([r['r2_scaled'] for r in fold_results]):.6f}")
print(f"    物理空间 R²:   {np.mean([r['r2_phys'] for r in fold_results]):.6f} +/- {np.std([r['r2_phys'] for r in fold_results]):.6f}")

# ==========================================
# 训练最终模型
# ==========================================
print("\n[Step 3] 训练最终模型...")

final_model = MLPRegressor(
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
    verbose=True
)

final_model.fit(X_train_scaled, Y_train_scaled)
print("  最终模型训练完成!")

# ==========================================
# 测试集评估
# ==========================================
print("\n[Step 4] 测试集评估...")

Y_pred_scaled = final_model.predict(X_test_scaled)

# 标准化空间指标
rmse_scaled = np.sqrt(mean_squared_error(Y_test_scaled, Y_pred_scaled))
r2_scaled = r2_score(Y_test_scaled.flatten(), Y_pred_scaled.flatten())

# 物理空间
Y_test_original = scaler_Y.inverse_transform(Y_test_scaled)
Y_pred_original = scaler_Y.inverse_transform(Y_pred_scaled)

rmse_phys = np.sqrt(mean_squared_error(Y_test_original, Y_pred_original))
r2_phys = r2_score(Y_test_original.flatten(), Y_pred_original.flatten())

print(f"\n  标准化空间:")
print(f"    整体 RMSE: {rmse_scaled:.6f}")
print(f"    整体 R²:  {r2_scaled:.6f}")

print(f"\n  物理空间:")
print(f"    整体 RMSE: {rmse_phys:.6f}")
print(f"    整体 R²:  {r2_phys:.6f}")

print(f"\n  逐参数R²分析:")
for i, name in enumerate(PARAM_NAMES):
    r2_i = r2_score(Y_test_original[:, i], Y_pred_original[:, i])
    rmse_i = np.sqrt(mean_squared_error(Y_test_original[:, i], Y_pred_original[:, i]))
    print(f"    {name}: R²={r2_i:.4f}, RMSE={rmse_i:.6f}")

# ==========================================
# 可视化
# ==========================================
print("\n[Step 5] 结果可视化...")

fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# 逐参数预测对比
for i, name in enumerate(PARAM_NAMES):
    ax = axes[i // 3, i % 3]
    ax.scatter(Y_test_original[:, i], Y_pred_original[:, i], alpha=0.5, s=20)
    
    min_val = min(Y_test_original[:, i].min(), Y_pred_original[:, i].min())
    max_val = max(Y_test_original[:, i].max(), Y_pred_original[:, i].max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
    
    r2_i = r2_score(Y_test_original[:, i], Y_pred_original[:, i])
    ax.set_xlabel(f'真实值')
    ax.set_ylabel(f'预测值')
    ax.set_title(f'{name}\nR² = {r2_i:.4f}')
    ax.grid(True, alpha=0.3)

# CV R²分布
ax_r2 = axes[1, 2]
r2_values = [r['r2_phys'] for r in fold_results]
ax_r2.bar(range(1, N_FOLDS + 1), r2_values, color='steelblue', alpha=0.7)
ax_r2.axhline(y=np.mean(r2_values), color='r', linestyle='--', 
              label=f'平均 R²={np.mean(r2_values):.4f}')
ax_r2.set_xlabel('Fold')
ax_r2.set_ylabel('R²')
ax_r2.set_title('K-Fold CV R²分布')
ax_r2.legend()
ax_r2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'bpnn_results.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  结果图已保存!")

# 误差分布
fig2, ax = plt.subplots(figsize=(10, 6))
errors = Y_test_original - Y_pred_original
for i, name in enumerate(PARAM_NAMES):
    ax.boxplot([errors[:, i]], positions=[i], widths=0.6,
               patch_artist=True,
               boxprops=dict(facecolor=f'C{i}', alpha=0.6),
               labels=[name])
ax.axhline(y=0, color='r', linestyle='--', alpha=0.5)
ax.set_ylabel('预测误差')
ax.set_title('各参数预测误差分布')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'bpnn_error_dist.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  误差分布图已保存!")

# ==========================================
# 保存结果
# ==========================================
print("\n[Step 6] 保存结果...")

# 保存模型
joblib.dump(final_model, os.path.join(OUTPUT_DIR, "bpnn_model.pkl"))
print("  模型保存: bpnn_model.pkl")

# 保存预测结果
np.save(os.path.join(OUTPUT_DIR, "Y_test_pred.npy"), Y_pred_original)
np.save(os.path.join(OUTPUT_DIR, "Y_test_true.npy"), Y_test_original)
print("  预测结果已保存!")

# 保存CV结果
cv_df = pd.DataFrame(fold_results)
cv_df.to_csv(os.path.join(OUTPUT_DIR, "cv_results.csv"), index=False)
print("  CV结果已保存!")

# 生成报告
report = f"""
================================================================================
BPNN(反向传播神经网络)基学习器训练报告
================================================================================
训练时间: {pd.Timestamp.now()}

【数据集信息】
  训练集样本数: {len(X_train)}
  测试集样本数: {len(X_test)}
  输入特征: {X_train.shape[1]} (S11频响)
  输出目标: {Y_train.shape[1]} (几何参数)
  参数: {PARAM_NAMES}

【模型架构】
  网络结构: (100) -> (128) -> (64) -> (32) -> (5)
  激活函数: ReLU
  优化器: Adam
  正则化: L2 (alpha=0.001) + Early Stopping
  Batch Size: 32
  Learning Rate: 0.001

【K-Fold交叉验证】({N_FOLDS}折)
  标准化空间:
    R²: {np.mean([r['r2_scaled'] for r in fold_results]):.6f} +/- {np.std([r['r2_scaled'] for r in fold_results]):.6f}
    RMSE: {np.mean([r['rmse_scaled'] for r in fold_results]):.6f}
  物理空间:
    R²: {np.mean([r['r2_phys'] for r in fold_results]):.6f} +/- {np.std([r['r2_phys'] for r in fold_results]):.6f}
    RMSE: {np.mean([r['rmse_phys'] for r in fold_results]):.6f}

【测试集评估】
  物理空间:
    R²: {r2_phys:.6f}
    RMSE: {rmse_phys:.6f}

【逐参数分析】
"""
for i, name in enumerate(PARAM_NAMES):
    r2_i = r2_score(Y_test_original[:, i], Y_pred_original[:, i])
    rmse_i = np.sqrt(mean_squared_error(Y_test_original[:, i], Y_pred_original[:, i]))
    report += f"  {name}: R²={r2_i:.4f}, RMSE={rmse_i:.6f}\n"

report += f"""
【输出文件】
  bpnn_model.pkl: 最终BPNN模型
  scaler_X.pkl, scaler_Y.pkl: 数据标准化器
  Y_test_pred.npy: 测试集预测结果
  cv_results.csv: 交叉验证结果
  bpnn_results.png: 预测结果可视化
  bpnn_error_dist.png: 误差分布图
================================================================================
"""

with open(os.path.join(OUTPUT_DIR, "training_report.txt"), 'w', encoding='utf-8') as f:
    f.write(report)
print("  报告已保存!")

print("\n" + "=" * 60)
print("BPNN训练完成!")
print("=" * 60)
