# -*- coding: utf-8 -*-
"""
4.2 折外预测机制(OOF)与特征维度重构
=====================================
使用K-Fold交叉验证生成OOF(Out-Of-Fold)预测
构建次级特征矩阵 P_OOF (N x 15) = N样本 x (3模型 x 5参数)

作用:
  - 阻断数据泄露
  - 非线性降维
  - 特征空间重构

输出:
  - Stacking/OOF/: OOF预测矩阵和特征重构结果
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
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# 路径配置
# ==========================================
BASE_DIR = r"E:\Tian  Xian\BISHE\新建文件夹 (2)"
DATA_DIR = os.path.join(BASE_DIR, "筛选")
OOF_DIR = os.path.join(BASE_DIR, "Stacking", "OOF")
os.makedirs(OOF_DIR, exist_ok=True)

# 参数名称
PARAM_NAMES = ['Length1', 'Length2', 'Antenna_Trace_Width', 'Antenna_Offset', 'Feed_Offset']

# 训练配置
N_FOLDS = 5
RANDOM_STATE = 42

print("=" * 70)
print("4.2 折外预测机制(OOF)与特征维度重构")
print("K-Fold划分 → 阻断数据泄露 → 构建次级特征矩阵")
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
# 初始化OOF预测矩阵 (训练集)
# ==========================================
print("\n[Step 2] 初始化OOF预测矩阵...")

n_train = X_train_scaled.shape[0]
n_test = X_test_scaled.shape[0]
n_params = len(PARAM_NAMES)

# OOF预测矩阵: (n_samples, n_models * n_params)
# 模型顺序: BPNN, SVR, RF
oof_predictions = np.zeros((n_train, 3 * n_params))
test_predictions = np.zeros((3, n_test, n_params))

print(f"  OOF矩阵形状: {oof_predictions.shape}")
print(f"  测试预测矩阵形状: {test_predictions.shape}")

# ==========================================
# K-Fold OOF生成
# ==========================================
print("\n[Step 3] K-Fold OOF预测生成...")
print(f"  折数: {N_FOLDS}")
print("  每个基学习器在每个fold上进行训练和验证\n")

kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
fold_indices = list(kfold.split(X_train_scaled))

# 模型索引映射
MODEL_NAMES = ['BPNN', 'SVR', 'RF']
model_idx = {'BPNN': 0, 'SVR': 1, 'RF': 2}

# 存储每个fold的测试预测，用于平均
fold_test_preds = {name: [] for name in MODEL_NAMES}

for fold, (train_idx, val_idx) in enumerate(fold_indices):
    print(f"\n  ===== Fold {fold+1}/{N_FOLDS} =====")
    X_fold_train = X_train_scaled[train_idx]
    X_fold_val = X_train_scaled[val_idx]
    Y_fold_train = Y_train_scaled[train_idx]
    
    print(f"    训练: {len(train_idx)}样本 | 验证: {len(val_idx)}样本")
    
    # -------- BPNN --------
    print("    [BPNN] 训练中...")
    bpnn = MLPRegressor(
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
    bpnn.fit(X_fold_train, Y_fold_train)
    
    # OOF预测 (验证集)
    bpnn_val_pred = bpnn.predict(X_fold_val)
    oof_predictions[val_idx, 0:5] = bpnn_val_pred
    
    # 测试集预测
    bpnn_test_pred = bpnn.predict(X_test_scaled)
    fold_test_preds['BPNN'].append(bpnn_test_pred)
    
    # 本fold评估
    bpnn_r2 = r2_score(Y_train_scaled[val_idx].flatten(), bpnn_val_pred.flatten())
    print(f"    [BPNN] 验证R2: {bpnn_r2:.6f}")
    
    # -------- SVR --------
    print("    [SVR] 训练中...")
    svr = MultiOutputRegressor(
        SVR(kernel='rbf', C=1.0, epsilon=0.1, gamma='scale'),
        n_jobs=-1
    )
    svr.fit(X_fold_train, Y_fold_train)
    
    # OOF预测
    svr_val_pred = svr.predict(X_fold_val)
    oof_predictions[val_idx, 5:10] = svr_val_pred
    
    # 测试集预测
    svr_test_pred = svr.predict(X_test_scaled)
    fold_test_preds['SVR'].append(svr_test_pred)
    
    svr_r2 = r2_score(Y_train_scaled[val_idx].flatten(), svr_val_pred.flatten())
    print(f"    [SVR] 验证R2: {svr_r2:.6f}")
    
    # -------- RandomForest --------
    print("    [RF] 训练中...")
    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    rf.fit(X_fold_train, Y_fold_train)
    
    # OOF预测
    rf_val_pred = rf.predict(X_fold_val)
    oof_predictions[val_idx, 10:15] = rf_val_pred
    
    # 测试集预测
    rf_test_pred = rf.predict(X_test_scaled)
    fold_test_preds['RF'].append(rf_test_pred)
    
    rf_r2 = r2_score(Y_train_scaled[val_idx].flatten(), rf_val_pred.flatten())
    print(f"    [RF] 验证R2: {rf_r2:.6f}")

# ==========================================
# 计算测试集预测的平均值
# ==========================================
print("\n[Step 4] 计算测试集预测平均值...")

for i, name in enumerate(MODEL_NAMES):
    test_preds = np.array(fold_test_preds[name])  # (n_folds, n_test, n_params)
    test_predictions[i] = np.mean(test_preds, axis=0)  # (n_test, n_params)
    print(f"  {name}: 测试预测均值计算完成")

# 保存测试预测
np.save(os.path.join(OOF_DIR, "test_predictions_bpnn.npy"), test_predictions[0])
np.save(os.path.join(OOF_DIR, "test_predictions_svr.npy"), test_predictions[1])
np.save(os.path.join(OOF_DIR, "test_predictions_rf.npy"), test_predictions[2])

# ==========================================
# OOF评估
# ==========================================
print("\n[Step 5] OOF预测评估...")

# 还原到物理空间 - 对每个模型的5个参数分别反标准化
# oof_predictions: (869, 15) = 3个模型 x 5个参数
oof_original = np.zeros_like(oof_predictions)
for i in range(3):  # 3个模型
    start_col = i * n_params
    end_col = (i + 1) * n_params
    oof_original[:, start_col:end_col] = scaler_Y.inverse_transform(oof_predictions[:, start_col:end_col])

Y_train_original = scaler_Y.inverse_transform(Y_train_scaled)

# 整体评估 - 对每个模型的预测分别计算
print(f"\n  OOF整体评估 (物理空间):")
for i, name in enumerate(MODEL_NAMES):
    start_col = i * n_params
    end_col = (i + 1) * n_params
    oof_i = oof_original[:, start_col:end_col]
    true_i = Y_train_original
    
    oof_r2_i = r2_score(true_i.flatten(), oof_i.flatten())
    oof_rmse_i = np.sqrt(mean_squared_error(true_i, oof_i))
    print(f"    {name}: R2={oof_r2_i:.6f}, RMSE={oof_rmse_i:.6f}")

# 分模型分参数评估
print(f"\n  分模型分参数OOF R2:")
for i, param_name in enumerate(PARAM_NAMES):
    bpnn_r2_i = r2_score(Y_train_original[:, i], oof_original[:, i])
    svr_r2_i = r2_score(Y_train_original[:, i], oof_original[:, i + n_params])
    rf_r2_i = r2_score(Y_train_original[:, i], oof_original[:, i + 2*n_params])
    print(f"    {param_name}: BPNN={bpnn_r2_i:.4f}, SVR={svr_r2_i:.4f}, RF={rf_r2_i:.4f}")

# ==========================================
# 构建P_OOF特征矩阵
# ==========================================
print("\n[Step 6] 构建P_OOF次级特征矩阵...")

# P_OOF: (n_train, 15) - 3个模型 x 5个参数
P_OOF = oof_predictions.copy()
print(f"  P_OOF形状: {P_OOF.shape}")
print(f"  特征含义:")
print(f"    列 0-4: BPNN对5个参数的OOF预测")
print(f"    列 5-9: SVR对5个参数的OOF预测")
print(f"    列10-14: RF对5个参数的OOF预测")

# 保存P_OOF
np.save(os.path.join(OOF_DIR, "P_OOF_train.npy"), P_OOF)
np.save(os.path.join(OOF_DIR, "Y_train_original.npy"), Y_train_original)

# 构建测试集的特征矩阵
P_OOF_test = np.zeros((n_test, 3 * n_params))
P_OOF_test[:, 0:5] = test_predictions[0]   # BPNN
P_OOF_test[:, 5:10] = test_predictions[1]  # SVR
P_OOF_test[:, 10:15] = test_predictions[2] # RF
np.save(os.path.join(OOF_DIR, "P_OOF_test.npy"), P_OOF_test)

print(f"\n  P_OOF测试集形状: {P_OOF_test.shape}")

# ==========================================
# 可视化
# ==========================================
print("\n[Step 7] OOF可视化...")

# 图1: P_OOF特征矩阵热力图
fig1, axes1 = plt.subplots(1, 3, figsize=(15, 5))

for i, name in enumerate(MODEL_NAMES):
    ax = axes1[i]
    start_col = i * n_params
    end_col = (i + 1) * n_params
    
    # 展示前50个样本
    im = ax.imshow(P_OOF[:50, start_col:end_col].T, aspect='auto', cmap='RdYlBu_r')
    ax.set_title(f'{name} OOF预测 (前50样本)')
    ax.set_xlabel('样本')
    ax.set_ylabel('参数')
    ax.set_yticks(range(n_params))
    ax.set_yticklabels(['L1', 'L2', 'W', 'AO', 'FO'])
    plt.colorbar(im, ax=ax)

plt.suptitle('4.2 P_OOF次级特征矩阵 (训练集前50样本)', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OOF_DIR, '4.2_P_OOF_heatmap.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  P_OOF热力图已保存: 4.2_P_OOF_heatmap.png")

# 图2: OOF vs 真实值散点图
fig2, axes2 = plt.subplots(2, 3, figsize=(15, 10))

for i, param_name in enumerate(PARAM_NAMES):
    ax = axes2[i // 3, i % 3]
    
    true_vals = Y_train_original[:, i]
    
    # BPNN
    bpnn_pred = oof_original[:, i]
    ax.scatter(true_vals, bpnn_pred, alpha=0.3, s=10, label='BPNN', c='steelblue')
    
    # SVR
    svr_pred = oof_original[:, i + n_params]
    ax.scatter(true_vals, svr_pred, alpha=0.3, s=10, label='SVR', c='forestgreen', marker='^')
    
    # RF
    rf_pred = oof_original[:, i + 2*n_params]
    ax.scatter(true_vals, rf_pred, alpha=0.3, s=10, label='RF', c='coral', marker='x')
    
    # 对角线
    min_val = true_vals.min()
    max_val = true_vals.max()
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=1.5)
    
    # R2值
    bpnn_r2 = r2_score(true_vals, bpnn_pred)
    svr_r2 = r2_score(true_vals, svr_pred)
    rf_r2 = r2_score(true_vals, rf_pred)
    
    ax.set_title(f'{param_name}\nBPNN:{bpnn_r2:.3f} SVR:{svr_r2:.3f} RF:{rf_r2:.3f}')
    ax.set_xlabel('真实值')
    ax.set_ylabel('OOF预测')
    ax.grid(True, alpha=0.3)
    if i == 0:
        ax.legend(fontsize=8)

axes2[1, 2].axis('off')

plt.suptitle('4.2 OOF预测 vs 真实值对比', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OOF_DIR, '4.2_OOF_scatter.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  OOF散点图已保存: 4.2_OOF_scatter.png")

# 图3: OOF流程示意图
fig3, ax3 = plt.subplots(figsize=(12, 6))
ax3.axis('off')

# 绘制流程图
box_style = dict(boxstyle='round,pad=0.5', facecolor='lightblue', edgecolor='navy', alpha=0.8)
arrow_style = dict(arrowstyle='->', connectionstyle='arc3,rad=0.2', color='navy', lw=2)

# 1. 原始数据
ax3.text(0.1, 0.7, '训练集\n(869样本)', fontsize=12, ha='center', va='center', bbox=box_style)
ax3.annotate('', xy=(0.22, 0.7), xytext=(0.18, 0.7), arrowprops=arrow_style)

# 2. K-Fold划分
ax3.text(0.35, 0.7, 'K-Fold划分\n(5折)', fontsize=12, ha='center', va='center', bbox=box_style)
ax3.annotate('', xy=(0.47, 0.7), xytext=(0.43, 0.7), arrowprops=arrow_style)

# 3. 模型训练
ax3.text(0.6, 0.7, '基学习器训练\n(BPNN/SVR/RF)', fontsize=12, ha='center', va='center', bbox=box_style)
ax3.annotate('', xy=(0.72, 0.7), xytext=(0.68, 0.7), arrowprops=arrow_style)

# 4. OOF预测
ax3.text(0.85, 0.7, 'OOF预测\nP_OOF(869x15)', fontsize=12, ha='center', va='center', bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', edgecolor='darkgreen', alpha=0.8))

# 说明文字
ax3.text(0.5, 0.25, 'OOF机制: 每折只用K-1折数据训练，对剩余1折预测\n保证: ① 训练数据不泄露到验证集 ② 充分利用所有训练样本', 
         fontsize=11, ha='center', va='center', 
         bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', edgecolor='orange', alpha=0.8))

ax3.set_title('4.2 OOF (Out-Of-Fold) 折外预测机制', fontsize=14, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig(os.path.join(OOF_DIR, '4.2_OOF_flowchart.png'), dpi=150, bbox_inches='tight')
plt.close()
print("  OOF流程图已保存: 4.2_OOF_flowchart.png")

# ==========================================
# 保存报告
# ==========================================
print("\n[Step 8] 保存报告...")

# 计算各模型OOF的统计信息
oof_stats = []
for i, name in enumerate(MODEL_NAMES):
    start_col = i * n_params
    end_col = (i + 1) * n_params
    
    for j, param_name in enumerate(PARAM_NAMES):
        pred = oof_original[:, start_col + j]
        true = Y_train_original[:, j]
        r2 = r2_score(true, pred)
        rmse = np.sqrt(mean_squared_error(true, pred))
        oof_stats.append({
            'Model': name,
            'Parameter': param_name,
            'R2': round(r2, 4),
            'RMSE': round(rmse, 4)
        })

stats_df = pd.DataFrame(oof_stats)
stats_df.to_csv(os.path.join(OOF_DIR, '4.2_OOF_statistics.csv'), index=False)

# 计算整体OOF评估
oof_overall_r2 = {}
oof_overall_rmse = {}
for i, name in enumerate(MODEL_NAMES):
    start_col = i * n_params
    end_col = (i + 1) * n_params
    oof_overall_r2[name] = r2_score(Y_train_original.flatten(), oof_original[:, start_col:end_col].flatten())
    oof_overall_rmse[name] = np.sqrt(mean_squared_error(Y_train_original, oof_original[:, start_col:end_col]))

report = f"""
================================================================================
4.2 折外预测机制(OOF)与特征维度重构报告
================================================================================
生成时间: {pd.Timestamp.now()}

【OOF机制说明】
--------------------------------------------------------------------------------
OOF (Out-Of-Fold) 折外预测是一种防止数据泄露的交叉验证策略:

1. 将训练集划分为K个互不重叠的折 (本项目K=5)
2. 对于每个折:
   - 使用其余K-1折的数据训练基学习器
   - 对当前折进行预测 (称为"折外预测")
3. 拼接所有K折的折外预测，形成完整的OOF预测矩阵

【关键优势】
--------------------------------------------------------------------------------
① 防止数据泄露: 验证集从未参与模型训练
② 充分利用数据: 每个样本都被预测但不是在自己训练的模型中
③ 噪声鲁棒: 减少模型预测的方差
④ 特征重构: OOF预测作为次级特征，捕捉不同模型的互补信息

【P_OOF次级特征矩阵】
--------------------------------------------------------------------------------
形状: ({n_train}, {3*n_params}) = ({n_train}, 15)
含义: 训练集样本 x (3个模型 × 5个参数)

列索引:
  0-4:   BPNN对 [Length1, Length2, Antenna_Trace_Width, Antenna_Offset, Feed_Offset] 的OOF预测
  5-9:   SVR对上述参数的OOF预测
  10-14: RF对上述参数的OOF预测

【OOF评估结果】
--------------------------------------------------------------------------------
整体OOF评估 (物理空间):
  BPNN: R2={oof_overall_r2['BPNN']:.6f}, RMSE={oof_overall_rmse['BPNN']:.6f}
  SVR:  R2={oof_overall_r2['SVR']:.6f}, RMSE={oof_overall_rmse['SVR']:.6f}
  RF:   R2={oof_overall_r2['RF']:.6f}, RMSE={oof_overall_rmse['RF']:.6f}

逐模型逐参数OOF R2:
{stats_df.to_string(index=False)}

【与直接预测的对比】
--------------------------------------------------------------------------------
直接使用原始S11预测几何参数 vs 使用OOF预测作为次级特征:
  - 直接预测: 模型直接学习 S11 → 几何参数
  - OOF特征: 模型学习 OOF(BPNN), OOF(SVR), OOF(RF) → 几何参数
  - 优势: OOF特征已经是"学习后的表示"，更接近目标空间

【输出文件】
--------------------------------------------------------------------------------
Stacking/OOF/:
  P_OOF_train.npy      - 训练集次级特征矩阵 (869 x 15)
  P_OOF_test.npy        - 测试集次级特征矩阵 (218 x 15)
  Y_train_original.npy  - 训练集真实标签 (用于元学习器训练)
  test_predictions_*.npy - 各模型测试预测
  
  4.2_P_OOF_heatmap.png - P_OOF特征热力图
  4.2_OOF_scatter.png   - OOF预测vs真实值散点图
  4.2_OOF_flowchart.png - OOF机制流程图
  4.2_OOF_statistics.csv - OOF统计信息
  4.2_OOF_report.txt     - 本报告

================================================================================
"""

with open(os.path.join(OOF_DIR, '4.2_OOF_report.txt'), 'w', encoding='utf-8') as f:
    f.write(report)
print("  报告已保存: 4.2_OOF_report.txt")

print("\n" + "=" * 70)
print("4.2 OOF折外预测机制完成!")
print("P_OOF次级特征矩阵已生成，可用于元学习器训练")
print("=" * 70)
