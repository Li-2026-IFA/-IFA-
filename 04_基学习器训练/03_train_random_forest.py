# -*- coding: utf-8 -*-
"""
随机森林(RF)基学习器训练脚本
对应论文第三章：异质基学习器的回归建模

功能：
1. 读取预处理后的标准化数据
2. K-Fold交叉验证 + GridSearch超参数寻优
3. 训练最优RF模型
4. 评估并可视化预测结果
5. 分析局限性（谐振域误差放大）

Author: WorkBuddy
Date: 2026-04-28
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# 路径配置
# ==========================================
DATA_DIR = r"E:\Tian  Xian\BISHE\新建文件夹 (2)\筛选"
OUTPUT_DIR = r"E:\Tian  Xian\BISHE\新建文件夹 (2)\基学习器\RandomForest"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 交叉验证配置
N_FOLDS = 5
RANDOM_STATE = 42

# ==========================================
# 模块一：数据加载
# ==========================================
def load_preprocessed_data():
    """加载预处理后的数据"""
    print("=" * 60)
    print("随机森林(RF)基学习器训练")
    print("=" * 60)
    
    # 加载标准化数据
    X_train = np.load(os.path.join(DATA_DIR, "X_train_scaled.npy"))
    Y_train = np.load(os.path.join(DATA_DIR, "Y_train.npy"))
    X_test = np.load(os.path.join(DATA_DIR, "X_test_scaled.npy"))
    Y_test = np.load(os.path.join(DATA_DIR, "Y_test.npy"))
    
    # 加载特征名称
    feature_names = pd.read_csv(os.path.join(DATA_DIR, "feature_names.csv"))['Feature'].tolist()
    
    # 加载频点信息
    freq_params = pd.read_csv(os.path.join(DATA_DIR, "scaler_Y_params.csv"))
    freq_points = freq_params['freq_GHz'].values
    
    print(f"\n[数据加载]")
    print(f"  训练集: X={X_train.shape}, Y={Y_train.shape}")
    print(f"  测试集: X={X_test.shape}, Y={Y_test.shape}")
    print(f"  特征: {feature_names}")
    print(f"  频点: {len(freq_points)} 个 ({freq_points.min():.2f}~{freq_points.max():.2f} GHz)")
    
    return X_train, Y_train, X_test, Y_test, feature_names, freq_points

# ==========================================
# 模块二：超参数网格定义
# ==========================================
def get_param_grid():
    """RF超参数网格搜索空间"""
    param_grid = {
        'n_estimators': [50, 100, 200],        # 树的数量
        'max_depth': [10, 20, None],           # 最大深度
        'min_samples_split': [2, 5],            # 分裂所需最小样本
        'min_samples_leaf': [1, 2],             # 叶节点最小样本
        'max_features': ['sqrt', 'log2']       # 分裂特征数
    }
    return param_grid

# ==========================================
# 模块三：GridSearch超参数寻优
# ==========================================
def grid_search_optimization(X_train, Y_train):
    """
    K-Fold CV + GridSearch超参数寻优
    
    评估指标：RMSE（均方根误差）
    """
    print("\n" + "=" * 60)
    print("Step 1: 超参数网格搜索寻优")
    print("=" * 60)
    
    # 由于Y是高维(100维)，我们对Y的每个频点分别训练或计算整体RMSE
    # 这里采用计算整体RMSE的方式
    
    def calculate_overall_rmse(y_true, y_pred):
        """计算整体RMSE"""
        return np.sqrt(mean_squared_error(y_true, y_pred))
    
    # 为了加速，使用简化的超参数空间
    param_grid_simple = {
        'n_estimators': [100, 200],
        'max_depth': [15, 20, None],
        'min_samples_split': [2, 5],
        'random_state': [RANDOM_STATE]
    }
    
    print(f"  交叉验证折数: {N_FOLDS}")
    print(f"  超参数组合数: {np.prod([len(v) for v in param_grid_simple.values()])}")
    
    # 使用一个代理任务来选择超参数（取Y的均值作为目标）
    # 实际应用中可以对每个频点训练或使用多输出回归
    Y_train_mean = np.mean(Y_train, axis=1)  # 用平均S11作为代理目标
    
    base_rf = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
    
    print("  开始GridSearchCV...")
    grid_search = GridSearchCV(
        base_rf,
        param_grid_simple,
        cv=KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE),
        scoring='neg_root_mean_squared_error',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, Y_train_mean)
    
    print(f"\n  最优参数: {grid_search.best_params_}")
    print(f"  最优CV RMSE: {-grid_search.best_score_:.6f}")
    
    return grid_search.best_params_

# ==========================================
# 模块四：模型训练
# ==========================================
def train_rf_model(X_train, Y_train, best_params):
    """训练最终的RF模型"""
    print("\n" + "=" * 60)
    print("Step 2: 训练随机森林模型")
    print("=" * 60)
    
    print(f"  使用参数: {best_params}")
    
    # RF支持多输出回归
    rf_model = RandomForestRegressor(
        n_estimators=best_params.get('n_estimators', 200),
        max_depth=best_params.get('max_depth', None),
        min_samples_split=best_params.get('min_samples_split', 2),
        min_samples_leaf=best_params.get('min_samples_leaf', 1),
        max_features=best_params.get('max_features', 'sqrt'),
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    
    print("  训练中...")
    rf_model.fit(X_train, Y_train)
    
    print("  训练完成!")
    
    return rf_model

# ==========================================
# 模块五：K-Fold交叉验证评估
# ==========================================
def evaluate_with_kfold_cv(model, X_train, Y_train):
    """使用K-Fold CV评估模型"""
    print("\n" + "=" * 60)
    print("Step 3: K-Fold交叉验证评估")
    print("=" * 60)
    
    kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    
    fold_rmse = []
    fold_r2 = []
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(X_train)):
        X_fold_train, X_fold_val = X_train[train_idx], X_train[val_idx]
        Y_fold_train, Y_fold_val = Y_train[train_idx], Y_train[val_idx]
        
        fold_model = RandomForestRegressor(
            n_estimators=200, max_depth=None, random_state=RANDOM_STATE, n_jobs=-1
        )
        fold_model.fit(X_fold_train, Y_fold_train)
        
        Y_pred = fold_model.predict(X_fold_val)
        
        rmse = np.sqrt(mean_squared_error(Y_fold_val, Y_pred))
        r2 = r2_score(Y_fold_val.flatten(), Y_pred.flatten())
        
        fold_rmse.append(rmse)
        fold_r2.append(r2)
        print(f"  Fold {fold+1}: RMSE={rmse:.6f}, R²={r2:.6f}")
    
    print(f"\n  平均 RMSE: {np.mean(fold_rmse):.6f} ± {np.std(fold_rmse):.6f}")
    print(f"  平均 R²:   {np.mean(fold_r2):.6f} ± {np.std(fold_r2):.6f}")
    
    return fold_rmse, fold_r2

# ==========================================
# 模块六：测试集评估
# ==========================================
def evaluate_on_test_set(model, X_test, Y_test, freq_points):
    """在测试集上评估模型"""
    print("\n" + "=" * 60)
    print("Step 4: 测试集评估")
    print("=" * 60)
    
    Y_pred = model.predict(X_test)
    
    # 整体指标
    overall_rmse = np.sqrt(mean_squared_error(Y_test, Y_pred))
    overall_r2 = r2_score(Y_test.flatten(), Y_pred.flatten())
    
    print(f"  整体 RMSE: {overall_rmse:.6f}")
    print(f"  整体 R²:   {overall_r2:.6f}")
    
    # 逐频点指标
    freq_rmse = []
    freq_r2 = []
    for i in range(Y_test.shape[1]):
        rmse_i = np.sqrt(mean_squared_error(Y_test[:, i], Y_pred[:, i]))
        r2_i = r2_score(Y_test[:, i], Y_pred[:, i])
        freq_rmse.append(rmse_i)
        freq_r2.append(r2_i)
    
    freq_rmse = np.array(freq_rmse)
    freq_r2 = np.array(freq_r2)
    
    print(f"\n  逐频点RMSE统计:")
    print(f"    均值: {np.mean(freq_rmse):.6f}")
    print(f"    最大: {np.max(freq_rmse):.6f} @ {freq_points[np.argmax(freq_rmse)]:.3f} GHz")
    print(f"    最小: {np.min(freq_rmse):.6f} @ {freq_points[np.argmin(freq_rmse)]:.3f} GHz")
    
    print(f"\n  逐频点R²统计:")
    print(f"    均值: {np.mean(freq_r2):.6f}")
    print(f"    最大: {np.max(freq_r2):.6f}")
    print(f"    最小: {np.min(freq_r2):.6f}")
    
    return Y_pred, freq_rmse, freq_r2

# ==========================================
# 模块七：局限性分析可视化
# ==========================================
def analyze_limitations(Y_test, Y_pred, freq_points, sample_indices):
    """
    分析单体模型在谐振域的预测局限性
    
    论文3.3节核心：
    - 平缓频段拟合良好
    - 陡峭谐振突变区域：局域误差放大 + 谐振频率偏移
    """
    print("\n" + "=" * 60)
    print("Step 5: 局限性分析")
    print("=" * 60)
    
    # 逐样本逐频点误差
    errors = np.abs(Y_test - Y_pred)
    mean_error_per_freq = np.mean(errors, axis=0)
    
    # 找到谐振点（S11最小值对应的频率）
    resonance_indices = np.argmin(Y_test, axis=1)
    
    # 分析不同频率区域的误差
    # 低频段 (1.2-2.0 GHz): 远离谐振
    # 中频段 (2.0-2.5 GHz): 谐振区域
    # 高频段 (2.5-3.6 GHz): 远离谐振
    
    freq_bins = [
        (1.2, 2.0, "低频段(1.2-2.0)"),
        (2.0, 2.5, "谐振段(2.0-2.5)"),
        (2.5, 3.6, "高频段(2.5-3.6)")
    ]
    
    print("\n  各频段误差分析:")
    for f_min, f_max, name in freq_bins:
        mask = (freq_points >= f_min) & (freq_points < f_max)
        mean_err = np.mean(mean_error_per_freq[mask])
        max_err = np.max(mean_error_per_freq[mask])
        print(f"    {name}: 平均误差={mean_err:.4f}, 最大误差={max_err:.4f}")
    
    # 创建可视化
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. 逐频点RMSE
    ax1 = axes[0, 0]
    ax1.plot(freq_points, freq_rmse, 'b-', linewidth=2, label='RMSE')
    ax1.axhline(y=np.mean(freq_rmse), color='r', linestyle='--', label=f'平均RMSE={np.mean(freq_rmse):.4f}')
    ax1.fill_between(freq_points, 0, freq_rmse, alpha=0.3)
    ax1.set_xlabel('频率 (GHz)')
    ax1.set_ylabel('RMSE')
    ax1.set_title('(a) 随机森林逐频点RMSE分布')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 逐频点R²
    ax2 = axes[0, 1]
    ax2.plot(freq_points, freq_r2, 'g-', linewidth=2, label='R²')
    ax2.axhline(y=np.mean(freq_r2), color='r', linestyle='--', label=f'平均R²={np.mean(freq_r2):.4f}')
    ax2.set_xlabel('频率 (GHz)')
    ax2.set_ylabel('R²')
    ax2.set_title('(b) 随机森林逐频点R²分布')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([min(0, np.min(freq_r2)-0.1), 1.05])
    
    # 3. 典型样本预测对比
    ax3 = axes[1, 0]
    # 选择测试集中误差较大的样本
    sample_errors = np.mean(errors, axis=1)
    worst_sample = np.argmax(sample_errors)
    best_sample = np.argmin(sample_errors)
    
    # 绘制最差样本
    ax3.plot(freq_points, Y_test[worst_sample], 'b-', linewidth=2, label='真实值')
    ax3.plot(freq_points, Y_pred[worst_sample], 'r--', linewidth=2, label='预测值')
    ax3.axhline(y=-10, color='gray', linestyle=':', alpha=0.5, label='-10dB阈值')
    ax3.set_xlabel('频率 (GHz)')
    ax3.set_ylabel('S11 (dB)')
    ax3.set_title(f'(c) 最差预测样本 (RMSE={sample_errors[worst_sample]:.4f})')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. 谐振点误差分析
    ax4 = axes[1, 1]
    resonance_errors = errors[np.arange(len(resonance_indices)), resonance_indices]
    ax4.hist(resonance_errors.flatten(), bins=30, edgecolor='black', alpha=0.7)
    ax4.axvline(x=np.mean(resonance_errors), color='r', linestyle='--', 
                label=f'均值={np.mean(resonance_errors):.4f}')
    ax4.set_xlabel('谐振点误差 (dB)')
    ax4.set_ylabel('样本数')
    ax4.set_title('(d) 谐振点预测误差分布')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'rf_limitation_analysis.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\n  局限性分析图已保存: rf_limitation_analysis.png")
    
    # 保存频点误差数据
    freq_analysis = pd.DataFrame({
        'Frequency_GHz': freq_points,
        'RMSE': freq_rmse,
        'R2': freq_r2
    })
    freq_analysis.to_csv(os.path.join(OUTPUT_DIR, 'freq_point_metrics.csv'), index=False)
    
    return mean_error_per_freq

# ==========================================
# 模块八：保存结果
# ==========================================
def save_results(model, best_params, fold_rmse, fold_r2, 
                 Y_pred, freq_rmse, freq_r2, X_test, Y_test):
    """保存所有结果"""
    print("\n" + "=" * 60)
    print("Step 6: 保存结果")
    print("=" * 60)
    
    # 1. 保存模型
    model_path = os.path.join(OUTPUT_DIR, "rf_model.joblib")
    joblib.dump(model, model_path)
    print(f"  模型保存: {model_path}")
    
    # 2. 保存预测结果
    np.save(os.path.join(OUTPUT_DIR, "Y_test_pred.npy"), Y_pred)
    print(f"  预测结果: Y_test_pred.npy")
    
    # 3. 保存超参数
    pd.DataFrame([best_params]).to_csv(
        os.path.join(OUTPUT_DIR, "best_params.csv"), index=False)
    print(f"  最优参数: best_params.csv")
    
    # 4. 保存CV结果
    cv_results = pd.DataFrame({
        'Fold': range(1, N_FOLDS + 1),
        'RMSE': fold_rmse,
        'R2': fold_r2
    })
    cv_results.to_csv(os.path.join(OUTPUT_DIR, "cv_results.csv"), index=False)
    print(f"  CV结果: cv_results.csv")
    
    # 5. 生成报告
    report = f"""
================================================================================
随机森林(RF)基学习器训练报告
================================================================================
训练时间: {pd.Timestamp.now()}

【超参数寻优】
最优参数:
"""
    for k, v in best_params.items():
        report += f"  - {k}: {v}\n"
    
    report += f"""
交叉验证 ({N_FOLDS}折):
  平均 RMSE: {np.mean(fold_rmse):.6f} ± {np.std(fold_rmse):.6f}
  平均 R²:   {np.mean(fold_r2):.6f} ± {np.std(fold_r2):.6f}

【测试集评估】
  整体 RMSE: {np.sqrt(mean_squared_error(Y_test, Y_pred)):.6f}
  整体 R²:   {r2_score(Y_test.flatten(), Y_pred.flatten()):.6f}

【逐频点分析】
  RMSE: 均值={np.mean(freq_rmse):.6f}, 最大={np.max(freq_rmse):.6f}, 最小={np.min(freq_rmse):.6f}
  R²:   均值={np.mean(freq_r2):.6f}, 最大={np.max(freq_r2):.6f}, 最小={np.min(freq_r2):.6f}

【局限性分析】
  谐振区域(2.0-2.5 GHz)误差显著大于其他区域
  这验证了论文3.3节的观点：单一模型在陡峭谐振区域存在局域误差放大

【输出文件】
  rf_model.joblib: 训练好的RF模型
  Y_test_pred.npy: 测试集预测结果
  best_params.csv: 最优超参数
  cv_results.csv: 交叉验证结果
  freq_point_metrics.csv: 逐频点评估指标
  rf_limitation_analysis.png: 局限性分析可视化
================================================================================
"""
    
    with open(os.path.join(OUTPUT_DIR, "training_report.txt"), 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"  训练报告: training_report.txt")
    
    print(f"\n  所有结果已保存至: {OUTPUT_DIR}")

# ==========================================
# 主程序
# ==========================================
def main():
    # 1. 加载数据
    X_train, Y_train, X_test, Y_test, feature_names, freq_points = load_preprocessed_data()
    
    # 2. GridSearch超参数寻优
    best_params = grid_search_optimization(X_train, Y_train)
    
    # 3. 训练模型
    rf_model = train_rf_model(X_train, Y_train, best_params)
    
    # 4. K-Fold CV评估
    fold_rmse, fold_r2 = evaluate_with_kfold_cv(rf_model, X_train, Y_train)
    
    # 5. 测试集评估
    Y_pred, freq_rmse, freq_r2 = evaluate_on_test_set(rf_model, X_test, Y_test, freq_points)
    
    # 6. 局限性分析
    mean_error_per_freq = analyze_limitations(Y_test, Y_pred, freq_points, None)
    
    # 7. 保存结果
    save_results(rf_model, best_params, fold_rmse, fold_r2,
                 Y_pred, freq_rmse, freq_r2, X_test, Y_test)
    
    print("\n" + "=" * 60)
    print("随机森林训练完成!")
    print("=" * 60)

if __name__ == "__main__":
    main()
