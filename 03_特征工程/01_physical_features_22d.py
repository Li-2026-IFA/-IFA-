"""
22维物理特征提取模块
基于IFA天线S11频响曲线的物理意义设计
论文: 基于多模型集成投票机制的IFA天线逆向设计研究
"""

import numpy as np
from scipy.signal import find_peaks
from scipy.integrate import trapezoid
from scipy.stats import skew, kurtosis


def extract_22_physical_features(s11_db, frequencies):
    """
    从S11频响曲线中提取22维物理特征
    
    参数:
        s11_db: S11幅度(dB), shape=(n_freq,)
        frequencies: 对应频率(GHz), shape=(n_freq,)
    
    返回:
        features: 22维特征向量
        feature_names: 特征名称列表
    """
    
    features = []
    feature_names = []
    
    # ==================== 1. 谐振特征 (5维) ====================
    
    # 1.1 最小S11值 (谐振深度)
    min_s11 = np.min(s11_db)
    features.append(min_s11)
    feature_names.append('min_s11_db')
    
    # 1.2 最小S11对应的频率 (谐振频率)
    min_idx = np.argmin(s11_db)
    resonance_freq = frequencies[min_idx]
    features.append(resonance_freq)
    feature_names.append('resonance_freq_GHz')
    
    # 1.3 -10dB带宽内的谐振点数 (多模态检测)
    below_threshold = s11_db < -10
    resonance_count = np.sum(np.diff(np.concatenate([[0], below_threshold.astype(int), [0]])) > 0)
    features.append(resonance_count)
    feature_names.append('resonance_count_10db')
    
    # 1.4 S11在谐振频率处的斜率 (左侧梯度)
    if min_idx > 0 and min_idx < len(s11_db) - 1:
        slope_left = (s11_db[min_idx] - s11_db[min_idx - 1]) / (frequencies[min_idx] - frequencies[min_idx - 1])
        slope_right = (s11_db[min_idx + 1] - s11_db[min_idx]) / (frequencies[min_idx + 1] - frequencies[min_idx])
        resonance_asymmetry = abs(slope_left - slope_right)
    else:
        resonance_asymmetry = 0
    features.append(resonance_asymmetry)
    feature_names.append('resonance_asymmetry')
    
    # 1.5 谐振品质因数 Q = f_res / bandwidth
    bandwidth_10db = calculate_bandwidth(s11_db, frequencies, threshold_db=-10)
    if bandwidth_10db > 0:
        Q_factor = resonance_freq / bandwidth_10db
    else:
        Q_factor = 0
    features.append(Q_factor)
    feature_names.append('Q_factor')
    
    # ==================== 2. 带宽特征 (4维) ====================
    
    # 2.1 -10dB绝对带宽
    features.append(bandwidth_10db)
    feature_names.append('bandwidth_10db_GHz')
    
    # 2.2 -6dB绝对带宽
    bandwidth_6db = calculate_bandwidth(s11_db, frequencies, threshold_db=-6)
    features.append(bandwidth_6db)
    feature_names.append('bandwidth_6db_GHz')
    
    # 2.3 相对带宽 (带宽/中心频率)
    if bandwidth_10db > 0:
        relative_bw = bandwidth_10db / resonance_freq
    else:
        relative_bw = 0
    features.append(relative_bw)
    feature_names.append('relative_bandwidth')
    
    # 2.4 带宽对称性 (上下限不对称程度)
    freq_at_threshold = find_freq_at_threshold(s11_db, frequencies, threshold_db=-10)
    if len(freq_at_threshold) >= 2:
        bw_low = resonance_freq - freq_at_threshold[0]
        bw_high = freq_at_threshold[-1] - resonance_freq
        if (bw_low + bw_high) > 0:
            bw_symmetry = abs(bw_high - bw_low) / (bw_low + bw_high)
        else:
            bw_symmetry = 0
    else:
        bw_symmetry = 0
    features.append(bw_symmetry)
    feature_names.append('bandwidth_symmetry')
    
    # ==================== 3. 频谱形状特征 (5维) ====================
    
    # 3.1 S11均值
    s11_mean = np.mean(s11_db)
    features.append(s11_mean)
    feature_names.append('s11_mean_db')
    
    # 3.2 S11标准差
    s11_std = np.std(s11_db)
    features.append(s11_std)
    feature_names.append('s11_std_db')
    
    # 3.3 S11频谱峰度 (分布尖锐程度)
    s11_kurtosis = kurtosis(s11_db)
    features.append(s11_kurtosis)
    feature_names.append('s11_kurtosis')
    
    # 3.4 S11频谱偏度 (分布对称程度)
    s11_skewness = skew(s11_db)
    features.append(s11_skewness)
    feature_names.append('s11_skewness')
    
    # 3.5 频谱能量 (S11曲线下面积绝对值)
    s11_energy = trapezoid(np.abs(s11_db), frequencies)
    features.append(s11_energy)
    feature_names.append('s11_energy')
    
    # ==================== 4. 微分/梯度特征 (3维) ====================
    
    # 4.1 S11一阶差分均值 (整体斜率趋势)
    s11_diff = np.diff(s11_db)
    freq_diff = np.diff(frequencies)
    s11_gradient = s11_diff / freq_diff
    features.append(np.mean(s11_gradient))
    feature_names.append('s11_gradient_mean')
    
    # 4.2 S11一阶差分标准差 (变化剧烈程度)
    features.append(np.std(s11_gradient))
    feature_names.append('s11_gradient_std')
    
    # 4.3 最大梯度绝对值
    features.append(np.max(np.abs(s11_gradient)))
    feature_names.append('s11_gradient_max')
    
    # ==================== 5. 频段特征 (3维) ====================
    
    # 定义三个子频段 (1.2-2.0, 2.0-2.8, 2.8-3.6 GHz)
    freq_bins = [1.2, 2.0, 2.8, 3.6]
    
    # 5.1 低频段(1.2-2.0 GHz)平均S11
    mask_low = (frequencies >= freq_bins[0]) & (frequencies < freq_bins[1])
    s11_low_mean = np.mean(s11_db[mask_low]) if np.any(mask_low) else 0
    features.append(s11_low_mean)
    feature_names.append('s11_band_low_mean')
    
    # 5.2 中频段(2.0-2.8 GHz)平均S11
    mask_mid = (frequencies >= freq_bins[1]) & (frequencies < freq_bins[2])
    s11_mid_mean = np.mean(s11_db[mask_mid]) if np.any(mask_mid) else 0
    features.append(s11_mid_mean)
    feature_names.append('s11_band_mid_mean')
    
    # 5.3 高频段(2.8-3.6 GHz)平均S11
    mask_high = (frequencies >= freq_bins[2]) & (frequencies <= freq_bins[3])
    s11_high_mean = np.mean(s11_db[mask_high]) if np.any(mask_high) else 0
    features.append(s11_high_mean)
    feature_names.append('s11_band_high_mean')
    
    # ==================== 6. 匹配质量特征 (2维) ====================
    
    # 6.1 2.45GHz处S11值 (Wi-Fi 2.4GHz目标频点)
    idx_2450 = np.argmin(np.abs(frequencies - 2.45))
    s11_at_2450 = s11_db[idx_2450]
    features.append(s11_at_2450)
    feature_names.append('s11_at_2450_GHz')
    
    # 6.2 匹配质量指标: S11<threshold的比例
    match_ratio = np.sum(s11_db < -10) / len(s11_db)
    features.append(match_ratio)
    feature_names.append('matching_ratio_10db')
    
    # ==================== 汇总 ====================
    features = np.array(features)
    
    # 处理NaN和Inf
    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    
    return features, feature_names


def calculate_bandwidth(s11_db, frequencies, threshold_db=-10):
    """
    计算S11低于指定阈值的带宽
    
    参数:
        s11_db: S11幅度(dB)
        frequencies: 频率(GHz)
        threshold_db: 阈值(dB), 默认-10dB
    
    返回:
        bandwidth: 带宽(GHz), 如果没有低于阈值则返回0
    """
    below_threshold = s11_db < threshold_db
    
    if not np.any(below_threshold):
        return 0.0
    
    # 找到连续低于阈值的区间
    threshold_indices = np.where(below_threshold)[0]
    
    if len(threshold_indices) == 0:
        return 0.0
    
    # 取第一个和最后一个低于阈值的频点
    freq_low = frequencies[threshold_indices[0]]
    freq_high = frequencies[threshold_indices[-1]]
    
    return freq_high - freq_low


def find_freq_at_threshold(s11_db, frequencies, threshold_db=-10):
    """
    找到S11等于指定阈值对应的频率点 (通过线性插值)
    
    参数:
        s11_db: S11幅度(dB)
        frequencies: 频率(GHz)
        threshold_db: 阈值(dB)
    
    返回:
        freqs_at_threshold: 满足条件的频率列表
    """
    freqs_at_threshold = []
    
    for i in range(len(s11_db) - 1):
        # 检查是否跨越阈值
        if (s11_db[i] - threshold_db) * (s11_db[i+1] - threshold_db) < 0:
            # 线性插值
            ratio = (threshold_db - s11_db[i]) / (s11_db[i+1] - s11_db[i])
            freq_at_thresh = frequencies[i] + ratio * (frequencies[i+1] - frequencies[i])
            freqs_at_threshold.append(freq_at_thresh)
    
    return np.array(freqs_at_threshold)


def extract_physical_features_batch(X_s11, frequencies):
    """
    批量提取物理特征
    
    参数:
        X_s11: S11数据, shape=(n_samples, n_freq)
        frequencies: 频率数组, shape=(n_freq,)
    
    返回:
        X_features: 物理特征矩阵, shape=(n_samples, 22)
        feature_names: 特征名称列表
    """
    n_samples = X_s11.shape[0]
    n_features = 22
    
    X_features = np.zeros((n_samples, n_features))
    
    for i in range(n_samples):
        features, feature_names = extract_22_physical_features(X_s11[i], frequencies)
        X_features[i] = features
    
    return X_features, feature_names


# ==================== 测试代码 ====================
if __name__ == "__main__":
    # 模拟测试
    print("=" * 60)
    print("22维物理特征提取模块测试")
    print("=" * 60)
    
    # 模拟频率范围 1.2-3.6 GHz, 100个频点
    frequencies = np.linspace(1.2, 3.6, 100)
    
    # 模拟一个理想谐振曲线 (高斯型)
    f_res = 2.45  # 谐振频率
    sigma = 0.3   # 带宽参数
    s11_test = -40 * np.exp(-0.5 * ((frequencies - f_res) / sigma) ** 2) - 5
    
    # 提取特征
    features, names = extract_22_physical_features(s11_test, frequencies)
    
    print("\n特征维度:", len(features))
    print("\n" + "-" * 60)
    print("22维物理特征列表:")
    print("-" * 60)
    
    categories = {
        '谐振特征': ['min_s11_db', 'resonance_freq_GHz', 'resonance_count_10db', 
                    'resonance_asymmetry', 'Q_factor'],
        '带宽特征': ['bandwidth_10db_GHz', 'bandwidth_6db_GHz', 'relative_bandwidth', 
                    'bandwidth_symmetry'],
        '频谱形状': ['s11_mean_db', 's11_std_db', 's11_kurtosis', 's11_skewness', 
                    's11_energy'],
        '梯度特征': ['s11_gradient_mean', 's11_gradient_std', 's11_gradient_max'],
        '频段特征': ['s11_band_low_mean', 's11_band_mid_mean', 's11_band_high_mean'],
        '匹配质量': ['s11_at_2450_GHz', 'matching_ratio_10db']
    }
    
    idx = 0
    for cat_name, cat_features in categories.items():
        print(f"\n【{cat_name}】({len(cat_features)}维)")
        for feat in cat_features:
            print(f"  {idx+1:2d}. {feat:25s} = {features[idx]:12.4f}")
            idx += 1
    
    print("\n" + "=" * 60)
    print(f"总计: {len(features)}维特征")
    print("=" * 60)
