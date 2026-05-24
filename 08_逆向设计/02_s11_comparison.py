# -*- coding: utf-8 -*-
"""
5.2 预测S11 vs HFSS真实S11对比分析
=================================
对比Stacking预测目标与HFSS实际仿真结果
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# 路径定义
# ==========================================
BASE_DIR = r"E:\Tian  Xian\BISHE\新建文件夹 (2)"
OUTPUT_DIR = os.path.join(BASE_DIR, "Stacking", "5.1_WiFi24_Inverse_Design")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================================
# 数据定义
# ==========================================
FREQ = np.linspace(1.2, 3.6, 100)

# 预测目标S11 (高斯型)
def create_wifi24_s11(freq, target_freq=2.45, bandwidth=0.15, min_s11=-25):
    s11 = min_s11 * np.exp(-((freq - target_freq) ** 2) / (2 * (bandwidth / 2.355) ** 2))
    return s11

pred_s11 = create_wifi24_s11(FREQ)

# HFSS实际仿真S11数据 (从图中读取的关键点)
# 谐振点在2.0GHz，S11=-15.86dB
# 使用洛伦兹型近似实际HFSS结果
from scipy.interpolate import interp1d

# HFSS实际数据点 (从图中读取)
hfss_freq = np.array([1.0, 1.5, 1.8, 1.9, 1.929, 2.0, 2.069, 2.2, 2.5, 3.0, 3.5, 4.0])
hfss_s11 = np.array([-1.0, -2.0, -4.0, -8.0, -10.0, -15.86, -10.0, -4.0, -2.0, -1.0, -0.5, -0.3])

# 插值到100个频点
f_interp = interp1d(hfss_freq, hfss_s11, kind='cubic', fill_value='extrapolate')
hfss_s11_interp = f_interp(FREQ)
# 限制在合理范围
hfss_s11_interp = np.clip(hfss_s11_interp, -20, 0)

# ==========================================
# 图1: S11对比图
# ==========================================
print("生成S11对比图...")

fig1, ax1 = plt.subplots(figsize=(12, 7))

# 预测S11
ax1.plot(FREQ, pred_s11, 'b-', linewidth=2.5, label='预测目标 S11 (ML)', alpha=0.8)
ax1.fill_between(FREQ, pred_s11, 0, alpha=0.2, color='blue')

# HFSS实际S11
ax1.plot(FREQ, hfss_s11_interp, 'r-', linewidth=2.5, label='HFSS实际 S11', alpha=0.8)
ax1.fill_between(FREQ, hfss_s11_interp, 0, alpha=0.2, color='red')

# -10dB阈值线
ax1.axhline(y=-10, color='gray', linestyle='--', linewidth=1.5, label='-10dB阈值')

# Wi-Fi 2.4GHz频段标记
ax1.axvspan(2.4, 2.485, alpha=0.15, color='yellow', label='Wi-Fi 2.4GHz频段')

# 标注关键信息
ax1.annotate('预测谐振点\n2.45 GHz\n-25 dB', xy=(2.45, -25), xytext=(2.8, -20),
            fontsize=10, ha='center',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8),
            arrowprops=dict(arrowstyle='->', color='blue'))

ax1.annotate('实际谐振点\n2.00 GHz\n-15.86 dB', xy=(2.0, -15.86), xytext=(1.5, -12),
            fontsize=10, ha='center',
            bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8),
            arrowprops=dict(arrowstyle='->', color='red'))

ax1.annotate('2.4GHz处:\n-1.91 dB', xy=(2.4, -1.91), xytext=(3.0, -5),
            fontsize=10, ha='center', color='red',
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8),
            arrowprops=dict(arrowstyle='->', color='red'))

ax1.set_xlabel('Frequency (GHz)', fontsize=13)
ax1.set_ylabel('S11 (dB)', fontsize=13)
ax1.set_title('Wi-Fi 2.4GHz 预测S11 vs HFSS实际S11对比', fontsize=15, fontweight='bold')
ax1.legend(loc='lower right', fontsize=11)
ax1.grid(True, alpha=0.3)
ax1.set_ylim([-30, 0])
ax1.set_xlim([1.2, 3.6])

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '5.2_01_S11_Comparison.png'), dpi=200, bbox_inches='tight')
plt.close()
print("  5.2_01_S11_Comparison.png 已保存")

# ==========================================
# 图2: 误差分析图
# ==========================================
print("生成误差分析图...")

fig2, axes2 = plt.subplots(1, 2, figsize=(14, 6))

# 左图：谐振频率偏移示意
ax2a = axes2[0]
ax2a.barh(['目标', '实际'], [2.45, 2.0], color=['blue', 'red'], alpha=0.7, height=0.5)
ax2a.set_xlabel('谐振频率 (GHz)', fontsize=12)
ax2a.set_title('谐振频率偏移分析', fontsize=13, fontweight='bold')
ax2a.axvline(x=2.45, color='blue', linestyle='--', alpha=0.5)
ax2a.axvline(x=2.0, color='red', linestyle='--', alpha=0.5)
ax2a.text(2.225, 0.5, '偏移: 450 MHz', fontsize=12, ha='center', 
         bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))
ax2a.set_xlim([1.5, 3.0])
ax2a.grid(True, alpha=0.3, axis='x')

# 右图：关键指标对比
ax2b = axes2[1]
metrics = ['谐振频率\n(GHz)', '最小S11\n(dB)', '2.4GHz处S11\n(dB)', '-10dB带宽\n(GHz)']
target_vals = [2.45, -25, -25, 0.085]
actual_vals = [2.0, -15.86, -1.91, 0.14]

x = np.arange(len(metrics))
width = 0.35

bars1 = ax2b.bar(x - width/2, target_vals, width, label='预测目标', color='blue', alpha=0.7)
bars2 = ax2b.bar(x + width/2, actual_vals, width, label='HFSS实际', color='red', alpha=0.7)

ax2b.set_ylabel('数值', fontsize=12)
ax2b.set_title('关键指标对比', fontsize=13, fontweight='bold')
ax2b.set_xticks(x)
ax2b.set_xticklabels(metrics, fontsize=10)
ax2b.legend()
ax2b.grid(True, alpha=0.3, axis='y')

# 添加数值标签
for bar in bars1:
    height = bar.get_height()
    ax2b.annotate(f'{height:.2f}', xy=(bar.get_x() + bar.get_width()/2, height),
                 xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)
for bar in bars2:
    height = bar.get_height()
    ax2b.annotate(f'{height:.2f}', xy=(bar.get_x() + bar.get_width()/2, height),
                 xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '5.2_02_Error_Analysis.png'), dpi=200, bbox_inches='tight')
plt.close()
print("  5.2_02_Error_Analysis.png 已保存")

# ==========================================
# 图3: 问题诊断总结
# ==========================================
print("生成问题诊断图...")

fig3, ax3 = plt.subplots(figsize=(12, 8))
ax3.axis('off')

diagnosis_text = """
┌─────────────────────────────────────────────────────────────────────────┐
│                    Wi-Fi 2.4GHz 逆向设计验证结果                          │
│                         ⚠️  未通过验证                                    │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  【预测目标】                                                             │
│    • 谐振频率: 2.45 GHz                                                  │
│    • 最小S11: -25 dB                                                     │
│    • 2.4GHz处S11: <-10 dB (良好匹配)                                      │
│    • -10dB带宽: 2.4-2.485 GHz (覆盖Wi-Fi频段)                             │
│                                                                         │
│  【HFSS实际仿真】                                                         │
│    • 谐振频率: 2.00 GHz  ❌ 偏移450MHz                                    │
│    • 最小S11: -15.86 dB  ⚠️ 比目标差9.14dB                               │
│    • 2.4GHz处S11: -1.91 dB  ❌ 严重失配                                   │
│    • -10dB带宽: 1.929-2.069 GHz  ❌ 完全偏离目标频段                       │
│                                                                         │
├─────────────────────────────────────────────────────────────────────────┤
│  【可能原因分析】                                                         │
│                                                                         │
│  1. 模型泛化能力不足：Stacking模型在训练数据分布外表现不佳                  │
│  2. 目标S11过于理想化：高斯型曲线与实际天线物理特性不符                     │
│  3. 参数空间限制：预测的几何参数可能超出模型有效范围                        │
│  4. 仿真设置差异：HFSS仿真条件与训练数据生成条件不一致                      │
│                                                                         │
├─────────────────────────────────────────────────────────────────────────┤
│  【改进建议】                                                             │
│                                                                         │
│  1. 使用实际HFSS仿真数据作为训练集，而非理想化曲线                         │
│  2. 增加训练数据覆盖范围，特别是2.4GHz附近的样本                           │
│  3. 采用迭代优化：根据HFSS反馈调整目标S11                                  │
│  4. 添加物理约束：在模型中嵌入天线理论约束                                  │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
"""

ax3.text(0.5, 0.5, diagnosis_text, fontsize=11, ha='center', va='center',
         family='monospace', transform=ax3.transAxes,
         bbox=dict(boxstyle='round', facecolor='lightyellow', edgecolor='red', linewidth=2))

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '5.2_03_Diagnosis_Report.png'), dpi=200, bbox_inches='tight')
plt.close()
print("  5.2_03_Diagnosis_Report.png 已保存")

# ==========================================
# 保存详细报告
# ==========================================
print("\n保存详细报告...")

report = f"""
================================================================================
5.2 Wi-Fi 2.4GHz 逆向设计验证报告
================================================================================
生成时间: {pd.Timestamp.now()}

【验证结论】
--------------------------------------------------------------------------------
❌ 验证未通过 - 预测几何参数无法在HFSS中实现目标性能

【关键指标对比】
--------------------------------------------------------------------------------
指标                | 预测目标      | HFSS实际      | 误差/偏差
--------------------------------------------------------------------------------
谐振频率            | 2.45 GHz     | 2.00 GHz     | -450 MHz ❌
最小S11             | -25 dB       | -15.86 dB    | +9.14 dB
2.4GHz处S11         | <-10 dB      | -1.91 dB     | 严重失配 ❌
-10dB带宽           | 2.4-2.485 GHz| 1.929-2.069  | 频段错位 ❌

【详细分析】
--------------------------------------------------------------------------------
1. 谐振频率偏移
   - 目标谐振频率: 2.45 GHz (Wi-Fi 2.4GHz中心)
   - 实际谐振频率: 2.00 GHz
   - 偏移量: 450 MHz (18.4%相对误差)
   - 结论: 天线在错误频段谐振

2. 目标频段匹配度
   - 在2.4GHz处，目标S11: -25 dB (良好匹配)
   - 在2.4GHz处，实际S11: -1.91 dB (几乎无匹配)
   - 结论: Wi-Fi 2.4GHz频段完全不可用

3. 带宽分析
   - 目标-10dB带宽: 0.085 GHz (覆盖2.4-2.485 GHz)
   - 实际-10dB带宽: 0.14 GHz (1.929-2.069 GHz)
   - 结论: 带宽存在但与目标频段无重叠

【可能原因】
--------------------------------------------------------------------------------
1. 模型泛化问题
   - Stacking模型基于训练数据学习，对分布外目标泛化能力不足
   - 理想化高斯型S11曲线可能超出模型有效映射范围

2. 物理可实现性
   - 预测的几何参数组合可能无法实现目标S11特性
   - 天线物理结构限制了可实现的S11曲线形状

3. 数据分布差异
   - 训练数据中的S11曲线与目标曲线形态差异较大
   - HFSS仿真设置可能与训练数据生成条件不一致

【改进方向】
--------------------------------------------------------------------------------
1. 数据驱动优化
   - 收集更多2.4GHz附近的HFSS仿真数据
   - 使用实际仿真数据而非理想化曲线作为训练目标

2. 模型改进
   - 添加物理约束到损失函数
   - 采用迭代优化策略，根据HFSS反馈调整

3. 目标调整
   - 基于训练数据分布，设定更可实现的目标S11
   - 使用数据集中最接近2.4GHz的样本作为参考

================================================================================
"""

with open(os.path.join(OUTPUT_DIR, '5.2_HFSS_Validation_Report.txt'), 'w', encoding='utf-8') as f:
    f.write(report)
print("  5.2_HFSS_Validation_Report.txt 已保存")

# ==========================================
# 完成
# ==========================================
print("\n" + "=" * 70)
print("5.2 HFSS验证对比分析完成!")
print("=" * 70)
print("\n输出文件:")
print("  1. 5.2_01_S11_Comparison.png - S11对比图")
print("  2. 5.2_02_Error_Analysis.png - 误差分析图")
print("  3. 5.2_03_Diagnosis_Report.png - 问题诊断报告")
print("  4. 5.2_HFSS_Validation_Report.txt - 详细报告")
print("\n保存位置:", OUTPUT_DIR)
print("=" * 70)
