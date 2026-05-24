import os
import subprocess
import time
import numpy as np
import pandas as pd
from scipy.stats import qmc
from ansys.aedt.core import Hfss

# ==========================================
# HFSS 2022.2 非默认安装路径配置
# ==========================================
os.environ["ANSYSEM_ROOT222"] = r"E:\Tian  Xian\LHY\lhy\v222\Win64"

# ==========================================
# 辅助：清理残留 HFSS 进程和锁文件
# ==========================================
def cleanup_before_launch(project_path):
    """确保没有残留的 HFSS 进程和锁文件"""
    try:
        subprocess.run(['taskkill', '/F', '/IM', 'ansysedt.exe'],
                       capture_output=True, text=True, timeout=10)
        subprocess.run(['taskkill', '/F', '/IM', 'ansyscl.exe'],
                       capture_output=True, text=True, timeout=10)
    except Exception:
        pass

    lock_file = project_path + ".lock"
    if os.path.exists(lock_file):
        try:
            os.remove(lock_file)
            print("[清理] 已删除锁文件")
        except Exception:
            pass

    time.sleep(2)

# ==========================================
# 模块一：高维物理特征空间约束与 LHS 抽样矩阵生成
# ==========================================
def generate_lhs_samples(num_samples=1000):
    """
    基于给定的微波器件几何尺寸边界，生成拉丁超立方抽样矩阵。
    物理变量组向量: [Length1, Length2, Antenna_Trace_Width, Antenna_Offset, Feed_Offset]
    单位基准: 厘米 (cm)
    """
    lower_bounds = [2.0,  0.5,  0.1,  0.2, -0.7]
    upper_bounds = [3.0,  1.1,  0.25, 0.7, -0.2]
    
    sampler = qmc.LatinHypercube(d=5, seed=42)
    raw_samples = sampler.random(n=num_samples)
    scaled_samples = qmc.scale(raw_samples, lower_bounds, upper_bounds)
    
    var_names = ['Length1', 'Length2', 'Antenna_Trace_Width', 'Antenna_Offset', 'Feed_Offset']
    df_samples = pd.DataFrame(scaled_samples, columns=var_names)
    
    print(f"[数据生成] 成功构建 {num_samples} 组 LHS 特征矩阵。")
    return df_samples

# ==========================================
# 模块二：全波电磁求解器联合仿真与频域响应特征提取
# ==========================================
def extract_s11_data(solution_data):
    """从 solution_data 提取 S11 数据，兼容多种 API"""
    try:
        # pyaedt 0.26.2 推荐: get_expression_data
        expr_data = solution_data.get_expression_data("dB(S(1,1))")
        if expr_data is not None and len(expr_data) > 1:
            freqs = expr_data[0]
            s11_values = np.array(expr_data[1], dtype=float)
            if len(freqs) > 0:
                return freqs, s11_values
    except Exception:
        pass

    try:
        # 备选: data_real()
        s11_values = solution_data.data_real()
        freqs = solution_data.primary_sweep_values
        if len(freqs) > 0:
            return freqs, np.array(s11_values, dtype=float)
    except Exception:
        pass

    return None, None


def run_hfss_automation(project_path, df_samples, output_dir):
    """
    驱动 HFSS 进行参数化遍历，并提取端口全频段反射系数 (S11)
    每个样本保存为独立的 CSV 文件
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    cleanup_before_launch(project_path)

    print("[系统初始化] 正在建立与电磁仿真引擎的进程连接...")
    hfss = Hfss(project=project_path, 
                version="2022.2",
                non_graphical=True,
                new_desktop=True)

    setup_name = "ATK_Solution"
    sweep_name = "SParam_Sweep"

    print(f"[环境载入] 激活求解方案: {setup_name}, 激活扫频配置: {sweep_name}")

    success_count = 0
    fail_count = 0
    skip_count = 0

    for index, row in df_samples.iterrows():
        sample_id = f"Sample_{index:04d}"
        output_file = os.path.join(output_dir, f"{sample_id}.csv")
        
        # 跳过已存在的样本（断点续跑）
        if os.path.exists(output_file):
            skip_count += 1
            continue

        print(f"[迭代求解] {sample_id} ({index+1}/{len(df_samples)})")

        # 1. 几何参数映射
        hfss["Length1"] = f"{row['Length1']}cm"
        hfss["Length2"] = f"{row['Length2']}cm"
        hfss["Antenna_Trace_Width"] = f"{row['Antenna_Trace_Width']}cm"
        hfss["Antenna_Offset"] = f"{row['Antenna_Offset']}cm"
        hfss["Feed_Offset"] = f"{row['Feed_Offset']}cm"

        # 2. 触发求解（cores=1 避免 HPC license 不足）
        try:
            result = hfss.analyze_setup(setup_name, cores=1, tasks=1, use_auto_settings=False)
            if not result:
                print(f"  [警告] analyze_setup 返回 False，仍尝试提取数据...")
        except Exception as e:
            print(f"  [异常] 求解失败: {e}")
            fail_count += 1
            continue

        # 3. 提取 S 参数
        try:
            solution_data = hfss.post.get_solution_data(
                expressions="dB(S(1,1))", 
                setup_sweep_name=f"{setup_name} : {sweep_name}"
            )
        except Exception as e:
            print(f"  [数据缺失] 提取异常: {e}")
            fail_count += 1
            continue
        
        # 4. 解析并保存数据
        freqs, s11_values = extract_s11_data(solution_data)
        
        if freqs is not None and len(freqs) > 0:
            df_result = pd.DataFrame({
                'Frequency': freqs,
                'S11_dB': s11_values
            })
            df_result.to_csv(output_file, index=False)
            print(f"  -> [成功] {sample_id} 已保存 ({len(freqs)} 频点)")
            success_count += 1
        else:
            print(f"  [数据缺失] {sample_id} 无法提取有效数据")
            fail_count += 1

    try:
        hfss.release_desktop()
    except Exception:
        pass
    
    print(f"\n{'='*50}")
    print(f"[任务完成] 成功: {success_count}, 失败: {fail_count}, 跳过: {skip_count}")
    print(f"[输出目录] {output_dir}")

# ==========================================
# 主程序控制流
# ==========================================
if __name__ == "__main__":
    PROJECT_PATH = r"E:\Tian  Xian\BISHE\PlanarInvertedF_ATK2.aedt" 
    DATASET_DIR = r"E:\Tian  Xian\BISHE\shuju" 

    TOTAL_SAMPLES = 1000
    design_matrix = generate_lhs_samples(num_samples=TOTAL_SAMPLES)
    
    os.makedirs(DATASET_DIR, exist_ok=True)
    design_matrix.to_csv(os.path.join(DATASET_DIR, "LHS_Features_X.csv"), index_label="Sample_ID")

    run_hfss_automation(PROJECT_PATH, design_matrix, DATASET_DIR)
