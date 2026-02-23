import os
import glob
import json
import numpy as np
import pandas as pd

# ================= 配置区域 =================
# 参数名称 (对应 CSV 中的列顺序)
PARAM_NAMES = ['α (Base)', 'β (Herd)', 'σ (Noise)']

# 默认真值 (如果在 json 元数据中找不到时使用)
# 请确保这里与你生成数据时使用的真值一致
DEFAULT_TRUE_PARAMS = [0.0003, 0.0014, 0.03]

class GroupMetricsCalculator:
    def __init__(self, folder_path, group_label="Experiment"):
        """
        初始化计算器
        :param folder_path: 存放该组所有 csv/json 文件的文件夹路径
        :param group_label: 组标签 (例如 "With-PSS" 或 "No-PSS")
        """
        self.folder_path = folder_path
        self.group_label = group_label
        self.estimates = []     # 存储每次 Run 的后验均值
        self.seeds = []         # 存储 Seed 编号
        self.true_params = None # 存储真值

    def load_data(self):
        """加载文件夹下所有 seed 的粒子文件"""
        # 寻找粒子文件 particles_seed_*.csv
        search_pattern = os.path.join(self.folder_path, "particles_seed_*.csv")
        csv_files = glob.glob(search_pattern)
        
        print(f"[{self.group_label}] 正在扫描目录: {self.folder_path}")
        print(f"[{self.group_label}] 找到 {len(csv_files)} 个结果文件。")

        if len(csv_files) == 0:
            print(f"警告: 在 {self.folder_path} 下未找到 CSV 文件，请检查路径。")
            return

        for csv_path in csv_files:
            try:
                # 1. 读取粒子数据
                # 假设 csv 是纯数字，无表头
                particles = np.loadtxt(csv_path, delimiter=',')
                
                # 计算点估计：使用后验均值 (Posterior Mean)
                # 如果你想用中位数，可以改为 np.median(particles, axis=0)
                post_mean = np.mean(particles, axis=0)
                self.estimates.append(post_mean)

                # 2. 提取 Seed 和 真值
                # 从文件名提取 seed: particles_seed_13.csv -> 13
                filename = os.path.basename(csv_path)
                seed_str = filename.replace("particles_seed_", "").replace(".csv", "")
                self.seeds.append(seed_str)
                
                # 尝试读取对应的 meta json 以获取真值 (只需读一次即可)
                if self.true_params is None:
                    # 匹配 run_meta_...seed13.json
                    json_pattern = os.path.join(self.folder_path, f"*seed{seed_str}.json")
                    json_files = glob.glob(json_pattern)
                    
                    if json_files:
                        with open(json_files[0], 'r') as f:
                            meta = json.load(f)
                            # 优先读取 meta 中的真值，读不到则用默认
                            tp = meta.get('theta_true_original', meta.get('theta_true_orig', DEFAULT_TRUE_PARAMS))
                            if tp == "unknown" or tp is None: 
                                tp = DEFAULT_TRUE_PARAMS
                            self.true_params = np.array(tp)
                            print(f"[{self.group_label}] 已从 {os.path.basename(json_files[0])} 读取真值: {self.true_params}")
                    else:
                        # 没找到 json，使用默认真值
                        self.true_params = np.array(DEFAULT_TRUE_PARAMS)
                        print(f"[{self.group_label}] 未找到 JSON 元数据，使用默认真值: {self.true_params}")

            except Exception as e:
                print(f"加载 {csv_path} 失败: {e}")

    def compute_metrics(self):
        """计算 Chen & Lux (2018) 核心指标"""
        if not self.estimates:
            print(f"[{self.group_label}] 数据为空，跳过计算。")
            return None

        estimates = np.array(self.estimates) # Shape: (N_runs, 3)
        N = len(estimates)
        
        # 1. Mean Estimate: 跨 Run 的平均估计值
        mean_est = np.mean(estimates, axis=0)
        
        # 2. Bias (偏差): 平均估计值 - 真值
        # 正值=高估，负值=低估
        bias = mean_est - self.true_params
        
        # 3. FSSE (有限样本标准误 / 稳定性): 估计值的标准差 (ddof=1)
        # 衡量算法在不同随机种子下结果跳得有多厉害
        fsse = np.std(estimates, axis=0, ddof=1)
        
        # 4. RMSE (均方根误差 / 准确性): 核心判据
        # 综合了偏差和方差，值越小越好
        mse = np.mean((estimates - self.true_params)**2, axis=0)
        rmse = np.sqrt(mse)

        # 整理成 DataFrame 输出
        df = pd.DataFrame([
            self.true_params, 
            mean_est, 
            bias, 
            fsse, 
            rmse
        ], columns=PARAM_NAMES, index=['True Value', 'Mean Est.', 'Bias', 'FSSE', 'RMSE'])
        
        print(f"\n{'='*20} {self.group_label} (N={N}) 纵向测算结果 {'='*20}")
        print(df)
        print("="*60 + "\n")
        
        return df

# ================= 主程序入口 =================
if __name__ == "__main__":
    # 请根据你的实际文件夹路径修改这里
    PSS_DIR = r"F:\CAU\last semester\漫漫长路\最后一轮粒子"       # PSS 结果文件夹
    NOPSS_DIR = r"F:\CAU\last semester\漫漫长路\最后一轮粒子\no-pss"   # No-PSS 结果文件夹

    # 1. 计算 PSS 组
    if os.path.exists(PSS_DIR):
        pss_calc = GroupMetricsCalculator(PSS_DIR, group_label="With-PSS")
        pss_calc.load_data()
        pss_metrics = pss_calc.compute_metrics()
        
        # 可选：保存到文件
        if pss_metrics is not None:
            pss_metrics.to_csv("metrics_summary_pss.csv")
    else:
        print(f"错误: 找不到 PSS 文件夹 {PSS_DIR}")

    # 2. 计算 No-PSS 组
    if os.path.exists(NOPSS_DIR):
        nopss_calc = GroupMetricsCalculator(NOPSS_DIR, group_label="No-PSS")
        nopss_calc.load_data()
        nopss_metrics = nopss_calc.compute_metrics()
        
        # 可选：保存到文件
        if nopss_metrics is not None:
            nopss_metrics.to_csv("metrics_summary_nopss.csv")
    else:
        print(f"错误: 找不到 No-PSS 文件夹 {NOPSS_DIR}")
        
    print("纵向测算完成。")