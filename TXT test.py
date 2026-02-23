import os
import glob
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ================= 配置区域 =================
PARAM_NAMES = ['α (Base)', 'β (Herd)', 'σ (Noise)']
DEFAULT_TRUE_PARAMS = [0.0003, 0.0014, 0.03]  # 用于画参考线

class ComparativeAnalyzer:
    def __init__(self, pss_dir, nopss_dir):
        self.pss_dir = pss_dir
        self.nopss_dir = nopss_dir
        # 数据结构: {seed: {'pss': [mean_vals], 'nopss': [mean_vals]}}
        self.paired_data = {} 
        self.pss_logs = []    

    def load_paired_data(self):
        """自动匹配两个文件夹下的相同 Seed"""
        print(f"正在匹配文件夹...\n  PSS: {self.pss_dir}\n  No-PSS: {self.nopss_dir}")
        
        # 获取所有 PSS 的 csv
        pss_files = glob.glob(os.path.join(self.pss_dir, "particles_seed_*.csv"))
        
        count = 0
        for p_file in pss_files:
            # 1. 提取 seed
            # 文件名示例: particles_seed_13.csv
            filename = os.path.basename(p_file)
            match = re.search(r"seed_(\d+).csv", filename)
            if not match: continue
            seed = match.group(1)
            
            # 2. 找对应的 No-PSS 文件
            np_file = os.path.join(self.nopss_dir, filename)
            
            if os.path.exists(np_file):
                try:
                    # 读取粒子，计算后验均值作为代表
                    p_particles = np.loadtxt(p_file, delimiter=',')
                    np_particles = np.loadtxt(np_file, delimiter=',')
                    
                    p_mean = np.mean(p_particles, axis=0)
                    np_mean = np.mean(np_particles, axis=0)
                    
                    self.paired_data[seed] = {'pss': p_mean, 'nopss': np_mean}
                    count += 1
                    
                    # 3. 顺便加载 PSS 的日志 (.txt) 用于机制分析
                    # 假设日志名包含 seed，例如 "13.txt" 或 "run_...seed13.txt"
                    # 这里尝试最简单的匹配：找文件夹里包含 seed 的 txt
                    log_candidates = glob.glob(os.path.join(self.pss_dir, f"*{seed}*.txt"))
                    if log_candidates:
                        with open(log_candidates[0], 'r', encoding='utf-8') as f:
                            self.pss_logs.append(f.read())
                            
                except Exception as e:
                    print(f"读取 Seed {seed} 出错: {e}")
        
        print(f"成功配对 {count} 组数据 (同时存在于两个文件夹)。")
        print(f"成功加载 {len(self.pss_logs)} 份 PSS 日志。")

    def plot_paired_boxplots(self):
        """图1：参数估计分布对比 (Boxplot)"""
        if not self.paired_data: 
            print("没有配对数据，无法画箱线图。")
            return
        
        # 准备绘图数据 (Long Format)
        plot_data = []
        for seed, data in self.paired_data.items():
            for i, p_name in enumerate(PARAM_NAMES):
                # PSS 数据点
                plot_data.append({
                    'Algorithm': 'With PSS', 
                    'Parameter': p_name, 
                    'Estimate': data['pss'][i]
                })
                # No-PSS 数据点
                plot_data.append({
                    'Algorithm': 'No PSS', 
                    'Parameter': p_name, 
                    'Estimate': data['nopss'][i]
                })
                
        df = pd.DataFrame(plot_data)
        
        # 开始绘图
        plt.figure(figsize=(14, 6))
        
        # 使用 Seaborn 画箱线图
        sns.boxplot(x='Parameter', y='Estimate', hue='Algorithm', data=df, 
                    palette={'With PSS': '#1f77b4', 'No PSS': '#d62728'},
                    width=0.5, fliersize=3)
        
        # 画真值虚线
        for i, val in enumerate(DEFAULT_TRUE_PARAMS):
            # 在对应的 x 轴位置画线 (0, 1, 2...)
            plt.plot([i-0.4, i+0.4], [val, val], 'g--', linewidth=2, label='True Value' if i==0 else "")

        plt.title(f"Parameter Estimation Comparison (Paired N={len(self.paired_data)})", fontsize=14)
        plt.grid(True, axis='y', alpha=0.3)
        plt.legend(loc='upper right')
        
        # 保存并显示
        plt.savefig("comparison_boxplot.png", dpi=150)
        plt.show()
        print("已生成对比图: comparison_boxplot.png")

    def parse_and_plot_weights(self):
        """图2：PSS 机制分析 (权重演变轨迹)"""
        if not self.pss_logs: 
            print("未找到 PSS 日志，无法分析权重机制。")
            return

        print("正在解析 PSS 权重日志...")
        all_stages_weights = {} # {stage: {moment: [value_run1, value_run2...]}}
        
        for content in self.pss_logs:
            # 正则分割 Stage
            blocks = re.split(r"=== \[PSS\] Stage (\d+) Summary ===", content)
            
            for i in range(1, len(blocks), 2):
                stage = int(blocks[i])
                text_block = blocks[i+1]
                
                # 提取权重部分
                if "Complete PSS weights:" in text_block:
                    # 截取到 Top-N 之前
                    section = text_block.split("Complete PSS weights:")[1].split("Top-")[0]
                    # 匹配 Name: Value
                    matches = re.findall(r"\s+([A-Za-z0-9_]+):\s+([0-9.]+)", section)
                    
                    if stage not in all_stages_weights: 
                        all_stages_weights[stage] = {}
                    
                    for name, val in matches:
                        if name not in all_stages_weights[stage]:
                            all_stages_weights[stage][name] = []
                        all_stages_weights[stage][name].append(float(val))
        
        # 计算每个 Stage 每个统计量的平均权重
        if not all_stages_weights:
            print("日志中未提取到有效权重数据。")
            return

        stages = sorted(all_stages_weights.keys())
        # 获取所有统计量名称
        moments = list(all_stages_weights[stages[0]].keys())
        
        avg_weights_df = pd.DataFrame(index=stages, columns=moments)
        
        for s in stages:
            for m in moments:
                vals = all_stages_weights[s].get(m, [])
                if vals:
                    avg_weights_df.at[s, m] = np.mean(vals)
        
        # 绘图
        plt.figure(figsize=(12, 6))
        
        # 为了图表清晰，只画变动最大的前 6 个，且强制包含 HillTail/ACF1
        variances = avg_weights_df.var().sort_values(ascending=False)
        top_moments = variances.head(5).index.tolist()
        for mandatory in ['HillTail', 'ACF1', 'Mean']:
            if mandatory in avg_weights_df.columns and mandatory not in top_moments:
                top_moments.append(mandatory)
        
        markers = ['o', 's', '^', 'D', 'v', 'x', '*']
        
        for i, col in enumerate(top_moments):
            plt.plot(avg_weights_df.index, avg_weights_df[col], 
                     marker=markers[i % len(markers)], linewidth=2, label=col)
            
        plt.title(f"Average PSS Weight Evolution (Mechanism Evidence, N={len(self.pss_logs)})", fontsize=14)
        plt.xlabel("Stage")
        plt.ylabel("Sensitivity Weight (Avg)")
        plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        plt.savefig("pss_mechanism_weights.png", dpi=150)
        plt.show()
        print("已生成机制图: pss_mechanism_weights.png")

# ================= 主程序入口 =================
if __name__ == "__main__":
    # 请填入刚才使用的两个文件夹路径
    PSS_DIR = r"F:\CAU\last semester\漫漫长路\最后一轮粒子"      
    NOPSS_DIR = r"F:\CAU\last semester\漫漫长路\最后一轮粒子\no-pss"
    
    # 检查路径
    if not os.path.exists(PSS_DIR) or not os.path.exists(NOPSS_DIR):
        print("错误：请检查文件夹路径是否存在！")
    else:
        analyzer = ComparativeAnalyzer(PSS_DIR, NOPSS_DIR)
        
        # 1. 加载并配对数据
        analyzer.load_paired_data()
        
        # 2. 画参数对比图 (箱线图)
        analyzer.plot_paired_boxplots()
        
        # 3. 画机制分析图 (权重轨迹)
        analyzer.parse_and_plot_weights()