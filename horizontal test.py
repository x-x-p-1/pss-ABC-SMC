import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import time
from scipy.stats import gaussian_kde
import concurrent.futures
from functools import partial
import warnings 
from typing import Dict, List, Mapping, Optional
import os
import glob  # [新增] 用于查找文件
import re    # [新增] 用于正则匹配日志

class EfficiencyAuditTxt:
    def __init__(self, pss_dir, nopss_dir):
        self.pss_dir = pss_dir
        self.nopss_dir = nopss_dir
        
        # 存储结构: {stage_id: {'acc_diff': [], 'pss_l2': [], 'pss_weights': {moment: []}}}
        self.stage_stats = {} 
        self.seeds_found = set()

    def _parse_file(self, filepath):
        """解析单个日志文件，返回 Seed 和每一轮的数据"""
        data = {} # 格式: {stage: {'acc': float, 'l2': int, 'weights': {}}}
        seed = None

        try:
            # 使用 errors='ignore' 防止中文乱码导致报错
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()

            # 1. 提取随机种子 (Seed)
            # 匹配日志中的: "[INIT] Random seeds configured - Master: 13"
            seed_match = re.search(r"Master:\s*(\d+)", content)
            if seed_match:
                seed = int(seed_match.group(1))

            # 2. 提取每一轮的摘要 (Stage Summary)
            # 匹配日志中的: "Stage 0 Summary: Collect 2121/4000 (53.0%) ... L2:2"
            # 兼容日志中可能存在的不同格式
            summary_pattern = re.compile(
                r"Stage (\d+) Summary:.*?\((\d+\.?\d*)%\).*?L2:(\d+)", 
                re.DOTALL
            )
            
            for match in summary_pattern.finditer(content):
                stage = int(match.group(1))
                acc_rate = float(match.group(2)) # 接受率百分比
                l2_count = int(match.group(3))   # 救回粒子数
                
                if stage not in data:
                    data[stage] = {'acc': acc_rate, 'l2': l2_count, 'weights': {}}

            # 3. 提取 PSS 权重 (仅 PSS 文件里有)
            # 匹配日志块: "=== [PSS] Stage 0 Summary ===" ... "Complete PSS weights: ..."
            pss_block_pattern = re.split(r"=== \[PSS\] Stage (\d+) Summary ===", content)
            
            # re.split 切分后，列表结构通常是 [前文, stage号, 内容, stage号, 内容...]
            for i in range(1, len(pss_block_pattern), 2):
                stage = int(pss_block_pattern[i])
                block = pss_block_pattern[i+1]
                
                if "Complete PSS weights:" in block:
                    # 截取 "Complete PSS weights:" 之后的内容
                    weight_section = block.split("Complete PSS weights:")[1]
                    # 截断到下一个关键词 (Top- 或 Group) 防止读到杂乱信息
                    if "Top-" in weight_section:
                        weight_section = weight_section.split("Top-")[0]
                    elif "Group" in weight_section:
                        weight_section = weight_section.split("Group")[0]
                        
                    # 查找所有的 "Name: Value" 对
                    w_matches = re.findall(r"\s+([a-zA-Z0-9_]+):\s+([0-9.]+)", weight_section)
                    
                    weights = {k: float(v) for k, v in w_matches}
                    
                    # 确保该 stage 在 data 中存在
                    if stage not in data:
                        data[stage] = {'acc': 0, 'l2': 0, 'weights': {}}
                    
                    data[stage]['weights'] = weights

        except Exception as e:
            print(f"解析出错 {os.path.basename(filepath)}: {e}")
            return None, None

        return seed, data

    def run_audit(self):
        print(f"正在扫描 PSS 目录: {self.pss_dir}")
        print(f"正在扫描 No-PSS 目录: {self.nopss_dir}")

        pss_files = glob.glob(os.path.join(self.pss_dir, "*.txt"))
        nopss_files = glob.glob(os.path.join(self.nopss_dir, "*.txt"))

        # 预加载 No-PSS 数据，方便快速查找
        nopss_data_map = {} # {seed: data}
        for f in nopss_files:
            s, d = self._parse_file(f)
            if s is not None:
                nopss_data_map[s] = d

        paired_count = 0
        
        # 遍历 PSS 文件并进行配对
        for f in pss_files:
            seed, pss_data = self._parse_file(f)
            
            # 如果找到种子，且该种子也在 No-PSS 组里
            if seed is not None and seed in nopss_data_map:
                nopss_data = nopss_data_map[seed]
                paired_count += 1
                self.seeds_found.add(seed)
                
                # 获取所有出现的 Stage 编号
                all_stages = sorted(list(set(pss_data.keys()) | set(nopss_data.keys())))
                
                for stage in all_stages:
                    if stage not in self.stage_stats:
                        self.stage_stats[stage] = {
                            'acc_diff': [], 
                            'pss_l2': [], 
                            'pss_weights': {}
                        }
                    
                    # 1. 计算接受率差值 (PSS - NoPSS)
                    if stage in pss_data and stage in nopss_data:
                        diff = pss_data[stage]['acc'] - nopss_data[stage]['acc']
                        self.stage_stats[stage]['acc_diff'].append(diff)
                    
                    # 2. 记录 PSS 的救回数 (L2)
                    if stage in pss_data:
                        self.stage_stats[stage]['pss_l2'].append(pss_data[stage]['l2'])
                        
                        # 3. 记录 PSS 权重
                        w_dict = pss_data[stage]['weights']
                        for m_name, m_val in w_dict.items():
                            if m_name not in self.stage_stats[stage]['pss_weights']:
                                self.stage_stats[stage]['pss_weights'][m_name] = []
                            self.stage_stats[stage]['pss_weights'][m_name].append(m_val)

        print(f"\n成功配对 {paired_count} 组运行数据 (Seeds: {sorted(list(self.seeds_found))})")
        self._print_report()
    
    def get_average_weights(self):
        """
        计算每一轮各统计量的平均权重，并返回一个干净的 DataFrame
        """
        avg_rows = []
        
        for stage in sorted(self.stage_stats.keys()):
            weights_dict = self.stage_stats[stage]['pss_weights']
            if not weights_dict:
                continue
                
            # 基础信息
            row = {'Stage': stage}
            
            # 计算当前 Stage 下每个统计量的平均值
            for moment_name, values in weights_dict.items():
                row[moment_name] = np.mean(values)
            
            avg_rows.append(row)
        
        # 转换为 DataFrame：行是 Stage，列是各个统计量
        df_avg_weights = pd.DataFrame(avg_rows).set_index('Stage')
        return df_avg_weights

    def export_summary(self, save_path="pss_audit_summary.csv"):
        """导出详细的审计摘要"""
        df = self.get_average_weights()
        df.to_csv(save_path)
        print(f"\n[导出成功] 每一轮的平均PSS权重已保存至: {save_path}")
        return df
    def _print_report(self):
        print("\n" + "="*60)
        print("算法效率与机制审计报告 (数据源: TXT日志)")
        print("="*60)
        
        sorted_stages = sorted(self.stage_stats.keys())
        
        for stage in sorted_stages:
            stats = self.stage_stats[stage]
            n = len(stats['acc_diff'])
            if n == 0: continue
            
            print(f"\n[Stage {stage}] (样本数 N={n})")
            
            # 1. 接受率对比
            avg_diff = np.mean(stats['acc_diff'])
            sign = "+" if avg_diff > 0 else ""
            print(f"  > 平均接受率差异 (PSS - NoPSS): {sign}{avg_diff:.2f}%")
            if avg_diff > 0:
                print(f"    (解读: PSS 平均每轮比 No-PSS 更容易接受粒子，效率更高)")
            else:
                print(f"    (解读: PSS 筛选更严格，接受率略低)")
            
            # 2. 救回机制 (A2)
            avg_l2 = np.mean(stats['pss_l2'])
            print(f"  > 平均救回粒子数 (L2/A2):       {avg_l2:.1f} 个")
            
            # 3. PSS 权重分析
            print(f"  > PSS 核心关注权重 (Top-5):")
            if stats['pss_weights']:
                # 按平均权重从大到小排序
                avg_w = {k: np.mean(v) for k, v in stats['pss_weights'].items()}
                sorted_w = sorted(avg_w.items(), key=lambda x: x[1], reverse=True)
                
                # 打印前5个
                top_str = ", ".join([f"{k}:{v:.1f}" for k, v in sorted_w[:5]])
                print(f"    {top_str}")
                
                # 特别关注 HillTail
                if 'HillTail' in avg_w:
                    print(f"    (HillTail 权重: {avg_w['HillTail']:.1f})")
            else:
                print("    (本轮无权重记录)")
    def plot_weight_evolution(self):
        df = self.get_average_weights()
        if df.empty:
            print("无权重数据可供绘图")
            return

        plt.figure(figsize=(10, 6))
        # 只画出平均权重最大的前 8 个统计量，防止图表太乱
        top_moments = df.mean().sort_values(ascending=False).head(8).index
        
        for moment in top_moments:
            plt.plot(df.index, df[moment], marker='o', label=moment)
            
        plt.title("PSS Weights Evolution (Average across Seeds)")
        plt.xlabel("Stage")
        plt.ylabel("Average Weight Value")
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    PSS_DIR_PATH = r"F:\CAU\last semester\漫漫长路\TXT文件"
    NOPSS_DIR_PATH = r"F:\CAU\last semester\漫漫长路\最后一轮粒子\no-pss\TXT文件"
    
    auditor = EfficiencyAuditTxt(PSS_DIR_PATH, NOPSS_DIR_PATH)
    auditor.run_audit()
    
    # --- 新增改进调用 ---
    # 1. 获取 DataFrame 并在控制台打印
    avg_df = auditor.get_average_weights()
    print("\n>>> 每一轮各统计量平均 PSS 权重汇总:")
    print(avg_df.round(3))  # 保留3位小数
    
    # 2. 导出到文件
    auditor.export_summary("stage_avg_weights.csv")
    
    # 3. 绘图观察趋势
    auditor.plot_weight_evolution()