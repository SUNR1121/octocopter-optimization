import numpy as np
from pyDOE2 import lhs
import pandas as pd

class OctocopterDOE:
    def __init__(self):
        # 设计变量边界
        self.bounds = {
            'H': [100.0, 600.0],
            'I': [323.0, 723.0],
            'L': [324.0, 1423.0],
            'R': [228.6, 279.4]
        }
        
    def generate_samples(self, n_samples=80):
        """生成Latin Hypercube采样点"""
        n_vars = len(self.bounds)
        
        # LHS采样（0-1范围）
        lhs_samples = lhs(n_vars, samples=n_samples, criterion='maximin')
        
        # 映射到实际范围
        samples = np.zeros_like(lhs_samples)
        for i, (var_name, (lb, ub)) in enumerate(self.bounds.items()):
            samples[:, i] = lhs_samples[:, i] * (ub - lb) + lb
        
        # 转换为DataFrame
        df = pd.DataFrame(samples, columns=['H', 'I', 'L', 'R'])
        
        return df
    
    def check_constraints(self, df):
        """检查约束条件"""
        # 约束1: L >= I
        constraint1 = df['L'] >= df['I']
        
        # 约束2: I > sqrt(2) * R
        constraint2 = df['I'] > np.sqrt(2) * df['R']
        
        # 几何冲突检查
        valid_mask = constraint1 & constraint2
        
        return df[valid_mask].reset_index(drop=True)

# 使用示例
doe = OctocopterDOE()
samples = doe.generate_samples(n_samples=80)
valid_samples = doe.check_constraints(samples)

print(f"初始样本数: {len(samples)}")
print(f"有效样本数: {len(valid_samples)}")
valid_samples.to_csv('doe_samples.csv', index=False)