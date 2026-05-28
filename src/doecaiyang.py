import numpy as np
from pyDOE2 import lhs
import pandas as pd

class OctocopterDOE:
    """
    八旋翼无人机实验设计(DOE)采样器
    使用拉丁超立方采样(LHS)生成设计变量样本，用于后续代理模型训练
    
    主要功能：
    1. 在指定边界内生成拉丁超立方采样点
    2. 检查样本点是否满足几何约束条件
    3. 输出有效样本供CFD模拟使用
    """
    
    def __init__(self):
        """
        初始化设计变量的边界条件
        
        变量说明：
        H: 上下层间距 (mm) - 文档中范围为100-600mm
        I: 臂长I (mm) - 约束范围为323-723mm
        L: 臂长L (mm) - 约束范围为324-1423mm
        R: 旋翼半径 (mm) - 基于文档中商用旋翼尺寸范围228.6-279.4mm
        """
        # 设计变量边界（基于文档表2的约束条件）
        self.bounds = {
            'H': [100.0, 600.0],    # 上下层间距范围
            'I': [323.0, 723.0],    # 臂长I范围
            'L': [324.0, 1423.0],   # 臂长L范围
            'R': [228.6, 279.4]     # 旋翼半径范围
        }
        
    def generate_samples(self, n_samples=80):
        """
        生成Latin Hypercube采样点
        
        参数：
        ----------
        n_samples : int
            需要生成的样本数量，默认为80个
            （文档中使用了80个样本点训练代理模型）
        
        返回：
        -------
        pandas.DataFrame
            包含所有设计变量样本的DataFrame，列名为['H', 'I', 'L', 'R']
        
        算法步骤：
        1. 在[0,1]区间生成拉丁超立方采样矩阵
        2. 将标准化值映射到实际设计变量范围
        3. 转换为DataFrame便于后续处理
        """
        n_vars = len(self.bounds)  # 设计变量个数，此处为4
        
        # 步骤1: 生成拉丁超立方采样矩阵
        # lhs函数返回n_samples × n_vars的矩阵，每列在[0,1]区间均匀分布
        # 'maximin'准则确保样本点尽可能分散
        lhs_samples = lhs(n_vars, samples=n_samples, criterion='maximin')
        
        # 步骤2: 映射到实际设计变量范围
        # 初始化结果矩阵
        samples = np.zeros_like(lhs_samples)
        
        # 遍历每个设计变量，将[0,1]区间映射到实际范围[lb, ub]
        for i, (var_name, (lb, ub)) in enumerate(self.bounds.items()):
            # 线性映射公式: x_actual = lb + (ub - lb) * x_normalized
            samples[:, i] = lhs_samples[:, i] * (ub - lb) + lb
        
        # 步骤3: 转换为DataFrame，添加列名
        df = pd.DataFrame(samples, columns=['H', 'I', 'L', 'R'])
        
        return df
    
    def check_constraints(self, df):
        """
        检查样本点是否满足几何约束条件
        
        参数：
        ----------
        df : pandas.DataFrame
            包含设计变量样本的DataFrame
        
        返回：
        -------
        pandas.DataFrame
            仅包含满足所有约束条件的样本
        
        约束条件（基于文档第3.2节）：
        1. L ≥ I: 臂长L必须大于等于臂长I
        2. I > √2 * R: 避免旋翼与臂的几何干涉
        """
        # 约束1: L必须大于等于I
        # 这是双层交错布局的基本要求
        constraint1 = df['L'] >= df['I']
        
        # 约束2: I必须大于√2 * R
        # 这是为了避免旋翼与臂的几何干涉
        # √2因子来自最坏情况的对角线方向
        constraint2 = df['I'] > np.sqrt(2) * df['R']
        
        # 组合约束条件，必须同时满足
        valid_mask = constraint1 & constraint2
        
        # 返回满足约束的样本，重置索引
        return df[valid_mask].reset_index(drop=True)
    
    def save_samples(self, df, filename='doe_samples.csv'):
        """
        保存样本到CSV文件
        
        参数：
        ----------
        df : pandas.DataFrame
            要保存的样本DataFrame
        filename : str
            输出文件名
        """
        df.to_csv(filename, index=False)
        print(f"样本已保存到文件: {filename}")


def main():
    """
    主函数：演示OctocopterDOE类的使用
    """
    # 创建DOE实例
    doe = OctocopterDOE()
    
    # 步骤1: 生成80个初始样本点
    # 这个数量与文档中训练代理模型的样本数量一致
    print("生成拉丁超立方采样点...")
    samples = doe.generate_samples(n_samples=80)
    
    # 步骤2: 检查几何约束
    print("检查几何约束条件...")
    valid_samples = doe.check_constraints(samples)
    
    # 步骤3: 输出统计信息
    print("\n" + "="*50)
    print("实验设计采样结果")
    print("="*50)
    print(f"初始样本数: {len(samples)}")
    print(f"有效样本数: {len(valid_samples)}")
    print(f"约束过滤比例: {100 * (1 - len(valid_samples)/len(samples)):.1f}%")
    
    # 步骤4: 显示有效样本的基本统计信息
    print("\n有效样本统计信息:")
    print(valid_samples.describe())
    
    # 步骤5: 保存结果
    doe.save_samples(valid_samples, 'octocopter_doe_samples.csv')
    
    # 步骤6: 显示前5个有效样本
    print("\n前5个有效样本:")
    print(valid_samples.head())
    
    return valid_samples


if __name__ == "__main__":
    # 运行主函数
    valid_samples = main()
