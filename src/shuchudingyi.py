import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

class ResultAnalyzer:
    """多目标优化结果分析器"""
    
    def __init__(self, pareto_solutions, pareto_front):
        """
        初始化分析器
        
        参数:
        ----------
        pareto_solutions : numpy.ndarray
            Pareto前沿对应的设计变量矩阵，形状为(n_points, 4)
            每行对应一个解的设计变量[H, I, L, R]
        pareto_front : numpy.ndarray
            Pareto前沿的目标函数值矩阵，形状为(n_points, 2)
            每行对应一个解的目标函数值[推力重量比(需最大化), 面积比(需最小化)]
        """
        self.solutions = pareto_solutions
        self.front = pareto_front
        
    def plot_pareto_front(self):
        """绘制Pareto前沿（2D散点图）"""
        plt.figure(figsize=(10, 6))
        # 注意：front的第一列是推力重量比，但原始优化可能是最大化问题
        # 这里取负号是因为NSGA-II通常处理最小化问题
        plt.scatter(-self.front[:, 0], -self.front[:, 1], 
                   c='blue', alpha=0.6, s=50)
        plt.xlabel('Thrust-to-Weight Ratio (y)', fontsize=12)
        plt.ylabel('Area Ratio (a)', fontsize=12)
        plt.title('Pareto Front', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('pareto_front.png', dpi=300)
        plt.show()
        
    def select_knee_point(self):
        """
        基于欧几里得距离选择膝点（Knee Point）
        
        方法:
        1. 标准化Pareto前沿的目标函数值
        2. 计算每个解到理想点(0,0)的欧几里得距离
        3. 选择距离最小的点作为膝点
        
        返回:
        -------
        tuple: (最优解的设计变量, 最优解的目标函数值)
        """
        # 步骤1: 目标函数值标准化到[0,1]范围
        F_normalized = (self.front - self.front.min(axis=0)) / \
                       (self.front.max(axis=0) - self.front.min(axis=0))
        
        # 步骤2: 计算到理想点(0,0)的距离
        # 理想点表示两个目标函数都达到最优
        distances = np.sqrt(np.sum(F_normalized**2, axis=1))
        
        # 步骤3: 选择距离最小的点
        knee_idx = np.argmin(distances)
        
        return self.solutions[knee_idx], self.front[knee_idx]
    
    def compare_with_paper(self, optimal_solution):
        """
        与论文中的最优结果进行对比
        
        参数:
        ----------
        optimal_solution : numpy.ndarray
            优化得到的最优解，包含4个设计变量[H, I, L, R]
        """
        H, I, L, R = optimal_solution
        
        print("=" * 50)
        print("优化结果对比")
        print("=" * 50)
        print(f"参数值:")
        print(f"  H = {H:.2f} mm  (论文: 435.49 mm)")
        print(f"  I = {I:.2f} mm  (论文: 665.90 mm)")
        print(f"  L = {L:.2f} mm  (论文: 671.86 mm)")
        print(f"  R = {R:.2f} mm  (论文: 269.72 mm)")
        
    def sensitivity_analysis(self):
        """
        执行灵敏度分析：可视化各设计变量对推力重量比的影响
        
        分析思路:
        1. 分别绘制四个设计变量(H, I, L, R)与推力重量比的关系
        2. 观察趋势，识别关键影响变量
        3. 4个子图展示不同变量的灵敏度
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        variables = ['H (mm)', 'I (mm)', 'L (mm)', 'R (mm)']
        
        for i, (ax, var_name) in enumerate(zip(axes.flat, variables)):
            # 提取第i个设计变量的所有值
            design_var_values = self.solutions[:, i]
            # 提取推力重量比目标函数值（取负号还原为最大化问题）
            thrust_weight_ratios = -self.front[:, 0]
            
            # 绘制散点图
            ax.scatter(design_var_values, thrust_weight_ratios, 
                      alpha=0.5, s=20)
            ax.set_xlabel(var_name, fontsize=11)
            ax.set_ylabel('Thrust-to-Weight Ratio', fontsize=11)
            ax.grid(True, alpha=0.3)
            
            # 可选的趋势线
            if len(design_var_values) > 1:
                z = np.polyfit(design_var_values, thrust_weight_ratios, 1)
                p = np.poly1d(z)
                ax.plot(np.sort(design_var_values), 
                       p(np.sort(design_var_values)), 
                       "r--", alpha=0.8, linewidth=1)
        
        plt.tight_layout()
        plt.savefig('sensitivity_analysis.png', dpi=300)
        plt.show()


# ========== 测试代码 ==========
if __name__ == "__main__":
    # 模拟生成Pareto前沿数据（用于测试）
    np.random.seed(42)
    n_points = 100
    
    # 模拟设计变量 (H, I, L, R)
    # 范围参考论文中的约束
    H_values = np.random.uniform(200, 600, n_points)  # 上下层间距: 200-600mm
    I_values = np.random.uniform(400, 800, n_points)  # 臂长I: 400-800mm
    L_values = np.random.uniform(400, 800, n_points)  # 臂长L: 400-800mm
    R_values = np.random.uniform(150, 300, n_points)  # 旋翼半径: 150-300mm
    
    pareto_solutions = np.column_stack([H_values, I_values, L_values, R_values])
    
    # 模拟目标函数值 (推力重量比, 面积比)
    # 假设推力重量比与R正相关，与H、I、L负相关
    thrust_weight_ratio = 2.5 + 0.01*R_values - 0.002*H_values - 0.001*I_values - 0.001*L_values + np.random.normal(0, 0.1, n_points)
    area_ratio = 1.0 + 0.005*H_values + 0.003*I_values + 0.003*L_values + 0.008*R_values + np.random.normal(0, 0.05, n_points)
    
    pareto_front = np.column_stack([-thrust_weight_ratio, area_ratio])
    
    # 创建分析器实例
    analyzer = ResultAnalyzer(pareto_solutions, pareto_front)
    
    # 1. 绘制Pareto前沿
    analyzer.plot_pareto_front()
    
    # 2. 选择膝点
    optimal_sol, optimal_obj = analyzer.select_knee_point()
    print(f"选择的膝点索引: {np.where(np.all(pareto_solutions == optimal_sol, axis=1))[0][0]}")
    print(f"最优解设计变量: H={optimal_sol[0]:.2f}, I={optimal_sol[1]:.2f}, L={optimal_sol[2]:.2f}, R={optimal_sol[3]:.2f}")
    print(f"目标函数值: 推力重量比={-optimal_obj[0]:.3f}, 面积比={optimal_obj[1]:.3f}")
    
    # 3. 与论文结果对比
    analyzer.compare_with_paper(optimal_sol)
    
    # 4. 灵敏度分析
    analyzer.sensitivity_analysis()
