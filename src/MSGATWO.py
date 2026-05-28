import numpy as np
import matplotlib.pyplot as plt
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.visualization.scatter import Scatter
import warnings
warnings.filterwarnings('ignore')

class OctocopterOptimization(Problem):
    """
    八旋翼无人机多目标优化问题定义
    
    目标函数：
    1. 最大化推重比 (y = T/(m*g))
    2. 最小化面积比 (a = Vs*H/Vf)
    
    设计变量（4个）：
    H: 上下层间距 (mm)
    I: 臂长I (mm)
    L: 臂长L (mm)
    R: 旋翼半径 (mm)
    
    约束条件：
    1. L >= I （几何合理性）
    2. I > √2 * R （避免旋翼与臂的干涉）
    """
    
    def __init__(self, thrust_model, area_model=None):
        """
        初始化优化问题
        
        参数：
        ----------
        thrust_model : SurrogateModel
            推力代理模型，用于快速预测推力
        area_model : SurrogateModel, optional
            面积比代理模型，如果为None则使用解析式计算
        """
        self.thrust_model = thrust_model
        self.area_model = area_model
        
        # 材料密度 (kg/mm³)
        # 铝合金密度: 2.8 g/cm³ = 2.8e-6 kg/mm³
        # 碳纤维密度: 2.0 g/cm³ = 2.0e-6 kg/mm³
        self.rho_al = 2.8e-6  # 铝合金密度
        self.rho_cf = 2.0e-6  # 碳纤维密度
        self.g = 9.8  # 重力加速度 (m/s²)
        
        # 设计变量边界（基于文档表2）
        xl = np.array([100.0, 323.0, 324.0, 228.6])  # 下界
        xu = np.array([600.0, 723.0, 1423.0, 279.4])  # 上界
        
        # 初始化pymoo问题
        super().__init__(
            n_var=4,      # 设计变量数量: H, I, L, R
            n_obj=2,      # 目标函数数量: 推重比, 面积比
            n_constr=2,   # 约束条件数量: 2个不等式约束
            xl=xl,        # 变量下界
            xu=xu,        # 变量上界
            elementwise_evaluation=False
        )
    
    def _evaluate(self, X, out, *args, **kwargs):
        """
        评估目标函数和约束条件（核心方法）
        
        参数：
        ----------
        X : numpy.ndarray, 形状为(n_samples, 4)
            设计变量矩阵
        out : dict
            输出字典，需要填充"F"（目标函数）和"G"（约束条件）
        """
        n_samples = X.shape[0]
        
        # 提取设计变量
        H = X[:, 0]  # 上下层间距 (mm)
        I = X[:, 1]  # 臂长I (mm)
        L = X[:, 2]  # 臂长L (mm)
        R = X[:, 3]  # 旋翼半径 (mm)
        
        # 1. 预测推力 (使用代理模型)
        # 推力单位: N
        T = self.thrust_model.predict(X)
        
        # 2. 计算质量
        # 2.1 旋翼质量 (基于拟合公式)
        # 公式: m_propeller = 8 * (0.00021189*R² - 0.36682283*R + 0.8801)
        m_propeller = 8 * (0.00021189 * R**2 - 0.36682283 * R + 0.8801)
        
        # 2.2 结构质量
        # 参数定义 (单位: mm)
        R1 = 12.5  # 外径
        R2 = 11.0  # 内径
        R3 = 6.5   # 铝合金管半径
        
        # 结构质量计算 (转换为kg)
        # 第一部分: 8个铝合金管 (上下层连接)
        mass_al = self.rho_al * 8 * np.pi * R3**2 * H
        
        # 第二部分: 4个碳纤维管 (臂)
        mass_cf_arms = 4 * self.rho_cf * np.pi * (R1**2 - R2**2) * (L - I + 2*R)
        
        # 第三部分: 2个碳纤维板 (连接板)
        # 假设连接板为正方形，边长(I-R)，厚度3mm
        mass_cf_plates = self.rho_cf * 2 * np.sqrt(2) * (I - R)**2 * 3
        
        m_structure = (mass_al + mass_cf_arms + mass_cf_plates) / 1000  # 转换为kg
        
        # 2.3 总质量
        m_total = m_propeller + m_structure
        
        # 3. 计算目标函数
        # 3.1 推重比: y = T / (m_total * g)
        y = T / (m_total * self.g)
        
        # 3.2 面积比
        if self.area_model is not None:
            # 使用代理模型预测面积比
            a = self.area_model.predict(X)
        else:
            # 使用解析式计算面积比
            # 安全体积: Vs = 2 * √2 * (I - R)² * H
            Vs = 2 * np.sqrt(2) * (I - R)**2 * H
            
            # 占用体积: Vf = 2 * L² * H
            Vf = 2 * L**2 * H
            
            # 面积比: a = (Vs / Vf) * H
            a = (Vs / Vf) * H
        
        # 4. 设置目标函数
        # pymoo默认最小化问题，所以最大化目标需要取负
        out["F"] = np.column_stack([-y, a])
        
        # 5. 设置约束条件
        # 约束1: L >= I  ->  L - I >= 0
        # 转换为g1 = -(L - I) <= 0
        g1 = -(L - I)
        
        # 约束2: I > √2 * R  ->  I - √2 * R > 0
        # 转换为g2 = -(I - np.sqrt(2) * R) <= 0
        g2 = -(I - np.sqrt(2) * R)
        
        out["G"] = np.column_stack([g1, g2])
    
    def calculate_objectives_detailed(self, X):
        """
        详细计算目标函数值（用于分析和调试）
        
        参数：
        ----------
        X : numpy.ndarray, 形状为(1, 4) 或 (4,)
            单个设计点
        
        返回：
        -------
        dict
            包含详细计算结果
        """
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        H, I, L, R = X[0, 0], X[0, 1], X[0, 2], X[0, 3]
        
        # 推力预测
        T = self.thrust_model.predict(X)[0]
        
        # 质量计算
        m_propeller = 8 * (0.00021189 * R**2 - 0.36682283 * R + 0.8801)
        
        R1, R2, R3 = 12.5, 11.0, 6.5
        mass_al = self.rho_al * 8 * np.pi * R3**2 * H
        mass_cf_arms = 4 * self.rho_cf * np.pi * (R1**2 - R2**2) * (L - I + 2*R)
        mass_cf_plates = self.rho_cf * 2 * np.sqrt(2) * (I - R)**2 * 3
        m_structure = (mass_al + mass_cf_arms + mass_cf_plates) / 1000
        m_total = m_propeller + m_structure
        
        # 目标函数
        y = T / (m_total * self.g)
        
        Vs = 2 * np.sqrt(2) * (I - R)**2 * H
        Vf = 2 * L**2 * H
        a = (Vs / Vf) * H
        
        return {
            'H': H, 'I': I, 'L': L, 'R': R,
            'thrust': T,
            'mass_propeller': m_propeller,
            'mass_structure': m_structure,
            'mass_total': m_total,
            'thrust_to_weight_ratio': y,
            'volume_safe': Vs,
            'volume_footprint': Vf,
            'area_ratio': a
        }


def run_optimization(thrust_model, area_model=None, n_gen=100, pop_size=100, seed=1):
    """
    运行NSGA-II多目标优化
    
    参数：
    ----------
    thrust_model : SurrogateModel
        推力代理模型
    area_model : SurrogateModel, optional
        面积比代理模型
    n_gen : int
        进化代数
    pop_size : int
        种群大小
    seed : int
        随机种子
    
    返回：
    -------
    dict
        优化结果，包含Pareto前沿、最优解等
    """
    print("=" * 60)
    print("开始八旋翼无人机多目标优化")
    print("=" * 60)
    
    # 1. 创建优化问题实例
    print(f"[1] 创建优化问题...")
    problem = OctocopterOptimization(thrust_model, area_model)
    
    # 2. 配置NSGA-II算法
    print(f"[2] 配置NSGA-II算法...")
    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=FloatRandomSampling(),  # 随机采样
        crossover=SBX(
            prob=0.9,   # 交叉概率
            eta=10      # 分布指数
        ),
        mutation=PM(
            eta=20      # 变异参数
        ),
        eliminate_duplicates=True
    )
    
    # 3. 运行优化
    print(f"[3] 运行优化 (种群大小={pop_size}, 代数={n_gen})...")
    res = minimize(
        problem,
        algorithm,
        ('n_gen', n_gen),
        seed=seed,
        verbose=True,  # 显示进度
        save_history=True
    )
    
    # 4. 提取结果
    pareto_front = res.F
    pareto_solutions = res.X
    
    # 转换目标函数值（从最小化到原始值）
    # 第一个目标（推重比）取负得到原始值
    original_front = pareto_front.copy()
    original_front[:, 0] = -original_front[:, 0]
    
    print(f"\n[4] 优化完成！")
    print(f"找到 {len(pareto_front)} 个Pareto最优解")
    
    # 5. 计算理想点和最差点
    ideal_point = np.min(original_front, axis=0)
    nadir_point = np.max(original_front, axis=0)
    
    print(f"理想点: 推重比={ideal_point[0]:.4f}, 面积比={ideal_point[1]:.4f}")
    print(f"最差点: 推重比={nadir_point[0]:.4f}, 面积比={nadir_point[1]:.4f}")
    
    return {
        'problem': problem,
        'algorithm': algorithm,
        'result': res,
        'pareto_front': pareto_front,
        'pareto_solutions': pareto_solutions,
        'original_front': original_front,
        'ideal_point': ideal_point,
        'nadir_point': nadir_point
    }


def visualize_results(opt_results):
    """
    可视化优化结果
    
    参数：
    ----------
    opt_results : dict
        优化结果字典
    """
    original_front = opt_results['original_front']
    pareto_solutions = opt_results['pareto_solutions']
    
    # 1. Pareto前沿图
    plt.figure(figsize=(12, 5))
    
    # 子图1: 目标空间
    plt.subplot(1, 2, 1)
    plt.scatter(original_front[:, 0], original_front[:, 1], 
                c='blue', alpha=0.6, s=30, label='Pareto前沿')
    
    # 标记理想点和最差点
    ideal = opt_results['ideal_point']
    nadir = opt_results['nadir_point']
    plt.scatter(ideal[0], ideal[1], c='red', s=100, marker='*', label='理想点')
    plt.scatter(nadir[0], nadir[1], c='green', s=100, marker='s', label='最差点')
    
    plt.xlabel('推重比 (y)', fontsize=12)
    plt.ylabel('面积比 (a)', fontsize=12)
    plt.title('Pareto前沿 (目标空间)', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图2: 设计变量分布
    plt.subplot(1, 2, 2)
    variables = ['H', 'I', 'L', 'R']
    colors = ['red', 'green', 'blue', 'orange']
    
    for i, (var, color) in enumerate(zip(variables, colors)):
        plt.scatter(range(len(pareto_solutions)), pareto_solutions[:, i], 
                   c=color, alpha=0.5, s=20, label=var)
    
    plt.xlabel('解索引', fontsize=12)
    plt.ylabel('设计变量值 (mm)', fontsize=12)
    plt.title('Pareto解的设计变量分布', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('optimization_results.png', dpi=300)
    plt.show()
    
    # 2. 使用pymoo内置可视化
    plot = Scatter(title="Pareto前沿", labels=["推重比", "面积比"])
    plot.add(opt_results['pareto_front'], color="red")
    plot.show()


def main():
    """
    主函数：演示完整的优化流程
    """
    # 注意：这里需要实际的代理模型
    # 为了演示，我们创建虚拟代理模型
    print("警告: 使用虚拟代理模型进行演示")
    print("实际使用时请加载训练好的代理模型")
    
    class VirtualThrustModel:
        """虚拟推力模型，用于演示"""
        def predict(self, X):
            # 简单模型: 推力与R正相关，与其他变量负相关
            H, I, L, R = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
            return 50 + 0.1*H - 0.05*I - 0.02*L + 0.3*R
    
    class VirtualAreaModel:
        """虚拟面积比模型，用于演示"""
        def predict(self, X):
            H, I, L, R = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
            return 2.0 + 0.005*H + 0.003*I + 0.003*L + 0.008*R
    
    # 创建虚拟模型
    thrust_model = VirtualThrustModel()
    area_model = VirtualAreaModel()
    
    # 运行优化
    opt_results = run_optimization(
        thrust_model=thrust_model,
        area_model=area_model,
        n_gen=50,      # 减少代数以快速演示
        pop_size=50,   # 减少种群大小
        seed=42
    )
    
    # 可视化结果
    visualize_results(opt_results)
    
    # 显示最优解详情
    print("\n" + "=" * 60)
    print("最优解分析")
    print("=" * 60)
    
    # 选择第一个Pareto解进行分析
    sample_solution = opt_results['pareto_solutions'][0]
    details = opt_results['problem'].calculate_objectives_detailed(sample_solution)
    
    for key, value in details.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
    
    return opt_results


if __name__ == "__main__":
    # 运行主函数
    results = main()
