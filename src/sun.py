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

class SimplifiedAeroModel:
    """基于动量理论的简化推力模型"""
    
    def __init__(self):
        self.rho = 1.225  # 空气密度 kg/m^3
        self.rpm = 1500   # 转速
        self.CT = 0.11    # 推力系数（经验值）
        
    def calculate_single_rotor_thrust(self, R):
        """单个旋翼推力（理想情况）"""
        omega = 2 * np.pi * self.rpm / 60  # 角速度
        T_single = self.CT * self.rho * (omega**2) * (R**4) * np.pi
        return T_single
    
    def calculate_interference_factor(self, H, I, L, R):
        """考虑气动干扰的修正系数"""
        # 上下层间距影响
        h_factor = 1 - 0.3 * np.exp(-H / (2*R))
        
        # 横向间距影响
        lateral_spacing = min(I, L)
        l_factor = 1 - 0.15 * np.exp(-lateral_spacing / (4*R))
        
        return h_factor * l_factor
    
    def calculate_total_thrust(self, H, I, L, R):
        """计算总推力"""
        T_ideal = 8 * self.calculate_single_rotor_thrust(R)
        interference = self.calculate_interference_factor(H, I, L, R)
        
        return T_ideal * interference

# 快速验证
model = SimplifiedAeroModel()
T = model.calculate_total_thrust(H=435, I=666, L=672, R=270)
print(f"预估总推力: {T:.2f} N")


from sklearn.model_selection import train_test_split
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.metrics import r2_score, mean_squared_error
import joblib

class SurrogateModel:
    def __init__(self):
        # RBF核（论文使用径向基函数）
        kernel = ConstantKernel(1.0) * RBF(length_scale=1.0)
        self.model = GaussianProcessRegressor(
            kernel=kernel,
            n_restarts_optimizer=10,
            random_state=42
        )
        
    def train(self, X, y):
        """训练代理模型"""
        # 数据标准化
        self.X_mean = X.mean(axis=0)
        self.X_std = X.std(axis=0)
        self.y_mean = y.mean()
        self.y_std = y.std()
        
        X_scaled = (X - self.X_mean) / self.X_std
        y_scaled = (y - self.y_mean) / self.y_std
        
        self.model.fit(X_scaled, y_scaled)
        
    def predict(self, X):
        """预测"""
        X_scaled = (X - self.X_mean) / self.X_std
        y_scaled = self.model.predict(X_scaled)
        return y_scaled * self.y_std + self.y_mean
    
    def evaluate(self, X_test, y_test):
        """评估模型"""
        y_pred = self.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        
        print(f"R² = {r2:.4f}")
        print(f"RMSE = {rmse:.4f}")
        
        return r2, rmse
    
    def save(self, filename):
        """保存模型"""
        joblib.dump(self, filename)

# 使用流程
# 1. 加载CFD数据
data = pd.read_csv('cfd_results.csv')
X = data[['H', 'I', 'L', 'R']].values
y_thrust = data['Thrust'].values

# 2. 训练-测试分割
X_train, X_test, y_train, y_test = train_test_split(
    X, y_thrust, test_size=0.2, random_state=42
)

# 3. 训练模型
thrust_model = SurrogateModel()
thrust_model.train(X_train, y_train)

# 4. 验证（论文：R² > 0.99）
thrust_model.evaluate(X_test, y_test)

# 5. 保存
thrust_model.save('thrust_surrogate.pkl')

from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling

class OctocopterOptimization(Problem):
    def __init__(self, thrust_model):
        self.thrust_model = thrust_model
        
        # 材料密度
        self.rho_al = 2.8e-6  # 铝合金 kg/mm³
        self.rho_cf = 2.0e-6  # 碳纤维 kg/mm³
        
        super().__init__(
            n_var=4,  # H, I, L, R
            n_obj=2,  # y (推重比), a (面积比)
            n_constr=2,  # L>=I, I>√2R
            xl=np.array([100, 323, 324, 228.6]),
            xu=np.array([600, 723, 1423, 279.4])
        )
    
    def _evaluate(self, X, out, *args, **kwargs):
        H, I, L, R = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
        
        # 1. 预测推力
        T = self.thrust_model.predict(X)
        
        # 2. 计算质量
        m_propeller = 8 * (0.00021189 * R**2 - 0.36682283 * R + 0.8801)
        
        R1, R2, R3 = 12.5, 11, 6.5  # mm
        m_structure = (
            self.rho_al * 8 * np.pi * R3**2 * H +
            4 * self.rho_cf * np.pi * (R1**2 - R2**2) * (L - I + 2*R) +
            self.rho_cf * 2 * np.sqrt(2) * (I - R)**2 * 3
        ) / 1000  # 转换为kg
        
        m_total = m_propeller + m_structure
        
        # 3. 目标函数
        y = T / (m_total * 9.8)  # 推重比
        
        Vs = 2 * np.sqrt(2) * (I - R)**2 * H
        Vf = 2 * L**2 * H
        a = Vs / Vf * H  # 面积比
        
        # 最大化 -> 最小化（取负）
        out["F"] = np.column_stack([-y, -a])
        
        # 4. 约束
        g1 = -(L - I)  # L >= I
        g2 = -(I - np.sqrt(2) * R)  # I > √2R
        out["G"] = np.column_stack([g1, g2])

# 运行优化
problem = OctocopterOptimization(thrust_model)

algorithm = NSGA2(
    pop_size=100,
    sampling=FloatRandomSampling(),
    crossover=SBX(prob=0.9, eta=10),
    mutation=PM(eta=20),
    eliminate_duplicates=True
)

res = minimize(
    problem,
    algorithm,
    ('n_gen', 100),
    seed=1,
    verbose=True
)

# 提取Pareto前沿
pareto_front = res.F
pareto_solutions = res.X

print(f"找到 {len(pareto_front)} 个Pareto最优解")

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

class ResultAnalyzer:
    def __init__(self, pareto_solutions, pareto_front):
        self.solutions = pareto_solutions
        self.front = pareto_front
        
    def plot_pareto_front(self):
        """绘制Pareto前沿"""
        plt.figure(figsize=(10, 6))
        plt.scatter(-self.front[:, 0], -self.front[:, 1], 
                   c='blue', alpha=0.6, s=50)
        plt.xlabel('Thrust-to-Weight Ratio (y)', fontsize=12)
        plt.ylabel('Area Ratio (a)', fontsize=12)
        plt.title('Pareto Front', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('pareto_front.png', dpi=300)
        
    def select_knee_point(self):
        """选择膝点（论文方法）"""
        # 标准化
        F_normalized = (self.front - self.front.min(axis=0)) / \\
                       (self.front.max(axis=0) - self.front.min(axis=0))
        
        # 计算到理想点(0,0)的距离
        distances = np.sqrt(np.sum(F_normalized**2, axis=1))
        knee_idx = np.argmin(distances)
        
        return self.solutions[knee_idx], self.front[knee_idx]
    
    def compare_with_paper(self, optimal_solution):
        """与论文结果对比"""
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
        """灵敏度分析"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        variables = ['H', 'I', 'L', 'R']
        
        for i, (ax, var) in enumerate(zip(axes.flat, variables)):
            ax.scatter(self.solutions[:, i], -self.front[:, 0], 
                      alpha=0.5, s=20)
            ax.set_xlabel(f'{var} (mm)', fontsize=11)
            ax.set_ylabel('Thrust-to-Weight Ratio', fontsize=11)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('sensitivity_analysis.png', dpi=300)

# 使用
analyzer = ResultAnalyzer(pareto_solutions, pareto_front)
analyzer.plot_pareto_front()

optimal_sol, optimal_obj = analyzer.select_knee_point()
analyzer.compare_with_paper(optimal_sol)
analyzer.sensitivity_analysis()