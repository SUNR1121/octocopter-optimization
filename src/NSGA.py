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