import numpy as np

class SimplifiedAeroModel:
    """基于动量理论的简化推力模型"""
    
    def __init__(self):
        # 初始化模型参数
        self.rho = 1.225  # 空气密度 (kg/m^3)，标准海平面值
        self.rpm = 1500   # 电机转速 (RPM)
        self.CT = 0.11    # 推力系数（经验值，与旋翼形状相关）
        
    def calculate_single_rotor_thrust(self, R):
        """计算单个旋翼的推力（理想情况，不考虑干扰）"""
        omega = 2 * np.pi * self.rpm / 60  # 将RPM转换为角速度 (rad/s)
        T_single = self.CT * self.rho * (omega**2) * (R**4) * np.pi
        return T_single
    
    def calculate_interference_factor(self, H, I, L, R):
        """计算气动干扰修正系数（考虑上下层和横向间距影响）"""
        # 上下层间距影响：随着H增加，干扰减小
        h_factor = 1 - 0.3 * np.exp(-H / (2*R))
        
        # 横向间距影响：取I和L中较小者，随着间距增加，干扰减小
        lateral_spacing = min(I, L)
        l_factor = 1 - 0.15 * np.exp(-lateral_spacing / (4*R))
        
        return h_factor * l_factor  # 总干扰系数是两者的乘积
    
    def calculate_total_thrust(self, H, I, L, R):
        """计算八旋翼无人机的总推力"""
        # 计算单个旋翼的理想推力
        T_ideal = 8 * self.calculate_single_rotor_thrust(R)
        
        # 计算气动干扰系数（范围0-1，1表示无干扰）
        interference = self.calculate_interference_factor(H, I, L, R)
        
        # 总推力 = 理想总推力 × 干扰系数
        return T_ideal * interference

# 测试用例
if __name__ == "__main__":
    # 创建模型实例
    model = SimplifiedAeroModel()
    
    # 测试1：使用论文中的最优参数
    print("测试1：论文最优参数验证")
    T_opt = model.calculate_total_thrust(H=435, I=666, L=672, R=270)
    print(f"预估总推力: {T_opt:.2f} N")
    print(f"单个旋翼推力: {model.calculate_single_rotor_thrust(R=270):.2f} N")
    
    # 测试2：不同旋翼半径的影响
    print("\n测试2：旋翼半径对推力的影响")
    radii = [200, 250, 300, 350]
    for R in radii:
        T = model.calculate_total_thrust(H=400, I=600, L=600, R=R)
        print(f"R={R}mm: 总推力={T:.2f}N, 单个推力={model.calculate_single_rotor_thrust(R):.2f}N")
    
    # 测试3：不同间距的影响
    print("\n测试3：间距对干扰系数的影响")
    H_values = [300, 400, 500]
    for H in H_values:
        interference = model.calculate_interference_factor(H, I=600, L=600, R=250)
        print(f"H={H}mm: 干扰系数={interference:.3f}")
