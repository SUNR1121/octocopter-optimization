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