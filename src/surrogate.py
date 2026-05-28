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