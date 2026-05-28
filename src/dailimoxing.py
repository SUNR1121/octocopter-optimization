import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.metrics import r2_score, mean_squared_error
import joblib
import matplotlib.pyplot as plt

class SurrogateModel:
    """
    基于高斯过程回归(GPR)的代理模型
    用于替代计算昂贵的CFD模拟，快速预测推力和面积比
    
    主要功能：
    1. 使用RBF核函数训练高斯过程回归模型
    2. 对设计变量(H, I, L, R)到目标函数(推力/面积比)的映射进行建模
    3. 提供模型训练、预测、评估和持久化功能
    """
    
    def __init__(self, kernel_type='RBF', random_state=42):
        """
        初始化代理模型
        
        参数：
        ----------
        kernel_type : str
            核函数类型，当前支持'RBF'（径向基函数）
        random_state : int
            随机种子，确保结果可重复
        """
        self.random_state = random_state
        
        # 构建核函数（基于文档中使用RBF的设定）
        if kernel_type == 'RBF':
            # RBF核：k(x, x') = constant * exp(-0.5 * ||x - x'||² / length_scale²)
            # 常数核 * RBF核
            kernel = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(
                length_scale=1.0, 
                length_scale_bounds=(1e-2, 1e2)
            )
        else:
            raise ValueError(f"不支持的核函数类型: {kernel_type}")
        
        # 初始化高斯过程回归模型
        self.model = GaussianProcessRegressor(
            kernel=kernel,
            n_restarts_optimizer=10,           # 优化器重启次数
            alpha=1e-10,                        # 噪声方差（假设数据基本无噪声）
            normalize_y=False,                  # 自行标准化
            random_state=self.random_state
        )
        
        # 标准化参数初始化
        self.X_mean = None
        self.X_std = None
        self.y_mean = None
        self.y_std = None
        
    def train(self, X, y):
        """
        训练代理模型
        
        参数：
        ----------
        X : numpy.ndarray, 形状为(n_samples, 4)
            输入特征矩阵，包含4个设计变量[H, I, L, R]
        y : numpy.ndarray, 形状为(n_samples,)
            目标值（推力或面积比）
        
        步骤：
        1. 数据标准化（零均值，单位方差）
        2. 训练高斯过程回归模型
        3. 存储标准化参数用于后续预测
        """
        # 步骤1: 计算标准化参数
        self.X_mean = np.mean(X, axis=0)
        self.X_std = np.std(X, axis=0)
        self.y_mean = np.mean(y)
        self.y_std = np.std(y)
        
        # 避免除零错误
        self.X_std[self.X_std == 0] = 1.0
        if self.y_std == 0:
            self.y_std = 1.0
        
        # 步骤2: 数据标准化
        X_scaled = (X - self.X_mean) / self.X_std
        y_scaled = (y - self.y_mean) / self.y_std
        
        # 步骤3: 训练高斯过程回归模型
        print(f"训练代理模型，样本数: {X.shape[0]}, 特征数: {X.shape[1]}")
        self.model.fit(X_scaled, y_scaled)
        
        # 打印训练后的核函数参数
        print(f"优化后的核函数: {self.model.kernel_}")
        print(f"对数边际似然: {self.model.log_marginal_likelihood():.4f}")
        
    def predict(self, X, return_std=False):
        """
        使用训练好的代理模型进行预测
        
        参数：
        ----------
        X : numpy.ndarray, 形状为(n_samples, 4)或单个样本
            输入特征矩阵
        return_std : bool
            是否返回预测的标准差（不确定性估计）
        
        返回：
        -------
        y_pred : numpy.ndarray
            预测的目标值
        y_std : numpy.ndarray, 可选
            预测的标准差（仅当return_std=True时返回）
        """
        # 输入验证
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        # 标准化输入
        X_scaled = (X - self.X_mean) / self.X_std
        
        # 预测
        if return_std:
            y_scaled, y_scaled_std = self.model.predict(X_scaled, return_std=True)
            # 反标准化
            y_pred = y_scaled * self.y_std + self.y_mean
            y_std = y_scaled_std * self.y_std
            return y_pred, y_std
        else:
            y_scaled = self.model.predict(X_scaled, return_std=False)
            # 反标准化
            y_pred = y_scaled * self.y_std + self.y_mean
            return y_pred
    
    def evaluate(self, X_test, y_test, verbose=True):
        """
        评估代理模型的性能
        
        参数：
        ----------
        X_test : numpy.ndarray
            测试集特征
        y_test : numpy.ndarray
            测试集真实值
        verbose : bool
            是否打印评估结果
        
        返回：
        -------
        dict
            包含R²分数和RMSE的字典
        """
        # 预测
        y_pred = self.predict(X_test)
        
        # 计算评估指标
        r2 = r2_score(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        
        # 相对误差统计
        relative_errors = np.abs((y_test - y_pred) / y_test) * 100
        mean_rel_error = np.mean(relative_errors)
        max_rel_error = np.max(relative_errors)
        
        if verbose:
            print("=" * 50)
            print("代理模型性能评估")
            print("=" * 50)
            print(f"决定系数 R² = {r2:.6f}")
            print(f"均方根误差 RMSE = {rmse:.6f}")
            print(f"平均相对误差 = {mean_rel_error:.2f}%")
            print(f"最大相对误差 = {max_rel_error:.2f}%")
            print("-" * 50)
            
            # 与论文要求对比
            if r2 > 0.99:
                print("✅ R² > 0.99，满足论文精度要求")
            else:
                print("⚠️  R² < 0.99，未达到论文精度要求")
        
        return {
            'r2': r2,
            'rmse': rmse,
            'mean_relative_error': mean_rel_error,
            'max_relative_error': max_rel_error
        }
    
    def plot_prediction_vs_actual(self, X_test, y_test, title="预测值 vs 真实值"):
        """
        绘制预测值与真实值的对比图
        
        参数：
        ----------
        X_test : numpy.ndarray
            测试集特征
        y_test : numpy.ndarray
            测试集真实值
        title : str
            图表标题
        """
        y_pred = self.predict(X_test)
        
        plt.figure(figsize=(10, 8))
        
        # 散点图
        plt.scatter(y_test, y_pred, alpha=0.6, s=50, label='测试样本')
        
        # 对角线（理想预测线）
        min_val = min(y_test.min(), y_pred.min())
        max_val = max(y_test.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 
                'r--', linewidth=2, label='理想预测线')
        
        plt.xlabel('真实值 (CFD模拟)', fontsize=12)
        plt.ylabel('预测值 (代理模型)', fontsize=12)
        plt.title(title, fontsize=14)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 添加R²值标注
        r2 = r2_score(y_test, y_pred)
        plt.text(0.05, 0.95, f'R² = {r2:.4f}', 
                transform=plt.gca().transAxes,
                fontsize=12, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig(f'{title}_scatter.png', dpi=300)
        plt.show()
    
    def save(self, filename):
        """
        保存训练好的代理模型
        
        参数：
        ----------
        filename : str
            模型保存路径
        """
        joblib.dump(self, filename)
        print(f"模型已保存到: {filename}")
    
    @classmethod
    def load(cls, filename):
        """
        加载已保存的代理模型
        
        参数：
        ----------
        filename : str
            模型文件路径
        
        返回：
        -------
        SurrogateModel
            加载的模型实例
        """
        model = joblib.load(filename)
        print(f"模型已从 {filename} 加载")
        return model


def load_cfd_data(data_path='cfd_results.csv'):
    """
    加载CFD模拟结果数据
    
    参数：
    ----------
    data_path : str
        CFD数据文件路径
    
    返回：
    -------
    tuple
        (X, y_thrust, y_area_ratio)
    """
    data = pd.read_csv(data_path)
    
    # 提取设计变量
    X = data[['H', 'I', 'L', 'R']].values
    
    # 提取目标函数（假设CSV中有对应列）
    if 'Thrust' in data.columns and 'AreaRatio' in data.columns:
        y_thrust = data['Thrust'].values
        y_area_ratio = data['AreaRatio'].values
    else:
        # 示例数据生成（实际应从CSV读取）
        print("警告: CSV中未找到'Thrust'和'AreaRatio'列，生成示例数据")
        y_thrust = 50 + 0.1*X[:,0] + 0.05*X[:,1] - 0.02*X[:,2] + 0.3*X[:,3] + np.random.normal(0, 5, len(X))
        y_area_ratio = 2.0 + 0.005*X[:,0] + 0.003*X[:,1] + 0.003*X[:,2] + 0.008*X[:,3] + np.random.normal(0, 0.2, len(X))
    
    return X, y_thrust, y_area_ratio


def main():
    """
    主函数：演示代理模型的完整使用流程
    """
    print("=" * 60)
    print("交错旋翼无人机代理模型训练与评估")
    print("=" * 60)
    
    # 步骤1: 加载CFD数据
    print("\n[1] 加载CFD模拟数据...")
    X, y_thrust, y_area_ratio = load_cfd_data('cfd_results.csv')
    print(f"数据形状: X={X.shape}, y_thrust={y_thrust.shape}, y_area_ratio={y_area_ratio.shape}")
    
    # 步骤2: 训练-测试分割
    print("\n[2] 分割训练集和测试集...")
    X_train, X_test, y_thrust_train, y_thrust_test = train_test_split(
        X, y_thrust, test_size=0.2, random_state=42
    )
    
    # 步骤3: 训练推力代理模型
    print("\n[3] 训练推力代理模型...")
    thrust_model = SurrogateModel(random_state=42)
    thrust_model.train(X_train, y_thrust_train)
    
    # 步骤4: 评估推力模型
    print("\n[4] 评估推力代理模型...")
    thrust_metrics = thrust_model.evaluate(X_test, y_thrust_test)
    
    # 步骤5: 可视化推力预测结果
    print("\n[5] 可视化推力预测结果...")
    thrust_model.plot_prediction_vs_actual(X_test, y_thrust_test, title="推力预测")
    
    # 步骤6: 训练面积比代理模型
    print("\n[6] 训练面积比代理模型...")
    _, _, y_area_ratio_train, y_area_ratio_test = train_test_split(
        X, y_area_ratio, test_size=0.2, random_state=42
    )
    
    area_model = SurrogateModel(random_state=42)
    area_model.train(X_train, y_area_ratio_train)
    
    # 步骤7: 评估面积比模型
    print("\n[7] 评估面积比代理模型...")
    area_metrics = area_model.evaluate(X_test, y_area_ratio_test)
    
    # 步骤8: 保存模型
    print("\n[8] 保存训练好的代理模型...")
    thrust_model.save('thrust_surrogate_model.pkl')
    area_model.save('area_ratio_surrogate_model.pkl')
    
    print("\n" + "=" * 60)
    print("代理模型训练完成!")
    print("=" * 60)
    
    return thrust_model, area_model


if __name__ == "__main__":
    # 运行主函数
    thrust_model, area_model = main()
