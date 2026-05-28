# 八轴飞行器多目标优化

基于代理模型和 NSGA-II 进化算法的八轴飞行器（Octocopter）气动设计与多目标优化。

## 项目结构

```
├── demo.py                 # DESDEO 多目标优化演示（DTLZ2 + 河流污染问题）
├── homework.py             # 龙格函数插值实验
├── requirements.txt        # Python 依赖
├── src/                    # 核心优化代码
│   ├── doecaiyang.py       # DOE 实验设计（完整版，含中文注释）
│   ├── doe.py              # DOE 实验设计（精简版）
│   ├── tuili.py            # 简化气动模型（完整版，含中文注释）
│   ├── aero_model.py       # 简化气动模型（精简版）
│   ├── dailimoxing.py      # 高斯过程代理模型（完整版，含中文注释）
│   ├── surrogate.py        # 高斯过程代理模型（精简版）
│   ├── MSGATWO.py          # NSGA-II 多目标优化（完整版，含中文注释与可视化）
│   ├── NSGA.py             # NSGA-II 多目标优化（精简版）
│   └── shuchudingyi.py     # 优化结果分析与可视化
└── data/                   # 数据文件
    ├── doe_samples.csv
    └── octocopter_doe_samples.csv
```

## 流水线

```
DOE 实验设计 → 气动建模 → 代理模型训练 → NSGA-II 多目标优化 → Pareto 前沿可视化
```

### 设计变量
- **H**: 螺旋桨间距 (100–600 mm)
- **I**: 轴距 (323–723 mm)
- **L**: 臂长 (324–1423 mm)
- **R**: 螺旋桨半径 (228.6–279.4 mm)

### 优化目标
- 推力重量比最大化
- 面积比最小化

## 安装

```bash
pip install -r requirements.txt
```

## 使用

运行完整版优化流程：

```bash
python src/MSGATWO.py
```

运行 DESDEO 多目标优化演示：

```bash
python demo.py
```
