# 普通 MPC（Non-incremental MPC）设计文档

## 1. 与增量式 MPC 的对比

| 特性 | 增量式 MPC | 普通 MPC |
|------|------------|----------|
| 状态维度 | n + m（增广后） | n（原始） |
| 优化变量 | Δu（控制增量） | u（控制量） |
| 状态增广 | 需要 | 不需要 |
| 控制平滑性 | 好（自然约束增量） | 一般（需额外约束） |
| 计算复杂度 | O((n+m)³) | O(n³)，更简单 |
| 实现难度 | 较复杂 | 较简单 |

## 2. 数学模型

### 2.1 运动学模型（自行车模型）

```
ẋ = v·cos(θ)
ẏ = v·sin(θ)
θ̇ = ω
```

### 2.2 离散状态空间

```
x(k+1) = A·x(k) + B·u(k)

其中：
        ┌                     ┐
        │ 1   0  -v·sin(θ)·dt │
A =     │ 0   1   v·cos(θ)·dt │
        │ 0   0       1       │
        └                     ┘

        ┌                    ┐
B =     │ cos(θ)·dt  0       │
        │ sin(θ)·dt  0       │
        │    0       dt      │
        └                    ┘
```

### 2.3 预测方程

从当前状态 x(0) 预测未来 Np 步：

```
x(1) = A·x(0) + B·u(0)
x(2) = A²·x(0) + A·B·u(0) + B·u(1)
x(3) = A³·x(0) + A²·B·u(0) + A·B·u(1) + B·u(2)
...
x(Np) = A^Np·x(0) + Σ A^(Np-i)·B·u(i)

堆叠形式：
X = S_x·x(0) + S_u·U

其中：
X = [x(1); x(2); ...; x(Np)]          (Np·n 维)
U = [u(0); u(1); ...; u(Nc-1)]        (Nc·m 维)
```

### 2.4 优化问题

```
min   Σ ||x(k|k+i) - x_d(k+i)||²_Q + Σ ||u(k|k+i)||²_R
     i=1..Np              i=0..Nc-1

s.t.  u_min ≤ u(k+i) ≤ u_max
      x_min ≤ x(k+i) ≤ x_max        （可选）
      x(k+1) = A·x(k) + B·u(k)      （预测约束）
```

展开为 QP 标准形式：

```
min   1/2 · Uᵀ · H · U + Uᵀ · f

H = S_uᵀ · Q̃ · S_u + R̃
f = S_uᵀ · Q̃ · S_x · x(0) - S_uᵀ · Q̃ · X_d
```

其中 Q̃ 和 R̃ 是权重矩阵的块对角扩展。

## 3. 状态误差的定义

```
e = x - x_d

e_x = x - x_d
e_y = y - y_d
e_θ = normalizeAngle(θ - θ_d)
```

在目标函数中，令 X_d = 0（参考轨迹为零），则：

```
min   1/2 · Uᵀ · H · U + Uᵀ · f

f = S_uᵀ · Q̃ · S_x · (x - x_d)
```

## 4. 代码结构

```
mpc_controller.cpp
├── computeVelocityCommands()     主循环
│   ├── 获取机器人状态
│   ├── 获取前瞻点
│   └── 调用 _mpcControl()
│
├── _mpcControl()                 MPC 核心算法
│   ├── 构建 A, B 矩阵
│   ├── 构建 S_x, S_u 预测矩阵
│   ├── 构建 QP 问题
│   └── 调用 OSQP 求解
│
└── 工具函数
    ├── getLookAheadPoint()       获取前瞻点
    ├── normalizeAngle()         角度归一化
    └── linear/angularRegularization() 限幅
```

## 5. 参数说明

| 参数 | 说明 | 典型值 |
|------|------|--------|
| Np (predict_time_domain) | 预测时域 | 10-20 |
| Nc (control_time_domain) | 控制时域 | 5-10 |
| Q | 状态误差权重 | diag(5, 5, 3) |
| R | 控制量权重 | diag(1, 0.5) |
| dt | 控制周期 | 0.1s |

## 6. 使用流程

```
1. 初始化：加载参数，构建 Q, R 矩阵
2. 主循环（每个控制周期）：
   a. 获取机器人当前状态 x(k)
   b. 从轨迹获取期望状态 x_d(k)
   c. 构建 A, B 矩阵
   d. 构建预测矩阵 S_x, S_u
   e. 构建 QP 问题
   f. OSQP 求解
   g. 取第一个控制量 u(0) 发送给机器人
3. 重复直到到达目标
```

## 7. 与增量式 MPC 的代码对比

### 普通 MPC 的 S_x 和 S_u

```cpp
// 普通 MPC：直接用 C = I（3x3）
Eigen::MatrixXd C = Eigen::Matrix3d::Identity();

// S_x: x(k) 对 Y 的影响
for (int i = 0; i < Np; i++) {
    S_x.block(i*n, 0, n, n) = C * A_pow(i+1);  // x(0) 的系数
}

// S_u: u(j) 对 Y 的影响
for (int i = 0; i < Np; i++) {
    for (int j = 0; j < Nc; j++) {
        if (j <= i) {
            S_u.block(i*n, j*m, n, m) = C * A_pow(i-j) * B;
        }
    }
}
```

### 增量式 MPC 的 S_x 和 S_u

```cpp
// 增量式 MPC：状态增广 x_aug = [e; du]，矩阵结构更复杂
// A_aug = | A_o  B_o |
//         |  0    I  |
// B_aug = | B_o |
//         |  I  |

// 需要从增广状态中提取原始状态
C = | I_3x3  0_3x2 |  // 提取前3维（误差）
```

## 8. 优缺点分析

### 优点
- 实现简单，易于理解和调试
- 计算量小，实时性好
- 调参直观（Q 调跟踪精度，R 调控制能量）

### 缺点
- 控制量可能有突变（无增量约束）
- 跟踪快速变化的轨迹时效果可能不如增量式

### 改进建议
- 在目标函数中加入控制增量项：`Δuᵀ·R·Δu`
- 或在约束中限制相邻时刻控制量的变化
