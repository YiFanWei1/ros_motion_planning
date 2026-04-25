# MPC 控制算法详解

> 本文档以 `mpc_controller.cpp` 中的 `_mpcControl` 函数为核心，逐行剖析增量式 MPC（Model Predictive Control）的推导过程与代码实现。

---

## 一、整体框架

`_mpcControl` 的本质是：**将一个连续时间非线性系统的轨迹跟踪问题，转化为一个离散时间的二次规划（QP）问题，然后用 OSQP 求解器在线求解**。

整个函数分为 13 个核心步骤：

```
输入: 当前状态 s, 期望状态 s_d, 参考控制 u_r, 上一时刻控制增量 du_p
  │
  ├─ 第1步:  构建增广状态向量 x = [e_x, e_y, e_theta, du_v, du_w]
  ├─ 第2步:  构建连续时间状态矩阵 A_o（自行车模型线性化）
  ├─ 第3步:  构建连续时间控制矩阵 B_o
  ├─ 第4步:  构建增广状态矩阵 A（5×5）
  ├─ 第5步:  构建增广控制矩阵 B（5×2）
  ├─ 第6步:  构建输出矩阵 C（提取原始状态误差）
  ├─ 第7步:  构建预测矩阵 S_x（状态→预测输出）
  ├─ 第8步:  构建预测矩阵 S_u（控制增量→预测输出）
  ├─ 第9步:  构建 QP 目标函数: min 1/2·du^T·P·du + q^T·du
  ├─ 第10步: 构建 QP 约束条件
  ├─ 第11步: 转换为 OSQP 稀疏矩阵格式
  ├─ 第12步: OSQP 求解 + 还原控制量
  └─ 第13步: 释放内存

输出: 最优控制向量 u = [v, w]
```

---

## 二、核心概念：自行车模型

机器人运动学采用**自行车模型**：

```
ẋ = v·cos(θ)
ẏ = v·sin(θ)
θ̇ = w
```

其中：
- `(x, y, θ)` 是机器人状态（位置 + 朝向）
- `v` 是线速度（纵向）
- `w` 是角速度（转向）

这是一个**非线性系统**，需要线性化后才能用线性 MPC 求解。

---

## 三、逐步骤详解

### 第1步：构建增广状态向量

```cpp
Eigen::VectorXd x = Eigen::VectorXd(X_DIM + U_DIM);  // 5维
x.topLeftCorner(X_DIM, 1) = s - s_d;   // [e_x, e_y, e_theta]
x[2] = normalizeAngle(x[2]);            // 角度误差归一化 本质是将任意角度映射到 `(-π, π]` 区间内，取最近的等价角。
x.bottomLeftCorner(U_DIM, 1) = du_p;   // [du_v, du_w]
```

**为什么需要增广状态？**

增广状态 = `[状态误差; 控制增量]` = `[e_x, e_y, e_theta, du_v, du_w]`

| 组成部分 | 维度 | 含义 |
|---------|-----|------|
| `e_x, e_y, e_theta` | 3 | 当前状态与期望状态的误差 |
| `du_v, du_w` | 2 | 上一时刻的控制增量 |

将控制增量纳入状态后，状态方程变为：

```
[ e ]   [A_o  B_o] [ e  ]   [B_o]       [ e ]
[   ] = [      ]  [   ] + [   ] · du = [   ]·du
[du]    [ 0    I ] [du ]   [ I  ]       [du]
```

注意右下角的单位阵 I，使得 `du(k+1) = du(k)`，即**控制增量本身不变化**。这自然地在预测方程中约束了控制量的变化率，实现"增量式"控制。

---

### 第2步：构建连续时间状态矩阵 A_o

```cpp
Eigen::Matrix3d A_o = Eigen::Matrix3d::Identity();
A_o(0, 2) = -u_r[0] * sin(s_d[2]) * control_dt_;
A_o(1, 2) = u_r[0] * cos(s_d[2]) * control_dt_;
```

**目的**：在期望点处对自行车模型进行**一阶泰勒展开线性化**。

自行车模型的雅可比矩阵（对状态求偏导）：

```
∂ẋ/∂x = 0,   ∂ẋ/∂y = 0,   ∂ẋ/∂θ = -v·sin(θ)
∂ẏ/∂x = 0,   ∂ẏ/∂y = 0,   ∂ẏ/∂θ =  v·cos(θ)
∂θ̇/∂x = 0,   ∂θ̇/∂y = 0,   ∂θ̇/∂θ = 0
```

离散化后得到：

```
A_o = I + A_cont · dt
```

```
         [ 1    0   -v·sin(θ_d)·dt ]
A_o  =   [ 0    1    v·cos(θ_d)·dt ]
         [ 0    0            1      ]
```

其中只有 `(0,2)` 和 `(1,2)` 位置有非零值。线性化点在期望状态 `s_d` 处。

---

### 第3步：构建连续时间控制矩阵 B_o

```cpp
Eigen::MatrixXd B_o = Eigen::MatrixXd::Zero(X_DIM, U_DIM);
B_o(0, 0) = cos(s_d[2]) * control_dt_;
B_o(1, 0) = sin(s_d[2]) * control_dt_;
B_o(2, 1) = control_dt_;
```

**目的**：描述控制量 `[v, w]` 如何影响状态变化。

自行车模型的雅可比矩阵（对控制量求偏导）：

```
∂ẋ/∂v = cos(θ),   ∂ẋ/∂w = 0
∂ẏ/∂v = sin(θ),   ∂ẏ/∂w = 0
∂θ̇/∂v = 0,        ∂θ̇/∂w = 1
```

离散化后（乘以 dt）：

```
         [ cos(θ_d)·dt    0       ]
B_o  =   [ sin(θ_d)·dt    0       ]
         [     0          dt      ]
```

---

### 第4步：构建增广状态矩阵 A

```cpp
Eigen::MatrixXd A = Eigen::MatrixXd::Zero(X_DIM + U_DIM, X_DIM + U_DIM);
A.topLeftCorner(X_DIM, X_DIM) = A_o;
A.topRightCorner(X_DIM, U_DIM) = B_o;
A.bottomLeftCorner(U_DIM, X_DIM) = Eigen::MatrixXd::Zero(U_DIM, X_DIM);
A.bottomRightCorner(U_DIM, U_DIM) = Eigen::Matrix2d::Identity();
```

**分块矩阵结构**：

```
A = | A_o   B_o |   (5×5)
    |  0     I  |
```

- **左上 A_o**：原有状态误差的转移矩阵
- **右上 B_o**：控制增量对状态误差的影响
- **左下 0**：状态误差对控制增量无反馈
- **右下 I**：控制增量保持不变（du(k+1) = du(k)）

---

### 第5步：构建增广控制矩阵 B

```cpp
Eigen::MatrixXd B = Eigen::MatrixXd::Zero(X_DIM + U_DIM, U_DIM);
B.topLeftCorner(X_DIM, U_DIM) = B_o;
B.bottomLeftCorner(U_DIM, U_DIM) = Eigen::Matrix2d::Identity();
```

```
B = | B_o |   (5×2)
    |  I  |
```

- **上行 B_o**：控制增量作用于状态误差
- **下行 I**：控制增量 = 优化变量本身（du 的增量即为 du）

---

### 第6步：构建输出矩阵 C

```cpp
Eigen::MatrixXd C = Eigen::MatrixXd::Zero(X_DIM, X_DIM + U_DIM);
C.topLeftCorner(X_DIM, X_DIM) = Eigen::Matrix3d::Identity();
C.topRightCorner(X_DIM, U_DIM) = Eigen::MatrixXd::Zero(X_DIM, U_DIM);
```

```
C = | I   0 |   (3×5)
```

**目的**：从 5 维增广状态中**提取前 3 维原始状态误差**，忽略后 2 维控制增量。

```
y = C · x  →  y = [e_x, e_y, e_theta]^T
```

---

### 第7步：构建预测矩阵 S_x

```cpp
Eigen::MatrixPower<Eigen::MatrixXd> A_pow(A);
Eigen::MatrixXd S_x = Eigen::MatrixXd::Zero(
    X_DIM * mpc_config_.predict_time_domain(), X_DIM + U_DIM);

for (int i = 0; i < mpc_config_.predict_time_domain(); i++) {
    S_x.middleRows(X_DIM * i, X_DIM) = C * A_pow(i + 1);
}
```

**目的**：描述从当前增广状态 `x(0)` 出发，预测未来 p 个时刻的**原始状态误差**。

设预测时域 `p = predict_time_domain`（例如 p=10，即预测未来10步）。

```
Y = S_x · x(0)
  = [ y(1); y(2); ...; y(p) ]     ← 堆叠的预测输出 (3p × 1)
```

推导过程：

```
x(1) = A·x(0) + B·du(0)
y(0) = C·x(0)          ← 但优化时不使用 y(0)
y(1) = C·x(1) = C·A·x(0)
y(2) = C·x(2) = C·A·x(1) + C·B·du(1) = C·A²·x(0) + C·A·B·du(1)
...
y(i) = C·A^(i+1)·x(0) + C·Σ(A^(i-j)·B·du(j), j=0..i)
```

由于当前时刻的控制增量 `du(0)` 是**待优化的变量**，它对 `x(0)` 的响应由 `S_u` 描述。`S_x` 仅描述**零输入响应**（即仅有初始状态误差驱动的响应）。

---

### 第8步：构建预测矩阵 S_u

```cpp
Eigen::MatrixXd S_u = Eigen::MatrixXd::Zero(
    X_DIM * mpc_config_.predict_time_domain(),
    U_DIM * mpc_config_.control_time_domain());

for (int i = 0; i < mpc_config_.predict_time_domain(); i++) {
    for (int j = 0; j < mpc_config_.control_time_domain(); j++) {
        if (j <= i) {
            S_u.block(X_DIM * i, U_DIM * j, X_DIM, U_DIM) = C * A_pow(i - j) * B;
        }
    }
}
```

**目的**：描述控制增量序列 `du = [du(0); du(1); ...; du(m-1)]` 对预测输出的影响。

设控制时域 `m = control_time_domain`（例如 m=5，即只有前5步的控制增量可优化，之后保持不变）。

```
Y = S_u · du
```

对于预测步 i（第 i+1 个时刻），只有 j ≤ i 的控制增量 `du(j)` 才对它有影响（因果性）：

```
y(i) = C·A^(i-j)·B·du(j)   (当 j ≤ i)
y(i) = 0                     (当 j > i)
```

**矩阵结构示意**（以 p=4, m=3 为例）：

```
S_u = | C·B          0        0    |   ← y(0) 只受 du(0) 影响
      | C·A·B       C·B        0   |   ← y(1) 受 du(0), du(1) 影响
      | C·A²·B   C·A·B      C·B   |   ← y(2) 受 du(0,1,2) 影响
      | C·A³·B   C·A²·B   C·A·B   |   ← y(3) 受 du(0,1,2) 影响（m=3后截断）
```

---

### 第9步：构建 QP 目标函数

```cpp
Eigen::VectorXd Yr = Eigen::VectorXd::Zero(X_DIM * mpc_config_.predict_time_domain());

Eigen::MatrixXd Q = Eigen::kroneckerProduct(
    Eigen::MatrixXd::Identity(mpc_config_.predict_time_domain(), mpc_config_.predict_time_domain()), Q_);

Eigen::MatrixXd R = Eigen::kroneckerProduct(
    Eigen::MatrixXd::Identity(mpc_config_.control_time_domain(), mpc_config_.control_time_domain()), R_);

Eigen::MatrixXd P = S_u.transpose() * Q * S_u + R;
Eigen::VectorXd q = S_u.transpose() * Q * (S_x * x - Yr);
```

**目标函数**：

```
min J = ||Y - Yr||²_Q + ||du||²_R
```

展开后得到标准 QP 形式：

```
min J = 1/2 · du^T · (S_u^T · Q · S_u + R) · du + (S_u^T · Q · S_x · x)^T · du + const
```

| 符号 | 含义 | 维度 |
|-----|------|------|
| `Q` | 状态误差权重（块对角） | 3p × 3p |
| `R` | 控制增量权重（块对角） | 2m × 2m |
| `P` | QP Hessian 矩阵 | 2m × 2m |
| `q` | QP 线性项 | 2m × 1 |
| `Yr` | 参考轨迹（设为零，因为误差已含在 x 中） | 3p × 1 |

**权重矩阵 Q 和 R**（在 `initialize` 中定义）：

```
Q = diag(q_x, q_y, q_theta)   ← 惩罚各方向的位置误差
R = diag(r_v, r_w)            ← 惩罚控制增量的大小（平滑性）
```

- `Q` 越大 → 越强调快速消除位置误差
- `R` 越大 → 越强调控制平滑（控制量变化小）

---

### 第10步：构建 QP 约束条件

```cpp
Eigen::Vector2d u_min(config_.min_linear_velocity(), -config_.max_angular_velocity());
Eigen::Vector2d u_max(config_.max_linear_velocity(), config_.max_angular_velocity());
Eigen::Vector2d u_k_1(du_p[0], du_p[1]);

Eigen::Vector2d du_min(mpc_config_.delta_linear_velocity_min(),
                       mpc_config_.delta_angular_velocity_min());
Eigen::Vector2d du_max(mpc_config_.delta_linear_velocity_max(),
                       mpc_config_.delta_angular_velocity_max());

// 控制量约束：U_min - U_k_1 - U_r <= du <= U_max - U_k_1 - U_r
lower.topRows(U_DIM * mpc_config_.control_time_domain()) = U_min - U_k_1 - U_r;
upper.topRows(U_DIM * mpc_config_.control_time_domain()) = U_max - U_k_1 - U_r;

// 控制增量约束
lower.bottomRows(U_DIM * mpc_config_.control_time_domain()) = dU_min;
upper.bottomRows(U_DIM * mpc_config_.control_time_domain()) = dU_max;
```

**两类约束**：

#### 10.1 控制量约束

```
u_min ≤ u_k ≤ u_max
```

其中 `u_k = u_r + du_p + du`，所以约束变为：

```
du_min ≤ du ≤ du_max
```

其中：
- `du_min = u_min - u_r - du_p`
- `du_max = u_max - u_r - du_p`

这确保了优化出的控制量不会超过物理极限。

#### 10.2 控制增量约束

```
Δu_min ≤ Δu ≤ Δu_max
```

直接对 `du` 本身限幅，限制加速度/角加速度，防止速度突变。

**最终约束向量**（4m × 1）：

```
lower = [ u_min - u_r - du_p;  Δu_min ]   ← 4m × 1
upper = [ u_max - u_r - du_p;  Δu_max ]   ← 4m × 1
```

---

### 第11步：转换为 OSQP 稀疏矩阵格式

```cpp
// P 的上三角部分（OSQP 默认只存储上三角）
for (int col = 0; col < 2m; ++col) {
    P_indptr.push_back(ind_P);
    for (int row = 0; row <= col; ++row) {
        P_data.push_back(P(row, col));
        P_indices.push_back(row);
        ind_P++;
    }
}

// A_con（单位阵，4m × 2m）
// 每行对应一个约束，只有对应的 du 变量系数为 1
```

**为什么要用稀疏格式？**

OSQP 使用 CSC（压缩列稀疏）格式存储矩阵，只存储非零元素及其位置。对于 `P` 只存上三角，对于 `A_con` 只有 4m 个非零元素（单位阵），节省内存和计算量。

---

### 第12步：OSQP 求解

```cpp
osqp_setup(&work, data, settings);
osqp_solve(work);

if ((status < 0) || (status != 1 && status != 2)) {
    return Eigen::Vector2d::Zero();
}

Eigen::Vector2d u(work->solution->x[0] + du_p[0] + u_r[0],
                  normalizeAngle(work->solution->x[1] + du_p[1] + u_r[1]));
```

**求解状态码**：
- `status = 1`：OPTIMAL（最优解）
- `status = 2`：SUBOPTIMAL（次优解，仍可用）
- `status < 0`：求解失败

**还原最终控制量**：

```
du* = osqp_solve()    ← 优化求解出的控制增量
u   = u_r + du_p + du* ← 最终控制量
```

注意角度的 `normalizeAngle` 处理，因为角度是循环的（-π 到 π）。

---

### 第13步：释放内存

```cpp
osqp_cleanup(work);
c_free(data->A);
c_free(data->P);
c_free(data);
c_free(settings);
```

避免内存泄漏。注意到 `data->q` 使用的是 Eigen 内部数据指针，不需要手动释放。

---

## 四、参数配置一览

| 参数 | 含义 | 典型值 |
|------|------|--------|
| `lookahead_time` | 前瞻时间（秒） | 1.0 |
| `min_lookahead_dist` | 最小前瞻距离（米） | 2.0 |
| `max_lookahead_dist` | 最大前瞻距离（米） | 3.0 |
| `predict_time_domain` | 预测时域（步数）p | - |
| `control_time_domain` | 控制时域（步数）m | - |
| `Q_matrix_x` | x 方向误差权重 | - |
| `Q_matrix_y` | y 方向误差权重 | - |
| `Q_matrix_theta` | 角度误差权重 | - |
| `R_matrix_v` | 线速度增量权重 | - |
| `R_matrix_w` | 角速度增量权重 | - |
| `delta_linear_velocity_min/max` | 线速度增量限幅 | - |
| `delta_angular_velocity_min/max` | 角速度增量限幅 | - |

---

## 五、数据流总览

```
                        ┌─────────────────────────────┐
                        │    机器人运动学模型           │
                        │  ẋ = v·cos(θ)               │
                        │  ẏ = v·sin(θ)               │
                        │  θ̇ = w                      │
                        └──────────┬──────────────────┘
                                   │
                    ┌──────────────▼──────────────────┐
                    │   在前瞻点 (s_d) 处一阶泰勒展开    │
                    │         线性化                    │
                    └──────────────┬──────────────────┘
                                   │
                    ┌──────────────▼──────────────────┐
                    │   离散化 → 构建 A_o, B_o 矩阵      │
                    └──────────────┬──────────────────┘
                                   │
                    ┌──────────────▼──────────────────┐
                    │   增广状态 x = [e; du_p]         │
                    │   构建 A, B, C 矩阵              │
                    └──────────────┬──────────────────┘
                                   │
                    ┌──────────────▼──────────────────┐
                    │   构建预测矩阵 S_x, S_u           │
                    │   Y = S_x·x(0) + S_u·du         │
                    └──────────────┬──────────────────┘
                                   │
                    ┌──────────────▼──────────────────┐
                    │   构建 QP 问题                    │
                    │   min 1/2·du^T·P·du + q^T·du     │
                    │   s.t. 约束条件                   │
                    └──────────────┬──────────────────┘
                                   │
                    ┌──────────────▼──────────────────┐
                    │        OSQP 求解器               │
                    │   du* = argmin J                │
                    └──────────────┬──────────────────┘
                                   │
                    ┌──────────────▼──────────────────┐
                    │   还原控制量                      │
                    │   u = u_r + du_p + du*          │
                    │   发送给机器人底盘                │
                    └────────────────────────────────┘
```

---

## 六、增量式 MPC vs 普通 MPC

| 特性 | 普通 MPC | 增量式 MPC（本实现） |
|------|---------|-------------------|
| 优化变量 | 控制量 `u` | 控制增量 `Δu` |
| 状态维度 | n | n + m（增广） |
| 控制平滑性 | 需额外惩罚 `Δu` | 自然嵌入状态方程 |
| 约束处理 | 直接对 `u` 限幅 | 对 `Δu` 和 `u` 双重约束 |
| 抗干扰能力 | 一般 | 更好（增量反馈） |

增量式 MPC 的核心优势：**不需要对系统模型精确建模**，因为它只优化变化量，而变化量通常比绝对量更容易预测和约束。

---

## 七、角度误差归一化：为何必须调用 normalizeAngle

在第1步中有这一行：

```cpp
x[2] = normalizeAngle(x[2]);  // 角度误差归一化到 [-π, π]
```

### 问题：角度是周期量

角度是**周期量**，`π` 和 `-π` 实际上是同一个方向。如果直接做减法，会出现错误的巨大误差。

**具体场景**：假设机器人当前朝向 `θ = 3.1 rad`（接近 π），期望朝向 `θ_d = -3.1 rad`（接近 -π）。

```
e_theta = θ - θ_d = 3.1 - (-3.1) = 6.2 rad   ← 错误！
```

6.2 rad ≈ 355°，MPC 会认为误差极大，导致机器人疯狂原地转圈。但实际上两个角度几乎已经对齐了。

### 正确结果

```
e_theta 实际 ≈ -0.04 rad   ← 只需要微调
```

### normalizeAngle 的实现原理

```cpp
double normalizeAngle(double angle) {
    while (angle > M_PI) angle -= 2 * M_PI;   // 超上限则减一圈
    while (angle < -M_PI) angle += 2 * M_PI;  // 超下限则加一圈
    return angle;
}
```

本质是将任意角度映射到 `(-π, π]` 区间内，取最近的等价角。

### 哪些地方需要归一化

| 位置 | 场景 | 是否需要 |
|------|------|---------|
| `x[2] = s - s_d` | 计算角度误差 | ✅ 必须 |
| `u[1] = normalizeAngle(...)` | 还原角速度输出 | ✅ 必须 |
| `computeVelocityCommands` 中 `du_p_` 计算 | 角速度误差 | ✅ 必须 |
| 目标函数 `q = S_u^T·Q·(S_x·x - Yr)` | 通过 `S_x·x` 传递 | ✅ 已包含在 `x` 中 |
| 参考轨迹 `Yr` | 设为零 | ❌ 不涉及 |

### 延伸：全向移动机器人中的角度归一化

在全向移动模型中，`θ` 仍然是一个角度状态（机器人朝向），因此 `normalizeAngle` 的必要性**完全不变**。无论是自行车模型还是全向模型，机器人朝向始终是周期量，角度误差必须归一化。唯一可能增加的是：如果你的状态中还包含其他周期量（如机械臂关节角度、四旋翼的航向角等），也需要对它们调用归一化。
