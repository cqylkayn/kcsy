# FedBalancer × PID 课程实验

本项目依据课程汇报材料 [`FedBalancer_创新点汇报.pptx`](./FedBalancer_创新点汇报.pptx) 完成一个轻量级联邦学习实验，用来观察两个机制的作用：

1. **FedBalancer 的训练侧控制**：优先训练高损失样本，并用简化 DDL-E 选择截止时间，减少慢设备等待。
2. **PID 的聚合侧控制**：在服务器验证集上估计参与客户端的 `U / R / S` 信息画像，把独有信息和协同信息更高的客户端赋予更高聚合权重。

实验定位是课程演示和小规模验证，不是 FedBalancer 论文的完整复现。

## 实验设置

- **数据**：5 类、8 维合成高斯分类数据；服务器验证集 1600 条，测试集 1200 条。
- **客户端**：10 个非 IID 客户端。
  - `C0–C4`：重复覆盖类别 0/1，样本量更大，模拟“冗余信息被样本量加权放大”。
  - `C5–C8`：分别偏向类别 2/3/4，样本量较小，模拟“独有信息”。
  - `C9`：混合分布客户端。
- **设备异构**：客户端速度在 `0.65–1.60 samples/s` 之间，模拟边缘设备算力差异。
- **本地模型**：NumPy 实现的多分类逻辑回归。
- **训练配置**：60 轮，每轮随机参与 6 个客户端，本地训练 2 个 epoch，学习率 0.4。
- **重复实验**：5 个随机种子（1–5）。
- **目标精度**：82%。未达到目标时，按完整 60 轮的总时间计入“capped time-to-target”。

对比方法：

| 方法 | 本地训练 | 聚合权重 |
| --- | --- | --- |
| `FedAvg` | 使用全部本地样本 | 按样本量加权 |
| `FedPID` | 使用全部本地样本 | 按 U/R/S 画像加权 |
| `FedBalancer (simplified)` | 高损失样本优先 + 简化 DDL-E 截止控制（保留约 70% 样本） | 按样本量加权 |
| `FedBalancer + FedPID` | 同上 | 按 U/R/S 画像加权 |

## PID 实现

对每个类别 `c`：

1. 将验证集真实标签转成 one-vs-rest 二值目标。
2. 客户端 `k` 对类别 `c` 的预测概率分箱，作为源 1。
3. 其余参与客户端的分箱预测组成有序元组，作为源 2。
4. 用带 Dirichlet 平滑的 Williams–Beer `I_min` 估计：客户端独有信息 `U`、冗余信息 `R` 和协同信息 `S`。
5. 按验证集类别先验汇总为客户端画像，并跨轮做 EMA 累积。

聚合评分使用：

```text
score_k = 1.0 * U_k + 0.10 * R_k + 0.50 * S_k
```

评分加入小权重下限后在当前参与客户端内归一化。`R` 只保留较低权重，`U` 权重最高，`S` 保留互补贡献。

## 实验结果

5 个随机种子的均值：

| 方法 | 最终精度 | 轮次-AUC | 达到 82% 的比例 | Capped time-to-target | 总模拟时间 | 处理样本数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FedAvg | 0.802 ± 0.008 | 0.772 | 0/5 | 23,648 s | 23,648 s | 65,800 |
| FedPID | **0.826 ± 0.006** | **0.821** | **5/5** | 2,769 s | 23,648 s | 65,800 |
| FedBalancer (simplified) | **0.829 ± 0.007** | 0.805 | **5/5** | **2,482 s** | **9,259 s** | **29,778** |
| FedBalancer + FedPID | 0.825 ± 0.009 | 0.807 | 4/5 | 2,628 s | **9,259 s** | **29,778** |

### 观察

- **PID 加权改善非 IID 聚合**：相比 FedAvg，FedPID 的最终精度提高约 2.4 个百分点，轮次-AUC 从 0.772 提高到 0.821，并在全部 5 个种子中达到 82%。
- **PID 权重确实发生迁移**：冗余客户端 `C0–C4` 的总权重占比从按样本量的 64.8% 降到 46.6%；专家客户端 `C5–C8` 从 24.2% 升到 44.3%。
- **FedBalancer 明显减少模拟时间**：简化截止时间控制把总模拟时间降低约 61%，处理样本数降低约 55%，同时保持较高最终精度。
- **叠加并不自动占优**：本实验里 `FedBalancer + FedPID` 的最终精度和达标率没有稳定超过单独 FedPID/FedBalancer。这说明较激进的样本裁剪会改变验证集预测分布，PID 权重与样本选择之间存在交互，后续需要更细的阈值和权重标定。

## 结果图

![Accuracy by round](results/accuracy_vs_round.png)

![Accuracy versus simulated time](results/accuracy_vs_time.png)

![PID profiles](results/pid_profiles.png)

![PID aggregation weights](results/pid_weights.png)

## 运行方式

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_experiments.py
```

实验输出位于 [`results/`](./results/)：

- `summary.csv`：按方法汇总的均值与标准差。
- `raw_runs.csv`：每个随机种子的原始指标。
- `pid_analysis.json`：代表性运行的 U/R/S 画像和客户端权重。
- `config.json`：完整实验配置。
- `accuracy_vs_round.png`、`accuracy_vs_time.png`、`pid_profiles.png`、`pid_weights.png`：结果图。

## 项目结构

```text
fedpid/
  data.py         # 合成非 IID 联邦数据与设备速度
  model.py        # NumPy 多分类逻辑回归
  pid.py          # 两源 PID、U/R/S 画像与权重
  federated.py    # FedAvg / FedPID / FedBalancer 模拟
tests/
  test_pid.py     # 冗余、独有、协同信息的基础测试
  test_simulation.py
run_experiments.py
results/
```

## 局限说明

- 数据、模型和训练轮数都经过精简，结论只用于说明机制，不代表论文级性能。
- DDL-E 和 FedBalancer 样本选择采用课程级简化实现。
- PID 估计使用服务器验证集上的经验分布和 Dirichlet 平滑；验证集大小、分箱数与平滑强度都会影响画像稳定性。
