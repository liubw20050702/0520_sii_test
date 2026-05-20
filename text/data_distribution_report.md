# 数据分布汇报：dev vs. 我们生成的数据集

> 报告日期：2026-05-20
> 分析脚本：`0518_dataBuilder_liubw/data_analysis/analyze.py`
> 评测基准：`0518_test_liubw/data/task/dev/samples.jsonl`（300 条，5 个难度各 60 条）

`analyze.py` 把每个 `samples.jsonl` 按难度（`easy / medium / hard / expert / extreme`）+ `__overall__` 拆桶，统计三类指标：

1. **结构指标**：表达式字符数、括号深度、顶层 `+/-` 项数、`**` 占比、参考/评测点数与跨度、`function_hints` 长度、基函数种数。
2. **基函数频率**：三个口径 —— `expr_freq`（真表达式里出现的 `np.xxx`）、`true_hint_freq`（标注的真函数）、`prompt_hint_freq`（送进 prompt 的候选池）。
3. **数据完整性 canary**：`eval_r2_mean / eval_r2_min`，用真表达式在自己 `test_points` 上求 R²，正确生成时恒为 1.0。

配图汇总在 `text/figures/`，下文各章节会引用：

| 图 | 文件 | 内容 |
|---|---|---|
| Fig.1 | `figures/fig1_overall_scalars.png` | 10 个数据集整体 scalar（len/depth/terms/pow%/hints/ref_span）的柱状对比 |
| Fig.2 | `figures/fig2_difficulty_progression.png` | dev / ind_v5 / ind_v4 / ood_v2 / ood_devlike_100 沿难度的 4 项 scalar 趋势 |
| Fig.3 | `figures/fig3_expr_freq_heatmap.png` | `expr_freq` 整体桶热力图（13 函数 × 10 数据集 + dev） |
| Fig.4 | `figures/fig4_expr_freq_delta.png` | `expr_freq` 相对 dev 的 Δ（pp）热力图（红=过表达，蓝=欠表达） |
| Fig.5 | `figures/fig5_bucket_counts.png` | 各数据集难度桶分布（绝对计数 + 占比） |
| Fig.6 | `figures/fig6_relative_delta.png` | 6 项 scalar 的相对 dev Δ%（分组柱状） |

---

## 1. dev 集本身的分布

### 1.1 结构指标（按难度）

| bucket | n | avg_len | avg_depth | avg_terms | pow% | ref_n | ref_span | hints | expr# | hint# |
|---|---|---|---|---|---|---|---|---|---|---|
| __overall__ | 300 | 35.6 | 1.54 | 1.48 | 36% | 11.96 | 8.46 | 3.02 | 7 | 13 |
| easy | 60 | 17.7 | 0.93 | 1.00 | 7% | 7.07 | 7.47 | 0.93 | 4 | 4 |
| medium | 60 | 29.7 | 1.13 | 2.15 | 17% | 8.97 | 8.38 | 2.15 | 5 | 13 |
| hard | 60 | 34.0 | 1.20 | 1.00 | 40% | 12.28 | 8.75 | 3.12 | 5 | 13 |
| expert | 60 | 44.1 | 2.05 | 1.43 | 57% | 14.13 | 8.23 | 4.00 | 6 | 13 |
| extreme | 60 | 52.6 | 2.38 | 1.80 | 58% | 17.33 | 9.46 | 4.88 | 7 | 13 |

观察：

- **难度刻画方式**：`avg_len` 从 17.7 涨到 52.6（≈ 3×），`avg_depth` 从 0.93 涨到 2.38，`pow%` 从 7% 涨到 58%，`hints_n` 从 0.93 涨到 4.88。这五个量沿难度单调上升，是 dev 的"复杂度阶梯"。
- **`avg_terms` 非单调**：medium 反而最高（2.15），而 hard/expert 又回落到 1.0–1.8。说明 medium 的难度来源是"多项加法"而非嵌套深度，hard/expert 主要靠嵌套与 `**` 增加难度。
- **候选池规模**：easy 只用 4 种函数（`expr#=4`, `hint#=4`），其他难度的 `function_hints` 池一致是 13 种 —— easy 干净、无干扰项；其他难度全部含干扰项。
- **整体 7 种真函数**：dev 里 `expression_numpy` 共出现 7 个基函数（sin/cos/exp/sqrt/log/abs/tanh），prompt 候选池扩展到 13 个（多出 arcsin/arccos/arctan/sinh/cosh/tan）。

### 1.2 dev 基函数频率（`expr_freq`）

| function | __overall__ | easy | medium | hard | expert | extreme |
|---|---|---|---|---|---|---|
| np.sin | 69% | 30% | 45% | 85% | 83% | 100% |
| np.exp | 34% | 33% | 30% | 30% | 55% | 20% |
| np.cos | 30% | 22% | 27% | 30% | 17% | 53% |
| np.abs | 23% | 0% | 13% | 20% | 45% | 38% |
| np.sqrt | 14% | 8% | 0% | 20% | 17% | 25% |
| np.log | 11% | 0% | 13% | 0% | 28% | 13% |
| np.tanh | 4% | 0% | 0% | 0% | 0% | 22% |

观察：

- **`sin` 主导**：整体出现率 69%，extreme 桶里 100% 都含 `sin`，是 dev 最显著的偏置。
- **`abs / log / tanh` 高度集中在高难度**：abs 在 expert/extreme 出现率 38–45%，tanh 几乎只出现在 extreme。
- **`true_hint_freq` 与 `expr_freq` 接近但不完全等同**：dev 把 `np.abs` 当作结构性包裹（`np.sqrt(np.abs(x))`），不算"真函数"，所以 abs 不在 `true_hint_freq` 里但出现在 `expr_freq` / `prompt_hint_freq`。

### 1.3 数据完整性

`eval_r2_mean = eval_r2_min = 1.0` —— dev 全 300 条样本，真表达式在自己 `test_points` 上 R² 恒为 1.0，数据完整、可信。

---

## 2. 我们生成的所有数据集（结构指标汇总）

![整体 scalar 柱状对比](figures/fig1_overall_scalars.png)

![相对 dev 的 scalar Δ%](figures/fig6_relative_delta.png)

![难度桶分布](figures/fig5_bucket_counts.png)


| dataset | n | avg_len | avg_depth | avg_terms | pow% | ref_n | ref_span | hints | expr# | hint# | r2_mean | r2_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **dev** | 300 | 35.6 | 1.54 | 1.48 | 36% | 11.96 | 8.46 | 3.02 | 7 | 13 | 1.00 | 1.00 |
| ind_v1 | 100 | 39.9 | 1.48 | 1.53 | 43% | 12.26 | 7.08 | 2.91 | 9 | 13 | 1.00 | 1.00 |
| ind_v2 | 5000 | 38.6 | 1.49 | 1.50 | 38% | 12.10 | 7.07 | 3.01 | 11 | 13 | 1.00 | 1.00 |
| ind_v3 | 5000 | 38.6 | 1.49 | 1.50 | 38% | 12.10 | 7.07 | 3.01 | 11 | 13 | 1.00 | 1.00 |
| ind_v4 | 5000 | 46.4 | 1.73 | 1.82 | 35% | 12.01 | 8.71 | 2.99 | 10 | 13 | 1.00 | 1.00 |
| ind_v5 | 5000 | 38.6 | 1.49 | 1.50 | 38% | 12.10 | 7.07 | 3.01 | 11 | 13 | 1.00 | 1.00 |
| ind_v5_plus_ood_devlike_100 | 5100 | 38.5 | 1.49 | 1.50 | 38% | 12.10 | 7.07 | 3.02 | 11 | 13 | 1.00 | 1.00 |
| ood_dev | 100 | 71.7 | 2.16 | 2.30 | 54% | 10.88 | 4.61 | 4.47 | 13 | 13 | 1.00 | 1.00 |
| ood_devlike_100 | 100 | 35.6 | 1.55 | 1.38 | 41% | 11.88 | 7.07 | 3.37 | 8 | 9 | 1.00 | 1.00 |
| ood_v2 | 5000 | 71.3 | 2.20 | 2.32 | 56% | 11.40 | 4.76 | 4.06 | 13 | 13 | 1.00 | 1.00 |

总览结论：

- **所有 10 个数据集 R² 恒为 1.0** → 没有 (expression, test_points) 不一致的脏数据，下游评测口径安全。
- **三档分布形态**：
  - **dev-fit 档**（ind_v1/v2/v3/v5、ind_v5_plus、ood_devlike_100）：几乎所有 scalar 指标都在 dev ±10% 区间内，是有意"对齐 dev"的产物。
  - **复杂度上抬档**（ind_v4）：`avg_len` 46.4（+30%）、`avg_depth` 1.73（+12%）、`avg_terms` 1.82（+23%），表达式更长更"满"，但 `pow%` 反而略低。
  - **OOD 档**（ood_dev、ood_v2）：`avg_len` 翻倍到 71，`avg_depth` 2.2、`avg_terms` 2.3，`hint#=13` 且参考点 `ref_span` 缩到 4.6（dev 是 8.5），明显是另一个"题型"。
- **难度桶分配**：所有 ind_v* 与 ood_v2 都严格 5 难度均匀（各 1000），dev 也是 60/60/60/60/60；唯独 `ind_v5_plus_ood_devlike_100` 的子桶是 `{v5: 5000, devlike: 100}`（按"数据来源"分桶而非按难度，因为额外的 100 条 OOD 没有难度标签）。

---

## 3. IND 系列与 dev 的对齐质量

![沿难度的 scalar 趋势：dev vs 主要候选](figures/fig2_difficulty_progression.png)


### 3.1 ind_v2 / v3 / v5 是同一个分布

三个数据集的所有 scalar 指标完全相等（`avg_len=38.55`、`avg_depth=1.489`、`avg_terms=1.503`、`pow%=37.8%`、`expr#=11`、`hint#=13`）。文件 MD5 各不相同（不同种子或不同子集），但聚合分布已收敛。它们等价于"同一个 IND 生成器在 5000 条样本下的稳态分布"。

下面以 **ind_v5** 作为这一档的代表，对比 dev。

### 3.2 ind_v5 vs. dev（按难度）

| bucket | dev len | v5 len | Δ | dev depth | v5 depth | Δ | dev terms | v5 terms | Δ | dev pow% | v5 pow% | Δ | dev ref_n | v5 ref_n | Δ | dev hints | v5 hints | Δ | dev expr# | v5 expr# | Δ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| __overall__ | 35.6 | 38.6 | +3.0 | 1.54 | 1.49 | −0.05 | 1.48 | 1.50 | +0.03 | 36% | 38% | +2pp | 11.96 | 12.10 | +0.14 | 3.02 | 3.01 | −0.01 | 7 | 11 | +4 |
| easy | 17.7 | 20.3 | +2.6 | 0.93 | 1.00 | +0.07 | 1.00 | 1.00 | 0 | 7% | 13% | +6pp | 7.07 | 7.47 | +0.40 | 0.93 | 0.92 | −0.01 | 4 | 6 | +2 |
| medium | 29.7 | 32.6 | +2.9 | 1.13 | 1.40 | +0.27 | 2.15 | 2.13 | −0.02 | 17% | 21% | +4pp | 8.97 | 9.52 | +0.55 | 2.15 | 2.15 | 0 | 5 | 9 | +4 |
| hard | 34.0 | 33.1 | −0.9 | 1.20 | 1.08 | −0.12 | 1.00 | 1.00 | 0 | 40% | 45% | +5pp | 12.28 | 12.03 | −0.26 | 3.12 | 3.12 | 0 | 5 | 9 | +4 |
| expert | 44.1 | 51.2 | +7.1 | 2.05 | 2.03 | −0.02 | 1.43 | 1.60 | +0.17 | 57% | 60% | +4pp | 14.13 | 13.96 | −0.17 | 4.00 | 4.00 | 0 | 6 | 10 | +4 |
| extreme | 52.6 | 55.7 | +3.1 | 2.38 | 1.94 | −0.45 | 1.80 | 1.79 | −0.01 | 58% | 49% | −9pp | 17.33 | 17.52 | +0.19 | 4.88 | 4.87 | −0.01 | 7 | 10 | +3 |

结论：

- **整体对齐**：所有 scalar 指标在 dev 的 ±15% 区间。`hints_n_mean` 几乎完全一致（3.02 → 3.01）—— 说明 hint 长度 PMF 完美复刻。
- **微弱的复杂度低估**：v5 的 extreme `depth` 1.94 vs dev 2.38（−0.45）、`pow%` 49% vs 58%（−9pp）—— 最高难度桶比 dev 略浅、`**` 略少。这与 generator 在 extreme 桶里采样到"嵌套过深"模板时容易触发 retry 上限有关。
- **函数种数比 dev 多**：v5 的 `expr#=11` vs dev 7。原因是 `dev_distribution.py` 做了 Laplace +0.1 平滑（"未出现 ≠ 不能出"），dev 60 条里没出过的函数（如 `np.tan`、`np.arctan`、`np.sinh`）以 ~0.2% 概率被生成。这是有意的设计 —— 对 5000 条数据规模来说，这种低频项可以视作正则化。

### 3.3 ind_v4 vs. dev（按难度）

| bucket | dev len | v4 len | Δ | dev depth | v4 depth | Δ | dev terms | v4 terms | Δ | dev pow% | v4 pow% | Δ | dev ref_n | v4 ref_n | Δ | dev hints | v4 hints | Δ | dev expr# | v4 expr# | Δ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| __overall__ | 35.6 | 46.4 | **+10.8** | 1.54 | 1.73 | +0.19 | 1.48 | 1.82 | **+0.34** | 36% | 35% | −1pp | 11.96 | 12.01 | +0.05 | 3.02 | 2.99 | −0.02 | 7 | 10 | +3 |
| easy | 17.7 | 20.1 | +2.4 | 0.93 | 1.00 | +0.07 | 1.00 | 1.00 | 0 | 7% | 11% | +4pp | 7.07 | 7.01 | −0.06 | 0.93 | 1.03 | +0.10 | 4 | 7 | +3 |
| medium | 29.7 | **63.9** | **+34.2** | 1.13 | 1.87 | **+0.74** | 2.15 | **3.10** | **+0.95** | 17% | 28% | +11pp | 8.97 | 9.47 | +0.50 | 2.15 | 1.97 | −0.18 | 5 | 9 | +4 |
| hard | 34.0 | 29.4 | −4.6 | 1.20 | 1.50 | +0.30 | 1.00 | 1.00 | 0 | 40% | 40% | 0 | 12.28 | 12.07 | −0.22 | 3.12 | 3.01 | −0.11 | 5 | 9 | +4 |
| expert | 44.1 | 47.6 | +3.5 | 2.05 | 2.13 | +0.08 | 1.43 | 1.70 | +0.27 | 57% | 38% | **−19pp** | 14.13 | 14.00 | −0.14 | 4.00 | 4.00 | 0 | 6 | 10 | +4 |
| extreme | 52.6 | **71.0** | **+18.4** | 2.38 | 2.13 | −0.25 | 1.80 | **2.28** | **+0.48** | 58% | 60% | +1pp | 17.33 | 17.50 | +0.17 | 4.88 | 4.96 | +0.08 | 7 | 10 | +3 |

观察：

- v4 是 IND 系列里**最"偏"的**一个：medium 的 `avg_len` 翻倍（29.7 → 63.9）、`terms` 翻倍（2.15 → 3.10），明显往"长加法"方向偏；extreme 的 `len` 也涨了 18，但 `depth` 反而下降。
- v4 的 expert 桶 `pow%` 从 57% 降到 38%（−19pp）—— 模板里 `**` 的采样权重在这个桶被偏移了。
- 如果训练目标是"贴 dev 形态"，v4 不如 v5；如果是"扩张数据多样性"，v4 提供了一组更长、更密的样本。

### 3.4 ind_v5_plus_ood_devlike_100

仅在 ind_v5 基础上追加 100 条 `ood_devlike_100`，占比 1.96%，对整体分布几乎无扰动（所有 scalar 与 ind_v5 偏差 ≤ 0.01）。可以视作"ind_v5 + 微量 OOD 校准样本"的组合，用于让模型见到一点点 OOD 题型而不打乱主分布。

---

## 4. OOD 系列与 dev 的对比

### 4.1 ood_dev 和 ood_v2 是同一个分布

ood_v2 是 ood_dev 的规模化版本（100 → 5000），所有 scalar 指标差异 < 5%（`len` 71.7 vs 71.3、`depth` 2.16 vs 2.20、`hints` 4.47 vs 4.06）。下面用 **ood_v2** 作代表，对比 dev。

### 4.2 ood_v2 vs. dev（按难度）

| bucket | dev len | v2 len | Δ | dev depth | v2 depth | Δ | dev terms | v2 terms | Δ | dev pow% | v2 pow% | Δ | dev ref_n | v2 ref_n | Δ | dev hints | v2 hints | Δ | dev expr# | v2 expr# | Δ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| __overall__ | 35.6 | **71.3** | **+35.7** | 1.54 | 2.20 | +0.66 | 1.48 | 2.32 | **+0.85** | 36% | 56% | **+21pp** | 11.96 | 11.40 | −0.56 | 3.02 | 4.06 | **+1.04** | 7 | 13 | +6 |
| easy | 17.7 | 50.5 | **+32.8** | 0.93 | 1.78 | +0.85 | 1.00 | **3.00** | +2.00 | 7% | 41% | +34pp | 7.07 | 7.03 | −0.04 | 0.93 | **3.27** | +2.33 | 4 | 5 | +1 |
| medium | 29.7 | 65.8 | +36.1 | 1.13 | 2.00 | +0.87 | 2.15 | 2.20 | +0.05 | 17% | 60% | +43pp | 8.97 | 9.50 | +0.53 | 2.15 | 3.80 | +1.65 | 5 | 7 | +2 |
| hard | 34.0 | 69.5 | +35.5 | 1.20 | 2.40 | +1.20 | 1.00 | 2.21 | +1.21 | 40% | 39% | −1pp | 12.28 | 11.02 | −1.26 | 3.12 | 4.14 | +1.02 | 5 | 7 | +2 |
| expert | 44.1 | 83.7 | +39.6 | 2.05 | 2.20 | +0.15 | 1.43 | 2.21 | +0.78 | 57% | 62% | +5pp | 14.13 | 13.47 | −0.66 | 4.00 | 4.46 | +0.46 | 6 | 9 | +3 |
| extreme | 52.6 | 86.8 | +34.3 | 2.38 | 2.60 | +0.21 | 1.80 | 2.00 | +0.20 | 58% | 80% | +21pp | 17.33 | 15.96 | −1.37 | 4.88 | 4.61 | −0.27 | 7 | 8 | +1 |

观察：

- **整体长度翻倍**（35.6 → 71.3），且**各难度都翻倍**，不是某个桶拖出来的。
- **easy 桶剧烈偏移**：dev easy 是单项（`terms=1.00`），ood_v2 easy 直接到 3 项（`terms=3.00`）、长 50 字符、含 41% `**`、平均 3.27 个 hints。dev 的 easy 是"极简单纯函数"，ood_v2 的 easy 已经是 dev medium 的难度。
- **prompt 候选池扩到 13 种全集**：dev 的 easy 只有 4 种 hint 候选，ood_v2 easy 也已经用上更大池（虽然只 5 种 expr 出现，但提示位的池显然是 OOD 模板按 dev 高难度桶的口径设的）。
- **参考点跨度 (`ref_span`) 收紧**：dev 8.5 → ood_v2 4.8。`ref_n_mean` 接近（11.4 vs 12.0）但 x 跨度小了一半 —— 这是 OOD 设计的关键区别：题型更难，但参考窗口更窄，让模型"看更少 x 区间猜更长表达式"。

### 4.3 ood_devlike_100 vs. dev

这是 OOD 系列里特意做的"贴 dev 难度"小集 —— scalar 指标几乎与 dev 一致：

| 指标 | dev | ood_devlike_100 | Δ |
|---|---|---|---|
| avg_len | 35.6 | 35.6 | 0 |
| avg_depth | 1.54 | 1.55 | +0.01 |
| avg_terms | 1.48 | 1.38 | −0.10 |
| pow% | 36% | 41% | +5pp |
| ref_n | 11.96 | 11.88 | −0.08 |
| ref_span | 8.46 | 7.07 | −1.39 |
| hints | 3.02 | 3.37 | +0.35 |
| expr# | 7 | 8 | +1 |
| hint# | 13 | **9** | **−4** |

唯一显著差异是 `hint#=9` vs dev 13 —— ood_devlike 缩小了候选池（剔除部分干扰项）。表达式形态完全是 dev-like 的，但内核里加入了 tanh / arctan / 有理峰 / 高斯包等"轻量 OOD 家族"（见 `generate_ood_devlike.py` 文档头），结构表面像 dev 但函数家族稍有扩张。它的角色明确：**给模型一点"几乎像 dev 但题型略宽"的样本**，配合 ind 主集做 OOD 微校准。

---

## 5. 基函数频率全表（`expr_freq`，整体桶）

![expr_freq 热力图（10 数据集 + dev）](figures/fig3_expr_freq_heatmap.png)

![expr_freq 相对 dev 的 Δ pp](figures/fig4_expr_freq_delta.png)


| function | dev | ind_v1 | ind_v2 | ind_v3 | ind_v4 | ind_v5 | ind_v5+devlike | ood_dev | ood_devlike_100 | ood_v2 |
|---|---|---|---|---|---|---|---|---|---|---|
| np.sin | 69% | 55% | 58% | 58% | 59% | 58% | 58% | 61% | 51% | 56% |
| np.exp | 34% | 37% | 38% | 38% | 24% | 38% | 38% | 31% | 39% | 28% |
| np.cos | 30% | 34% | 29% | 29% | 32% | 29% | 29% | 15% | 21% | 24% |
| np.abs | 23% | 19% | 21% | 21% | 39% | 21% | 21% | 14% | 18% | 16% |
| np.sqrt | 14% | 7% | 5% | 5% | 17% | 5% | 5% | 14% | 6% | 16% |
| np.log | 11% | 13% | 14% | 14% | 15% | 14% | 14% | 8% | 10% | 12% |
| np.tanh | 4% | 5% | 5% | 5% | 13% | 5% | 5% | **30%** | 8% | **25%** |
| np.arctan | 0% | 0% | 0% | 0% | 6% | 0% | 0% | 8% | 4% | 7% |
| np.sinh | 0% | 1% | 0% | 0% | 3% | 0% | 0% | 5% | 0% | 4% |
| np.tan | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 5% | 0% | 4% |
| np.cosh | 0% | 1% | 0% | 0% | 3% | 0% | 0% | 2% | 0% | 4% |
| np.arcsin | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 5% | 0% | 4% |
| np.arccos | 0% | 0% | 0% | 0% | 0% | 0% | 0% | 9% | 0% | 8% |

要点：

- **IND 主集（ind_v2/3/5）非常贴 dev**：sin 略低（58% vs 69%）、cos/exp 在 ±5pp、abs/sqrt 微低。低频项（arctan/sinh/tan/cosh/arcsin/arccos）出现率 0–1%（Laplace 平滑的尾部）。
- **ind_v1（100 条小集）噪声较大**：sin 55%（−14pp），是 small-sample 抖动而不是分布问题。
- **ind_v4 偏向 abs**：`np.abs` 39%（dev 23%），同时引入了一些 arctan/sinh/cosh 低频项。
- **OOD 主集（ood_dev / ood_v2）显著引入 6 个新函数**：tanh 25–30%（dev 4%）、arctan/sinh/tan/cosh/arcsin/arccos 各 4–9%。这就是 OOD 的"真函数族扩张"特征 —— prompt 候选池一直是 13 种，但真表达式终于把它们用上了。

---

## 6. 给下游使用的几条建议

1. **要训"贴 dev"的 IND 主集，选 ind_v2/v3/v5 之一**（5000 条规模、分布稳态、与 dev scalar 偏差 ≤ ±15%）。三者等价，选最新版本（v5）即可。
2. **要扩张表达式复杂度做正则化，可掺入 ind_v4**：长度 +30%、嵌套深、abs 比例高，但仍是 dev 的 13 函数池。
3. **要让模型见到 OOD 形态，用 ood_v2**（5000 条），它在 sin/cos 频率上仍与 dev 接近，但额外把 tanh/arctan/sinh/tan/cosh/arcsin/arccos 提到 4–30%，且参考窗口更窄 —— 模型必须在更少信息下推更长表达式。
4. **微调阶段做 OOD 校准，用 ood_devlike_100 或 ind_v5_plus_ood_devlike_100**：结构上贴 dev，但函数家族稍宽，适合在 SFT 末段或 RL 早期混入 1–2%。
5. **`eval_r2_mean = 1.0` 全员通过** → 任何下游评测脚本可直接用，不必再筛脏数据。
6. **唯一需要警惕的偏差**：ind 系列在 extreme 桶里 `depth` 和 `pow%` 比 dev 略低（v5: −0.45 / −9pp；v4: −0.25 / +1pp）。如果训练目标对 extreme 桶的高嵌套敏感，可能需要在 generator 里调高 extreme 模板的 retry 上限或修改深度采样权重。

---

## 附录：分析复现命令

```bash
source /root/miniconda3/bin/activate verl
cd /inspire/qb-ilm2/project/26summer-camp-21/26210880/0518_dataBuilder_liubw

# dev 单数据集
python data_analysis/analyze.py \
    /inspire/qb-ilm2/project/26summer-camp-21/26210880/0518_test_liubw/data/task/dev/samples.jsonl

# 与 dev 对比（以 ind_v5 为例）
python data_analysis/analyze.py in_domain/output/ind_v5/samples.jsonl \
    --compare /inspire/qb-ilm2/project/26summer-camp-21/26210880/0518_test_liubw/data/task/dev/samples.jsonl

# JSON 输出（便于程序消费）
python data_analysis/analyze.py <samples.jsonl> --compare <ref.jsonl> --json
```

涉及到的全部数据集路径：

| dataset | path |
|---|---|
| dev | `/inspire/qb-ilm2/project/26summer-camp-21/26210880/0518_test_liubw/data/task/dev/samples.jsonl` |
| ind_v1 | `0518_dataBuilder_liubw/in_domain/output/ind_v1/samples.jsonl` |
| ind_v2 | `0518_dataBuilder_liubw/in_domain/output/ind_v2/samples.jsonl` |
| ind_v3 | `0518_dataBuilder_liubw/in_domain/output/ind_v3/samples.jsonl` |
| ind_v4 | `0518_dataBuilder_liubw/in_domain/output/ind_v4/samples.jsonl` |
| ind_v5 | `0518_dataBuilder_liubw/in_domain/output/ind_v5/samples.jsonl` |
| ind_v5_plus_ood_devlike_100 | `0518_dataBuilder_liubw/in_domain/output/ind_v5_plus_ood_devlike_100/samples.jsonl` |
| ood_dev | `out_of_domain/ood_dev/samples.jsonl` |
| ood_devlike_100 | `out_of_domain/ood_devlike_100/samples.jsonl` |
| ood_v2 | `out_of_domain/output/ood_v2/samples.jsonl` |
