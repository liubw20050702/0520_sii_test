# data_analysis

读 `samples.jsonl`，按难度（`easy / medium / hard / expert / extreme`）和整体（`__overall__`）算分布统计；带 `--compare` 时与参考集逐字段对照。

## 用法

```bash
# 单数据集统计
python data_analysis/analyze.py in_domain/output/ind_v1/samples.jsonl

# 与 dev 对比（每字段输出 ref / cand / Δ）
python data_analysis/analyze.py in_domain/output/ind_v1/samples.jsonl \
    --compare /inspire/qb-ilm2/project/26summer-camp-21/26210880/0518_test_liubw/data/task/dev/samples.jsonl

# JSON 输出（便于程序消费）
python data_analysis/analyze.py <jsonl> --json
```

## 输出有哪些字段

每个 bucket（每个难度 + `__overall__`）一行，字段分两类：**结构指标** 和 **基函数频率**。

### 结构指标

衡量"表达式长什么样、采点采得怎样"。

| 字段              | 含义                                                                 | 你应该关注它什么 |
|-------------------|----------------------------------------------------------------------|------------------|
| `n`               | 样本数                                                               | 看分难度配比 |
| `avg_len`         | `expression_numpy` 字符数均值                                        | 反映表达式整体规模，难度越高应越长 |
| `avg_depth`       | 括号最大嵌套深度均值（如 `log(abs(sin(x)))` 深度 = 3）              | 反映嵌套复杂度 |
| `avg_terms`       | 顶层 `+` / `-` 分隔的项数均值（如 `a*sin(x) + b*x` 是 2 项）        | 反映加性结构 |
| `pow_pct`         | 含 `**` 的样本占比                                                  | 多项式成分占比 |
| `ref_n_mean`      | `data_points_text`（参考点）每条平均多少点                          | 参考点是给模型看的"few-shot 提示" |
| `ref_span_mean`   | `data_points_text` 的 x 跨度均值（max − min）                       | 参考点覆盖多大的 x 区间 |
| `test_n_mean`     | `test_points`（评测点）每条平均多少点                               | 应恒为 50 |
| `test_span_mean`  | `test_points` 的 x 跨度均值                                         | 评测窗口宽度 |
| `hints_n_mean`    | `function_hints`（候选基函数列表）平均长度                          | 真函数 + 干扰项总数 |
| `expr_n_distinct` | 该 bucket 里 `expression_numpy` 共出现过几种基函数                  | dev 上整体 = 7 |
| `prompt_hint_n_distinct` | 该 bucket 里 `function_hints` 总共用过几种基函数（候选池规模） | dev 上整体 = 13 |
| `eval_r2_mean`    | **数据完整性 canary**：用真表达式在自己 `test_points` 上算 R²，再取均值。生成正确时 ≈ 1.0；若 < 1 说明 `test_points` 的 y 与 `expression_numpy` 对不上 | 偏离 1.0 立即排查 |
| `eval_r2_min`     | 同上，最小值                                                        | 同上 |

### 基函数频率（function frequency）

每条样本的"基函数"有三个口径，分别用一张表展示，便于交叉对照：

| 口径                | 数据来源                       | 含义 |
|---------------------|--------------------------------|------|
| `expr_freq`         | 直接从 `expression_numpy` 抠 `np.<f>` | 真表达式实际用了哪些函数 |
| `true_hint_freq`    | `true_function_hints` 字段     | 数据集标注的"真函数"——某些情况下与 `expr_freq` 不完全一致（如 dev 把 `np.abs` 当结构性包裹，不算真函数） |
| `prompt_hint_freq`  | `function_hints` 字段          | 喂给模型的候选池（真函数 + 干扰项） |

每张表的格式：行 = 基函数（按整体频率降序）、列 = bucket（`__overall__` + 5 个难度）、格子 = 该 bucket 里多少比例的样本含此函数。`--` 表示零出现。

`--compare` 模式下，每格变成 `ref% / cand% / Δ`（如 `73% / 39% / -34%`），三张表分别对照：能立刻看出"真表达式分布"和"prompt 候选池分布"哪一个更偏。

> 注：每条样本可同时含多个函数，所以一个 bucket 内"sin% + cos% + …"加起来可超过 100%。

另有两个 scalar 字段配合使用：

- `expr_n_distinct` —— 该 bucket 里 `expression_numpy` 共出现过几种不同基函数
- `prompt_hint_n_distinct` —— 该 bucket 里 `function_hints` 字段总共用过几种基函数（候选池规模）

dev 集（300 条）一跑就能看到：`expr_n_distinct=7`、`prompt_hint_n_distinct=13`，两者差 6 个就是干扰项种数。

## 一个简化输出示例

单数据集模式下，三张矩阵依次打印：

```
== function appears in expression_numpy (expr_freq) ==
function  __overall__  easy   medium  hard   expert  extreme
--------  -----------  -----  ------  -----  ------  -------
np.sin    47%          20%    52%     32%    31%     100%
np.cos    39%          23%    36%     32%    27%     76%
np.exp    32%          39%    --      68%    28%     26%

== function listed in true_function_hints (true_hint_freq) ==
... 同样格式 ...

== function listed in function_hints (prompt 池) (prompt_hint_freq) ==
... 同样格式（多出干扰项行）...
```

读法：整体 47% 的样本含 `np.sin`，但其中 extreme 子集 100% 都含 sin；medium 一条都没出现 `np.exp`。

`--compare` 模式下每格变成 `ref% / cand% / Δ`，三张表分别对照"实际表达式分布"、"标注真函数分布"、"prompt 候选池分布"。

## 实现说明

只依赖 `numpy` + stdlib。R² 用与 `eval.py` 相同的受限沙箱求值（`{"x":x, "np":np, "__builtins__":{}}`），保证数据完整性检查与下游评测口径一致。
