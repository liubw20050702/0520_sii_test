# Qwen3-VL 符号回归后训练实验总结

## 1. 总体介绍

本项目面向“复杂规律推理”的多模态后训练任务，目标是在给定函数图像、采样点、可用函数提示和自然语言约束的情况下，让 Qwen3-VL-8B 系列模型归纳出背后的数学表达式，并以评测脚本可解析的格式提交最终公式。

任务表面上是视觉问答或图像理解，但实际核心更接近多模态符号回归：模型需要先从图像中识别曲线形态，再结合参考点推断函数族、参数、符号、周期、幅度、偏移等信息，最后输出可执行的 NumPy 表达式。评测只关心最终表达式在采样区间上的拟合质量，主要指标是 `R^2@0.99`。

我们的探索路径大致经历了四个阶段：

1. 先做 prompt baseline，确认 Qwen3-VL-8B-Thinking / Instruct 在原始评测链路中的能力边界。
2. 构造 in-domain 训练数据，尝试 SFT 对齐输出格式和符号回归能力。
3. 发现 SFT 对 Thinking 模型容易破坏原有推理分布后，转向 RL，重点优化最终 `submit_expression` tool call 的可解析性。
4. 最终在时间和算力受限的情况下，采用 prompt engineering + 初步 RL reward 设计作为主要方案，并为后续 scale-up 留下脚本和分析依据。

最终阶段的关键认识是：当前任务的主要瓶颈不是模型完全不会解题，而是模型经常无法在有限生成长度内稳定给出合法、可解析、可执行的最后一跳答案。因此，训练目标应从“让模型写更长 CoT”转为“保留 Thinking 模型已有推理能力，同时强制最后一跳落到 `submit_expression` tool call”。

## 2. 任务定义

### 2.1 输入与输出

每条样本包含以下信息：

- 函数图像：模型需要从视觉输入中识别曲线整体形状。
- 参考点：若干 `(x, y)` 数值点，用于约束函数参数。
- 函数提示：例如 `np.sin`、`np.cos`、`np.exp`、`np.log` 等候选函数族。
- 轴信息或额外 note：辅助判断范围、缩放、异常值或函数结构。

模型最终必须输出一个可以被评测脚本解析和执行的表达式，例如：

```xml
<tool_call>
{"name": "submit_expression", "arguments": {"expression": "0.5 * np.sin(2 * x)"}}
</tool_call>
```

其中 `expression` 只能依赖 `x` 和 `np`，不能包含 imports、变量定义、解释文本或插值代码。评测脚本会执行该表达式，并计算预测曲线与目标函数之间的 `R^2`。

### 2.2 评价指标

公开 dev 集共 300 条，测试集分为 in-domain 和 out-of-domain。核心指标是：

- `acc@0.99`：`R^2 >= 0.99` 的比例，是主要排名指标。
- `acc@0.95 / acc@0.9 / acc@0.8`：辅助观察近似正确能力。
- `null_ratio`：模型输出无法解析出表达式的比例。
- `truncated_ratio`：生成到最大长度仍未正常结束的比例。
- `mean_R2 / median_R2`：观察整体拟合质量，但容易受极端错误表达式影响。

在我们的实验中，`null_ratio` 和 `truncated_ratio` 是非常关键的诊断指标。很多低分实验不是因为所有表达式都数学上错误，而是因为模型最后没有输出合法 tool call，导致评测直接记为 null。

### 2.3 任务难点

这个任务有三个难点：

第一，视觉到函数族的识别不是普通 OCR。模型需要判断图像曲线是周期函数、指数函数、多项式、对数函数、分段近似还是组合函数。

第二，参数拟合需要数值推理。例如看到点 `(1.2258, 0.3183)` 和 `(3.4907, 0.3215)` 时，需要判断是否可能是 `0.5 * np.sin(2 * x)` 这类周期结构，而不是简单套用单点拟合。

第三，输出格式是硬约束。自然语言解释即使正确，如果最后没有合法 `submit_expression`，评测仍然可能记为 null。这一点决定了后训练目标必须同时优化“会解题”和“可解析输出”。

## 3. 相关工作与方法背景

本任务与以下方向相关。

### 3.1 符号回归

符号回归的目标是从数据中搜索闭式数学表达式。传统方法包括遗传编程、枚举搜索、稀疏回归和神经引导搜索。与传统符号回归不同，本任务额外包含函数图像输入，且需要模型利用自然语言 prompt 和函数提示完成归纳。

### 3.2 多模态科学推理

Qwen3-VL 等多模态大模型具备图像理解和语言推理能力，但科学图表推理仍然存在困难。模型需要从曲线趋势、坐标轴、采样点中抽象规律，这比普通图文问答更依赖结构化推理。

### 3.3 Chain-of-Thought 与 Thinking 模型

Thinking 模型天然倾向于输出较长推理过程。对于符号回归，这有两面性：

- 优点：模型会主动尝试函数族、参数、奇偶性、周期性等假设。
- 缺点：模型容易把大量 token 花在推理上，最终在 tool call 前被截断。

因此，本项目中的关键问题不是简单“开启或关闭 CoT”，而是如何让模型保留内部推理，同时稳定完成最终格式化提交。

### 3.4 SFT 与 RLVR

监督微调可以直接教模型输出目标格式，但如果训练数据的 reasoning 轨迹和 base Thinking 模型分布不一致，可能导致能力退化。RLVR / GRPO 则可以用结果奖励约束最终输出，不必强行模仿某一种 CoT 轨迹，更适合“保持原有 Thinking，只奖励最后可解析和正确”的目标。

## 4. 训练数据分析与数据生成器

### 4.1 数据格式

我们主要使用 OpenAI-style `messages` 格式组织训练数据。一个理想样本应包含：

```json
{
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "image", "image": "..."},
        {"type": "text", "text": "...prompt with function_hints/data_points/axis_note..."}
      ]
    },
    {
      "role": "assistant",
      "content": "",
      "tool_calls": [
        {
          "type": "function",
          "function": {
            "name": "submit_expression",
            "arguments": "{\"expression\": \"0.5 * np.sin(2 * x)\"}"
          }
        }
      ]
    }
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "submit_expression",
        "parameters": {
          "type": "object",
          "properties": {
            "expression": {"type": "string"}
          },
          "required": ["expression"]
        }
      }
    }
  ]
}
```

这个格式的优点是训练数据不直接绑定某个模型的特殊 token。真正的 `<tool_call>...</tool_call>` 文本由 `tokenizer.apply_chat_template(messages, tools=tools)` 在训练和推理时生成。这样可以保证 SFT、RL rollout 和 vLLM/sglang eval 使用同一套 chat template 语义。

### 4.2 CoT 数据与非 CoT 数据

我们尝试过两类数据：

- 带 CoT 数据：assistant 中包含 `<think>...</think>` 推理过程，再给出答案。
- 非 CoT tool-call 数据：assistant `content` 为空，只保留最终 `submit_expression` tool call。

早期直觉是 Thinking 模型应该使用带 CoT 数据训练，因为它本身需要推理轨迹。但实验后发现，带 CoT 数据并不必然更好，原因有两个：

第一，合成 CoT 的风格和 Qwen3-VL-8B-Thinking 原生 reasoning 分布不一致。模型可能学到不自然的推理格式，反而破坏原有能力。

第二，评测只解析最终 tool call。如果训练数据强调长推理但没有强约束最后一跳，模型更容易生成长文本，导致 null 或 truncated。

因此，当前更合理的数据目标是：输入部分与 eval prompt 完全一致，assistant 目标只保留一个合法 `submit_expression` tool call。Thinking 过程不一定通过 SFT 监督，而可以通过 base model 自身能力和 RL reward 保留。

### 4.3 Prompt 对齐

我们最终更倾向使用 `prompt_v5_minimal.txt`，其核心约束包括：

```text
Think silently. Match the global curve first, then use the points to choose simple constants.
Call submit_expression exactly once. Output nothing except the tool call.
```

这个 prompt 的作用不是让模型完全不推理，而是压缩外显推理，并强化最终 tool call 约束。在线 eval 中确认，这个 prompt 确实被加载：

```text
SYMREG_EVAL_PROMPT_FILE=.../Qwen3-VL-8B-Thinking/prompt_v5_minimal.txt
```

已知结果：

- `Qwen3-VL-8B-Thinking + prompt_v5_minimal.txt + 2-step GRPO smoke`
- dev online eval: `acc@0.99 = 21.33%`
- `null_ratio = 78%`
- `truncated_ratio = 78%`

这里的 21.33% 说明新 prompt 能显著激发 base Thinking 模型能力，但 78% null/truncated 也说明最终格式稳定性仍然不足。

占位：

- `[图表占位] 不同 prompt 的 dev acc/null/truncated 对比`
- `[结果占位] prompt_base / prompt_v5_minimal / prompt_cot 的 dev 与 test 分数`

### 4.4 数据生成器设计

数据生成器的目标不是简单生成更多样本，而是覆盖符号回归所需的难度维度：

- 函数族：三角函数、多项式、指数、对数、组合函数、近常数函数。
- 参数范围：幅度、频率、相位、平移、缩放。
- 视觉变化：不同坐标范围、曲线密度、图像风格、噪声。
- 提示变化：函数 hints 是否完整、是否有 distractor、axis_note 是否存在。
- 难度梯度：从单一函数到组合函数，从标准点到稀疏点，从 clean 到 OOD。

但由于时间和算力限制，我们没有充分展开难度梯度构造和 OOD 分布猜测。后续如果继续做，应该把数据生成器从“多生成”升级为“按错误类型生成”：针对模型最常错的函数族、参数和格式失败类型定向补数据。

## 5. Baseline 探索

这一阶段的核心目标不是立刻训练，而是先回答三个问题：

第一，当前模型到底是“不会做符号回归”，还是“会做但输出格式不稳定”。如果是前者，需要优先做能力训练；如果是后者，需要优先做格式、prompt 和 reward。

第二，Qwen3-VL-8B-Instruct 和 Qwen3-VL-8B-Thinking 谁更适合作为最终底座。Instruct 更听话，但可能推理弱；Thinking 推理强，但可能慢且格式不稳。

第三，高质量答案长什么样。只有先看强模型或 prompt baseline 的成功输出，才能知道训练数据应该模仿什么、reward 应该奖励什么。

因此 baseline 探索实际承担了“定义训练目标”的作用，而不是单纯刷分。

### 5.1 Prompt-based baseline

最早的强 baseline 来自 prompt engineering，而不是训练。原因是 Qwen3-VL-8B-Thinking 本身已经具备一定图表推理和数学归纳能力，只要 prompt 能明确：

- 先看全局曲线；
- 再用点约束参数；
- 使用简单常数；
- 最终必须调用工具；

模型就能在一部分样本上直接给出正确表达式。

我们最开始的 prompt 设计偏自然语言问答，强调“根据图像和点推断函数”。这种 prompt 的问题是模型会给出解释性答案，例如 “the function is approximately ...”，但评测脚本并不会读自然语言解释。后续 prompt 逐渐变成任务规约式，明确要求：

- 从全局形状判断函数族，而不是只拟合局部点。
- 参考点用于校准参数，而不是逐点插值。
- 优先简单闭式表达式，而不是复杂拟合。
- 只能使用 `x` 和 `np`，避免不可执行代码。
- 最后必须调用 `submit_expression`，不能输出解释文本。

这里的关键变化是把 prompt 从“让模型回答问题”改成“让模型执行一个受约束的工具调用任务”。这个变化直接提升了 baseline，也暴露了后续训练的真正目标：训练不是为了让模型多说，而是为了让模型最后稳定调用工具。

一个成功 prompt 输出通常有如下结构：

```xml
<think>
模型先判断曲线奇偶性、周期、幅度，再用参考点验证频率和常数。
</think>
<tool_call>
{"name": "submit_expression", "arguments": {"expression": "0.5 * np.sin(2 * x)"}}
</tool_call>
```

一个失败 prompt 输出通常不是数学完全不会，而是卡在格式：

```text
The curve appears to be 0.5 * sin(2x), so the answer is 0.5 * np.sin(2 * x).
```

这个答案人看是对的，但评测脚本可能记为 null。因此 prompt baseline 阶段已经明确：`null_ratio` 和 `truncated_ratio` 必须和 `acc@0.99` 一起看。

这也解释了为什么最后版本仍然带有明显 prompt engineering 色彩：在训练尚未稳定带来正收益前，prompt 是最可靠、最快速、风险最低的提升手段。

占位：

- `[结果占位] 原始 prompt dev acc@0.99 = __`
- `[结果占位] v3/v5 prompt dev acc@0.99 = __`
- `[结果占位] 最终提交 prompt test in-domain = __, OOD = __`

### 5.2 API / 外部强模型探索

在规则允许范围内，我们分析过使用更强模型进行数据合成或结果参考的可能性，例如 Qwen 系列、DeepSeek 风格数据、flash API 等。相关数据如 `deepseek_on.jsonl` / `deepseek_off.jsonl` 给了一个重要启发：高质量输出通常同时满足两个条件：

- 推理过程能围绕函数族、参数、点值校验展开，而不是泛泛解释。
- 最终答案有明确、单一、可解析的表达式。

这说明高质量 teacher 的价值不只是给最终答案，还包括提供“如何把推理收束成表达式”的样例。但最终方案不能依赖外部 API 或非允许模型权重，因此这些探索主要用于理解数据质量和输出结构。

更具体地说，我们看强模型输出不是为了直接照抄，而是为了分析“正确样本的共同结构”。对 `deepseek_on.jsonl` / `deepseek_off.jsonl` 的观察可以概括为三点。

第一，强输出一般会先做函数族判断。例如看到上下对称或原点反对称，会先判断偶函数/奇函数；看到周期波动，会优先考虑 `sin/cos`；看到单调增长并有弯曲，会考虑 `exp/log/polynomial`。这类推理比直接拟合点更稳。

第二，强输出会做参数校验。不是只写 “it is sine”，而是会把参考点代入候选表达式，验证幅度、频率和符号。例如从多个点同时满足 `0.5 * np.sin(2 * x)`，推断 amplitude=0.5、frequency=2。

第三，强输出会收束到一个单一表达式。它不会给多个候选，不会输出“可能是 A 或 B”，也不会把解释混进最终答案。这一点对评测尤其重要。

因此，我们从强模型探索中得到的数据构造原则是：

- user 输入要足够接近 eval，包括图像、参考点、function hints 和 axis note。
- assistant 目标不应是开放式数学解释，而应是最终唯一表达式。
- 如果保留 CoT，CoT 必须服务于最终表达式，不能变成冗长泛化解释。
- 最终一跳必须是标准 `submit_expression`，否则再好的推理也无法计分。

这也解释了为什么后续我们反复强调训练数据里的 `tools` 字段和 chat template。训练数据不应该手写某个模型专属 token，而应该存 OpenAI-style tool call 结构，让 SFT 和推理都通过同一个 chat template 转成 `<tool_call>...</tool_call>`。这样才能保证训推一致。

### 5.3 Instruct 与 Thinking baseline

我们比较了 Instruct 和 Thinking 两条路线。

Instruct 模型优势是输出更短、更听格式指令，SFT 后更容易学 tool call。但劣势是复杂符号归纳能力相对弱，尤其需要多步假设和参数验证时不如 Thinking 自然。

Thinking 模型优势是原生推理强，能够主动进行函数族识别、周期/奇偶性判断、点值验证。劣势是生成长度长，且容易在最后 tool call 前截断。

最终判断是：Thinking base 更适合作为主模型，但训练方法不能简单照搬 Instruct 的 SFT 格式对齐策略。对 Thinking 模型，更合理的是用 RL 保持原有 reasoning 分布，只奖励最终格式和表达式正确性。

这条判断链比较关键，可以拆成四步。

第一步，我们先看 Instruct。Instruct 的优点是响应短、格式服从性强，更容易被 prompt 约束为 tool call。因此从工程角度看，它似乎适合做 SFT：给它大量 `(input -> submit_expression)` 样本，它可能很快学会输出格式。

但 Instruct 的问题是复杂符号归纳能力不足。符号回归不是分类任务，很多题需要多步假设：先猜函数族，再猜频率/幅度/相位，再用点验证。Instruct 如果没有充分推理，很容易给出一个格式合法但数学错误的表达式。换句话说，Instruct 可能降低 `null_ratio`，但不一定提高 `acc@0.99`。

第二步，我们考虑 `Instruct -> Thinking` 的路径，也就是先用 Instruct 学格式，再试图让它具备 Thinking 能力。这个方向理论上可行，但成本很高。让一个短回答模型学会稳定长链推理，可能需要大量高质量 CoT 数据和长时间训练。我们当时的数据规模和训练步数都不足，贸然做这条线风险较大。

第三步，我们看 Thinking。Thinking 原生会做长推理，能自然出现函数族判断、参数验证和错误修正。这正是符号回归需要的能力。因此 Thinking base 在能力上更适合作为最终底座。

第四步，Thinking 的问题不是不会想，而是想太久、输出不收束。它经常生成很长 `<think>`，最后还没输出 tool call 就达到 `max_response_len`。所以 Thinking 的后训练目标不应该是“再教它怎么想”，而应该是“让它在想完之后稳定提交”。

因此最后形成的路线判断是：

```text
Instruct 路线：格式好，但推理弱；ins -> think 成本高，数据不够。
Thinking 路线：推理强，但格式和长度不稳；更适合用 prompt + RL 约束最后一跳。
```

这也是为什么后续 SFT 和 RL 的侧重点不同：SFT 更适合 Instruct 做格式蒸馏，RL 更适合 Thinking 保留原推理能力并优化结果。

## 6. SFT 探索

### 6.1 SFT 目标

SFT 最初目标是让模型学会：

- 看懂 prompt 中的函数提示和参考点；
- 输出符号回归表达式；
- 遵守 tool call 格式。

理论上，如果训练和评估都使用同一 prompt，同一 chat template，同一 tool schema，SFT 应该能降低 null ratio。但实际效果不稳定。

我们最开始对 SFT 的假设是：只要把训练数据做成 eval 同款输入，并把答案做成 tool call，模型就能学会“看到图像和点 -> 输出表达式”。这个假设对 Instruct 更合理，因为 Instruct 的主要短板是格式和任务适应；但对 Thinking 不一定成立，因为 Thinking 的行为分布更复杂。

SFT 实际上会同时改变三件事：

- 改变模型对任务的理解。
- 改变模型的输出格式。
- 改变模型的推理轨迹长度和风格。

如果训练数据很强，这三者都会变好；如果训练数据规模小或 CoT 风格不自然，SFT 可能只学到表层格式，同时破坏原本推理能力。

因此我们后来把 SFT 数据拆成两个问题看：

- input 是否和 eval 对齐：prompt 是否一致、图像占位符是否一致、tools 是否一致。
- assistant target 是否和评测目标对齐：最后是否是唯一、合法、可解析的 `submit_expression`。

这两个条件缺一不可。只对齐 prompt 但 target 是自然语言，会造成格式失败；target 是 tool call 但 prompt 与 eval 不一致，会造成训推分布差。

### 6.2 实验现象

我们尝试了多组 SFT：

- Instruct + v3/no-cot 数据；
- Thinking + cot 数据；
- Thinking + no-cot tool-call 数据；
- 20 step / 100 step / 300 step；
- global batch size 64 / 128；
- prompt.txt 与 `prompt_v5_minimal.txt` 对齐实验。

观察到的典型现象：

- 有些 SFT 结果比 base 更差。
- 20 step 也可能快速破坏输出分布。
- cot 数据并没有稳定提升 Thinking 模型。
- 如果 assistant 目标不是严格 tool call，模型可能生成长解释，评测仍然 null。

示例结果：

```text
SFT 100 step 某次 dev:
total  acc@0.99  acc@0.95  acc@0.9  acc@0.8  null%  mean_R2  med_R2
300      6.0%      6.3%     8.7%     9.0%    1.0%   ...      ...
```

```text
Thinking + no-cot v3 SFT 100 step 某次 dev:
acc@0.99 = 7.7%
acc@0.95 = 8.7%
acc@0.9  = 10.7%
acc@0.8  = 11.3%
null%    = 8.0%
```

这些结果说明，SFT 虽然能改善格式，但可能损伤 Thinking 模型原本的解题能力。尤其当数据规模只有几千条、训练步数较少时，SFT 更像是在快速改变输出风格，而不是稳定提升符号推理能力。

更细地看，SFT 实验中出现了几类典型失败。

第一类是“格式变好了，但表达式变差”。这类模型能输出 tool call，`null_ratio` 下降，但 `acc@0.99` 不高。这说明模型学会了提交答案，但没有真正提升符号归纳能力。

第二类是“推理变短，但更草率”。尤其 no-cot tool-call SFT 会让 Thinking 模型更快输出表达式，但它可能跳过原本的多步验证，导致频率、符号、幅度错误。

第三类是“CoT 学歪”。带 CoT 数据看起来更适合 Thinking，但如果 CoT 是另一个模型生成的，风格和 Qwen3-VL-8B-Thinking 原生轨迹不一致，模型会被拉向不自然的解释模式。表现上就是输出变长、变啰嗦，但最后答案不一定更好。

第四类是“训练步数越多不一定越好”。20 step、100 step、300 step 的变化并不是单调提升，因为小数据 SFT 很容易先改变输出分布，再慢慢学习任务能力。若前期已经破坏 Thinking，继续训练可能只是强化错误分布。

这也是为什么我们后来不再把 SFT 当作主线，而是把它视为格式对齐工具或蒸馏工具。它需要更高质量数据、更明确目标和更强 teacher，否则不适合直接覆盖 Thinking 模型。

### 6.3 SFT 的阶段性结论

SFT 适合用于 Instruct 模型的格式对齐，但对 Thinking 模型需要非常谨慎。Thinking 模型的 CoT 轨迹不应被低质量或风格不一致的合成 CoT 强行覆盖。更好的做法可能是：

- SFT 只训最后 tool-call 结构；
- 或用高质量 teacher 生成更自然的 Thinking 轨迹；
- 或改用 RL，让模型自己保留原推理，只优化最终可解析性。

占位：

- `[TensorBoard 占位] SFT loss 曲线`
- `[结果占位] SFT 20/100/300 step dev acc/null/truncated 对比`
- `[样例占位] SFT 后错误输出示例：长解释但无 tool_call`

从方法选择上，SFT 给我们的最终结论是：

```text
如果目标是让 Instruct 学会工具调用，可以继续 SFT。
如果目标是让 Thinking 保持推理能力并提高最终答案，单纯 SFT 风险较高。
```

因此我们后续转向 RL，并不是因为 SFT 理论上不可行，而是因为当前数据质量、训练步数和时间条件下，RL 更符合“只优化最终结果，不强迫模型模仿 CoT”的需求。

## 7. RL 探索

### 7.1 为什么转向 RL

SFT 的问题在于它要求模型模仿训练数据中的完整输出分布。如果 CoT 数据风格和 base Thinking 不一致，模型会被拉向不自然分布。RL 的优势是可以不规定具体推理轨迹，只规定结果好坏。

本任务中，RL 的目标非常明确：

- 不要求模型模仿某个固定 CoT。
- 鼓励模型最终输出合法 `submit_expression`。
- 奖励表达式可执行。
- 奖励 `R^2` 高。
- 惩罚过长输出和截断。

这与 Thinking 模型天然能力更匹配。

这个转向背后的理论逻辑是：Thinking 模型已经有一个可用的隐式策略 `π_base`，它会进行较长推理并在部分样本上得到正确表达式。我们不希望用 SFT 把这个策略整体改写成某个 teacher 的输出风格，而是希望在 `π_base` 附近优化：

```text
maximize: 表达式正确性 + 格式可解析性
subject to: 不要偏离 base Thinking 太远
```

这正好对应 RL + KL 的设置。KL 项保留原模型分布，reward 项只告诉模型哪些输出更好。对当前任务而言，reward 可以直接来自评测逻辑：能否解析、能否 eval、R2 多高、是否截断。

因此 RL 的目标比 SFT 更窄，也更符合实际：

- 不训练模型“必须这样推理”。
- 只训练模型“最后必须提交正确表达式”。
- 允许模型继续使用自己的 Thinking 轨迹。

这就是我们认为 `think + rl` 比 `think + sft` 更自然的原因。

### 7.2 GRPO

GRPO 是我们主要尝试的 RL 方法。基本配置包括：

- student / actor: `Qwen3-VL-8B-Thinking`
- reference: 原始 `Qwen3-VL-8B-Thinking`
- rollout: sglang 4 卡 TP
- prompt data: v3/v5 RL 数据
- reward: format + accuracy + length/truncation shaping
- KL: 保持模型不要偏离原始 Thinking 太远

早期 GRPO 遇到两个问题。

第一，reward 方差太小。日志中经常出现：

```text
rollout/zero_std/count_0.0 = 13-16 / 16
train/pg_loss ≈ 0
train/loss 主要由 kl_loss 主导
```

这说明同一个 prompt 的多个 sample 得分几乎一样，GRPO 无法形成有效相对优势。

第二，输出过长且频繁截断。例如：

```text
rollout/response_len/mean ≈ 7k-8k
truncated_ratio ≈ 0.73-0.98
```

当 `rollout_max_response_len` 提到 16384 后，截断稍有缓解，但 rollout 和 eval 明显变慢。一次 300 条 dev online eval 耗时约 25 分 55 秒，且：

```text
null_ratio = 0.78
truncated_ratio = 0.78
```

这说明大量样本仍然是长 Thinking 到截断，最后没有可解析 tool call。

GRPO 早期结果还暴露了一个容易忽略的问题：如果 reward 太稀疏，GRPO 实际上不会学到任务。GRPO 依赖同一 prompt 下多个 sample 的相对优劣。如果 4 个或 8 个 sample 全部都是 0 分，或者全部都被截断，那么 group 内优势为 0，`pg_loss` 就会接近 0。此时训练日志里看起来在跑，但主要优化项可能只剩 KL。

这解释了为什么我们后来修改了三件事。

第一，增加 `n_samples_per_prompt`。更多 sample 可以提高同一 prompt 下出现“一个好、一个坏”的概率，从而产生优势信号。但这会增加 rollout 成本。

第二，设计分层格式 reward。即使没有完全答对，也要区分“完全没 expression”和“已经有合法 tool call”。这样可以缓解全 0 reward。

第三，控制长度和截断。截断样本即使前面推理正确，最终也没有答案。对这类样本必须扣分，否则模型会继续学会无限 Thinking。

所以 GRPO 的关键不是简单跑更多 step，而是先让每个 group 内出现足够 reward 方差。

### 7.3 Reward 设计

为了解决稀疏 reward 和格式不可解析问题，我们设计了分层 reward：

```text
0.0: 无 expression
0.2: 有 expression JSON fallback，但不是合法 tool_call
0.4: 有 <tool_call>，但 function/name/arguments 不规范
0.6: 合法 submit_expression tool_call
1.0: 合法 tool_call 且表达式可 eval
```

在此基础上加入：

- dense R2 shaping：让接近正确的表达式也有信号。
- exact bonus：`R2 >= 0.99` 给额外奖励。
- length penalty：只惩罚超过 8k 的部分，避免压制正常 Thinking。
- truncated penalty：截断样本 `reward *= 0.2`。

这个 reward 的目标是让模型知道“哪里错了”：不是只有全对和全错，而是区分没表达式、伪 JSON、坏 tool call、合法但不可执行、合法且正确。

这里 reward 的设计其实对应了任务失败的“诊断树”。

第一层，是否有 expression。如果模型完全没有给表达式，说明它还停留在解释阶段，必须给最低分。

第二层，是否有可抽取表达式。有些输出虽然不是标准 tool call，但包含 JSON 或自然语言表达式。这说明模型知道答案，但不懂提交格式，所以给少量格式进步奖励。

第三层，是否有 `<tool_call>`。这说明模型开始对齐 chat template，但字段可能不规范，例如缺少 `name`、`arguments` 或把 expression 放错位置。

第四层，是否是合法 `submit_expression`。这说明格式已经满足评测要求，但表达式可能不可执行或数学错误。

第五层，表达式是否可 eval 且 R2 高。这才是最终任务成功。

这个分层设计的好处是 reward 和 debug 指标一致。训练后如果 `format_score` 上升但 `R2` 不升，说明模型在学格式；如果 `R2` 上升但 null 高，说明解析仍有问题；如果 truncated 高，说明长度控制失败。

长度惩罚也不是简单越短越好。Thinking 模型确实需要一定推理 token，如果过早惩罚长度，会把模型推向 Instruct 式短答，损伤解题能力。因此我们只惩罚超过 8k 的部分，并对 truncated 额外降权。这体现了我们的目标：允许正常 Thinking，但不允许无效拖长。

### 7.4 DAPO / GSPO

我们也讨论和准备过 DAPO / GSPO 实验。核心动机是提升对长输出和低方差 reward 的鲁棒性。但实验过程中发现，单纯换算法不能绕过两个基础问题：

- reward 必须足够密集；
- rollout 必须能在合理长度内产生可解析结果。

因此 DAPO / GSPO 更适合作为 reward 和数据稳定后的 scale-up 方向，而不是当前阶段的首要突破点。

DAPO / GSPO 的价值在于可能更好地处理 off-policy、长序列和 group 内样本选择，但它们不能替代 reward 本身。如果模型输出全都不可解析，算法再复杂也没有有效学习信号。我们的实际判断是：先用 GRPO 把最小闭环跑通，确认 reward 有方差、null/truncated 下降，再考虑切 DAPO/GSPO。

因此这部分探索的结论不是“DAPO/GSPO 无效”，而是“当前瓶颈还没到算法细节，而在数据、prompt、reward 和 stop 条件”。

### 7.5 OPD

OPD 的思路是用更强 teacher 指导 student，尤其适合 Thinking 蒸馏 Thinking。我们分析过：

- 8B Thinking teacher -> 8B Thinking student；
- 30B-A3B Thinking FP8 teacher -> 8B Thinking student；
- teacher/student 2 卡 + 2 卡分配；
- sglang teacher 服务和 student 训练的兼容性。

OPD 的潜在优势是 teacher 可以提供更高质量推理轨迹。但它也存在工程和算力成本，尤其 teacher 长输出会进一步拖慢训练。因此 OPD 后续应优先用于小规模高质量数据蒸馏，而不是直接大规模在线蒸馏。

OPD 方向本质上是在回答另一个问题：如果 SFT 的 CoT 质量不够，能不能用更强 Thinking teacher 产生更自然的推理轨迹。这个方向理论上很有价值，因为它可能同时解决“推理能力”和“格式收束”两个问题。

但实际工程上有三个限制。

第一，teacher 如果也是 Thinking 模型，输出长度会很长，在线蒸馏成本高。

第二，30B-A3B FP8 teacher 和 8B student 架构不同，不能简单走同构 Megatron OPD，需要通过 sglang teacher 服务生成。

第三，只有四张卡时，teacher/student 需要 2+2 分卡，吞吐会更低。

因此 OPD 更适合作为后续高质量数据生成策略：先离线让强 teacher 生成少量高质量、格式严格的样本，再筛选和蒸馏，而不是在提交前做大规模在线训练。

占位：

- `[TensorBoard 占位] GRPO raw_reward / pg_loss / kl_loss 曲线`
- `[TensorBoard 占位] rollout response length / truncated_ratio 曲线`
- `[结果占位] GRPO iter_7 / iter_20 / iter_100 dev eval 对比`
- `[样例占位] RL 前后同一题输出格式对比`

## 8. 关键实验结果与分析

### 8.1 Prompt v5 minimal 的效果

当前最明确的正向结果是：

```text
Qwen3-VL-8B-Thinking + prompt_v5_minimal.txt + 2-step GRPO smoke
dev acc@0.99 = 21.33%
null_ratio = 78%
truncated_ratio = 78%
```

这个结果需要谨慎解读。它说明 v5 minimal prompt 能让 Thinking 模型在一部分样本上完成正确推理并输出合法 tool call，但大多数样本仍然失败在输出终止和格式上。因此，21.33% 更像是 base Thinking 能力被 prompt 激发出来，而不是 RL 已经训练成功。

### 8.2 SFT 下降的原因

SFT 下降主要有三类原因：

第一，训练目标和评测目标不完全一致。若训练数据最后不是严格 tool call，模型学到的输出可能无法被 eval parser 解析。

第二，Thinking 模型的原始 reasoning 分布被破坏。低步数、少数据 SFT 也可能快速改变模型输出习惯，使其不再稳定进行原有推理。

第三，数据难度和测试分布不完全匹配。只有约 5000 条 in-domain 数据时，模型可能记住局部格式或函数分布，但不能泛化到 dev/OOD。

### 8.3 GRPO 暂未稳定正收益的原因

GRPO 的困难不是算法本身不可行，而是当前训练信号不足：

- 多数 group 内 reward 没方差，无法形成优势。
- 大量输出被截断，reward 被压低。
- 16k 长度让 rollout 和 eval 成本上升，限制实验迭代速度。
- 正确样本比例不高，导致有效梯度稀疏。

后续如果继续做 GRPO，优先级应是：

1. 降低 truncated ratio。
2. 增强格式 reward 密度。
3. 保证 eval stop 与 rollout stop 一致。
4. 再扩大训练步数和数据规模。

## 9. 最终方案为何偏向 Prompt Engineering

最终版本偏向 prompt engineering 不是因为训练方向无效，而是由实验约束决定的。

第一，前一天最强可用结果仍然来自 prompt baseline。训练方案在截至提交前还没有稳定超过 prompt baseline 的正向证据。

第二，GRPO 到下午前仍处于调 reward、调长度、调 stop、解决 null/truncated 的阶段，尚未形成可放心提交的稳定 checkpoint。

第三，SFT 多次显示退化风险，尤其 Thinking + SFT 容易损伤原生推理能力。在时间不足时，提交一个不稳定训练模型风险高于提交 prompt-optimized base。

第四，评测环境要求 dev 规模 1 卡 30 分钟内输出。Thinking 长输出模型如果不控制 stop，很容易超时或截断。因此最终方案必须优先保证推理链路稳定。

更完整地说，我们当时面对的是一个三选一决策。

第一种选择是提交 SFT 模型。优点是可能格式更稳定，缺点是多次实验显示 Thinking + SFT 有退化风险，且 dev 分数没有稳定超过 prompt baseline。如果提交 SFT 模型，风险是数学推理能力下降，即使 null 降低也不一定提分。

第二种选择是提交 RL 模型。优点是方向更符合 Thinking 模型，缺点是截至提交前 GRPO 还处在 reward/length/stop 调试阶段。虽然 2-step smoke + v5 prompt 有 21.33% dev 结果，但同时伴随 78% null 和 78% truncated，说明它还不是稳定训练收益。提交未充分验证的 RL checkpoint，风险是 in-domain/OOD 上不稳定。

第三种选择是提交 prompt-optimized Thinking base。优点是最稳、可复现、风险最低；缺点是没有充分利用训练数据。考虑到最终评测只能每天提交、且推理速度和格式稳定性都很重要，这成为当时最理性的工程选择。

因此最终方案可以理解为：

```text
短期提交：prompt engineering 激活 Thinking base，保证可复现和低风险。
中期提升：GRPO/RLVR 用 format + accuracy reward 降低 null/truncated。
长期路线：高质量 teacher 数据 + 难度梯度数据 + RL scale-up。
```

这条路线也符合实验观察：prompt 证明了 base Thinking 有能力，SFT 暴露了强行模仿 CoT 的风险，RL 指出了更自然的优化方向，但 RL 需要更多时间和算力 scale。

最终 prompt engineering 不是“只调 prompt”，而是在数据、SFT、RL 多轮失败分析后得到的保守最优解。它利用了 Thinking 模型原生能力，同时避免在提交前引入不稳定训练权重。

## 10. 不足与反思

### 10.1 时间和算力不足

最大限制是时间和 GPU 数量不足。很多训练只跑了 2、7、20、100 step，数据也主要在几千条级别。对于 RL 来说，这远远不够判断算法上限。

### 10.2 算法探索过多，主线收敛偏晚

我们尝试了 SFT、GRPO、DAPO、GSPO、OPD、prompt baseline、不同数据版本和不同模型版本。探索覆盖面较广，但时间安排有些分散，导致每条路线都没有充分 scale。

更合理的节奏应该是：

1. 先固定 prompt 和 eval 格式。
2. 固定一个主数据版本。
3. 用最小实验确认 reward 有方差。
4. 再扩大 GRPO 步数。

### 10.3 交流偏少，容易闷头苦干

很多问题，例如 tool call 模板注入、SFT 目标是否与 eval 一致、Thinking 是否应该监督 CoT，本可以更早通过讨论收敛。后续类似任务应更频繁同步中间判断，减少无效实验。

### 10.4 没有充分做难度梯度和 OOD 分布建模

因为 base 结果不够稳定，我们没有深入做：

- 数据难度梯度构造；
- OOD prompt 分布猜测；
- 针对错误函数族的定向数据增强；
- 按 null/truncated 类型反向生成训练样本。

这些其实是后续最值得做的方向。

## 11. 后续工作建议

后续如果继续推进，建议按以下优先级。

第一，先解决 eval/rollout stop 一致性。当前训练 rollout 设置了 stop token，但 online eval 中 `stop=None, stop_token_ids=None`，导致 eval 仍然长生成到 16k。这会严重影响速度和 null ratio。

第二，继续优化 reward。重点奖励“早出现合法 tool call”，并对截断和超长输出做更强约束，但不要压制 2k-8k 范围内的正常 Thinking。

第三，做 checkpoint 横向评估。建议把 `iter_0000007`、`iter_0000020`、`iter_0000100` 转为 HF 后，用同一 eval.py 测：

```text
acc@0.99 / null_ratio / truncated_ratio / median_R2 / eval time
```

不要只看 acc，因为 null/truncated 才是当前主要瓶颈。

第四，构造 targeted data。对 dev 中失败样本分类：

- 无 tool call；
- tool call 格式错误；
- 表达式不可 eval；
- 函数族错；
- 参数错；
- 长推理截断。

然后针对每类错误生成训练数据或 reward。

第五，再考虑 scale up。只有当小规模实验中 reward 方差、null ratio、truncated ratio 有改善后，扩大 step 和数据才有意义。

## 12. 可放入汇报的结果占位

### 12.1 Baseline 表格

| 模型 | Prompt | 数据/训练 | dev acc@0.99 | null | truncated | 备注 |
|---|---|---|---:|---:|---:|---|
| Qwen3-VL-8B-Thinking | 原始 prompt | none | `[填]` | `[填]` | `[填]` | baseline |
| Qwen3-VL-8B-Thinking | v5 minimal | none / smoke | 21.33% | 78% | 78% | prompt 有效但长输出严重 |
| Qwen3-VL-8B-Instruct | v3 prompt | SFT 100 | `[填]` | `[填]` | `[填]` | 格式更稳但能力弱 |
| Qwen3-VL-8B-Thinking | cot prompt | SFT 100/300 | `[填]` | `[填]` | `[填]` | CoT SFT 不稳定 |
| Qwen3-VL-8B-Thinking | v5 minimal | GRPO iter_7 | `[填]` | `[填]` | `[填]` | 待 HF eval |

### 12.2 TensorBoard 图占位

- `[图] GRPO raw_reward vs step`
- `[图] GRPO pg_loss / kl_loss vs step`
- `[图] rollout response length vs step`
- `[图] truncated_ratio vs step`
- `[图] SFT loss vs step`
- `[图] 不同实验 dev acc@0.99 对比柱状图`

### 12.3 输出样例占位

成功样例：

```xml
<think>
模型识别奇偶性、周期和幅度，并用参考点验证参数。
</think>
<tool_call>
{"name": "submit_expression", "arguments": {"expression": "0.5 * np.sin(2 * x)"}}
</tool_call>
```

失败样例 1：长 Thinking 后截断。

```text
<think>
... very long reasoning ...
[truncated before tool_call]
```

失败样例 2：有答案但不是合法 tool call。

```text
The answer is 0.5 * np.sin(2 * x).
```

失败样例 3：tool call 字段不规范。

```xml
<tool_call>
{"expression": "0.5 * np.sin(2 * x)"}
</tool_call>
```

## 13. 总结

本项目最终形成的核心判断是：Qwen3-VL-8B-Thinking 已经具备一定符号回归能力，prompt 能显著激活这部分能力；当前主要短板是长输出、截断和最终 tool call 不稳定。SFT 可以学习格式，但容易破坏 Thinking 模型原有推理分布；RL 更符合目标，但需要更密集的 reward、更一致的 stop 设置和更多训练资源。

因此，当前阶段最稳的方案是以 prompt engineering 为提交主线，同时保留 GRPO/RLVR 训练链路作为后续提升方向。后续真正的提升空间在于：降低 null/truncated，把少数能正确完成 tool call 的样本扩展到更多样本，而不是单纯让模型生成更长 CoT。
