本课题面向复杂规律推理的多模态大模型后训练，关注科学发现中的一个核心问题：模型能否从图像、数据点、表格和曲线等多模态观测信息中，自动归纳出背后的数学公式与科学规律。本实训题将以“根据数据点和函数图像进行公式发现”为核心任务，训练具备复杂规律推理能力的多模态大模型。学生需要围绕数据构造、任务设计、后训练方法和评估指标开展实践，例如构造不同类型的函数规律样本，设计从简单函数到组合函数、从干净数据到噪声数据的难度层级，并探索监督微调或强化学习等后训练方式如何提升模型的多步推理与假设迭代能力。

最终方案必须只能基于Qwen3-VL-8B (base/instruct/thinking版本均可）
数据合成和蒸馏允许使用：
Qwen 系列
以上模型可用于数据合成、蒸馏或其他辅助训练的方法，不能用于最终方案。不能借助这些模型的权重（例如使用权重编辑手段）提高最终方案模型性能。禁止调用外部模型API（如GPT, Claude等）辅助训练。

可能的技术路线：


数据增强：
知识蒸馏（knowledge distillation）
从更好的模型蒸馏推理过程，构成微调数据
拒绝采样（rejection sampling）
根据答案，筛出正确的数据
数据重构（reformatted alignment）
对训练数据进行重新组织或格式化，增强模型的表现或适应特定任务。

推理时计算（Inference-time Scaling）：
促使模型进行更长的COT

微调方法：
全参微调（full parameter  fine tuning）
能学到的知识更多
高效微调（parameter efficient fine tuning）
LoRA, Prefix Tuning
遗忘更少、显存更少、速度更快
强化学习（reinforcement learning）
RLHF, PPO, DPO, GRPO


数据集范围：所有测试集数据均包含函数图像、目标均为预测公式
数据语言：英文
训练集
允许使用互联网上公开免费可获取资料或自行合成数据集。对数据集来源和数量不做任何限制。
验证集
公开题目和答案，可自行评测。
共300条数据。
测试集
不公开题目和答案，只公开分数。
测试集数据的文件组织形式与验证集完全相同。
in-domain：和验证集难度类似的任务， 共300条数据 。
out-of-domain：在图像输入、prompt所给信息等方面有一定变化的任务，共300条数据。
测试集分数需要选手提交代码进行评测。每天可提交一次，分数对所有人可见。
评价指标：根据不同的测试数据，每道题的评价指标为正确率（R^2@0.99）。

提交和输出要求
你需要将模型权重提交模型权重路径，如果有修改prompt需要在模型文件夹下构建prompt.txt，评测脚本默认读取。
不能修改评测脚本，不能hack评测脚本，ood评测脚本与所给评测脚本有区别，故必须按照要求提交
我们复现环境和与我们提供的的eval环境一致，为了能及时更新榜单，需保证你的模型在dev集规模的数据时（1卡），能在30分钟内输出结果。 

模型评估（60%）（所有基线以thinking model为准）
验证集高于基线（10分）
in-domain 测试集高于基线（10分）
out-of-domain 测试集高于基线 (10分）
in-domain 测试集得分（12分）
out-of-domain 测试集得分（18分）

测试集得分与正确率换算公式：得分=max(ceil((𝑠_𝑖−𝑏𝑎𝑠𝑒𝑙𝑖𝑛𝑒)/(max⁡(𝑠_j )−𝑏𝑎𝑠𝑒𝑙𝑖𝑛e))"∗该测试集总分,0" )

所有公开数据均存放在/inspire/qb-ilm2/project/26summer-camp-21/public中。不能对该文件夹进行任何修改！！！！！

  data/task/dev：提供dev集数据，方便同学测试
  conda/eval：评测环境
  model：已下载好的可用模型
  scripts：可能会用到的脚本
  convert_megatron_to_hf.sh：用于将slime云联结束的模型转为huggingface格式
  initial.sh：基础环境配置，包括换镜像源、安装一些包
  Miniconda3-latest-Linux-x86_64.sh：miniconda安装包
  training.sh：简单的训练脚本
slime：slime-0.2.4版本
eval.py：dev评测脚本

评测环境说明
  1. 复制/inspire/qb-ilm2/project/26summer-camp-21/public/conda/eval.tar.gz到自有文件夹并解压。
  2. 将eval文件夹软连接到/workspace/conda/eval并conda activate workspace/conda/eval 即可评测
