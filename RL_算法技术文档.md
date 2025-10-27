# Nanochat 强化学习算法技术文档

## 目录
1. [概述](#概述)
2. [算法原理](#算法原理)
3. [系统架构](#系统架构)
4. [实现细节](#实现细节)
5. [数学推导](#数学推导)
6. [代码解析](#代码解析)
7. [超参数配置](#超参数配置)
8. [训练流程](#训练流程)
9. [评估指标](#评估指标)
10. [与其他算法的对比](#与其他算法的对比)
11. [最佳实践](#最佳实践)

---

## 概述

### 1.1 算法定位

Nanochat 的强化学习实现基于简化版的 GRPO (Group Relative Policy Optimization)，但实际上更接近经典的 **REINFORCE** 算法。

**主要文件：**
- **核心实现**: `scripts/chat_rl.py` (332 行)
- **奖励函数**: `tasks/gsm8k.py`
- **采样引擎**: `nanochat/engine.py`

### 1.2 设计哲学

相比于复杂的 PPO/DPO 算法，本实现做了以下简化：

| 简化项 | 传统方法 | 本实现 | 优势 |
|--------|----------|--------|------|
| **信任域约束** | KL 散度正则化 | 无 | 更简单，更快 |
| **重要性采样** | PPO ratio+clip | 无（on-policy） | 稳定性更好 |
| **优势归一化** | Z-score: (r-μ)/σ | 仅中心化: r-μ | 避免除零问题 |
| **参考模型** | 需要冻结副本 | 无 | 节省显存 |

---

## 算法原理

### 2.1 强化学习基本要素

在大语言模型的上下文中，传统 RL 概念被重新映射：

```
┌─────────────────────────────────────────────────────────┐
│  传统 RL           →    LLM RL                          │
├─────────────────────────────────────────────────────────┤
│  状态 (State)      →    用户问题 (Prompt)               │
│  动作 (Action)     →    生成的 Token 序列               │
│  策略 (Policy)     →    语言模型 π_θ(a|s)               │
│  奖励 (Reward)     →    任务评估分数 (0/1)              │
│  优势 (Advantage)  →    相对平均水平的表现              │
└─────────────────────────────────────────────────────────┘
```

### 2.2 REINFORCE 算法

**策略梯度定理：**

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ \sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t|s_t) \cdot A_t \right]
$$

其中：
- $\theta$ : 模型参数
- $\pi_\theta$ : 策略（语言模型）
- $a_t$ : 在时刻 t 的动作（生成的 token）
- $A_t$ : 优势函数
- $\tau$ : 轨迹（完整的生成序列）

**直观理解：**
- 对于高优势的动作 → 增加其对数概率 → 未来更可能采取
- 对于低优势的动作 → 减少其对数概率 → 未来更不可能采取

### 2.3 优势函数设计

**标准定义：**
$$
A(s, a) = Q(s, a) - V(s)
$$

**本实现的简化版：**
$$
A_i = r_i - \mu
$$

其中：
- $r_i$ : 第 i 个样本的奖励
- $\mu = \frac{1}{N}\sum_{i=1}^N r_i$ : 批次内的平均奖励

**示例计算：**

假设生成 4 个样本：

| 样本 | 答案正确性 | 奖励 $r_i$ | 优势 $A_i$ | 含义 |
|------|-----------|-----------|-----------|------|
| 1 | ✅ 正确 | 1.0 | +0.75 | 远超平均，大幅增强 |
| 2 | ❌ 错误 | 0.0 | -0.25 | 低于平均，轻微削弱 |
| 3 | ❌ 错误 | 0.0 | -0.25 | 低于平均，轻微削弱 |
| 4 | ❌ 错误 | 0.0 | -0.25 | 低于平均，轻微削弱 |

平均奖励: $\mu = 0.25$

---

## 系统架构

### 3.1 整体流程图

```
┌─────────────────────────────────────────────────────────────┐
│                    训练循环 (每个 step)                      │
└───────────────────────┬─────────────────────────────────────┘
                        │
        ┌───────────────┴───────────────┐
        ▼                               ▼
┌──────────────┐              ┌──────────────────┐
│ 采样阶段      │              │ 优化阶段          │
│ (Rollout)    │              │ (Optimization)   │
└──────┬───────┘              └────────┬─────────┘
       │                               │
       ▼                               ▼
┌─────────────────────────────────────────────────┐
│  1. 数据采样                                    │
│     - 从训练集选择问题                          │
│     - examples_per_step = 16 (并行)             │
└─────────────────┬───────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────┐
│  2. 批量生成 (Engine)                           │
│     - 每个问题生成 num_samples=16 个答案        │
│     - 使用 temperature=1.0 的随机采样           │
│     - KV cache 优化推理速度                     │
└─────────────────┬───────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────┐
│  3. 奖励计算 (GSM8K.reward)                     │
│     - 提取答案中的数字                          │
│     - 与标准答案比对                            │
│     - 返回 0.0 (错误) 或 1.0 (正确)             │
└─────────────────┬───────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────┐
│  4. 优势计算                                    │
│     - advantages = rewards - rewards.mean()    │
│     - 中心化但不标准化                          │
└─────────────────┬───────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────┐
│  5. 策略梯度计算                                │
│     - 前向传播获取 log probabilities            │
│     - 计算加权和: Σ(log_p * advantage)          │
│     - 反向传播梯度                              │
└─────────────────┬───────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────┐
│  6. 参数更新                                    │
│     - 学习率线性衰减                            │
│     - 多优化器更新 (Muon + AdamW)               │
└─────────────────────────────────────────────────┘
```

### 3.2 分布式训练架构

```
┌──────────────────────────────────────────────────┐
│              8 GPUs DDP Training                 │
└────────┬────────┬────────┬────────┬──────────────┘
         │        │        │        │
    ┌────▼───┐┌──▼────┐┌──▼────┐┌──▼────┐
    │ Rank 0 ││Rank 1 ││Rank 2 ││Rank 3 │  ...
    └────┬───┘└───┬───┘└───┬───┘└───┬───┘
         │        │        │        │
         │   各自处理不同的训练样本    │
         │   (example_idx 交错分配)   │
         │                           │
         └───────────┬───────────────┘
                     │
                ┌────▼─────┐
                │AllReduce │  ← 聚合梯度
                └────┬─────┘
                     │
                ┌────▼─────┐
                │Sync Step │  ← 同步参数更新
                └──────────┘
```

---

## 实现细节

### 4.1 采样生成器 (Rollout Generator)

**位置**: `chat_rl.py:78-140`

**功能**: 无限生成训练批次的生成器函数

```python
@torch.no_grad()
def get_batch():
    """
    生成器函数，不断产生训练批次
    每次 yield 一个 (sequences, inputs, targets, rewards, advantages) 元组
    """
    assistant_end = tokenizer.encode_special("<|assistant_end|>")

    # 每个 rank 处理不同的样本索引（DDP）
    rank_indices = range(ddp_rank, len(train_task), ddp_world_size)

    for example_idx in itertools.cycle(rank_indices):
        # 1. 获取对话数据
        conversation = train_task[example_idx]

        # 2. 准备补全（删除最后的 Assistant 消息，只保留开始标记）
        tokens = tokenizer.render_for_completion(conversation)
        prefix_length = len(tokens)

        # 3. 批量生成多个样本（避免 OOM）
        model.eval()
        generated_token_sequences = []
        masks = []

        num_sampling_steps = num_samples // device_batch_size
        for sampling_step in range(num_sampling_steps):
            # 确保每个采样步骤有不同的随机种子
            seed = hash((step, example_idx, sampling_step)) & 0x7FFFFFFF

            with autocast_ctx:
                seqs, msks = engine.generate_batch(
                    tokens,
                    num_samples=device_batch_size,
                    max_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    seed=seed,
                )
            generated_token_sequences.extend(seqs)
            masks.extend(msks)

        # 4. 计算每个样本的奖励
        rewards = []
        for sample_tokens in generated_token_sequences:
            generated_tokens = sample_tokens[prefix_length:]
            generated_text = tokenizer.decode(generated_tokens)
            reward = train_task.reward(conversation, generated_text)
            rewards.append(reward)

        # 5. 填充序列到相同长度
        max_length = max(len(seq) for seq in generated_token_sequences)
        padded_sequences = [
            seq + [assistant_end] * (max_length - len(seq))
            for seq in generated_token_sequences
        ]
        padded_masks = [
            mask + [0] * (max_length - len(mask))
            for mask in masks
        ]

        # 6. 转换为 PyTorch 张量
        ids = torch.tensor(padded_sequences, dtype=torch.long, device=device)
        mask_ids = torch.tensor(padded_masks, dtype=torch.long, device=device)

        # 7. 生成自回归输入和目标
        inputs = ids[:, :-1]  # (B, T)
        targets = ids[:, 1:].clone()
        targets[mask_ids[:, 1:] == 0] = -1  # ignore_index

        # 8. 计算优势
        rewards = torch.tensor(rewards, dtype=torch.float, device=device)
        mu = rewards.mean()
        advantages = rewards - mu

        yield generated_token_sequences, inputs, targets, rewards, advantages
```

**关键设计点：**

1. **循环生成器**: 使用 `itertools.cycle()` 无限循环遍历数据集
2. **DDP 友好**: 每个 rank 处理不同的样本，避免重复
3. **批量采样**: 分多次生成以避免显存溢出
4. **确定性随机**: 使用 `hash((step, example_idx, sampling_step))` 保证可复现
5. **Mask 机制**:
   - `mask=1`: 模型采样的 token（需要训练）
   - `mask=0`: 强制注入的 token（prompt、工具输出，不训练）

### 4.2 奖励函数实现

**位置**: `tasks/gsm8k.py:110-117`

```python
def reward(self, conversation, assistant_response):
    """
    计算奖励值

    Args:
        conversation: 包含标准答案的对话
        assistant_response: 模型生成的回答

    Returns:
        float: 0.0 (错误) 或 1.0 (正确)
    """
    is_correct = self.evaluate(conversation, assistant_response)
    return float(is_correct)

def evaluate(self, conversation, assistant_response):
    """
    评估答案正确性

    核心逻辑:
    1. 从 conversation 中提取标准答案
    2. 从 assistant_response 中提取预测答案
    3. 比较两者是否相等
    """
    # 提取标准答案
    assistant_message = conversation['messages'][-1]
    last_text_part = assistant_message['content'][-1]['text']
    ref_num = extract_answer(last_text_part)  # 使用正则提取 #### 后的数字

    # 提取预测答案
    pred_num = extract_answer(assistant_response)

    # 比较
    is_correct = int(pred_num == ref_num)
    return is_correct

def extract_answer(completion):
    """
    使用正则表达式提取答案

    GSM8K 格式: "推理过程... #### 42"
    """
    GSM_RE = re.compile(r"#### (\-?[0-9\.\,]+)")
    match = GSM_RE.search(completion)
    if match:
        match_str = match.group(1).strip()
        match_str = match_str.replace(",", "")  # 移除千位分隔符
        return match_str
    return None
```

**奖励稀疏性问题：**

GSM8K 的奖励是**稀疏**的（0 或 1），这对 RL 是一个挑战：
- 初期：大部分样本得 0 分 → 优势几乎都是负值
- 后期：正确率提高 → 优势分布更均衡

**可能的改进方向：**
1. **密集奖励**: 根据推理步骤的正确性给予部分奖励
2. **格式奖励**: 即使答案错误，也奖励正确的格式
3. **过程奖励**: 使用 PRM (Process Reward Model) 评估中间步骤

### 4.3 策略梯度计算

**位置**: `chat_rl.py:259-270`

```python
# 对每个 device_batch_size 大小的子批次
for pass_idx in range(num_passes):
    # 1. 取出当前批次
    b0, b1 = pass_idx * device_batch_size, (pass_idx + 1) * device_batch_size
    inputs = inputs_all[b0:b1]      # (B, T)
    targets = targets_all[b0:b1]    # (B, T)
    rewards = rewards_all[b0:b1]    # (B,)
    advantages = advantages_all[b0:b1]  # (B,)

    # 2. 计算对数概率
    # model 返回的是 NLL (Negative Log-Likelihood)
    with autocast_ctx:
        nll = model(inputs, targets, loss_reduction='none')  # (B*T,)
        logp = -nll.view_as(inputs)  # (B, T), 转回对数概率

    # 3. 计算策略梯度目标
    # logp: (B, T) - 每个 token 的对数概率
    # advantages: (B,) -> (B, 1) -> 广播到 (B, T)
    # 结果: 每个 token 都被相同的优势加权
    pg_obj = (logp * advantages.unsqueeze(-1)).sum()

    # 4. 归一化
    num_valid = (targets >= 0).sum().clamp(min=1)  # 统计有效 token 数
    pg_obj = pg_obj / (num_valid * num_passes * examples_per_rank)

    # 5. 转换为损失（梯度上升 → 梯度下降）
    loss = -pg_obj

    # 6. 反向传播（累积梯度）
    loss.backward()
```

**数学细节：**

对于一个序列，策略梯度为：

$$
\nabla_\theta J = \frac{1}{T} \sum_{t=1}^T \nabla_\theta \log \pi_\theta(a_t | s_t) \cdot A
$$

在代码中：
- `logp[t]` = $\log \pi_\theta(a_t | s_t)$
- `advantages` = $A$ (对整个序列恒定)
- `sum()` = $\sum_{t=1}^T$
- 除以 `num_valid` = $\frac{1}{T}$ 归一化

**为什么优势对所有 token 相同？**

这是 **序列级 RL** 的特点：
- 整个序列得到一个奖励（答案对或错）
- 优势应用于生成这个序列的所有 token
- 相当于说："这些 token 组合导致了好/坏的结果"

**Mask 的作用：**

```python
targets[mask_ids[:, 1:] == 0] = -1  # ignore_index
```

设置 `targets=-1` 的位置在计算损失时会被忽略，包括：
1. **Prompt tokens**: 不应该改变输入部分
2. **工具使用 tokens**: 计算器输出是强制的，不应训练

### 4.4 参数更新策略

**位置**: `chat_rl.py:190-304`

```python
# ===== 初始化优化器 =====
optimizers = model.setup_optimizers(
    unembedding_lr=0.004,   # lm_head (输出层)
    embedding_lr=0.2,       # wte (词嵌入)
    matrix_lr=0.02,         # 其他权重矩阵
    weight_decay=0.0,       # 无权重衰减
)

# ===== 设置初始学习率 =====
init_lr_frac = 0.05  # 从 5% 的学习率开始
for opt in optimizers:
    for group in opt.param_groups:
        group["lr"] = group["lr"] * init_lr_frac
        group["initial_lr"] = group["lr"]

# ===== 学习率调度器 =====
def get_lr_multiplier(it):
    """线性衰减到 0"""
    return 1.0 - it / num_steps

# ===== 训练循环中更新 =====
for step in range(num_steps):
    # ... 采样和梯度计算 ...

    # 更新学习率
    lrm = get_lr_multiplier(step)
    for opt in optimizers:
        for group in opt.param_groups:
            group["lr"] = group["initial_lr"] * lrm

    # 执行参数更新
    for opt in optimizers:
        opt.step()

    # 清空梯度
    model.zero_grad(set_to_none=True)
```

**学习率调度可视化：**

```
Learning Rate Multiplier
1.0 │●
    │ ●
0.8 │  ●
    │   ●
0.6 │    ●
    │     ●
0.4 │      ●
    │       ●
0.2 │        ●
    │         ●
0.0 │          ●
    └────────────────→
    0        num_steps
```

**不同参数的实际学习率：**

| 参数类型 | Base LR | Init (×0.05) | Final (×0.0) |
|---------|---------|--------------|--------------|
| Embedding | 0.200 | 0.010 | 0.000 |
| Matrix | 0.020 | 0.001 | 0.000 |
| Unembedding | 0.004 | 0.0002 | 0.000 |

**为什么使用不同的学习率？**
1. **Embedding 更大**: 嵌入层更新频繁，需要更激进的学习
2. **Unembedding 更小**: 输出层直接影响生成，需要更谨慎

---

## 数学推导

### 5.1 策略梯度定理推导

**目标**: 最大化期望回报

$$
J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta}[R(\tau)]
$$

其中 $\tau = (s_0, a_0, s_1, a_1, ..., s_T, a_T)$ 是轨迹。

**梯度计算：**

$$
\begin{align}
\nabla_\theta J(\theta)
&= \nabla_\theta \int \pi_\theta(\tau) R(\tau) d\tau \\
&= \int \nabla_\theta \pi_\theta(\tau) R(\tau) d\tau \\
&= \int \pi_\theta(\tau) \frac{\nabla_\theta \pi_\theta(\tau)}{\pi_\theta(\tau)} R(\tau) d\tau \\
&= \int \pi_\theta(\tau) \nabla_\theta \log \pi_\theta(\tau) R(\tau) d\tau \\
&= \mathbb{E}_{\tau \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(\tau) R(\tau)]
\end{align}
$$

使用 $\nabla \log f = \frac{\nabla f}{f}$ 的性质（对数导数技巧）。

**序列分解：**

$$
\pi_\theta(\tau) = \prod_{t=0}^T \pi_\theta(a_t | s_t)
$$

因此：

$$
\log \pi_\theta(\tau) = \sum_{t=0}^T \log \pi_\theta(a_t | s_t)
$$

$$
\nabla_\theta \log \pi_\theta(\tau) = \sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t | s_t)
$$

**最终形式：**

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim \pi_\theta} \left[ \sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t|s_t) \cdot R(\tau) \right]
$$

### 5.2 优势函数的引入

用 $R(\tau)$ 作为权重会有高方差问题。引入基线 (baseline)：

$$
\nabla_\theta J(\theta) = \mathbb{E}_{\tau} \left[ \sum_{t=0}^T \nabla_\theta \log \pi_\theta(a_t|s_t) \cdot (R(\tau) - b) \right]
$$

可以证明，基线 $b$ 不影响梯度的期望值（无偏性），但可以减少方差。

**最优基线**: 平均回报 $b = \mathbb{E}[R(\tau)]$

在本实现中：

$$
b = \mu = \frac{1}{N} \sum_{i=1}^N r_i
$$

因此优势为：

$$
A_i = r_i - \mu
$$

### 5.3 在 LLM 中的具体化

对于语言模型，"动作"是生成的 token，"状态"是前缀序列：

$$
\pi_\theta(a_t | s_t) = \text{Softmax}(f_\theta(s_t))_{a_t}
$$

其中 $f_\theta(s_t)$ 是模型的 logits。

**对数概率：**

$$
\log \pi_\theta(a_t | s_t) = \log \text{Softmax}(f_\theta(s_t))_{a_t}
$$

这正是交叉熵损失的负数（NLL 的负数）。

**代码对应：**

```python
nll = model(inputs, targets, loss_reduction='none')  # 负对数似然
logp = -nll  # 对数概率
```

### 5.4 梯度计算

损失函数（负的目标函数）：

$$
L(\theta) = -\frac{1}{N \cdot T} \sum_{i=1}^N \sum_{t=1}^T \log \pi_\theta(a_t^{(i)} | s_t^{(i)}) \cdot A_i
$$

梯度：

$$
\nabla_\theta L(\theta) = -\frac{1}{N \cdot T} \sum_{i=1}^N \sum_{t=1}^T \nabla_\theta \log \pi_\theta(a_t^{(i)} | s_t^{(i)}) \cdot A_i
$$

PyTorch 的 `backward()` 自动计算这个梯度。

---

## 代码解析

### 6.1 主训练循环

**位置**: `chat_rl.py:216-322`

```python
batch_iterator = get_batch()  # 初始化生成器

for step in range(num_steps):

    # ========== 1. 定期评估 ==========
    if step % eval_every == 0:
        model.eval()
        passk = torch.zeros(device_batch_size, device=device)

        with autocast_ctx:
            records_iter = run_gsm8k_eval(
                val_task, tokenizer, engine,
                num_samples=device_batch_size,
                max_examples=eval_examples,
                temperature=1.0
            )
            records = list(records_iter)

        # 计算 Pass@K
        for k in range(1, device_batch_size + 1):
            passk[k - 1] = sum(
                any(o["is_correct"] for o in r["outcomes"][:k])
                for r in records
            )

        # DDP 聚合
        num_records = torch.tensor(len(records), dtype=torch.long, device=device)
        if ddp:
            dist.all_reduce(num_records, op=dist.ReduceOp.SUM)
            dist.all_reduce(passk, op=dist.ReduceOp.SUM)

        passk = passk / num_records.item()

        # 记录到 wandb
        log_passk = {f"pass@{k}": passk[k - 1].item() for k in range(1, device_batch_size + 1)}
        wandb_run.log({"step": step, **log_passk})

    # ========== 2. 梯度累积循环 ==========
    rewards_list = []
    sequence_lengths = []

    for example_step in range(examples_per_rank):
        # 获取一个样本的所有生成结果
        sequences_all, inputs_all, targets_all, rewards_all, advantages_all = next(batch_iterator)

        model.train()

        # 分批处理以避免 OOM
        num_passes = inputs_all.size(0) // device_batch_size
        for pass_idx in range(num_passes):
            b0, b1 = pass_idx * device_batch_size, (pass_idx + 1) * device_batch_size
            inputs = inputs_all[b0:b1]
            targets = targets_all[b0:b1]
            advantages = advantages_all[b0:b1]

            # 前向传播
            with autocast_ctx:
                logp = -model(inputs, targets, loss_reduction='none').view_as(inputs)

            # 策略梯度
            pg_obj = (logp * advantages.unsqueeze(-1)).sum()
            num_valid = (targets >= 0).sum().clamp(min=1)
            pg_obj = pg_obj / (num_valid * num_passes * examples_per_rank)

            # 反向传播
            loss = -pg_obj
            loss.backward()

        # 记录统计信息
        rewards_list.append(rewards_all.mean().item())
        sequence_lengths.extend(len(seq) for seq in sequences_all)

    # ========== 3. 聚合统计信息 ==========
    mean_reward = sum(rewards_list) / len(rewards_list)
    mean_sequence_length = sum(sequence_lengths) / len(sequence_lengths)

    if ddp:
        mean_reward_tensor = torch.tensor(mean_reward, dtype=torch.float, device=device)
        mean_sequence_length_tensor = torch.tensor(mean_sequence_length, dtype=torch.float, device=device)
        dist.all_reduce(mean_reward_tensor, op=dist.ReduceOp.AVG)
        dist.all_reduce(mean_sequence_length_tensor, op=dist.ReduceOp.AVG)
        mean_reward = mean_reward_tensor.item()
        mean_sequence_length = mean_sequence_length_tensor.item()

    wandb_run.log({
        "step": step,
        "reward": mean_reward,
        "sequence_length": mean_sequence_length,
    })

    # ========== 4. 更新参数 ==========
    lrm = get_lr_multiplier(step)
    for opt in optimizers:
        for group in opt.param_groups:
            group["lr"] = group["initial_lr"] * lrm
        opt.step()

    model.zero_grad(set_to_none=True)

    # ========== 5. 保存检查点 ==========
    if master_process and ((step > 0 and step % save_every == 0) or step == num_steps - 1):
        checkpoint_dir = os.path.join(base_dir, "chatrl_checkpoints", model_tag)
        save_checkpoint(
            checkpoint_dir,
            step,
            model.state_dict(),
            None,  # 不保存优化器状态
            {"model_config": model.config.__dict__}
        )
```

### 6.2 评估函数

**位置**: `chat_rl.py:144-185`

```python
def run_gsm8k_eval(task, tokenizer, engine,
                   max_examples=None,
                   num_samples=1,
                   max_completion_tokens=256,
                   temperature=0.0,
                   top_k=50):
    """
    评估 GSM8K 任务，返回评估记录的生成器

    在分布式设置中，所有 rank 协作但不自动聚合结果
    聚合由调用者负责
    """
    max_examples = min(max_examples, len(task)) if max_examples is not None else len(task)

    # 每个 rank 处理不同的样本
    for idx in range(ddp_rank, max_examples, ddp_world_size):
        conversation = task[idx]
        tokens = tokenizer.render_for_completion(conversation)
        prefix_length = len(tokens)

        # 生成 k 个样本
        generated_token_sequences, masks = engine.generate_batch(
            tokens,
            num_samples=num_samples,
            max_tokens=max_completion_tokens,
            temperature=temperature,
            top_k=top_k
        )

        # 检查每个样本的正确性
        outcomes = []
        for sample_tokens in generated_token_sequences:
            generated_tokens = sample_tokens[prefix_length:]
            generated_text = tokenizer.decode(generated_tokens)
            is_correct = task.evaluate(conversation, generated_text)
            outcomes.append({"is_correct": is_correct})

        record = {
            "idx": idx,
            "outcomes": outcomes,
        }
        yield record
```

**Pass@K 计算逻辑：**

```python
for k in range(1, device_batch_size + 1):
    passk[k - 1] = sum(
        any(o["is_correct"] for o in r["outcomes"][:k])
        for r in records
    )
```

解释：
- 对每个问题，取前 k 个生成结果
- 如果至少有一个正确 → 计为成功
- 统计所有问题的成功率

### 6.3 工具使用机制

**位置**: `nanochat/engine.py:245-261`

语言模型可以调用计算器工具来辅助数学推理：

```python
# 特殊 token
python_start = tokenizer.encode_special("<|python_start|>")
python_end = tokenizer.encode_special("<|python_end|>")
output_start = tokenizer.encode_special("<|output_start|>")
output_end = tokenizer.encode_special("<|output_end|>")

# 状态机
if next_token == python_start:
    state.in_python_block = True
    state.python_expr_tokens = []

elif next_token == python_end and state.in_python_block:
    state.in_python_block = False

    if state.python_expr_tokens:
        # 解码表达式
        expr = tokenizer.decode(state.python_expr_tokens)

        # 安全执行
        result = use_calculator(expr)

        if result is not None:
            # 强制注入结果 token
            result_tokens = tokenizer.encode(str(result))
            state.forced_tokens.append(output_start)
            state.forced_tokens.extend(result_tokens)
            state.forced_tokens.append(output_end)

    state.python_expr_tokens = []

elif state.in_python_block:
    state.python_expr_tokens.append(next_token)
```

**工具使用流程示例：**

```
模型生成: "First calculate <|python_start|>12/60<|python_end|>"
                                           ↓
                            解码: "12/60"
                                           ↓
                            执行: eval("12/60") = 0.2
                                           ↓
                            编码: "0.2"
                                           ↓
强制注入: "<|output_start|>0.2<|output_end|>"
```

**为什么工具 token 不参与训练？**

```python
# 在 get_batch() 中
masks.extend(masks_batch)  # mask=0 for forced tokens

# 在训练循环中
targets[mask_ids[:, 1:] == 0] = -1  # ignore these tokens
```

这些 token 是确定性的（非采样的），不应该影响策略学习。

---

## 超参数配置

### 7.1 完整超参数表

**位置**: `chat_rl.py:31-50`

```python
# ===== 基本配置 =====
run = "dummy"                    # WandB 运行名称
source = "sft"                   # 模型来源: "mid" 或 "sft"
dtype = "bfloat16"               # 混合精度类型

# ===== 采样配置 =====
device_batch_size = 8            # 单次前向传播的最大批量大小
examples_per_step = 16           # 每步使用的样本数（跨所有 rank）
num_samples = 16                 # 每个问题生成的答案数
max_new_tokens = 256             # 每个答案的最大长度
temperature = 1.0                # 采样温度
top_k = 50                       # Top-K 采样

# ===== 优化器配置 =====
unembedding_lr = 0.004           # lm_head 学习率
embedding_lr = 0.2               # wte 学习率
matrix_lr = 0.02                 # 权重矩阵学习率
weight_decay = 0.0               # 权重衰减
init_lr_frac = 0.05              # 初始学习率比例

# ===== 训练配置 =====
num_epochs = 1                   # 数据集遍历次数
save_every = 60                  # 保存检查点的频率（步数）
eval_every = 60                  # 评估频率（步数）
eval_examples = 400              # 评估时使用的样本数
```

### 7.2 超参数影响分析

| 超参数 | 值 | 影响 | 调整建议 |
|--------|-----|------|---------|
| **num_samples** | 16 | 每个问题的探索程度 | ↑ 增加多样性，但降低效率 |
| **temperature** | 1.0 | 采样随机性 | ↓ 减少可提高稳定性 |
| **examples_per_step** | 16 | 批量大小（有效） | ↑ 增加可稳定梯度 |
| **matrix_lr** | 0.02 | 参数更新速度 | 需要根据收敛情况调整 |
| **init_lr_frac** | 0.05 | 初始谨慎程度 | ↓ 减少可加速但可能不稳定 |
| **top_k** | 50 | 采样空间大小 | ↑ 增加可提高多样性 |

### 7.3 计算资源需求

**单步计算量：**

```
总序列数 = examples_per_step × num_samples
         = 16 × 16
         = 256 sequences/step

前向传播次数 (采样) = 256 / device_batch_size
                     = 256 / 8
                     = 32 次

前向传播次数 (训练) = 256 / device_batch_size
                     = 32 次

每步总前向传播 ≈ 64 次
```

**显存需求（估算）：**

假设模型 500M 参数，序列长度 512：

```
模型参数: 500M × 2 bytes (bf16) = 1 GB
优化器状态: 500M × 8 bytes (2 moments) = 4 GB
激活值 (batch=8, seq=512): ~2 GB
KV cache (batch=8, seq=512): ~1 GB
-------------------------------------------------
单 GPU 总需求: ~8 GB

推荐配置: 8 × A100 (40GB) 或 8 × H100 (80GB)
```

---

## 训练流程

### 8.1 启动命令

**单 GPU：**
```bash
python -m scripts.chat_rl
```

**多 GPU (推荐)：**
```bash
torchrun --standalone --nproc_per_node=8 -m scripts.chat_rl -- --run=my_experiment
```

**自定义配置：**
```bash
torchrun --standalone --nproc_per_node=8 -m scripts.chat_rl -- \
    --run=high_lr_experiment \
    --matrix_lr=0.05 \
    --num_samples=32 \
    --temperature=1.2
```

### 8.2 训练阶段

```
┌──────────────────────────────────────────────────────┐
│ 阶段 0: 初始化                                        │
│ - 加载 SFT 模型                                       │
│ - 初始化优化器（低学习率开始）                         │
│ - 设置分布式训练                                      │
└────────────────────┬─────────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────────────────┐
│ 阶段 1: 探索期 (Step 0-100)                          │
│ - 模型探索不同的解题策略                              │
│ - 奖励可能很低且不稳定                                │
│ - Pass@1 可能在 10-30%                               │
└────────────────────┬─────────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────────────────┐
│ 阶段 2: 优化期 (Step 100-300)                        │
│ - 模型逐渐聚焦于有效策略                              │
│ - 奖励稳步提升                                        │
│ - Pass@1 提升到 40-60%                               │
└────────────────────┬─────────────────────────────────┘
                     │
                     ▼
┌──────────────────────────────────────────────────────┐
│ 阶段 3: 收敛期 (Step 300-end)                        │
│ - 性能趋于稳定                                        │
│ - 学习率衰减到 0                                      │
│ - Pass@1 可能达到 60-70%                             │
└──────────────────────────────────────────────────────┘
```

### 8.3 典型训练曲线

**奖励曲线：**

```
Mean Reward
1.0 │                           ┌─────────
    │                      ┌────┘
0.8 │                 ┌────┘
    │            ┌────┘
0.6 │       ┌────┘
    │   ┌───┘
0.4 │┌──┘
    │●
0.2 │
    │
0.0 │
    └─────────────────────────────────────→
    0      100     200     300     400  steps
```

**Pass@K 曲线：**

```
Pass@K
1.0 │
    │                 ●●●●●●  Pass@16
0.8 │              ●●●
    │           ●●●
0.6 │        ●●●           ●●●●●●  Pass@4
    │     ●●●           ●●●
0.4 │  ●●●          ●●●
    │●●●        ●●●            ●●●●  Pass@1
0.2 │       ●●●
    │  ●●●●
0.0 │●●
    └─────────────────────────────────────→
    0      100     200     300     400  steps
```

### 8.4 检查点保存

**保存策略：**
- 每 60 步保存一次
- 最后一步必定保存
- 只保存模型权重，不保存优化器状态（节省空间）

**文件结构：**
```
chatrl_checkpoints/
└── d20/                    # 模型深度标识
    ├── step_060.pt
    ├── step_120.pt
    ├── step_180.pt
    └── ...
```

**加载检查点：**
```python
from nanochat.checkpoint_manager import load_model

model, tokenizer, meta = load_model("chatrl", device, phase="eval")
```

---

## 评估指标

### 9.1 Pass@K

**定义：**

Pass@K 衡量生成 K 个答案时，至少有一个正确的概率。

$$
\text{Pass@K} = \frac{1}{N} \sum_{i=1}^N \mathbb{1}\left[ \exists j \in [1, K] : \text{answer}_j^{(i)} \text{ is correct} \right]
$$

**解释：**
- Pass@1: 单次生成的正确率（最重要）
- Pass@4: 生成 4 次有 1 次正确的概率
- Pass@16: 生成 16 次有 1 次正确的概率

**实际意义：**

| 指标 | 场景 | 用户体验 |
|------|------|---------|
| Pass@1 = 0.6 | 用户直接采用第一个答案 | 60% 的问题一次解决 |
| Pass@4 = 0.8 | 用户愿意看 4 个答案 | 80% 的问题能找到正确答案 |
| Pass@16 = 0.9 | 批量生成后筛选 | 90% 的问题可解 |

### 9.2 平均奖励

**定义：**

$$
\bar{R} = \frac{1}{N \times K} \sum_{i=1}^N \sum_{j=1}^K r_j^{(i)}
$$

其中：
- N: 问题数量
- K: 每个问题的样本数

**与 Pass@1 的关系：**

当 K=1 时，平均奖励 = Pass@1

当 K>1 时，平均奖励 ≤ Pass@K

### 9.3 序列长度

**监控意义：**

```python
mean_sequence_length = sum(sequence_lengths) / len(sequence_lengths)
```

**异常检测：**
- **过短** (< 50 tokens): 模型可能学会了"偷懒"，直接输出简短但错误的答案
- **过长** (> 500 tokens): 模型可能陷入重复或无意义的生成
- **理想范围**: 100-300 tokens（取决于问题复杂度）

### 9.4 WandB 记录

**每步记录：**
```python
wandb_run.log({
    "step": step,
    "reward": mean_reward,
    "sequence_length": mean_sequence_length,
    "lrm": lrm,  # 学习率乘数
})
```

**评估步记录：**
```python
wandb_run.log({
    "step": step,
    "pass@1": passk[0].item(),
    "pass@2": passk[1].item(),
    "pass@4": passk[3].item(),
    "pass@8": passk[7].item(),
    "pass@16": passk[15].item(),
})
```

---

## 与其他算法的对比

### 10.1 算法对比表

| 特性 | 本实现 (REINFORCE) | PPO | DPO | GRPO |
|------|-------------------|-----|-----|------|
| **参考模型** | ❌ 不需要 | ✅ 需要 | ✅ 需要 | ✅ 需要 |
| **奖励模型** | ❌ 不需要（直接验证） | ✅ 需要 | ✅ 需要（隐式） | ❌ 不需要 |
| **KL 正则化** | ❌ 无 | ✅ 有 | ✅ 有（隐式） | ✅ 有 |
| **重要性采样** | ❌ On-policy | ✅ Off-policy | ✅ Off-policy | ❌ On-policy |
| **裁剪机制** | ❌ 无 | ✅ 有 | ❌ 无 | ✅ 有 |
| **实现复杂度** | ⭐ 简单 | ⭐⭐⭐ 复杂 | ⭐⭐ 中等 | ⭐⭐ 中等 |
| **显存需求** | ⭐ 低 | ⭐⭐⭐ 高 | ⭐⭐ 中 | ⭐⭐ 中 |
| **训练稳定性** | ⭐⭐ 中 | ⭐⭐⭐ 高 | ⭐⭐⭐ 高 | ⭐⭐⭐ 高 |
| **适用场景** | 稀疏奖励任务 | 通用对话 | 偏好学习 | 代码/数学 |

### 10.2 详细对比

#### 10.2.1 REINFORCE (本实现)

**优点：**
- 实现简单（~300 行核心代码）
- 显存需求低（无需参考模型）
- 适合有明确对错的任务（GSM8K、HumanEval）

**缺点：**
- 高方差（即使有基线）
- 可能不稳定
- 容易导致模式坍塌

**适用场景：**
- 数学推理
- 代码生成
- 逻辑问题求解

#### 10.2.2 PPO (Proximal Policy Optimization)

**公式：**

$$
L^{PPO}(\theta) = \mathbb{E}_t \left[ \min(r_t(\theta) A_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) A_t) \right]
$$

其中 $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)}$

**优点：**
- 训练稳定
- 通用性强
- 业界标准（ChatGPT 使用）

**缺点：**
- 实现复杂
- 需要参考模型（2× 显存）
- 超参数敏感

#### 10.2.3 DPO (Direct Preference Optimization)

**公式：**

$$
L^{DPO}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( \beta \log \frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)} \right) \right]
$$

**优点：**
- 无需奖励模型
- 训练稳定
- 数学上优雅

**缺点：**
- 需要成对偏好数据
- 仍需参考模型
- 不适合有客观答案的任务

#### 10.2.4 GRPO (Group Relative Policy Optimization)

**公式（完整版）：**

$$
L^{GRPO}(\theta) = -\mathbb{E} \left[ \min(r_t(\theta) \tilde{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon) \tilde{A}_t) - \beta \cdot \text{KL}(\pi_\theta || \pi_{ref}) \right]
$$

其中 $\tilde{A}_t = \frac{R - \mu_R}{\sigma_R}$ (group-wise normalization)

**本实现的简化：**
- 移除 $r_t(\theta)$ 和 clip（on-policy）
- 移除 KL 项（无参考模型）
- 简化归一化（仅中心化）

### 10.3 何时使用哪种算法

```
┌────────────────────────────────────────────────────┐
│               算法选择决策树                        │
└────────────────┬───────────────────────────────────┘
                 │
      ┌──────────┴──────────┐
      │                     │
   有客观答案？          无客观答案
      │                     │
    YES                    NO
      │                     │
      ▼                     ▼
┌─────────────┐      ┌─────────────┐
│ REINFORCE   │      │ 有偏好数据？ │
│ 或 GRPO     │      └──────┬──────┘
└─────────────┘             │
                   ┌────────┴────────┐
                  YES               NO
                   │                 │
                   ▼                 ▼
            ┌────────────┐    ┌────────────┐
            │    DPO     │    │    PPO     │
            └────────────┘    └────────────┘

示例：
- 数学题 → REINFORCE
- 代码生成 → GRPO
- 对话风格 → DPO
- 通用助手 → PPO
```

---

## 最佳实践

### 11.1 超参数调优

**推荐调优顺序：**

1. **先确定采样配置**
   ```python
   num_samples = 16      # 从 8 开始，逐步增加到 32
   temperature = 1.0     # 保持 1.0（探索性任务）
   ```

2. **然后调整学习率**
   ```python
   matrix_lr = 0.02      # 主要调这个
   # 尝试: 0.01, 0.02, 0.05
   ```

3. **最后优化批量大小**
   ```python
   examples_per_step = 16  # 根据显存调整
   # 越大越稳定，但速度越慢
   ```

**调优技巧：**

| 现象 | 可能原因 | 解决方案 |
|------|---------|---------|
| 奖励不上升 | 学习率过低 | 增加 `matrix_lr` |
| 训练不稳定 | 学习率过高 | 减少 `matrix_lr` 或增加 `init_lr_frac` |
| Pass@K 增长但 Pass@1 不增 | 模式坍塌 | 增加 `temperature` 或减少 `top_k` |
| 序列长度爆炸 | 奖励作弊 | 添加长度惩罚或检查奖励函数 |

### 11.2 分布式训练优化

**数据并行策略：**

```python
# 确保每个 rank 处理不同的样本
rank_indices = range(ddp_rank, len(train_task), ddp_world_size)

# 示例: 8 GPUs, 1319 个训练样本
# Rank 0: [0, 8, 16, 24, ...]
# Rank 1: [1, 9, 17, 25, ...]
# Rank 2: [2, 10, 18, 26, ...]
# ...
```

**梯度同步：**

```python
# PyTorch DDP 自动同步梯度
# 确保所有 rank 在相同步数调用 backward()
```

**统计信息聚合：**

```python
# 求和
dist.all_reduce(num_records, op=dist.ReduceOp.SUM)

# 求平均
dist.all_reduce(mean_reward_tensor, op=dist.ReduceOp.AVG)
```

### 11.3 显存优化

**1. 梯度检查点**

虽然当前实现未使用，但可以添加：

```python
from torch.utils.checkpoint import checkpoint

# 在模型前向传播中
def forward(self, x):
    for layer in self.layers:
        x = checkpoint(layer, x)  # 节省显存，但增加计算
    return x
```

**2. 混合精度训练**

```python
dtype = torch.bfloat16  # 使用 BF16 而非 FP32
autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=dtype)

with autocast_ctx:
    logits = model(inputs, targets)
```

**3. 分批采样**

```python
# 不是一次性生成 num_samples=16
# 而是分 num_samples // device_batch_size 次
for sampling_step in range(num_samples // device_batch_size):
    generated = engine.generate_batch(..., num_samples=device_batch_size)
```

### 11.4 调试技巧

**1. 过拟合单个批次**

```python
# 修改 get_batch() 只返回一个固定样本
conversation = train_task[0]  # 总是第一个
```

如果模型无法在单个样本上达到 100% 正确率，说明有 bug。

**2. 检查梯度范数**

```python
total_norm = 0
for p in model.parameters():
    if p.grad is not None:
        total_norm += p.grad.data.norm(2).item() ** 2
total_norm = total_norm ** 0.5
print(f"Gradient norm: {total_norm}")
```

异常值：
- 太小 (< 0.001): 学习率可能太低或梯度消失
- 太大 (> 100): 梯度爆炸，需要裁剪

**3. 记录样本**

```python
# 定期打印生成的样本
if step % 10 == 0:
    sample_text = tokenizer.decode(generated_token_sequences[0])
    print(f"Sample:\n{sample_text}\n")
```

观察生成质量的演变。

### 11.5 常见陷阱

**1. 奖励作弊 (Reward Hacking)**

**现象**: 模型学会了"骗过"奖励函数但没有真正解决问题

**示例**:
```python
# 如果奖励函数只检查格式
def bad_reward(text):
    return 1.0 if "####" in text else 0.0

# 模型可能学会只输出 "#### 42" 而不推理
```

**解决**: 使用严格的奖励函数（如本实现的数值比较）

**2. 模式坍塌 (Mode Collapse)**

**现象**: 所有生成结果趋于相同

**检测**:
```python
# 计算生成的多样性
unique_outputs = len(set(generated_texts))
diversity = unique_outputs / len(generated_texts)
print(f"Diversity: {diversity}")  # 应该 > 0.5
```

**解决**: 增加温度或添加熵奖励

**3. 分布偏移 (Distribution Shift)**

**现象**: 模型在训练集上很好，但在验证集上差

**检测**: 监控 train_reward vs val_pass@1 的差距

**解决**:
- 使用更多训练数据
- 添加正则化
- 早停

### 11.6 扩展方向

**1. 更复杂的奖励**

```python
def advanced_reward(conversation, response):
    # 基础奖励
    correctness = 1.0 if is_correct(response) else 0.0

    # 格式奖励
    has_reasoning = 1.0 if has_step_by_step(response) else 0.0

    # 长度惩罚
    length_penalty = max(0, 1.0 - len(response) / 1000)

    # 组合
    total_reward = 0.7 * correctness + 0.2 * has_reasoning + 0.1 * length_penalty
    return total_reward
```

**2. 课程学习 (Curriculum Learning)**

```python
def get_batch_curriculum(difficulty_level):
    # 从简单问题开始
    if step < 100:
        task = easy_problems
    elif step < 300:
        task = medium_problems
    else:
        task = hard_problems
    ...
```

**3. 多任务 RL**

```python
tasks = [GSM8K(), ARC(), MMLU()]
weights = [0.5, 0.3, 0.2]

def get_mixed_batch():
    task = random.choices(tasks, weights=weights)[0]
    return task.get_example(idx)
```

---

## 总结

### 核心设计原则

1. **简单性优先**: 移除不必要的复杂性（KL、PPO clip）
2. **任务特定**: 针对有明确对错的任务（GSM8K）
3. **效率优化**: 分布式训练、混合精度、KV cache
4. **可复现性**: 确定性随机种子、详细日志

### 适用场景

✅ **推荐使用**:
- 数学推理任务
- 代码生成任务
- 有客观评估标准的任务
- 计算资源有限的情况

❌ **不推荐使用**:
- 开放式对话
- 创意写作
- 需要多样性的任务
- 偏好学习场景

### 进一步学习

**论文：**
1. [REINFORCE: Simple Statistical Gradient-Following](https://people.cs.umass.edu/~barto/courses/cs687/williams92simple.pdf)
2. [PPO: Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
3. [DPO: Direct Preference Optimization](https://arxiv.org/abs/2305.18290)
4. [GRPO: Group Relative Policy Optimization](https://arxiv.org/abs/2402.03300)

**代码资源：**
- [DeepSpeed-Chat](https://github.com/microsoft/DeepSpeed/tree/master/blogs/deepspeed-chat)
- [TRL (Transformer Reinforcement Learning)](https://github.com/huggingface/trl)
- [OpenRLHF](https://github.com/OpenLLMAI/OpenRLHF)

---

**文档版本**: 1.0
**最后更新**: 2025-10-27
**作者**: Claude (基于 Nanochat 代码分析)
