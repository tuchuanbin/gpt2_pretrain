# GPT-2 从零构建 & 预训练

基于《Build a Large Language Model (From Scratch)》一书，从零实现 GPT-2 (124M) 模型架构，并在无标签文本数据上完成预训练。全部代码整合为单一 Python 脚本，依赖 PyTorch 框架，可直接运行。

## 项目结构

```
gpt2_pretrain/
├── train.py          # 完整的模型定义与训练脚本（自包含）
├── config.json       # 模型与训练超参数配置（可选）
├── the-verdict.txt   # 训练语料（Edith Wharton 短篇小说 The Verdict）
└── README.md
```

训练完成后会自动生成：

```
├── gpt2_pretrained.pth   # 模型权重 & 优化器状态
└── loss_curve.png        # 训练/验证损失曲线图
```

## 快速开始

### 1. 安装依赖

```bash
pip install torch tiktoken matplotlib
```

如果只需 CPU 训练（无 NVIDIA GPU），可安装轻量版 PyTorch 以减小下载体积：

```bash
pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
pip install tiktoken matplotlib
```

### 2. 运行训练

```bash
python train.py
```

脚本会依次完成以下步骤：加载并分词训练文本 → 划分训练集/验证集（90%/10%）→ 初始化 GPT-2 模型 → 执行预训练 → 绘制损失曲线 → 保存模型权重 → 使用训练后的模型生成示例文本。

### 3. 调整参数

编辑 `config.json` 即可覆盖默认配置，无需修改代码。例如，将 Transformer 层数减少到 2 层以加速训练：

```json
{
    "model": {
        "n_layers": 2
    },
    "training": {
        "num_epochs": 15,
        "learning_rate": 0.0005
    }
}
```

只需写入你想修改的字段，其余参数保持默认值。

## 模型架构

本项目实现的是 GPT-2 Small (124M) 架构，遵循 Pre-LayerNorm 设计：

```
输入 Token IDs
      │
      ▼
┌─────────────────────┐
│  Token Embedding    │  (vocab_size × emb_dim)
│  + Position Embedding│  (context_length × emb_dim)
│  + Dropout          │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  TransformerBlock ×N │  N = n_layers (默认12)
│  ┌─────────────────┐ │
│  │ LayerNorm       │ │
│  │ MultiHeadAttn   │ │  因果掩码 + Dropout
│  │ + 残差连接      │ │
│  ├─────────────────┤ │
│  │ LayerNorm       │ │
│  │ FeedForward     │ │  Linear→GELU→Linear (4x扩展)
│  │ + 残差连接      │ │
│  └─────────────────┘ │
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│  Final LayerNorm    │
│  Linear (→vocab)    │  输出 logits
└─────────────────────┘
```

### 默认超参数

| 参数 | 值 | 说明 |
|------|-----|------|
| `vocab_size` | 50,257 | GPT-2 BPE 词汇表大小 |
| `context_length` | 256 | 上下文窗口长度（原版1024，缩短以适配CPU） |
| `emb_dim` | 768 | 嵌入维度 |
| `n_heads` | 12 | 多头注意力头数 |
| `n_layers` | 12 | Transformer 层数 |
| `drop_rate` | 0.1 | Dropout 率 |
| `learning_rate` | 0.0004 | AdamW 学习率 |
| `weight_decay` | 0.1 | 权重衰减 |
| `batch_size` | 2 | 训练批大小 |
| `num_epochs` | 10 | 训练轮数 |

## 代码与书中章节的对应关系

`train.py` 中的每个模块均标注了对应的书中 Listing 编号：

| 代码模块 | 书中章节 | Listing |
|----------|---------|---------|
| `GPTDatasetV1` | 第2章 - 处理文本数据 | Listing 2.5 |
| `create_dataloader_v1` | 第2章 - 处理文本数据 | Listing 2.6 |
| `MultiHeadAttention` | 第3章 - 实现注意力机制 | Listing 3.5 |
| `LayerNorm` | 第4章 - 实现GPT模型 | Listing 4.2 |
| `GELU` | 第4章 - 实现GPT模型 | Listing 4.3 |
| `FeedForward` | 第4章 - 实现GPT模型 | Listing 4.4 |
| `TransformerBlock` | 第4章 - 实现GPT模型 | Listing 4.6 |
| `GPTModel` | 第4章 - 实现GPT模型 | Listing 4.7 |
| `generate_text_simple` | 第4章 - 实现GPT模型 | Listing 4.8 |
| `generate` (temperature+top-k) | 第5章 - 预训练 | Listing 5.4 |
| `calc_loss_loader` | 第5章 - 预训练 | Listing 5.2 |
| `train_model_simple` | 第5章 - 预训练 | Listing 5.3 |

## 技术要点

**分词器**：使用 `tiktoken` 库加载 GPT-2 的 BPE 编码器，词汇表大小 50,257。

**数据采样**：滑动窗口方式构建输入-目标对，窗口大小等于 `context_length`，步长可通过 `stride` 控制。

**因果注意力**：通过上三角掩码矩阵实现，确保每个 token 只能关注它自身及之前的 token。

**文本生成**：支持两种模式——贪心解码（`generate_text_simple`）和带 temperature scaling + top-k 采样的多样化生成（`generate`）。

**模型保存**：训练结束后保存完整的 checkpoint（模型权重 + 优化器状态 + 配置），支持断点续训。

## 参考

- Sebastian Raschka,《Build a Large Language Model (From Scratch)》
- [书籍配套代码仓库](https://github.com/rasbt/LLMs-from-scratch)
