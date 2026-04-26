"""
GPT-2 从零构建 & 预训练
========================
基于《Build a Large Language Model (From Scratch)》书中代码整合而成。
本脚本包含完整的数据处理、模型定义和预训练流程，可直接运行。

依赖: pip install torch tiktoken matplotlib
"""

import os
import math
import json
import time
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import tiktoken
import matplotlib.pyplot as plt

# ============================================================================
# 第一部分：配置
# ============================================================================

# 加载外部配置（如果存在），否则使用默认配置
_config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
if os.path.exists(_config_path):
    with open(_config_path, "r", encoding="utf-8") as f:
        _user_cfg = json.load(f)
else:
    _user_cfg = {}

# GPT-2 124M 模型配置（书中第4章 GPT_CONFIG_124M）
GPT_CONFIG_124M = {
    "vocab_size": 50257,         # BPE 词汇表大小
    "context_length": 256,       # 上下文长度（缩短以便在CPU上训练）
    "emb_dim": 768,              # 嵌入维度
    "n_heads": 12,               # 注意力头数
    "n_layers": 12,              # Transformer 层数
    "drop_rate": 0.1,            # Dropout 率
    "qkv_bias": False            # QKV 偏置
}
GPT_CONFIG_124M.update(_user_cfg.get("model", {}))

# 训练超参数
TRAIN_CONFIG = {
    "batch_size": 2,
    "num_epochs": 10,
    "eval_freq": 5,              # 每隔多少步评估一次
    "eval_iter": 1,              # 评估时使用的批次数
    "learning_rate": 0.0004,
    "weight_decay": 0.1,
}
TRAIN_CONFIG.update(_user_cfg.get("training", {}))


# ============================================================================
# 第二部分：数据处理（书中第2章）
# ============================================================================

class GPTDatasetV1(Dataset):
    """
    Listing 2.5 - 使用滑动窗口构建输入-目标对的数据集
    """
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})

        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i : i + max_length]
            target_chunk = token_ids[i + 1 : i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader_v1(txt, batch_size=4, max_length=256,
                         stride=128, shuffle=True, drop_last=True,
                         num_workers=0):
    """
    Listing 2.6 - 创建数据加载器
    """
    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )
    return dataloader


# ============================================================================
# 第三部分：注意力机制（书中第3章）
# ============================================================================

class MultiHeadAttention(nn.Module):
    """
    Listing 3.5 - 高效的多头注意力实现
    通过权重分割实现多头注意力机制，包含因果掩码和 dropout。
    """
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out 必须能被 num_heads 整除"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key   = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)

        # 因果掩码（上三角矩阵）
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x):
        b, num_tokens, d_in = x.shape

        keys    = self.W_key(x)
        queries = self.W_query(x)
        values  = self.W_value(x)

        # 拆分为多头: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        keys    = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)
        values  = values.view(b, num_tokens, self.num_heads, self.head_dim)

        # 转置: (b, num_heads, num_tokens, head_dim)
        keys    = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values  = values.transpose(1, 2)

        # 注意力得分
        attn_scores = queries @ keys.transpose(2, 3)

        # 应用因果掩码
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        # 缩放 + softmax + dropout
        attn_weights = torch.softmax(
            attn_scores / keys.shape[-1] ** 0.5, dim=-1
        )
        attn_weights = self.dropout(attn_weights)

        # 加权求和
        context_vec = (attn_weights @ values).transpose(1, 2)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)

        return context_vec


# ============================================================================
# 第四部分：GPT 模型架构（书中第4章）
# ============================================================================

class LayerNorm(nn.Module):
    """
    Listing 4.2 - 层归一化
    """
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    """
    Listing 4.3 - GELU 激活函数
    """
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) *
            (x + 0.044715 * torch.pow(x, 3))
        ))


class FeedForward(nn.Module):
    """
    Listing 4.4 - 前馈神经网络模块
    """
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    """
    Listing 4.6 - Transformer 模块
    包含多头注意力、前馈网络、层归一化和残差连接。
    """
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"],
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        # 注意力子层 + 残差连接
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        # 前馈子层 + 残差连接
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        return x


class GPTModel(nn.Module):
    """
    Listing 4.7 - 完整的 GPT 模型架构
    """
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(
            torch.arange(seq_len, device=in_idx.device)
        )
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits


# ============================================================================
# 第五部分：文本生成（书中第4章 & 第5章）
# ============================================================================

def generate_text_simple(model, idx, max_new_tokens, context_size):
    """
    Listing 4.8 - 简单的贪心解码文本生成
    """
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]
        probas = torch.softmax(logits, dim=-1)
        idx_next = torch.argmax(probas, dim=-1, keepdim=True)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx


def generate(model, idx, max_new_tokens, context_size,
             temperature=1.0, top_k=None, eos_id=None):
    """
    Listing 5.4 - 支持 temperature scaling 和 top-k 采样的文本生成
    """
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]

        # Top-k 过滤
        if top_k is not None:
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1]
            logits = torch.where(
                logits < min_val,
                torch.tensor(float("-inf")).to(logits.device),
                logits,
            )

        # Temperature scaling + 概率采样
        if temperature > 0.0:
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)

        if eos_id is not None and (idx_next == eos_id).any():
            break

        idx = torch.cat((idx, idx_next), dim=1)
    return idx


# ============================================================================
# 第六部分：训练工具函数（书中第5章）
# ============================================================================

def text_to_token_ids(text, tokenizer):
    """Listing 5.1 - 文本转 token ID"""
    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)
    return encoded_tensor


def token_ids_to_text(token_ids, tokenizer):
    """Listing 5.1 - token ID 转文本"""
    flat = token_ids.squeeze(0)
    return tokenizer.decode(flat.tolist())


def calc_loss_batch(input_batch, target_batch, model, device):
    """计算单个批次的交叉熵损失"""
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), target_batch.flatten()
    )
    return loss


def calc_loss_loader(data_loader, model, device, num_batches=None):
    """
    Listing 5.2 - 计算数据加载器上的平均损失
    """
    total_loss = 0.0
    if len(data_loader) == 0:
        return float("nan")
    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))

    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    return total_loss / num_batches


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    """评估模型在训练集和验证集上的损失"""
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


def generate_and_print_sample(model, tokenizer, device, start_context):
    """在训练过程中生成文本样本以监控效果"""
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text_simple(
            model=model, idx=encoded,
            max_new_tokens=50, context_size=context_size
        )
        decoded_text = token_ids_to_text(token_ids, tokenizer)
        print(decoded_text.replace("\n", " "))
    model.train()


# ============================================================================
# 第七部分：训练主循环（书中第5章）
# ============================================================================

def train_model_simple(model, train_loader, val_loader, optimizer, device,
                       num_epochs, eval_freq, eval_iter, start_context,
                       tokenizer):
    """
    Listing 5.3 - LLM 预训练主函数
    """
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
            tokens_seen += input_batch.numel()
            global_step += 1

            # 定期评估
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(
                    f"Ep {epoch+1} (Step {global_step:06d}): "
                    f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}"
                )

        # 每个 epoch 结束后生成示例文本
        generate_and_print_sample(model, tokenizer, device, start_context)

    return train_losses, val_losses, track_tokens_seen


def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses, save_path=None):
    """绘制训练损失和验证损失曲线"""
    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")
    ax1.set_title("GPT-2 Pretraining Loss Curve")

    ax2 = ax1.twiny()
    ax2.plot(tokens_seen, train_losses, alpha=0)
    ax2.set_xlabel("Tokens seen")

    fig.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Loss curve saved to: {save_path}")
    plt.show()


# ============================================================================
# 第八部分：主入口
# ============================================================================

def main():
    print("=" * 60)
    print("  GPT-2 从零构建 & 预训练")
    print("  基于《Build a Large Language Model (From Scratch)》")
    print("=" * 60)

    # ---- 0. 设备选择 ----
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[INFO] 使用设备: {device}")

    # ---- 1. 加载训练数据 ----
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "the-verdict.txt")
    if not os.path.exists(data_path):
        print(f"[ERROR] 找不到训练数据文件: {data_path}")
        print("请将 'the-verdict.txt' 放到脚本同目录下。")
        return

    with open(data_path, "r", encoding="utf-8") as f:
        text_data = f.read()

    total_characters = len(text_data)
    tokenizer = tiktoken.get_encoding("gpt2")
    total_tokens = len(tokenizer.encode(text_data))
    print(f"[INFO] 训练文本: {total_characters} 字符, {total_tokens} tokens")

    # ---- 2. 划分训练集/验证集 ----
    train_ratio = 0.90
    split_idx = int(train_ratio * len(text_data))
    train_data = text_data[:split_idx]
    val_data = text_data[split_idx:]

    torch.manual_seed(123)
    train_loader = create_dataloader_v1(
        train_data,
        batch_size=TRAIN_CONFIG["batch_size"],
        max_length=GPT_CONFIG_124M["context_length"],
        stride=GPT_CONFIG_124M["context_length"],
        drop_last=True,
        shuffle=True,
        num_workers=0,
    )
    val_loader = create_dataloader_v1(
        val_data,
        batch_size=TRAIN_CONFIG["batch_size"],
        max_length=GPT_CONFIG_124M["context_length"],
        stride=GPT_CONFIG_124M["context_length"],
        drop_last=False,
        shuffle=False,
        num_workers=0,
    )

    print(f"[INFO] 训练批次数: {len(train_loader)}, 验证批次数: {len(val_loader)}")

    # ---- 3. 初始化模型 ----
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] 模型参数量: {total_params:,}")
    print(f"[INFO] 模型大小: {total_params * 4 / 1024 / 1024:.2f} MB (FP32)")

    # ---- 4. 训练前评估 ----
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device)
        val_loss = calc_loss_loader(val_loader, model, device)
    print(f"\n[INFO] 训练前 - Train loss: {train_loss:.3f}, Val loss: {val_loss:.3f}")

    # ---- 5. 开始训练 ----
    print(f"\n{'='*60}")
    print(f"  开始预训练: {TRAIN_CONFIG['num_epochs']} epochs")
    print(f"  学习率: {TRAIN_CONFIG['learning_rate']}")
    print(f"  批大小: {TRAIN_CONFIG['batch_size']}")
    print(f"{'='*60}\n")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=TRAIN_CONFIG["learning_rate"],
        weight_decay=TRAIN_CONFIG["weight_decay"],
    )

    start_time = time.time()

    train_losses, val_losses, tokens_seen = train_model_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=TRAIN_CONFIG["num_epochs"],
        eval_freq=TRAIN_CONFIG["eval_freq"],
        eval_iter=TRAIN_CONFIG["eval_iter"],
        start_context="Every effort moves you",
        tokenizer=tokenizer,
    )

    elapsed = time.time() - start_time
    print(f"\n[INFO] 训练完成! 耗时: {elapsed:.1f} 秒")

    # ---- 6. 绘制损失曲线 ----
    epochs_tensor = torch.linspace(0, TRAIN_CONFIG["num_epochs"], len(train_losses))
    loss_plot_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "loss_curve.png"
    )
    plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses, save_path=loss_plot_path)

    # ---- 7. 保存模型 ----
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpt2_pretrained.pth")
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": GPT_CONFIG_124M,
        "train_config": TRAIN_CONFIG,
    }, save_path)
    print(f"[INFO] 模型已保存到: {save_path}")

    # ---- 8. 使用训练后的模型生成文本 ----
    print(f"\n{'='*60}")
    print("  文本生成示例")
    print(f"{'='*60}")

    model.eval()
    model.to(device)

    prompts = [
        "Every effort moves you",
        "I had always thought",
        "The meaning of life is",
    ]

    for prompt in prompts:
        print(f"\n>>> 输入: \"{prompt}\"")
        token_ids = generate(
            model=model,
            idx=text_to_token_ids(prompt, tokenizer).to(device),
            max_new_tokens=50,
            context_size=GPT_CONFIG_124M["context_length"],
            top_k=25,
            temperature=1.4,
        )
        output_text = token_ids_to_text(token_ids, tokenizer)
        print(f"    输出: {output_text}")

    print(f"\n{'='*60}")
    print("  完成! ")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
