# lmxdgAI1-Flash

一个从零训练的 **0.05B（50M 参数）** 英文对话小模型，Llama 架构，已转换为 GGUF 格式，可直接用 Ollama 运行。

> 已在沙箱内完成 **训练 → 转换 GGUF → 导入 Ollama → 实际对话验证** 全流程，中英文问答（英文）正常工作。

## 📥 下载模型

GGUF 模型文件通过 GitHub Releases 提供下载（推荐）：

| 版本 | 大小 | 下载链接 |
|------|------|----------|
| F16（高精度） | 97 MB | [lmxdgAI1-Flash.gguf](https://github.com/lmxdg/lmxdgAI1-Flash/releases/download/v1.0.0/lmxdgAI1-Flash.gguf) |
| Q8_0（量化，更小） | 52 MB | [lmxdgAI1-Flash-Q8_0.gguf](https://github.com/lmxdg/lmxdgAI1-Flash/releases/download/v1.0.0/lmxdgAI1-Flash-Q8_0.gguf) |

下载后把 GGUF 文件放到与本仓库 `Modelfile` 相同目录，即可执行 `ollama create lmxdgAI1-Flash -f Modelfile`。

## 模型信息

| 项目 | 值 |
|------|-----|
| 名称 | lmxdgAI1-Flash |
| 参数量 | 50,391,680（约 50M / 0.05B） |
| 架构 | LlamaForCausalLM（GQA: 10 attention heads / 2 KV heads） |
| 词表 | 2492（ByteLevel BPE） |
| 隐藏层维度 | 640 |
| 中间层维度 | 1536 |
| 层数 | 12 |
| 上下文长度 | 256 tokens |
| 训练数据 | 816 组英文问答对话 |
| 训练轮数 | 30 epochs，最终 loss ≈ 0.0004 |
| 语言 | 英文 |
| 格式 | GGUF（F16 / Q8_0 两种） |

## 一、文件清单

| 文件 | 说明 |
|------|------|
| `lmxdgAI1-Flash.gguf` | GGUF 模型（F16，97 MB，精度更高） |
| `lmxdgAI1-Flash-Q8_0.gguf` | GGUF 模型（Q8_0 量化，52 MB，体积更小） |
| `Modelfile` | Ollama 模型定义（含聊天模板与参数） |
| `scripts/` | 完整复现脚本（数据生成、tokenizer、训练、GGUF 转换） |
| `README.md` | 本文档 |

## 二、用 Ollama 运行

### 1. 导入模型

```bash
cd 本目录
ollama create lmxdgAI1-Flash -f Modelfile
```

### 2. 开始对话

```bash
ollama run lmxdgAI1-Flash
```

进入交互后直接输入英文，例如：

```
>>> Hello! How are you?
Hello! It's nice to talk to you. How can I help you today?

>>> What is your name?
I'm lmxdgAI1-Flash, a small but helpful AI assistant created to chat in English. You can just call me Flash!

>>> What is 15 plus 27?
15 plus 27 equals 42.

>>> Thank you!
You're very welcome! Happy to help anytime.
```

### 3. 单次提问

```bash
ollama run lmxdgAI1-Flash "Goodbye!"
```

### 4. HTTP API

```bash
curl http://localhost:11434/api/chat -d '{
  "model": "lmxdgAI1-Flash",
  "messages": [{"role": "user", "content": "What is your name?"}],
  "stream": false
}'
```

## 三、Ollama 常用命令

```bash
ollama list                        # 查看已安装模型
ollama show lmxdgAI1-Flash         # 查看模型信息
ollama rm lmxdgAI1-Flash           # 删除模型
```

## 四、模型能力说明

这是一个**演示级小模型**，专注于基础英文交流：

- ✅ 问候、自我介绍、感谢、道歉、告别
- ✅ 日常闲聊、情感回应、澄清请求
- ✅ 常见问答（食物、爱好、天气、技术、学习、数学等）
- ✅ 简单建议

**局限**：参数量很小（50M）且训练数据有限，不适合复杂推理、长文本、专业知识或精确事实查询。措辞与训练数据差异较大时可能生成不流畅内容。它主要用于演示小模型训练与 GGUF/Ollama 部署完整流程。

## 五、从零复现

```bash
# 1. 生成训练数据（816 组英文问答）
python3 scripts/gen_data.py

# 2. 训练 BPE tokenizer（vocab 2492）
python3 scripts/train_tokenizer.py

# 3. 训练模型（需要 torch + transformers，CPU 约 30 分钟）
#    注意：训练前请把 hf_model/tokenizer_config.json 中的 add_eos_token 设为 false
python3 scripts/train_model.py --epochs 30

# 4. 转换 GGUF（需要 gguf 库）
python3 scripts/convert_old.py hf_model \
    --outfile lmxdgAI1-Flash.gguf --outtype f16 --model-name lmxdgAI1-Flash
python3 scripts/convert_old.py hf_model \
    --outfile lmxdgAI1-Flash-Q8_0.gguf --outtype q8_0 --model-name lmxdgAI1-Flash

# 5. 导入 Ollama
ollama create lmxdgAI1-Flash -f Modelfile
```

### 两个关键部署细节（已在本模型中处理）

1. **`add_eos_token=False`**：GGUF 若设为 True，llama.cpp 会自动在输入 prompt 末尾加 EOS，与训练格式不一致导致输出错乱。已在 `tokenizer_config.json` 中设为 false。
2. **模板不写 `<s>`**：BOS 由 GGUF 的 `add_bos_token=True` 自动添加，若模板里再手写 `<s>` 会造成重复 BOS。因此 `Modelfile` 的 TEMPLATE 只写 `Human: ... / Assistant: ...`。
