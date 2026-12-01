# 基层医疗 AI 智能辅助系统

**健康守门人**是一套面向基层医疗场景的问答原型，用于验证 RAG 检索增强与 LoRA 微调在医疗问答中的部署流程。

项目以 Qwen2.5 0.5B 为微调基座，在 Kylin Linux 上通过 Ollama 运行本地模型。系统使用 Gradio 提供流式对话和文件上传，使用 ChromaDB 检索医疗知识，使用 MySQL / MariaDB 保存用户与对话历史。图片和音频由 Gemini API 处理。

## 目录

- [系统架构](#系统架构)
- [项目结构](#项目结构)
- [环境要求](#环境要求)
- [部署与运行](#部署与运行)
- [LoRA 微调](#lora-微调)
- [代码说明](#代码说明)
- [故障排查](#故障排查)
- [致谢与参考文献](#致谢与参考文献)
- [许可证](#许可证)

## 系统架构

```mermaid
flowchart TD
    UI["Gradio Web 界面<br/>流式对话 · 文件上传 · 注册与登录"]
    APP["app.py<br/>请求路由与对话处理"]
    RAG["rag.py<br/>医疗知识检索"]
    DB["database.py<br/>用户认证与对话记录"]

    UI --> APP
    APP -->|"文本问答"| RAG
    RAG --> CHROMA[("ChromaDB")]
    RAG --> OLLAMA["Ollama · 本地 Qwen 推理"]
    APP -->|"图片、音频或全量云端模式"| GEMINI["Gemini API"]
    APP --> DB
    DB --> SQL[("MySQL / MariaDB")]
```

| `BACKEND_MODE` | 文本问答 | 图片与音频 |
| --- | --- | --- |
| `ollama` | 本地 Ollama 推理，可启用 RAG | Gemini API，需配置 API Key |
| `gemini` | Gemini API | Gemini API |

本地文本链路支持离线运行。RAG 知识库以《默克家庭医学手册》文本为来源，LoRA 实验结果见 [微调结果](#微调结果)。项目采用分层架构，支持容器化部署，原项目已在华为云验证部署。

## 项目结构

```text
health_guardian/
├── app.py                 # Gradio 界面、认证入口与对话逻辑
├── rag.py                 # 知识库构建与检索
├── database.py            # 用户与对话历史的数据库操作
├── requirements.txt       # Python 依赖
├── .env                   # 环境变量，修改后需重启应用
├── knowledge_base/        # 手动放入医疗知识文本
│   └── 默克家庭诊疗手册.txt
├── chroma_db/             # ChromaDB 持久化目录，运行时生成
└── model_cache/
    └── embedding/         # CoROM 中文嵌入模型缓存
```

## 环境要求

| 组件 | 项目部署环境 |
| --- | --- |
| 操作系统 | Kylin Linux V10 / Ubuntu 20.04+ / CentOS 7+ |
| Python | 3.10+，推荐使用 Conda 管理 |
| 内存 | 8 GB 及以上 |
| GPU | 可使用 CPU 模式。本地 GPU 推理建议使用至少 4 GB 显存的 NVIDIA 显卡 |
| 数据库 | MySQL 5.7+ / MariaDB 10.3+ |
| 源码编译工具 | 原 Ollama 部署流程使用 Go 1.22+ 和 GCC 11+ |

## 部署与运行

### 1. 准备 Python 环境与系统依赖

以下以 Linux x86_64 为例安装 Miniconda。安装时按提示完成初始化，再重新加载 `~/.bashrc`。

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
source ~/.bashrc

conda create -n myenv python=3.10 -y
conda activate myenv
```

**Kylin Linux / CentOS**

```bash
sudo yum install -y git cmake make gcc-c++ curl wget mysql-devel pkg-config
```

**Ubuntu / Debian**

```bash
sudo apt update
sudo apt install -y git cmake make g++ curl wget libmysqlclient-dev pkg-config
```

### 2. 安装 Ollama 与本地模型

已安装 Ollama 时，可以直接拉取模型。使用 `BACKEND_MODE=gemini` 时，可跳过本节。

<details>
<summary>Kylin Linux 上的 Ollama 源码编译步骤</summary>

#### 配置 GCC

在提供 `gcc-toolset-11` 软件包的系统上，可以通过 Yum 安装。

```bash
sudo yum install -y gcc-toolset-11-gcc gcc-toolset-11-gcc-c++
source /opt/rh/gcc-toolset-11/enable

gcc --version
g++ --version
```

软件包不可用时，可以源码编译 GCC 11.4。

```bash
wget https://ftp.gnu.org/gnu/gcc/gcc-11.4.0/gcc-11.4.0.tar.gz
tar -xzf gcc-11.4.0.tar.gz
cd gcc-11.4.0

./contrib/download_prerequisites
mkdir build
cd build
../configure --enable-languages=c,c++ --disable-multilib
make -j"$(nproc)"
sudo make install

sudo update-alternatives --install /usr/bin/gcc gcc /usr/local/bin/gcc 100
sudo update-alternatives --install /usr/bin/g++ g++ /usr/local/bin/g++ 100

gcc --version
g++ --version
```

如果编译时报 `GLIBCXX_xxx not found`，并且所需库位于 `/usr/local/lib64`，可先在当前终端加载该路径。

```bash
export LD_LIBRARY_PATH=/usr/local/lib64:$LD_LIBRARY_PATH
```

#### 配置 Go

原部署使用 Go 1.22.10。先用 `go version` 检查现有版本。手动安装到 `/usr/local/go` 时，应先清理该位置的旧版本目录。

```bash
wget https://go.dev/dl/go1.22.10.linux-amd64.tar.gz
sudo rm -rf /usr/local/go
sudo tar -C /usr/local -xzf go1.22.10.linux-amd64.tar.gz

echo 'export PATH=/usr/local/go/bin:$PATH' >> ~/.bashrc
echo 'export GOPATH=$HOME/go' >> ~/.bashrc
source ~/.bashrc

go version
```

#### 编译并安装 Ollama

```bash
git clone https://github.com/ollama/ollama.git
cd ollama

go version
gcc --version
go build -ldflags="-s -w" -o ollama .

sudo cp ollama /usr/local/bin/
ollama --version
```

</details>

在一个终端启动 Ollama 服务。

```bash
ollama serve
```

在另一个终端检查服务并拉取 `.env` 示例使用的模型。

```bash
curl http://127.0.0.1:11434/api/tags
ollama pull qwen2.5:latest
ollama list
```

也可以按需拉取以下模型，并将 `.env` 中的 `OLLAMA_MODEL_NAME` 改成对应名称。

```bash
ollama pull qwen2.5:3b
ollama pull qwen2.5:0.5b
ollama pull deepseek-r1:1.5b
```

<details>
<summary>可选：设置 Ollama 开机自启</summary>

以下示例对应源码编译后安装到 `/usr/local/bin/ollama` 的情况。若已手动启动 `ollama serve`，先停止该进程，再切换到 systemd 服务。

```bash
sudo tee /etc/systemd/system/ollama.service <<'EOF'
[Unit]
Description=Ollama Service
After=network.target

[Service]
Type=simple
User=root
ExecStart=/usr/local/bin/ollama serve
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now ollama
sudo systemctl status ollama
```

</details>

### 3. 获取项目并安装依赖

将命令中的仓库地址换成实际地址，也可以直接将项目文件复制到服务器。后续命令均在项目根目录执行。

```bash
git clone https://github.com/你的用户名/health-guardian.git health_guardian
cd health_guardian

conda activate myenv
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

如果 Python 侧使用 GPU 加载嵌入模型，可先运行 `nvidia-smi`，再按部署环境选择相应的 PyTorch 安装命令。

```bash
# CUDA 12.4
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 --no-cache-dir --default-timeout=600

# CUDA 11.8
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# CPU
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### 4. 配置 MySQL / MariaDB

**Kylin Linux / CentOS**

```bash
sudo yum install -y mariadb-server mariadb-devel
sudo systemctl enable --now mariadb
```

**Ubuntu**

```bash
sudo apt install -y mysql-server
sudo systemctl enable --now mysql
```

使用 MariaDB 时，可运行 `sudo mysql_secure_installation`，按提示配置管理员账号、移除匿名用户和测试库，并关闭远程 `root` 登录。

```bash
sudo mysql -u root -p
```

登录后创建数据库和应用账号。将示例密码替换为实际密码。

```sql
CREATE DATABASE cyber_doctor
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

CREATE USER 'health'@'localhost' IDENTIFIED BY '你的数据库密码';

GRANT ALL PRIVILEGES ON cyber_doctor.* TO 'health'@'localhost';

FLUSH PRIVILEGES;
EXIT;
```

### 5. 创建 `.env`

在项目根目录创建 `.env`。`DB_USER` 和 `DB_PASSWORD` 应与上一步创建的账号一致。使用 Gemini 时填写 `GEMINI_API_KEY`。修改配置后重启 `app.py`。

```dotenv
# 推理模式：ollama 或 gemini
BACKEND_MODE=ollama

# Ollama
OLLAMA_BASE_URL=http://127.0.0.1:11434/v1
OLLAMA_API_KEY=ollama
OLLAMA_MODEL_NAME=qwen2.5:latest

# Gemini
GEMINI_BASE_URL=
GEMINI_API_KEY=
GEMINI_MODEL=gemini-3-flash

# MySQL / MariaDB
DB_HOST=localhost
DB_PORT=3306
DB_NAME=cyber_doctor
DB_USER=health
DB_PASSWORD=你的数据库密码

# RAG
RAG_ENABLED=true
KNOWLEDGE_DIR=./knowledge_base
CHROMA_DIR=./chroma_db
HF_ENDPOINT=https://hf-mirror.com
EMBEDDING_MODEL=./model_cache/embedding
EMBEDDING_CACHE=./model_cache
```

### 6. 准备 RAG 知识库

启用 `RAG_ENABLED` 的本地文本模式需要准备嵌入模型与知识库文件。

```bash
pip install modelscope

python - <<'PY'
from modelscope import snapshot_download

path = snapshot_download(
    "iic/nlp_corom_sentence-embedding_chinese-base",
    cache_dir="./model_cache/embedding",
)
print(path)
PY

mkdir -p knowledge_base
```

1. 将 `.env` 中的 `EMBEDDING_MODEL` 指向命令输出的实际模型目录。
2. 将《默克家庭医学手册》的 `.txt` 文本放入 `knowledge_base/`。推荐使用 UTF-8 编码，原项目也支持自动转换 GBK 文本。
3. 首次启动时，系统构建并保存 ChromaDB 索引。已有索引时会直接加载。

### 7. 启动并访问

确认数据库服务已启动。使用 `ollama` 模式时，还需确认 Ollama 服务正在运行。

```bash
conda activate myenv
python app.py
```

启动后，终端会显示数据库和 RAG 初始化状态，以及 Gradio 的监听地址。

```text
Running on local URL: http://0.0.0.0:10032
```

在浏览器打开 `http://服务器IP:10032`。首次使用需注册账号，应用将密码的 SHA-256 哈希存入数据库。

在华为云等云平台部署时，可通过服务器公网 IP 访问。安全组需允许预期访问来源连入 TCP `10032`。Ollama 的 `11434` 端口供本机应用访问。

在运行 `app.py` 的终端按 `Ctrl+C` 可停止应用，再次运行 `python app.py` 即可启动。通过 systemd 管理 Ollama 时，可用 `sudo systemctl restart ollama` 重启服务。

## LoRA 微调

微调实验以 `Qwen2.5-0.5B-Instruct` 为基座。已有 `qwen_medical_0.5b.gguf` 时，可直接跳到 [导入 Ollama](#导入-ollama)。

### 1. 安装训练依赖

以下以 CUDA 12.4 为例。

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 --no-cache-dir --default-timeout=600
pip install modelscope transformers peft trl datasets accelerate bitsandbytes -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 2. 下载基座模型

```python
from modelscope import snapshot_download

model_path = snapshot_download(
    "Qwen/Qwen2.5-0.5B-Instruct",
    cache_dir="./models",
)
print(model_path)
```

训练和合并脚本中的模型路径应与下载命令输出一致。

### 3. 准备训练数据

`train_data.jsonl` 每行存放一条对话。每条对话包含一个 `messages` 数组，按 `system`、`user`、`assistant` 的顺序组织。

```jsonl
{"messages":[{"role":"system","content":"你是一个专业的家庭医疗助手，回答准确、清晰，并在必要时建议就医。"},{"role":"user","content":"老年人如何预防和处理中暑？"},{"role":"assistant","content":"老年人预防和处理中暑的方法如下：1. 预防中暑：- 避免高温环境：尽量避免在高温时段（10:00-16:00）外出……"}]}
```

本次实验用 Trae CN 调用智谱 GLM-5 和豆包-Seed-Code 合成数据，共生成 758 段对话，其中约 300 段不重复。

### 4. 训练并保存 LoRA 权重

<details>
<summary>展开 train_lora.py</summary>

```python
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

model_path = "./models/Qwen2___5-0___5B-Instruct"

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    trust_remote_code=True,
    torch_dtype="auto",
)
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    bias="none",
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

training_args = SFTConfig(
    output_dir="./output_0.5b",
    num_train_epochs=3,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    learning_rate=1e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    bf16=True,
    logging_steps=10,
    save_steps=100,
    save_total_limit=2,
    dataloader_num_workers=0,
    optim="paged_adamw_8bit",
    max_grad_norm=1.0,
    report_to="none",
    max_length=512,
    dataset_text_field="text",
)

dataset = load_dataset("json", data_files="./train_data.jsonl", split="train")


def format_chat(example):
    return {
        "text": tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
    }


dataset = dataset.map(format_chat)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    tokenizer=tokenizer,
)
trainer.train()
model.save_pretrained("./lora_output")
```

</details>

```bash
python train_lora.py
```

### 5. 合并 LoRA 权重

将下面的代码保存为 `merge_lora.py`，然后运行 `python merge_lora.py`。合并结果保存在 `./output_0.5b/merged_model`。

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base_model = AutoModelForCausalLM.from_pretrained(
    "./models/Qwen2___5-0___5B-Instruct",
    trust_remote_code=True,
    torch_dtype="auto",
)

model = PeftModel.from_pretrained(base_model, "./lora_output")
merged_model = model.merge_and_unload()
merged_model.save_pretrained("./output_0.5b/merged_model")
```

### 6. 转换为 GGUF

在训练项目目录下克隆 `llama.cpp` 并安装转换依赖。

```bash
git clone https://github.com/ggerganov/llama.cpp.git
cd llama.cpp
pip install -r requirements.txt
```

**Windows PowerShell**

```powershell
$env:PYTHONUTF8 = "1"
python convert_hf_to_gguf.py ../output_0.5b/merged_model --outfile ../qwen_medical_0.5b.gguf --outtype q8_0
```

**Linux**

```bash
PYTHONUTF8=1 python convert_hf_to_gguf.py \
    ../output_0.5b/merged_model \
    --outfile ../qwen_medical_0.5b.gguf \
    --outtype q8_0
```

### 导入 Ollama

在 `qwen_medical_0.5b.gguf` 所在目录创建 `Modelfile`。

```dockerfile
FROM ./qwen_medical_0.5b.gguf

TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{ end }}<|im_start|>assistant
"""

PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
```

```bash
ollama create qwen-medical:0.5b -f Modelfile
ollama list
```

将 `.env` 中的 `OLLAMA_MODEL_NAME` 改为 `qwen-medical:0.5b`，然后重启应用。

### 微调结果

| 训练指标 | 记录值 |
| --- | ---: |
| 训练步数 | 144 步 |
| 训练时长 | 26 分钟（RTX 4060 8 GB） |
| 初始 / 最终 Loss | 1.766 / 1.035 |
| 初始 / 最终准确率（训练日志） | 58.52% / 76.33% |
| 可训练参数占比 | 0.88% |

**项目实验中的模型评分（满分 10 分）**

| 评分模型 | LoRA 微调版 | 官方原版 |
| --- | ---: | ---: |
| Claude Opus 4.6 | 6.55 | 4.45 |
| Gemini 3.1 Pro | 8.50 | 4.00 |
| DeepSeek V3.2 Think | 9.50 | 6.80 |

> **Gemini 3.1 Pro 实验点评**  
> “微调有效修正了原版 0.5B 模型在垂直领域的严重幻觉，使其初步具备了家庭医疗问答的可靠性。在安全关键问题上给出了正确且负责任的回答，而官方原版出现了危险性错误信息。”

## 代码说明

| 模块 | 职责 |
| --- | --- |
| `app.py` | 构建 Gradio 登录、注册和聊天界面。`chat()` 负责路由、检索、模型调用、流式输出和历史记录保存 |
| `rag.py` | 使用 CoROM 生成文本向量，使用 ChromaDB 持久化。文本切片大小为 400、重叠为 50，每次按余弦相似度召回前 3 个文本块 |
| `database.py` | 管理用户与对话历史。`users` 保存账号及密码哈希，`chat_history` 通过 `user_id` 关联用户与消息 |

`app.py` 通过 `call_ollama_stream()` 调用本地模型，通过 `call_gemini()` 处理 Gemini 请求。

## 故障排查

| 问题 | 排查方式 |
| --- | --- |
| Ollama 连接失败 | 运行 `curl http://127.0.0.1:11434/api/tags` 检查服务。若服务未启动，运行 `ollama serve` 或启动对应的 systemd 服务 |
| 数据库连接失败 | 用 `sudo systemctl status mariadb` 或 `sudo systemctl status mysql` 检查服务，核对 `.env` 中的主机、端口、库名和账号 |
| RAG 初始化失败 | 检查 `knowledge_base/` 是否包含 `.txt` 文件，并确认 `EMBEDDING_MODEL` 指向实际模型目录 |
| 更换知识库后仍召回旧内容 | 停止应用，将原索引目录改名备份，再启动应用重建索引。例如 `mv chroma_db chroma_db.backup` |
| 找不到嵌入模型 | 用 `ls ./model_cache/embedding/` 检查下载结果。需要重新下载时，执行 [准备 RAG 知识库](#6-准备-rag-知识库) 中的命令 |
| `10032` 端口被占用 | 用 `lsof -i :10032` 或 `netstat -tlnp \| grep 10032` 确认占用进程，再按该进程的管理方式停止它 |

## 致谢与参考文献

本项目的业务层基于 Warma10032（一只小包子丶）的开源项目进行定制。[cyber-doctor](https://github.com/Warma10032/cyber-doctor)

开发过程中使用了 Roo Code、Trae CN、Claude Sonnet 4.6 和 Gemini 3 Pro。

1. BISHOP C M, BISHOP H.《深度学习基础与概念》[M]. 邹欣、阮思捷、刘志毅、王树良译. 北京：人民邮电出版社，2025.
2. ALAMAR J, GROOTENDORST M.《图解大模型：生成式 AI 原理与实战》[M]. 李博杰译. 北京：人民邮电出版社，2025.
3. BROWN T, MANN B, RYDER N, et al. *Language Models Are Few-Shot Learners*. 2020. [arXiv:2005.14165](https://arxiv.org/abs/2005.14165)
4. KAPLAN J, MCCANDLISH S, HENIGHAN T, et al. *Scaling Laws for Neural Language Models*. 2020. [arXiv:2001.08361](https://arxiv.org/abs/2001.08361)
5. GULLI A. *Agentic Design Patterns: A Hands-On Guide to Building Intelligent Systems*. Cham: Springer, 2025.
6. Warma10032. *cyber-doctor*. 2024-10-12. [GitHub 仓库](https://github.com/Warma10032/cyber-doctor)

## 许可证

项目采用 **GPL-3.0** 许可证。项目使用的 Qwen2.5 模型采用 **Apache 2.0** 许可证。
