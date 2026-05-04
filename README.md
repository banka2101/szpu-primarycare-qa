# 基层医疗AI智能辅助系统
## 项目简介
本课题旨在进行一次RAG与LoRA的部署尝试，内容为设计并实现一套面向基层医疗场景的问答系统。系统以Qwen2.5 0.5B为推理底座，通过Ollama部署于Kylin Linux系统，采用RAG构建知识库，LoRA微调提升医疗专业性，Web端以Gradio框架构建交互界面，由MariaDB持久化存储对话历史。

---

## 系统架构
```plain
┌─────────────────────────────────────────────────────┐
│                   用户交互层                          │
│           Gradio Web UI (流式对话 / 文件上传)          │
├─────────────────────────────────────────────────────┤
│                   业务逻辑层                          │
│     app.py — 核心路由 / 认证 / 对话处理               │
│     rag.py — RAG 检索增强                            │
│     database.py — 数据库操作 (SHA-256 密码哈希)       │
├─────────────────────────────────────────────────────┤
│                   模型服务层                          │
│     Ollama (本地 Qwen 推理)  +  Gemini API (多模态)   │
├─────────────────────────────────────────────────────┤
│                   数据存储层                          │
│     MySQL/MariaDB (用户 + 对话历史)                   │
│     ChromaDB (医疗知识库向量索引)                      │
└─────────────────────────────────────────────────────┘
```

**推理路由策略：**

| 输入类型 | 后端 | 说明 |
| --- | --- | --- |
| 纯文本 | Ollama + RAG | 本地模型 + 知识库增强 |
| 图片/音频 | Gemini API | 云端多模态大模型 |
| 全量模式（可选） | Gemini API | 全部请求走云端 |


---

## 功能特性
+ ✅ **本地大模型推理**：Ollama 部署 Qwen 系列模型，支持离线运行
+ ✅ **RAG 检索增强**：基于《默克家庭医学手册》百万字知识库，有效缓解 AI 幻觉
+ ✅ **LoRA 医疗微调**：消费级显卡可完成的领域特化训练，回答安全性显著提升
+ ✅ **多模态理解**：Google Gemini 支持图片（化验单/症状照片）和音频分析
+ ✅ **流式对话**：Gradio 打字机输出效果，实时响应
+ ✅ **用户认证**：注册/登录系统，密码 SHA-256 哈希加密存储
+ ✅ **对话持久化**：MySQL 存储历史记录，重新登录自动恢复
+ ✅ **云原生兼容**：分层解耦，支持容器化部署（已通过华为云验证）
+ ✅ **双模式切换**：`.env` 一键切换纯本地 / 纯云端模式

---

## 项目结构
```plain
health_guardian/
├── app.py                 # 主程序 — Gradio 界面 + 核心对话逻辑
├── rag.py                 # RAG 检索模块 — ChromaDB 知识库构建与检索
├── database.py            # 数据库模块 — MySQL 用户认证与聊天记录
├── requirements.txt       # Python 依赖列表
├── .env                   # 环境变量配置（修改后重启生效）
├── knowledge_base/        # 医疗知识 txt 文件（需手动放入）
│   └── 默克家庭诊疗手册.txt
├── chroma_db/             # ChromaDB 向量数据库（自动生成）
└── model_cache/           # 嵌入模型缓存目录
    └── embedding/         # CoROM 嵌入模型（从魔搭下载）
```

---

## 环境要求
| 组件 | 要求 |
| --- | --- |
| 操作系统 | Kylin Linux V10 / Ubuntu 20.04+ / CentOS 7+ |
| GPU（本地推理） | NVIDIA GPU（建议 4GB+ 显存），或 CPU-only 模式 |
| Python | 3.10+（推荐 conda 管理） |
| Go | 1.22+（Ollama 源码编译需要） |
| GCC | 11+（Ollama 编译需要 C++17 支持） |
| 数据库 | MySQL 5.7+ / MariaDB 10.3+ |
| 内存 | 8GB+（含模型推理） |


---

## 一、基础环境配置
### 1.1 安装 Conda（Python 环境管理）
```bash
# 下载 Miniconda（以 Linux x86_64 为例）
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh

# 安装
bash Miniconda3-latest-Linux-x86_64.sh
# 按提示操作：回车阅读协议 → yes 接受 → 确认安装路径 → yes 写入 .bashrc

# 重新加载环境变量
source ~/.bashrc

# 创建项目专用虚拟环境（Python 3.10）
conda create -n myenv python=3.10 -y

# 激活环境
conda activate myenv
```

### 1.2 安装系统依赖
```bash
# Kylin Linux / CentOS
sudo yum install -y git cmake make gcc-c++ curl wget mysql-devel pkg-config

# Ubuntu / Debian
sudo apt update
sudo apt install -y git cmake make g++ curl wget libmysqlclient-dev pkg-config
```

---

## 二、GCC 升级（Kylin Linux 必需）
> Kylin Linux 自带的 GCC 版本过低，Ollama 编译需要 C++17 支持（GCC ≥ 8，推荐 11+）。
>

```bash
# ---- 方法一：yum 直接安装（适用 Kylin V10 SP1+）----
sudo yum install -y gcc-toolset-11-gcc gcc-toolset-11-gcc-c++
source /opt/rh/gcc-toolset-11/enable

# 验证版本
gcc --version   # 应显示 11.x
g++ --version

# ---- 方法二：源码编译（yum 不可用时）----
# 下载 GCC 11.4 源码
wget https://ftp.gnu.org/gnu/gcc/gcc-11.4.0/gcc-11.4.0.tar.gz
tar -xzf gcc-11.4.0.tar.gz
cd gcc-11.4.0

# 下载依赖
./contrib/download_prerequisites

# 配置编译（--disable-multilib 跳过 32 位兼容加快编译）
mkdir build && cd build
../configure --enable-languages=c,c++ --disable-multilib

# 编译（-j$(nproc) 使用全部 CPU 核心，耗时约 30-60 分钟）
make -j$(nproc)

# 安装
sudo make install

# 更新系统默认 GCC
sudo update-alternatives --install /usr/bin/gcc gcc /usr/local/bin/gcc 100
sudo update-alternatives --install /usr/bin/g++ g++ /usr/local/bin/g++ 100

# 验证
gcc --version
```

**⚠️**** 注意：** 部分 Kylin Linux 系统的动态链接库较旧，如果编译失败提示 `GLIBCXX_xxx not found`，需额外设置：

```bash
export LD_LIBRARY_PATH=/usr/local/lib64:$LD_LIBRARY_PATH
# 建议写入 ~/.bashrc 永久生效
echo 'export LD_LIBRARY_PATH=/usr/local/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc
```

---

## 三、Go 语言升级（Ollama 编译必需）
> Ollama 需要 Go 1.22+，Kylin Linux 仓库中的 Go 版本通常较旧，需手动升级。
>

```bash
# 查看当前 Go 版本
go version

# 如果版本 < 1.22，下载新版本
wget https://go.dev/dl/go1.22.10.linux-amd64.tar.gz

# 删除旧版本
sudo rm -rf /usr/local/go

# 解压安装
sudo tar -C /usr/local -xzf go1.22.10.linux-amd64.tar.gz

# 配置环境变量
echo 'export PATH=/usr/local/go/bin:$PATH' >> ~/.bashrc
echo 'export GOPATH=$HOME/go' >> ~/.bashrc
source ~/.bashrc

# 验证
go version   # 应显示 go1.22.x
```

---

## 四、Ollama 源码编译部署
> 使用 GCC 11 + Go 1.22 从源码编译 Ollama，解决 Kylin Linux 官方预编译包不兼容问题。
>

```bash
# 克隆 Ollama 源码
cd /root
git clone https://github.com/ollama/ollama.git
cd ollama

# 确认环境
go version    # go1.22+
gcc --version # 11.x+

# 开始编译（耗时约 5-15 分钟，取决于 CPU 性能）
go build -ldflags="-s -w" -o ollama .

# 移动到系统路径
sudo cp ollama /usr/local/bin/

# 验证安装
ollama --version

# 后台启动 Ollama 服务
nohup ollama serve > /var/log/ollama.log 2>&1 &

# 确认服务正常运行
curl http://127.0.0.1:11434/api/tags
```

### 4.1 下载并部署 Qwen 模型
```bash
# 拉取推荐模型（3B 为演示用，0.5B 为 LoRA 微调用）
ollama pull qwen2.5:3b
ollama pull qwen2.5:0.5b
ollama pull qwen2.5:latest     # 默认版本

# 也可以部署 1.5B 蒸馏模型
ollama pull deepseek-r1:1.5b

# 查看已安装的模型列表
ollama list
```

### 4.2 设置 Ollama 开机自启（可选）
```bash
# 创建 systemd 服务文件
sudo tee /etc/systemd/system/ollama.service << 'EOF'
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

# 启用并启动服务
sudo systemctl daemon-reload
sudo systemctl enable ollama
sudo systemctl start ollama

# 检查状态
sudo systemctl status ollama
```

---

## 五、Python 运行环境配置
### 5.1 克隆项目
```bash
# 克隆本项目
git clone https://github.com/你的用户名/health-guardian.git
# 或直接复制文件到服务器
cd /root/health_guardian
```

### 5.2 安装 PyTorch（GPU 推理必需）
```bash
# 确认 CUDA 版本
nvidia-smi

# CUDA 12.4 示例（根据实际情况选择对应的 index-url）
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu124 --no-cache-dir --default-timeout=600

# CUDA 11.8
# pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# CPU-only 模式（无 GPU 时）
# pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### 5.3 安装项目依赖
```bash
# 确保已激活 conda 环境
conda activate myenv

# 进入项目目录
cd /root/health_guardian

# 安装 Python 依赖（使用清华镜像加速）
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 5.4 安装魔搭下载工具
```bash
pip install modelscope
```

---

## 六、MySQL / MariaDB 数据库配置
### 6.1 安装数据库
```bash
# ---- Kylin Linux / CentOS（MariaDB）----
sudo yum install -y mariadb-server mariadb-devel
sudo systemctl start mariadb
sudo systemctl enable mariadb

# ---- Ubuntu ----
# sudo apt install -y mysql-server
# sudo systemctl start mysql
# sudo systemctl enable mysql
```

### 6.2 安全初始化
```bash
# MariaDB
sudo mysql_secure_installation
# 按提示：设置 root 密码 → 移除匿名用户 → 禁止远程 root 登录 → 移除测试库 → 重载权限表
# 一般全部回答 Y 即可
```

### 6.3 创建数据库和用户
```bash
# 登录数据库
sudo mysql -u root -p

# 在 MySQL 命令行中执行：
CREATE DATABASE cyber_doctor CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE USER 'health'@'localhost' IDENTIFIED BY '你的数据库密码';
GRANT ALL PRIVILEGES ON cyber_doctor.* TO 'health'@'localhost';
FLUSH PRIVILEGES;
EXIT;
```

---

## 七、项目部署
### 7.1 配置文件 .env
在项目根目录创建 `.env` 文件：

```bash
cd /root/health_guardian
vim .env   # 或 nano .env
```

填入以下内容（**务必修改标注 **`修改`** 的字段**）：

```properties
# ============================================================
# 健康守门人 - 环境变量配置文件
# 修改后重启 app.py 才会生效
# ============================================================

# ---- 本地 Ollama 模型配置 ----
OLLAMA_BASE_URL=http://127.0.0.1:11434/v1
OLLAMA_API_KEY=ollama
OLLAMA_MODEL_NAME=qwen2.5:latest

# ---- 推理后端选择 ----
# ollama  = 纯文字用本地 Ollama+RAG，图片/音频用 Gemini
# gemini  = 所有请求都走 Gemini（不需要启动 Ollama，不使用 RAG）
BACKEND_MODE=ollama

# ---- Gemini 多模态配置（处理图片和音频时使用）----
# 如果不需要图片/音频功能，可以留空
GEMINI_BASE_URL=
GEMINI_API_KEY=                          # <-- 修改
GEMINI_MODEL=gemini-3-flash

# ---- MySQL 数据库配置 ----
DB_HOST=localhost
DB_PORT=3306
DB_NAME=cyber_doctor
DB_USER=health                           # <-- 修改（前面创建的用户名）
DB_PASSWORD=你的数据库密码                # <-- 修改

# ---- RAG 知识库配置 ----
RAG_ENABLED=true
KNOWLEDGE_DIR=./knowledge_base
CHROMA_DIR=./chroma_db
HF_ENDPOINT=https://hf-mirror.com
EMBEDDING_MODEL=./model_cache/embedding
EMBEDDING_CACHE=./model_cache
```

### 7.2 下载 CoROM 中文嵌入模型
```bash
# 使用魔搭社区下载嵌入模型
python3 -c "
from modelscope import snapshot_download
snapshot_download(
    'iic/nlp_corom_sentence-embedding_chinese-base',
    cache_dir='./model_cache/embedding'
)
"

# 确认下载路径（后续 .env 中 EMBEDDING_MODEL 要对应）
ls ./model_cache/embedding/
# 一般路径为：./model_cache/embedding/iic/nlp_corom_sentence-embedding_chinese-base
```

**⚠️**** 注意：** 如果下载后的目录结构与预期不同，请用 `ls ./model_cache/embedding/` 确认实际目录名，然后在 `.env` 中修改 `EMBEDDING_MODEL` 为实际路径。

### 7.3 准备 RAG 知识库文件
```bash
# 创建知识库目录
mkdir -p /root/health_guardian/knowledge_base

# 将《默克家庭医学手册》txt 文件放入该目录
# 可通过 SCP / FTP 等方式上传
# 文件应使用 UTF-8 编码（GBK 编码也支持自动转换）

# 示例：通过 SCP 上传
# scp 默克家庭诊疗手册.txt root@服务器IP:/root/health_guardian/knowledge_base/
```

---

## 八、启动运行
### 8.1 启动命令汇总
```bash
# 终端1：激活环境
conda activate myenv

# 终端1：进入项目目录
cd /root/health_guardian

# 终端2：启动 Ollama 服务（如果还没启动）
ollama serve

# 终端1：启动主程序
python app.py
```

启动成功后会显示：

```plain
==================================================
健康守门人 启动中...
推理模式: OLLAMA
==================================================
[启动] 正在初始化数据库...
[数据库] 表结构初始化完成
[启动] 正在初始化RAG知识库...
[RAG] 正在加载嵌入模型: ./model_cache/embedding
[RAG] 嵌入模型加载完成
[RAG] 检测到已有知识库，直接加载: ./chroma_db
[RAG] 知识库加载完成
[启动] RAG知识库就绪
[启动] 初始化完成，正在启动界面...
Running on local URL:  http://0.0.0.0:10032
```

### 8.2 浏览器访问
```plain
http://服务器IP:10032
```

首次使用需先注册账号，密码经 SHA-256 哈希后存入数据库，不存储明文。

### 8.3 华为云部署注意事项
如果在华为云等云平台上部署，注意以下事项：

+ **安全组规则**：在控制台开放 `10032` 端口（TCP 入方向）
+ **公网 IP**：使用云服务器的公网 IP 访问
+ **Ollama 端口**：`11434` 端口仅本地监听即可，无需对外开放

### 8.4 关闭与重启
```bash
# 停止 app.py：Ctrl + C

# 重启 Ollama
pkill ollama
ollama serve &

# 重新启动项目
conda activate myenv
cd /root/health_guardian
python app.py
```

---

## 九、LoRA 微调（Windows端微调）
如果想自行微调 Qwen 模型以提升医疗问答能力，可参考以下流程。**已微调完成的 GGUF 模型文件可直接导入 Ollama 使用，无需重新训练。**

### 9.1 微调环境配置（Windows / Linux）
```bash
# 安装 PyTorch（CUDA 12.4 示例）
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu124 --no-cache-dir --default-timeout=600

# 安装微调依赖（清华镜像）
pip install modelscope transformers peft trl datasets accelerate bitsandbytes -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 9.2 下载基座模型
```python
# 从阿里云魔搭社区下载 Qwen2.5-0.5B-Instruct
from modelscope import snapshot_download
snapshot_download(
    'Qwen/Qwen2.5-0.5B-Instruct',
    cache_dir='./models'
)
```

### 9.3 训练集格式（JSONL）
训练集为 JSONL 格式，每行一条对话数据：

```json
{"messages":[{"role":"system","content":"你是一个专业的家庭医疗助手，回答准确、清晰，并在必要时建议就医。"},{"role":"user","content":"老年人如何预防和处理中暑？"},{"role":"assistant","content":"老年人预防和处理中暑的方法如下：1. 预防中暑：- 避免高温环境：尽量避免在高温时段（10:00-16:00）外出……"}]}
```

> 本次实验使用字节跳动 Trae CN 编程 AI 合成训练数据，共 758 段对话（约 300 段不重复），调用智谱 GLM-5 和豆包-Seed-Code 生成。
>

### 9.4 LoRA 微调代码
```python
# train_lora.py
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTConfig, SFTTrainer
from datasets import load_dataset

# 加载模型和分词器
model_path = "./models/Qwen2___5-0___5B-Instruct"
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    trust_remote_code=True,
    torch_dtype="auto"
)
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

# LoRA 配置
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=8,                     # 秩
    lora_alpha=16,           # 缩放系数
    lora_dropout=0.05,       # Dropout 防止过拟合
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",   # 注意力层
        "gate_proj", "up_proj", "down_proj"        # FFN 层
    ],
    bias="none"
)

# 应用 LoRA
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()   # 仅约 0.88% 参数可训练

# 训练配置
training_args = SFTConfig(
    output_dir="./output_0.5b",
    num_train_epochs=3,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=16,
    learning_rate=1e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    bf16=True,                            # RTX 40 系列支持 BF16
    logging_steps=10,
    save_steps=100,
    save_total_limit=2,
    dataloader_num_workers=0,             # Windows 下必须为 0
    optim="paged_adamw_8bit",             # 8bit 优化器节省显存
    max_grad_norm=1.0,
    report_to="none",
    max_length=512,
    dataset_text_field="text",
)

# 加载数据集
dataset = load_dataset("json", data_files="./train_data.jsonl", split="train")

# 格式化对话数据
def format_chat(example):
    messages = example["messages"]
    return {"text": tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )}

dataset = dataset.map(format_chat)

# 开始训练
trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    tokenizer=tokenizer,
)
trainer.train()

# 保存 LoRA 权重
model.save_pretrained("./lora_output")
```

### 9.5 LoRA 权重合并
```python
# merge_lora.py
from peft import PeftModel
from transformers import AutoModelForCausalLM

base_model = AutoModelForCausalLM.from_pretrained(
    "./models/Qwen2___5-0___5B-Instruct",
    trust_remote_code=True,
    torch_dtype="auto"
)

model = PeftModel.from_pretrained(base_model, "./lora_output")
merged_model = model.merge_and_unload()          # 合并权重（不可逆）
merged_model.save_pretrained("./output_0.5b/merged_model")
```

### 9.6 GGUF 量化转换
```bash
# 克隆 llama.cpp（含转换脚本）
git clone https://github.com/ggerganov/llama.cpp.git
cd llama.cpp

# 安装转换依赖
pip install -r requirements.txt

# 转换 HuggingFace 模型为 GGUF（q8_0 量化）
set PYTHONUTF8=1 && python convert_hf_to_gguf.py \
    ../output_0.5b/merged_model \
    --outfile ../qwen_medical_0.5b.gguf \
    --outtype q8_0

# Linux 下：
PYTHONUTF8=1 python convert_hf_to_gguf.py \
    ../output_0.5b/merged_model \
    --outfile ../qwen_medical_0.5b.gguf \
    --outtype q8_0
```

### 9.7 导入 Ollama
```bash
# 创建 Modelfile
cat > Modelfile << 'EOF'
FROM ./qwen_medical_0.5b.gguf
TEMPLATE """{{ if .System }}<|im_start|>system
{{ .System }}<|im_end|>
{{ end }}{{ if .Prompt }}<|im_start|>user
{{ .Prompt }}<|im_end|>
{{ end }}<|im_start|>assistant
"""
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
EOF

# 导入为 Ollama 模型
ollama create qwen-medical:0.5b -f Modelfile

# 验证
ollama list
```

导入后在 `.env` 中将 `OLLAMA_MODEL_NAME` 改为 `qwen-medical:0.5b` 即可使用微调后的模型。

### 9.8 微调效果（日志数据）
| 指标 | 数值 |
| --- | --- |
| 训练步数 | 144 步 |
| 训练时长 | 26 分钟 (RTX 4060 8GB) |
| 初始 Loss | 1.766 |
| 最终 Loss | 1.035 |
| 初始准确率 | 58.52% |
| 最终准确率 | 76.33% |
| 可训练参数量 | 仅 0.88% |


**3 个云端旗舰大模型交叉打分（满分 10）：**

| 评分模型 | LoRA 微调 | 官方原版 |
| --- | --- | --- |
| Claude Opus 4.6 | 6.55 | 4.45 |
| Gemini 3.1 Pro | 8.50 | 4.00 |
| DeepSeek V3.2 Think | 9.50 | 6.80 |


> **Gemini 3.1 Pro 点评：** "微调有效修正了原版 0.5B 模型在垂直领域的严重幻觉，使其初步具备了家庭医疗问答的可靠性。在安全关键问题上给出了正确且负责任的回答，而官方原版出现了危险性错误信息。"
>

---

## 十、代码架构说明
### 10.1 app.py — 主程序
+ **用户交互层**：Gradio Web 界面，登录/注册/聊天面板
+ **核心对话逻辑**：`chat()` 函数 — 路由判断 → RAG 检索 → 模型调用 → 流式输出 → 保存记录
+ **模型调用**：`call_ollama_stream()`（流式）、`call_gemini()`（多模态）
+ **推理模式切换**：通过 `BACKEND_MODE` 环境变量控制，支持 ollama / gemini 两种模式

### 10.2 rag.py — RAG 检索模块
+ **嵌入模型**：阿里云 CoROM 中文嵌入模型（`iic/nlp_corom_sentence-embedding_chinese-base`）
+ **向量数据库**：ChromaDB（本地持久化存储于 `chroma_db/`）
+ **文本切片**：`RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)`
+ **检索策略**：余弦相似度检索，每次召回 Top-3 最相关文本块

### 10.3 database.py — 数据库模块
+ **用户表 (users)**：`id`、`username`、`password_hash`（SHA-256）、`created_at`
+ **对话历史表 (chat_history)**：`id`、`user_id`（外键）、`user_message`、`bot_response`、`created_at`
+ **安全措施**：密码以 SHA-256 哈希存储，数据库不存明文

---

## 十一、故障排查
### Ollama 连接失败
```bash
# 确认 Ollama 服务是否运行
curl http://127.0.0.1:11434/api/tags

# 如果未运行，启动它
ollama serve
```

### MySQL 连接失败
```bash
# 确认 MySQL 服务状态
sudo systemctl status mariadb
# 或
sudo systemctl status mysql

# 如果未运行
sudo systemctl start mariadb

# 检查 .env 中的数据库连接信息是否正确
```

### RAG 初始化失败
```bash
# 检查知识库目录是否有 txt 文件
ls knowledge_base/

# 如果知识库为空，放入《默克家庭诊疗手册》txt 文件后重启

# 如果想重新构建知识库（如更换了知识库文件）
rm -rf chroma_db/
# 然后重启 app.py，系统会自动重建
```

### 端口被占用
```bash
# 查看端口占用
netstat -tlnp | grep 10032
# 或
lsof -i :10032

# 杀死占用进程
kill -9 <PID>
```

### 嵌入式模型下载失败
```bash
# 手动下载
pip install modelscope
python3 -c "from modelscope import snapshot_download; snapshot_download('iic/nlp_corom_sentence-embedding_chinese-base', cache_dir='./model_cache/embedding')"

# 确认下载路径后在 .env 中设置
ls model_cache/embedding/
```

---

## 致谢
本项目业务层基于 GitHub 开源项目 [cyber-doctor](https://github.com/Warma10032/cyber-doctor)（作者：Warma10032 一只小包子丶）进行定制化删改。

项目所使用的 Agent 编程工具及模型：Roo Code、Trae CN、Claude Sonnet 4.6、Gemini 3 Pro

---

## 参考文献
1. BISHOP C M, BISHOP H. 深度学习基础与概念[M]. 邹欣, 阮思捷, 刘志毅, 王树良, 译. 北京: 人民邮电出版社, 2025.
2. ALAMAR J, GROOTENDORST M. 图解大模型：生成式AI原理与实战[M]. 李博杰, 译. 北京: 人民邮电出版社, 2025.
3. BROWN T, MANN B, RYDER N, et al. Language models are few-shot learners[EB/OL]. (2020-05-28). [https://arxiv.org/abs/2005.14165](https://arxiv.org/abs/2005.14165).
4. KAPLAN J, MCCANDLISH S, HENIGHAN T, et al. Scaling laws for neural language models[EB/OL]. (2020-04-30). [https://arxiv.org/abs/2001.08361](https://arxiv.org/abs/2001.08361).
5. GULLI A. Agentic Design Patterns: A Hands-On Guide to Building Intelligent Systems[M]. Cham: Springer, 2025.
6. Warma10032. cyber-doctor[EB/OL]. (2024-10-12). [https://github.com/Warma10032/cyber-doctor](https://github.com/Warma10032/cyber-doctor).

---

## 许可证
本项目基于 GPL-3.0 协议开源。使用的 Qwen 2.5 模型为 Apache 2.0 协议。

