# app.py
# 健康守门人 - 基层医疗AI智能辅助系统
# 主程序入口，运行这一个文件即可启动整个系统
#
# 架构说明：
#   用户交互层：Gradio Web界面（浏览器访问）
#   业务逻辑层：本文件中的处理函数
#   模型服务层：Ollama本地模型 或 Gemini云端API（通过.env中BACKEND_MODE切换）
#   数据持久化层：MySQL（用户账号和对话历史）+ ChromaDB（知识库向量索引）
#
# 推理后端说明（在.env中配置BACKEND_MODE）：
#   ollama模式：纯文字问题 → 本地Ollama + RAG知识库增强；图片/音频 → Gemini
#   gemini模式：所有请求都走Gemini云端API，不需要启动Ollama，不使用RAG

import os
import base64
import mimetypes
import json
import requests

import gradio as gr
from dotenv import load_dotenv

# 必须最先加载.env，后续所有os.getenv都依赖它
load_dotenv()

# 导入自己写的模块
from database import create_tables, create_user, verify_user, save_message, get_history
from rag import init_rag, retrieve

# ============================================================
# 从.env读取所有配置参数
# ============================================================

# 推理后端模式：ollama 或 gemini
BACKEND_MODE = os.getenv("BACKEND_MODE", "ollama").strip().lower()

# 本地Ollama配置（BACKEND_MODE=ollama时使用）
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
OLLAMA_API_KEY  = os.getenv("OLLAMA_API_KEY", "ollama")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL_NAME", "qwen2.5:latest")

# Gemini配置（处理图片/音频时使用，或BACKEND_MODE=gemini时全量使用）
GEMINI_BASE_URL = os.getenv("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
GEMINI_API_KEY  = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL    = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

# RAG开关：true=启用知识库增强，false=关闭
RAG_ENABLED = os.getenv("RAG_ENABLED", "true").strip().lower() == "true"


# ============================================================
# 启动时初始化（按顺序执行）
# ============================================================

print("=" * 50)
print("健康守门人 启动中...")
print(f"推理模式: {BACKEND_MODE.upper()}")
print("=" * 50)

# 初始化数据库表结构（已存在则跳过）
print("[启动] 正在初始化数据库...")
create_tables()

# 根据模式决定是否初始化RAG
if BACKEND_MODE == "ollama" and RAG_ENABLED:
    print("[启动] 正在初始化RAG知识库...")
    print("[启动] 知识库已存在则直接加载，不存在则重新构建（首次较慢）")
    rag_available = init_rag()
    if rag_available:
        print("[启动] RAG知识库就绪")
    else:
        print("[启动] RAG知识库不可用，将直接回答（无知识库增强）")
else:
    rag_available = False
    if BACKEND_MODE == "gemini":
        print("[启动] Gemini模式，跳过RAG初始化")
    else:
        print("[启动] RAG已关闭（RAG_ENABLED=false）")

print("[启动] 初始化完成，正在启动界面...")


# ============================================================
# 工具函数
# ============================================================

def file_to_base64(file_path: str) -> tuple[str, str]:
    """
    将文件读取并转换为Base64编码字符串。
    Gemini API通过Base64接收图片和音频数据。
    返回 (base64字符串, MIME类型)。
    """
    # 自动识别文件MIME类型
    mime_type, _ = mimetypes.guess_type(file_path)

    # 如果系统识别不出来，根据扩展名手动映射
    if mime_type is None:
        ext = file_path.lower().split(".")[-1]
        mime_map = {
            "jpg":  "image/jpeg",
            "jpeg": "image/jpeg",
            "png":  "image/png",
            "mp3":  "audio/mpeg",
            "wav":  "audio/wav",
            "m4a":  "audio/mp4"
        }
        mime_type = mime_map.get(ext, "application/octet-stream")

    with open(file_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")

    return b64, mime_type


# ============================================================
# 模型调用函数
# ============================================================

def call_ollama_stream(prompt: str, history: list):
    """
    调用本地Ollama模型，流式生成回复（边生成边显示）。
    history格式为Gradio6新格式：[{"role": "user"/"assistant", "content": "..."}, ...]
    使用生成器（yield）实现流式输出效果。
    """
    # 构建消息列表，第一条是系统提示，定义AI角色和行为规范
    messages = [
        {
            "role": "system",
            "content": (
                "你是「健康守门人」，一个专业的基层医疗AI助手。"
                "请用简洁、专业、易懂的语言回答用户的健康和医疗问题。"
                "如果不确定，请建议用户就医。"
                "不要提供具体的用药剂量建议。"
                "回答时请使用中文。"
            )
        }
    ]

    # 将历史对话拼入消息列表（只取最近20条，避免超出模型上下文窗口）
    for msg in history[-20:]:
        role    = msg.get("role", "")
        content = msg.get("content", "")
        if role in ["user", "assistant"] and content:
            messages.append({"role": role, "content": str(content)})

    # 追加当前用户的问题（已经过RAG增强的prompt）
    messages.append({"role": "user", "content": prompt})

    headers = {
        "Authorization": f"Bearer {OLLAMA_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": True,        # 开启流式输出
        "repeat_penalty": 1.1, # 重复惩罚，减少模型重复说同样的话
        "temperature": 0.7     # 温度，控制回答的随机性（0=保守，1=创意）
    }

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/chat/completions",
            headers=headers,
            json=payload,
            stream=True,
            timeout=2400  # 超时2400秒，避免模型生成慢时断连
        )

        result = ""
        # 逐行读取流式响应
        for line in response.iter_lines():
            if not line:
                continue
            line_str = line.decode("utf-8")
            # 流式响应每行以"data: "开头
            if not line_str.startswith("data: "):
                continue
            data_str = line_str[6:]
            # "[DONE]"表示生成结束
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
                delta = chunk["choices"][0]["delta"].get("content", "")
                if delta:
                    result += delta
                    yield result  # 每收到一个token就yield一次，实现实时显示
            except Exception:
                continue

    except requests.exceptions.ConnectionError:
        yield "❌ 无法连接到Ollama服务，请确认Ollama已启动（执行：ollama serve）"
    except requests.exceptions.Timeout:
        yield "❌ Ollama响应超时，请检查模型是否正常加载"
    except Exception as e:
        yield f"❌ 调用Ollama时出错：{str(e)}"


def call_gemini(text: str, media_files: list) -> str:
    """
    调用Gemini API处理图片或音频（非流式，等待完整回复）。
    支持图片（jpg/png）和音频（mp3/wav/m4a）。
    文件通过Base64编码传输给API。
    """
    if not GEMINI_API_KEY:
        return (
            "❌ 未配置Gemini API Key。\n"
            "请在.env文件中填写 GEMINI_API_KEY=你的密钥"
        )

    # 构建多模态消息内容列表
    content = []

    # 把每个文件转成Base64，按类型拼入消息
    for file_path in media_files:
        b64, mime_type = file_to_base64(file_path)

        if mime_type.startswith("image/"):
            # 图片格式：image_url类型
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{mime_type};base64,{b64}"
                }
            })
        elif mime_type.startswith("audio/"):
            # 音频格式：input_audio类型
            fmt = file_path.split(".")[-1].lower()
            content.append({
                "type": "input_audio",
                "input_audio": {
                    "data": b64,
                    "format": fmt
                }
            })

    # 追加文字问题，如果没有文字则给一个默认提示
    if text:
        content.append({"type": "text", "text": text})
    else:
        content.append({
            "type": "text",
            "text": "请描述这个文件的内容。如果是医疗相关的图片或音频，请给出专业分析。"
        })

    headers = {
        "Authorization": f"Bearer {GEMINI_API_KEY}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": GEMINI_MODEL,
        "messages": [
            {
                "role": "system",
                "content": (
                    "你是「健康守门人」，一个专业的基层医疗AI助手。"
                    "请用简洁、专业、易懂的语言回答用户的健康和医疗问题。"
                    "如果是医疗图片请给出专业分析，但要提醒用户以医生诊断为准。"
                    "回答时请使用中文。"
                )
            },
            {
                "role": "user",
                "content": content
            }
        ]
    }

    try:
        base_url = GEMINI_BASE_URL.rstrip("/") + "/"
        resp = requests.post(
            f"{base_url}chat/completions",
            headers=headers,
            json=payload,
            timeout=2400
        )
        result = resp.json()

        # 检查API是否返回了错误信息
        if "error" in result:
            return f"❌ Gemini API错误：{result['error'].get('message', str(result['error']))}"

        return result["choices"][0]["message"]["content"]

    except requests.exceptions.Timeout:
        return "❌ Gemini响应超时，请稍后重试"
    except Exception as e:
        return f"❌ 调用Gemini时出错：{str(e)}"


# ============================================================
# 核心对话处理函数
# ============================================================

def chat(user_state, chatbot, text_input, file_input):
    """
    处理用户的每一次输入，生成AI回复。
    使用生成器（yield）实现流式输出，让用户看到逐字生成的效果。
    Gradio 6新格式：chatbot是 [{"role":..., "content":...}, ...] 列表。

    处理流程：
    1. 检查登录状态
    2. 解析输入（文字 + 文件）
    3. 判断用哪个模型（Ollama或Gemini）
    4. RAG检索相关知识（Ollama模式下）
    5. 调用模型生成回复
    6. 保存对话记录到数据库
    """

    # ---- 检查登录状态，未登录不处理 ----
    if not user_state:
        gr.Warning("请先登录！")
        yield chatbot
        return

    # ---- 解析文字输入 ----
    user_text = text_input.strip() if text_input else ""

    # ---- 解析文件输入（支持多文件） ----
    uploaded_files = []
    if file_input is not None:
        if isinstance(file_input, list):
            uploaded_files = [f for f in file_input if f is not None]
        else:
            uploaded_files = [file_input]

    # 筛选出支持的媒体文件格式（图片和音频）
    media_files = []
    for f in uploaded_files:
        ext = f.lower().split(".")[-1]
        if ext in ["jpg", "jpeg", "png", "mp3", "wav", "m4a"]:
            media_files.append(f)

    # 文字和文件都为空，提示用户
    if not user_text and not media_files:
        gr.Warning("请输入问题或上传文件")
        yield chatbot
        return

    # ---- 构建显示在界面上的用户消息（包含文件名提示） ----
    display_text = user_text
    if media_files:
        file_names = [os.path.basename(f) for f in media_files]
        suffix = f"\n[已上传: {', '.join(file_names)}]"
        display_text = (user_text + suffix) if user_text else suffix.strip()

    # 先追加用户消息和AI占位符，让界面立即有响应感
    chatbot.append({"role": "user",      "content": display_text})
    chatbot.append({"role": "assistant", "content": "▌"})
    yield chatbot

    # ---- 根据后端模式和输入类型决定调用哪个模型 ----
    bot_response = ""

    if BACKEND_MODE == "gemini":
        # Gemini全量模式：所有请求都走Gemini
        chatbot[-1]["content"] = "正在思考..."
        yield chatbot
        bot_response = call_gemini(user_text, media_files)
        chatbot[-1]["content"] = bot_response
        yield chatbot

    elif media_files:
        # Ollama模式但有图片/音频：转给Gemini处理多模态
        chatbot[-1]["content"] = "正在分析文件..."
        yield chatbot
        bot_response = call_gemini(user_text, media_files)
        chatbot[-1]["content"] = bot_response
        yield chatbot

    else:
        # Ollama模式，纯文字：先RAG检索，再调用Ollama
        rag_context = retrieve(user_text) if rag_available else ""

        if rag_context:
            # 有检索到相关知识：构建增强prompt，要求模型详细引用资料回答
            enhanced_prompt = (
                f"你是一个专业的医学助手。请根据以下参考资料，尽可能详细地回答用户问题。\n"
                f"要求：\n"
                f"1. 直接引用参考资料中的原文内容\n"
                f"2. 回答要详细完整，不要省略重要信息\n"
                f"3. 如果资料中没有相关内容，请根据医学知识详细回答\n\n"
                f"【参考资料】\n{rag_context}\n\n"
                f"【用户问题】\n{user_text}\n\n"
                f"【详细回答】\n"
            )
        else:
            # 没有检索到相关知识：直接用原始问题
            enhanced_prompt = user_text

        # 流式调用Ollama，把当前assistant占位符之前的历史传给模型
        for partial_response in call_ollama_stream(enhanced_prompt, chatbot[:-1]):
            bot_response = partial_response
            chatbot[-1]["content"] = bot_response + "▌"  # 末尾加光标动画
            yield chatbot

        # 生成完毕，去掉末尾光标
        chatbot[-1]["content"] = bot_response
        yield chatbot

    # ---- 保存对话记录到数据库（只保存纯文字问题，不保存文件） ----
    if bot_response and user_text:
        try:
            save_message(user_state["id"], user_text, bot_response)
        except Exception as e:
            print(f"[数据库] 保存对话记录失败: {e}")


# ============================================================
# 用户认证函数
# ============================================================

def handle_login(username, password):
    """
    处理登录请求。
    验证成功后加载该用户的历史对话，并切换到聊天界面。
    """
    if not username or not password:
        gr.Warning("用户名和密码不能为空")
        return None, [], gr.update(visible=True), gr.update(visible=False)

    user = verify_user(username, password)

    if user:
        # 从数据库加载历史对话，转换为Gradio6新格式
        raw_history = get_history(user["id"])
        history = []
        for item in raw_history:
            # get_history返回 [[user_msg, bot_msg], ...] 格式
            if isinstance(item, (list, tuple)) and len(item) == 2:
                user_msg, bot_msg = item
                if user_msg:
                    history.append({"role": "user",      "content": str(user_msg)})
                if bot_msg:
                    history.append({"role": "assistant", "content": str(bot_msg)})
            elif isinstance(item, dict):
                # 如果已经是dict格式则直接使用
                history.append(item)

        gr.Info(f"欢迎回来，{username}！")
        return (
            user,
            history,
            gr.update(visible=False),  # 隐藏登录面板
            gr.update(visible=True)    # 显示聊天面板
        )
    else:
        gr.Warning("用户名或密码错误")
        return None, [], gr.update(visible=True), gr.update(visible=False)


def handle_register(username, password, confirm_password):
    """
    处理注册请求。
    校验输入格式后写入数据库，返回结果提示文字。
    """
    if not username or not password or not confirm_password:
        return "❌ 所有字段不能为空"
    if len(username) < 2:
        return "❌ 用户名至少2个字符"
    if len(password) < 6:
        return "❌ 密码至少6个字符"
    if password != confirm_password:
        return "❌ 两次输入的密码不一致"

    success, msg = create_user(username, password)
    if success:
        return "✅ 注册成功！请切换到登录标签页登录。"
    else:
        return f"❌ 注册失败：{msg}"


def handle_logout():
    """
    处理退出登录。
    清空用户状态和聊天记录，切换回登录界面。
    """
    return (
        None,                          # 清空user_state
        [],                            # 清空聊天记录
        gr.update(visible=True),       # 显示登录面板
        gr.update(visible=False)       # 隐藏聊天面板
    )


# ============================================================
# 界面状态栏文字（显示当前运行模式）
# ============================================================

def get_status_text():
    """
    生成显示在界面上的状态说明文字。
    让用户知道当前用的是哪种模式、RAG是否可用、Gemini是否配置。
    """
    mode = "🤖 Gemini全量模式" if BACKEND_MODE == "gemini" else "🖥️ 本地Ollama模式"

    if BACKEND_MODE == "gemini":
        rag_info = "📚 RAG：已跳过（Gemini模式）"
    elif not RAG_ENABLED:
        rag_info = "📚 RAG：已关闭"
    elif rag_available:
        rag_info = "📚 RAG知识库：✅ 已加载"
    else:
        rag_info = "📚 RAG知识库：⚠️ 未加载"

    gemini_info = "🖼️ 图片/音频：✅ 已配置" if GEMINI_API_KEY else "🖼️ 图片/音频：⚠️ 未配置Gemini Key"

    return f"{mode} | {rag_info} | {gemini_info}"


# ============================================================
# Gradio界面构建（兼容Gradio 6新格式）
# ============================================================

with gr.Blocks(title="健康守门人") as demo:

    # user_state：存储当前登录用户信息，None表示未登录
    user_state = gr.State(None)

    gr.Markdown(
        "# 🏥 健康守门人\n##### 基层医疗AI智能辅助系统",
        elem_id="title"
    )

    # ================================================================
    # 登录/注册面板（未登录时显示）
    # ================================================================
    with gr.Group(visible=True) as login_panel:

        with gr.Tab("登录"):
            gr.Markdown("### 请登录")
            login_username = gr.Textbox(
                label="用户名",
                placeholder="输入用户名",
                max_lines=1
            )
            login_password = gr.Textbox(
                label="密码",
                placeholder="输入密码",
                type="password",
                max_lines=1
            )
            login_btn = gr.Button("登录", variant="primary", size="lg")

        with gr.Tab("注册新账号"):
            gr.Markdown("### 注册账号")
            reg_username = gr.Textbox(
                label="用户名",
                placeholder="设置用户名（至少2个字符）",
                max_lines=1
            )
            reg_password = gr.Textbox(
                label="密码",
                placeholder="设置密码（至少6个字符）",
                type="password",
                max_lines=1
            )
            reg_confirm = gr.Textbox(
                label="确认密码",
                placeholder="再次输入密码",
                type="password",
                max_lines=1
            )
            reg_btn    = gr.Button("注册", variant="secondary", size="lg")
            reg_status = gr.Markdown("")

    # ================================================================
    # 聊天面板（登录后显示）
    # ================================================================
    with gr.Group(visible=False) as chat_panel:

        with gr.Row():
            with gr.Column(scale=8):
                gr.Markdown("### 💬 医疗咨询")
            with gr.Column(scale=2):
                logout_btn = gr.Button("退出登录", size="sm", variant="stop")

        # 聊天记录展示区
        chatbot = gr.Chatbot(
            label="对话记录",
            height=480,
            placeholder=(
                "👋 你好！我是健康守门人。\n\n"
                "你可以：\n"
                "- 直接输入医疗健康问题\n"
                "- 上传 JPG / PNG 图片（化验单、症状照片等）\n"
                "- 上传 MP3 音频描述症状\n\n"
                "⚠️ 本系统仅供参考，不替代专业医疗诊断。"
            )
        )

        # 状态栏：显示当前运行模式
        gr.Markdown(get_status_text())

        with gr.Row():
            with gr.Column(scale=7):
                text_input = gr.Textbox(
                    label="输入问题",
                    placeholder="输入你的健康或医疗问题...",
                    lines=3,
                    max_lines=6,
                    show_label=False
                )
            with gr.Column(scale=3):
                file_input = gr.File(
                    label="上传图片或音频",
                    file_types=[".jpg", ".jpeg", ".png", ".mp3", ".wav", ".m4a"],
                    file_count="multiple"
                )

        with gr.Row():
            submit_btn = gr.Button("发送", variant="primary", size="lg", scale=3)
            clear_btn  = gr.ClearButton(
                components=[chatbot, text_input, file_input],
                value="清空对话",
                size="lg",
                scale=1
            )

        gr.Markdown(
            """
            ---
            **说明：**
            纯文字问题 → 本地Ollama模型（结合医疗知识库） |
            上传图片/音频 → Gemini多模态API分析 |
            对话记录自动保存，重新登录后恢复
            """
        )

    # ================================================================
    # 事件绑定：把界面组件和处理函数连接起来
    # ================================================================

    # 点击登录按钮
    login_btn.click(
        fn=handle_login,
        inputs=[login_username, login_password],
        outputs=[user_state, chatbot, login_panel, chat_panel]
    )

    # 在密码框按回车也触发登录
    login_password.submit(
        fn=handle_login,
        inputs=[login_username, login_password],
        outputs=[user_state, chatbot, login_panel, chat_panel]
    )

    # 点击注册按钮
    reg_btn.click(
        fn=handle_register,
        inputs=[reg_username, reg_password, reg_confirm],
        outputs=[reg_status]
    )

    # 点击发送按钮：发送消息，发送完清空输入框和文件
    submit_btn.click(
        fn=chat,
        inputs=[user_state, chatbot, text_input, file_input],
        outputs=[chatbot]
    ).then(
        fn=lambda: (None, None),
        outputs=[text_input, file_input]
    )

    # 在输入框按回车也触发发送
    text_input.submit(
        fn=chat,
        inputs=[user_state, chatbot, text_input, file_input],
        outputs=[chatbot]
    ).then(
        fn=lambda: (None, None),
        outputs=[text_input, file_input]
    )

    # 点击退出登录
    logout_btn.click(
        fn=handle_logout,
        inputs=[],
        outputs=[user_state, chatbot, login_panel, chat_panel]
    )


# ============================================================
# 启动Web服务
# ============================================================

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",   # 监听所有网卡，局域网内其他设备也能访问
        server_port=10032,        # 端口号，浏览器访问 http://服务器IP:10032
        share=False,              # 不生成公网分享链接
        show_error=True,          # 显示详细错误信息，方便调试
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="cyan",
        ),
        css="""
            #title { text-align: center; padding: 20px 0 10px 0; }
            .status-bar { font-size: 0.8em; color: #888; }
            footer { display: none !important; }
        """
    )