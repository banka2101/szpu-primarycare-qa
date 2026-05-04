# database.py
# 数据库模块：负责用户认证和对话历史的存储与读取
# 数据库：MySQL/MariaDB
# 密码加密：SHA-256哈希，数据库里只存哈希值，不存明文密码

import hashlib
import mysql.connector
from mysql.connector import Error
import os
from dotenv import load_dotenv

load_dotenv()


def get_connection():
    """
    创建并返回一个MySQL数据库连接。
    每次需要操作数据库时调用，用完自动关闭，避免连接长期占用。
    连接参数全部从.env读取，不写死在代码里。
    """
    return mysql.connector.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=int(os.getenv("DB_PORT", 3306)),
        database=os.getenv("DB_NAME", "cyber_doctor"),
        user=os.getenv("DB_USER", "root"),
        password=os.getenv("DB_PASSWORD", "")
    )


def hash_password(password: str) -> str:
    """
    对密码进行SHA-256哈希加密。
    SHA-256是单向不可逆的，即使数据库泄露也无法还原原始密码。
    """
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def create_tables():
    """
    初始化数据库表结构。
    使用 IF NOT EXISTS，保证多次运行不会报错（幂等操作）。
    建两张表：
      - users：存用户名和密码哈希值
      - chat_history：存每条对话记录，通过user_id关联到用户
    """
    conn = get_connection()
    cursor = conn.cursor()

    # 用户表：存账号信息
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INT AUTO_INCREMENT PRIMARY KEY,
            username VARCHAR(255) UNIQUE NOT NULL,
            password_hash VARCHAR(255) NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        ) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci
    """)

    # 对话历史表：存每轮对话，关联到用户
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chat_history (
            id INT AUTO_INCREMENT PRIMARY KEY,
            user_id INT NOT NULL,
            user_message TEXT NOT NULL,
            bot_response TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        ) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci
    """)

    conn.commit()
    cursor.close()
    conn.close()
    print("[数据库] 表结构初始化完成")


def create_user(username: str, password: str) -> tuple[bool, str]:
    """
    注册新用户。
    返回 (True, "注册成功") 或 (False, "错误原因")。
    密码存入数据库前先做SHA-256哈希，不存明文。
    """
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO users (username, password_hash) VALUES (%s, %s)",
            (username, hash_password(password))
        )
        conn.commit()
        cursor.close()
        conn.close()
        return True, "注册成功"
    except Error as e:
        # MySQL错误码1062表示唯一约束冲突，即用户名已存在
        if e.errno == 1062:
            return False, "用户名已存在"
        return False, str(e)


def verify_user(username: str, password: str) -> dict | None:
    """
    验证用户登录。
    将输入密码哈希后与数据库对比，匹配则返回用户信息字典，不匹配返回None。
    """
    conn = get_connection()
    # dictionary=True 让查询结果以字典格式返回，方便取字段
    cursor = conn.cursor(dictionary=True)
    cursor.execute(
        "SELECT id, username FROM users WHERE username=%s AND password_hash=%s",
        (username, hash_password(password))
    )
    user = cursor.fetchone()
    cursor.close()
    conn.close()
    # 登录成功返回 {'id': 1, 'username': 'xxx'}，失败返回 None
    return user


def save_message(user_id: int, user_msg: str, bot_msg: str):
    """
    保存一条对话记录到数据库。
    在每次AI回答完成后调用，持久化存储对话内容。
    """
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO chat_history (user_id, user_message, bot_response) VALUES (%s, %s, %s)",
        (user_id, user_msg, bot_msg)
    )
    conn.commit()
    cursor.close()
    conn.close()


def get_history(user_id: int) -> list:
    """
    读取用户的历史对话记录。
    返回格式为 [[用户消息, AI回复], ...]，可直接传给Gradio的Chatbot组件。
    只取最近50条，避免上下文过长影响性能。
    """
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute(
        """SELECT user_message, bot_response FROM chat_history
           WHERE user_id=%s ORDER BY created_at DESC LIMIT 50""",
        (user_id,)
    )
    rows = cursor.fetchall()
    cursor.close()
    conn.close()
    # 数据库取出是倒序（最新的在前），反转成正序方便界面展示
    rows.reverse()
    return [[row[0], row[1]] for row in rows]