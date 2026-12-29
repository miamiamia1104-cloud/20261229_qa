"""室內裝修客服。以使用者問題的向量搜尋既有問答。"""

import csv
import json
import os
from html import escape
from pathlib import Path

import httpx
import numpy as np
import streamlit as st
from dotenv import dotenv_values
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
MODEL = "BAAI/bge-small-zh-v1.5"
DIMENSIONS = 512
EXAMPLES = ("裝修費用怎麼算？", "住宅裝修要多久？", "裝修前要準備什麼？")


@st.cache_resource(show_spinner=False)
def load_model():
    # 模型跨查詢共用，優先使用 Hugging Face 本機快取。
    try:
        return SentenceTransformer(MODEL, device="cpu", local_files_only=True)
    except OSError:
        return SentenceTransformer(MODEL, device="cpu")


def prepare_index(rows):
    # Supabase 的 pgvector 與 CSV 都可能以 JSON 字串傳送向量。
    vectors = np.asarray([
        json.loads(row["embedding"]) if isinstance(row["embedding"], str)
        else row["embedding"] for row in rows
    ], dtype=np.float32)
    if vectors.shape != (len(rows), DIMENSIONS) or not np.isfinite(vectors).all():
        raise ValueError("向量格式錯誤")
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(lengths == 0):
        raise ValueError("向量長度為零")
    return [(row["question"], row["answer"]) for row in rows], vectors / lengths


@st.cache_data(ttl=300, show_spinner=False)
def supabase_index(url, key):
    # 僅在伺服器端使用金鑰。透過分頁讀取完整資料，避免受 API 列數上限影響。
    rows = []
    with httpx.Client(timeout=12, headers={"apikey": key}) as client:
        while True:
            response = client.get(
                url.rstrip("/") + "/rest/v1/qa_512",
                params={"select": "id,question,answer,embedding", "order": "id.asc",
                        "limit": 500, "offset": len(rows)},
            )
            response.raise_for_status()
            page = response.json()
            if not page:
                break
            rows.extend(page)
    return prepare_index(rows)


@st.cache_data(show_spinner=False)
def local_index(modified):
    # 檔案更新時間作為快取鍵，替換 CSV 後會重新載入。
    with (ROOT / "qa_512.csv").open(encoding="utf-8-sig", newline="") as source:
        return prepare_index(list(csv.DictReader(source)))


def get_index():
    settings = dotenv_values(ROOT / ".env", encoding="utf-8-sig")
    url = os.getenv("SUPABASE_URL") or settings.get("SUPABASE_URL")
    key = os.getenv("SUPABASE_SECRET_KEY") or settings.get("SUPABASE_SECRET_KEY")
    source = "本機 CSV"
    if url and key:
        try:
            if not url.startswith("https://"):
                raise ValueError("請使用 HTTPS")
            return supabase_index(url, key), "Supabase"
        except (httpx.HTTPError, ValueError, TypeError, KeyError):
            source = "Supabase 無法讀取，已改用本機 CSV"
    return local_index((ROOT / "qa_512.csv").stat().st_mtime_ns), source


def search(question):
    # 與 qa_512.csv 使用相同模型及正規化方式，單位向量內積即餘弦相似度。
    query = load_model().encode(question, normalize_embeddings=True)
    if query.shape != (DIMENSIONS,) or not np.isfinite(query).all():
        raise ValueError("查詢向量格式錯誤")
    (pairs, vectors), source = get_index()
    scores = vectors @ query
    matches = [pairs[i] for i in np.argsort(-scores, kind="stable")[:3]]
    return matches, source


STYLE = """
<style>
:root {color-scheme:light}
.stApp {background:linear-gradient(155deg,#e1f2ec 0%,#f4f7f4 45%,#f0f4f7 100%);color:#163c39}
[data-testid="stHeader"] {background:transparent}
.block-container {max-width:880px;padding:clamp(3.5rem,8vh,6rem) 1.4rem 2rem}
.brand {display:flex;align-items:center;gap:18px;margin-bottom:12px}
.mark {background:#075e55;color:white;border-radius:20px;width:64px;height:64px;
display:grid;place-items:center;font-size:34px;box-shadow:0 6px 15px #124b4620}
.brand h1 {font-size:clamp(1.55rem,4vw,2.15rem);padding:0;color:#113b37;letter-spacing:.02em}
.brand h1, .brand h1 span {margin:0;line-height:1.3}
.brand p {margin:5px 0 0;color:#466660;font-size:.96rem}
.st-key-chat {background:#ffffffdb;border:1px solid #dae6e1;border-radius:26px;
padding:clamp(16px,4vw,32px);box-shadow:0 14px 48px #1a4a4010}
.line {display:flex;align-items:flex-start;gap:12px;margin:4px 0}
.avatar {flex:none;width:36px;height:36px;display:grid;place-items:center;
background:#d3f1e5;color:#08675a;border-radius:50%;font-size:20px}
.bubble {padding:15px 19px;line-height:1.8;background:#eef5f2;border-radius:6px 21px 21px;
max-width:88%;overflow-wrap:anywhere;color:#183833;white-space:pre-wrap}
.user {justify-content:flex-end}
.user .bubble {border-radius:21px 6px 21px 21px;background:#086b5f;color:white}
.match {font-weight:650;color:#096358;margin-bottom:6px}
.source {font-size:.8rem;color:#56706d;margin-top:8px}
.st-key-examples {padding-left:48px}
.st-key-examples button {border:1px solid #b9d9cd;background:white;color:#12655a;
border-radius:24px;min-height:40px}
.st-key-examples button:hover {background:#e4f6ee;color:#07564e;border-color:#579f8d}
[data-testid="stForm"] {padding:14px 0 0;border:none;border-top:1px solid #dce8e4;border-radius:0}
[data-testid="stTextInput"] input {color:#173e3a;background:#f7faf9;font-size:16px;height:48px}
[data-testid="stTextInput"] [data-baseweb="input"] {background:#f7faf9;border-radius:14px;min-height:50px}
[data-testid="stFormSubmitButton"] button {background:#086b5f;color:white;border:none;
border-radius:14px;height:50px;font-weight:600}
[data-testid="stFormSubmitButton"] button:hover {background:#055248;color:white}
.reminder {font-size:.88rem;color:#546b66;text-align:center;margin-top:6px}
.reminder strong {color:#304f49;margin-right:8px}
@media(max-width:640px) {
 .block-container {padding-left:12px;padding-right:12px}
 .brand {gap:10px}.mark {height:46px;width:46px;border-radius:14px;font-size:25px}
 .brand p {font-size:.84rem}.st-key-examples {padding-left:0}
 .bubble {max-width:92%;padding:12px 14px}.line {gap:8px}.avatar {width:28px;height:28px}
}
</style>
"""


def bubble(text, user=False, title="", source=""):
    # 所有外部文字都先轉義，避免輸入或資料庫內容被當成 HTML。
    avatar = "" if user else '<span class="avatar" aria-hidden="true">✦</span>'
    heading = f'<div class="match">{escape(title)}</div>' if title else ""
    note = f'<div class="source">資料來源 · {escape(source)}</div>' if source else ""
    role = "user" if user else "assistant"
    st.html(f'<div class="line {role}">{avatar}<div class="bubble">{heading}{escape(text)}{note}</div></div>')


def show_reply(matches, source):
    if not matches:
        bubble("暫時無法查詢，請確認模型與問答資料是否可用，再試一次。")
        return
    question, answer = matches[0]
    bubble(answer, title=question, source=source)
    if len(matches) > 1:
        with st.expander("查看相關問題"):
            for question, answer in matches[1:]:
                st.html(f'<div class="match">{escape(question)}</div><p>{escape(answer)}</p>')


def main():
    st.set_page_config(page_title="AI 線上客服系統", page_icon="✦", layout="centered")
    st.html(STYLE)
    st.html("""<div class="brand"><div class="mark" aria-hidden="true">✦</div>
    <div><h1>AI 線上客服系統</h1><p>用自己的話提問，快速找到室內裝修的相關解答。</p></div></div>""")
    history = st.session_state.setdefault("history", [])
    with st.container(key="chat"):
        bubble("您好！想了解裝修預算、施工流程，還是材料選擇？")
        prompt = ""
        if not history:
            with st.container(key="examples"):
                for col, example in zip(st.columns(3), EXAMPLES):
                    if col.button(example, width="stretch"):
                        prompt = example
        for question, matches, source in history:
            bubble(question, user=True)
            show_reply(matches, source)
        with st.form("query", clear_on_submit=True):
            field, submit = st.columns([4, 1.3], vertical_alignment="bottom")
            text = field.text_input("想查詢的問題", placeholder="輸入您想查詢的問題…",
                                    label_visibility="collapsed", max_chars=500)
            if submit.form_submit_button("送出查詢", width="stretch"):
                prompt = text.strip()
                if not prompt:
                    st.warning("請先輸入問題。")
        if history and st.button("清除對話", type="tertiary"):
            history.clear()
            st.rerun()
        if prompt:
            with st.spinner("正在搜尋相關問答…"):
                try:
                    matches, source = search(prompt)
                except (OSError, ValueError, KeyError, TypeError, RuntimeError, httpx.HTTPError):
                    matches, source = [], ""
            history.append((prompt, matches, source))
            st.rerun()
    st.html('<div class="reminder"><strong>使用提醒</strong>此模型僅供教學展示，實際施工請諮詢專業人員。</div>')


if __name__ == "__main__":
    main()
