# app.py
import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

from Agent import run_sap_chatbot

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="SAP Intelligent Module Recommender",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 SAP Intelligent Module Recommender")
st.caption("ML + RAG + Gemini powered SAP consulting assistant")

# ---------------- SESSION STATE ----------------
if "business_text" not in st.session_state:
    st.session_state.business_text = ""

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "started" not in st.session_state:
    st.session_state.started = False

if "initial_answer_done" not in st.session_state:
    st.session_state.initial_answer_done = False   # 🔐 prevents reruns

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.header("📘 Business Scenario")

    business_text = st.text_area(
        "Describe your business requirement:",
        height=220,
        placeholder=(
            "Example:\n"
            "We want to implement a textile manufacturing company with "
            "make-to-order production, retrospective rebates, and "
            "inventory-based costing."
        )
    )

    if st.button("🚀 Get SAP Recommendation"):
        if business_text.strip():
            st.session_state.business_text = business_text
            st.session_state.chat_history = []
            st.session_state.started = True
            st.session_state.initial_answer_done = False
            st.rerun()
        else:
            st.warning("Please enter a business scenario.")

    if st.button("🔄 Reset Conversation"):
        st.session_state.business_text = ""
        st.session_state.chat_history = []
        st.session_state.started = False
        st.session_state.initial_answer_done = False
        st.rerun()

# ---------------- MAIN CHAT AREA ----------------
if not st.session_state.started:
    st.info("👈 Enter a business scenario in the sidebar to begin.")
else:
    st.subheader("💬 SAP Consultant Chat")

    # ✅ INITIAL ANSWER (ONLY ONCE)
    if not st.session_state.initial_answer_done:
        with st.spinner("Analyzing business scenario and SAP documentation..."):
            answer, history = run_sap_chatbot(
                st.session_state.business_text,
                st.session_state.chat_history
            )
            st.session_state.chat_history = history
            st.session_state.initial_answer_done = True

    # Display chat history
    for msg in st.session_state.chat_history:
        if isinstance(msg, HumanMessage):
            st.chat_message("user").markdown(msg.content)
        elif isinstance(msg, AIMessage):
            st.chat_message("assistant").markdown(msg.content)

    # Follow-up input
    follow_up = st.chat_input(
        "Ask a follow-up question (e.g., configuration, scope, master data)..."
    )

    if follow_up:
        st.session_state.chat_history.append(
            HumanMessage(content=follow_up)
        )

        with st.spinner("Consultant is thinking..."):
            answer, history = run_sap_chatbot(
                st.session_state.business_text,
                st.session_state.chat_history
            )
            st.session_state.chat_history = history

        st.rerun()
