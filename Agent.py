# agent.py
import os
from typing import Dict, List

from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
# from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings


from module_recommender import recommend_modules

# ================= CONFIG =================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VECTOR_BASE_DIR = os.path.join(BASE_DIR, "faiss_indexes")

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 6

# Gemini LLM 
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2
)

embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

# ================= HELPERS =================

def normalize_module_name(module: str) -> str:
    """
    Keep folder naming consistent with FAISS directories
    Example: 'SAP FI' -> 'SAP FI'
    """
    return module.strip().upper()


def load_vectorstore(module: str):
    module_key = normalize_module_name(module)
    path = os.path.join(VECTOR_BASE_DIR, module_key)

    if not os.path.exists(path):
        print(f"⚠️ FAISS index not found for {module_key}")
        return None

    return FAISS.load_local(
        path,
        embeddings,
        allow_dangerous_deserialization=True
    )


def retrieve_context(module: str, business_text: str) -> str:
    """
    Retrieve SAP Help documentation relevant to scope & master data
    """
    store = load_vectorstore(module)
    if not store:
        return ""

    rag_query = f"""
    SAP {module} scope items and master data requirements.
    Business scenario: {business_text}
    """

    docs = store.similarity_search(rag_query, k=TOP_K)

    if not docs:
        return ""

    return "\n\n".join(d.page_content for d in docs)


# ================= LLM CORE =================

def ask_llm_conversational(
    business_text: str,
    module_context_map: Dict[str, str],
    chat_history: List
) -> str:
    """
    Central LLM reasoning function (conversation-aware)
    """

    context_blocks = []
    for module, ctx in module_context_map.items():
        if ctx.strip():
            context_blocks.append(
                f"\n===== MODULE: {module} =====\n{ctx}\n"
            )

    system_prompt = f"""
You are a senior SAP S/4HANA functional consultant.

Business Scenario:
{business_text}

Retrieved SAP Documentation:
{''.join(context_blocks)}

Rules:
- Prefer the provided SAP documentation context.
- If documentation is missing or insufficient, respond using SAP best practices and clearly state assumptions.
- Do NOT hallucinate technical configuration details.
- Respond in structured, professional SAP consultant style.
"""

    messages = [SystemMessage(content=system_prompt)]
    messages.extend(chat_history)

    response = llm.invoke(messages)
    return response.content


# ================= MAIN PIPELINE =================

def run_sap_chatbot(
    business_text: str,
    chat_history: List
):
    """
    Full ML + RAG + LLM orchestration
    """

    # 1️⃣ Predict SAP Modules (ML)
    modules, probs = recommend_modules(business_text)

    if not modules:
        return "❌ No SAP module could be predicted.", chat_history

    selected_modules = modules[:3]

    # 2️⃣ Retrieve SAP Knowledge (RAG)
    module_context_map = {}
    for module in selected_modules:
        ctx = retrieve_context(module, business_text)
        module_context_map[module] = ctx

    # 3️⃣ Initial agenda prompt (only once)
    if not chat_history:
        agenda = f"""
Tasks for the recommended SAP modules ({', '.join(selected_modules)}):

1. Explain why each module is recommended.
2. List top 5–8 Item Scope items.
3. List top 5–8 required Master Data objects.
4. Provide Implementation Considerations.
5. Provide Next Steps.

End with:
"Would you like me to elaborate on any specific module or provide more detailed configuration guidance?"
"""
        chat_history.append(HumanMessage(content=agenda))

    # 4️⃣ LLM reasoning
    answer = ask_llm_conversational(
        business_text,
        module_context_map,
        chat_history
    )

    chat_history.append(AIMessage(content=answer))
    return answer, chat_history


# ================= CLI TEST =================

if __name__ == "__main__":
    print("\n🤖 SAP INTELLIGENT MODULE RECOMMENDER\n")

    business_text = input("🧠 Enter your business scenario:\n> ").strip()
    chat_history = []

    answer, chat_history = run_sap_chatbot(
        business_text,
        chat_history
    )

    print("\n================ FINAL ANSWER ================\n")
    print(answer)

    print("\n💬 You can now ask follow-up questions (type 'exit' to quit)\n")

    while True:
        follow_up = input("You: ").strip()
        if follow_up.lower() in ("exit", "quit"):
            print("👋 Session ended.")
            break

        chat_history.append(HumanMessage(content=follow_up))
        answer, chat_history = run_sap_chatbot(
            business_text,
            chat_history
        )

        print("\n🤖 Consultant:\n")
        print(answer)
