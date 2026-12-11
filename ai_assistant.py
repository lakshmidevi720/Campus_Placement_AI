
def get_groq_api_key():
    api_key = os.getenv("GROQ_API_KEY")
    if api_key:
        return api_key

    try:
        import streamlit as st
        return st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        return ""


def use_ollama():
    try:
        import streamlit as st
        setting = st.secrets.get("USE_OLLAMA", None)

        if setting is not None:
            return bool(setting)

        return not bool(get_groq_api_key())

    except Exception:
        return not bool(get_groq_api_key())


def answer_placement_question(df, question, api_key=None):
    context = build_placement_context(df)

    prompt = f"""
You are a Campus Placement AI Assistant.

Answer using only the dataset information below.

RULES:
1. Never invent statistics.
2. Explain in simple English.
3. Say when information is unavailable.
4. Distinguish correlation from causation.
5. Never reveal student names or IDs.
6. Use exact dataset figures.
7. Use separate category-wise salary figures.
8. Never repeat the overall average as every category's average.
9. Mention salary record counts when useful.

DATASET INFORMATION:
{context}

USER QUESTION:
{question}

Give a clear and helpful answer.
"""

    if use_ollama():
        llm = ChatOllama(
            model="llama3.2:3b",
            temperature=0.1
        )
    else:
        from langchain_groq import ChatGroq

        groq_api_key = get_groq_api_key()

        if not groq_api_key:
            raise ValueError("GROQ_API_KEY is missing.")

        llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            groq_api_key=groq_api_key,
            temperature=0.1
        )

    response = llm.invoke(prompt)
    return response.content
