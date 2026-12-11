import os
import pandas as pd

def build_placement_context(df):
    data = df.copy()

    data["placed"] = pd.to_numeric(
        data["placed"], errors="coerce"
    ).fillna(0).astype(int)

    total = len(data)
    placed = int((data["placed"] == 1).sum())
    not_placed = total - placed
    rate = placed / total * 100 if total else 0

    context = f"""
CAMPUS PLACEMENT DATASET SUMMARY

Total students: {total}
Placed students: {placed}
Not placed students: {not_placed}
Placement percentage: {rate:.2f}%
"""

    placed_data = pd.DataFrame()

    if "salary_lpa" in data.columns:
        data["salary_lpa"] = pd.to_numeric(
            data["salary_lpa"], errors="coerce"
        )
        placed_data = data[
            (data["placed"] == 1) &
            (data["salary_lpa"] > 0)
        ].copy()

        if not placed_data.empty:
            context += f"""

OVERALL SALARY ANALYSIS

Average salary: {placed_data['salary_lpa'].mean():.2f} LPA
Median salary: {placed_data['salary_lpa'].median():.2f} LPA
Highest salary: {placed_data['salary_lpa'].max():.2f} LPA
Lowest salary: {placed_data['salary_lpa'].min():.2f} LPA
Valid salary records: {len(placed_data)}
"""

    group_columns = [
        "branch", "college_tier", "internships",
        "python_skill", "dsa_skill", "ml_skill",
        "web_dev_skill"
    ]

    for column in group_columns:
        if column not in data.columns:
            continue

        grouped = data.groupby(
            column, dropna=False
        )["placed"].agg(
            total_students="count",
            placed_students="sum",
            placement_rate="mean"
        )
        grouped["placement_rate"] *= 100

        context += f"\n\nPLACEMENT BY {column.upper()}:\n"
        context += grouped.round(2).to_string()

        if not placed_data.empty:
            salary_grouped = placed_data.groupby(
                column, dropna=False
            )["salary_lpa"].agg(
                average_salary="mean",
                median_salary="median",
                salary_records="count"
            )

            context += f"\n\nAVERAGE SALARY BY {column.upper()}:\n"
            context += salary_grouped.round(2).to_string()

    return context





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
            model="openai/gpt-oss-120b",
            groq_api_key=groq_api_key,
            temperature=0.1
        )

    response = llm.invoke(prompt)
    return response.content
