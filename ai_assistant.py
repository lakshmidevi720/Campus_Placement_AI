import pandas as pd
from langchain_ollama import ChatOllama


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
Total students: {total}
Placed students: {placed}
Not placed students: {not_placed}
Placement percentage: {rate:.2f}%
"""

    if "salary_lpa" in data.columns:
        salaries = pd.to_numeric(
            data.loc[data["placed"] == 1, "salary_lpa"],
            errors="coerce"
        ).dropna()

        salaries = salaries[salaries > 0]

        if not salaries.empty:
            context += f"\nAverage salary: {salaries.mean():.2f} LPA"

    for column in [
        "branch", "college_tier", "internships",
        "python_skill", "dsa_skill", "ml_skill",
        "web_dev_skill"
    ]:
        if column in data.columns:
            grouped = data.groupby(
                column, dropna=False
            )["placed"].agg(
                total_students="count",
                placed_students="sum",
                placement_rate="mean"
            )

            grouped["placement_rate"] *= 100

            context += f"\n\nPlacement by {column}:\n"
            context += grouped.round(2).to_string()

    return context


def answer_placement_question(df, question, api_key=None):
    llm = ChatOllama(
        model="llama3.2:3b",
        temperature=0.1
    )

    context = build_placement_context(df)

    prompt = f"""
You are a Campus Placement AI Assistant.

Answer using only the dataset information below.
Never invent statistics.
Use simple English.
Say when information is unavailable.
Distinguish correlation from causation.
Never reveal student names or IDs.

DATASET:
{context}

QUESTION:
{question}
"""

    response = llm.invoke(prompt)
    return response.content
