
import json
import math
import os
from typing import TypedDict

import streamlit as st
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, END


class PlacementState(TypedDict):
    student_data: dict
    verified_data: str
    academic_analysis: str
    placement_analysis: str
    salary_analysis: str
    final_analysis: str


def get_groq_api_key():
    """Read Groq API key from environment or Streamlit Secrets."""

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        try:
            api_key = st.secrets.get("GROQ_API_KEY", "")
        except Exception:
            api_key = ""

    return api_key


def get_llm():
    """Use Ollama locally and Groq online."""

    setting = st.secrets.get("USE_OLLAMA", None)

    if setting is None:
        use_local_ollama = not bool(get_groq_api_key())
    else:
        use_local_ollama = setting

    if use_local_ollama:
        return ChatOllama(
            model="llama3.2:3b",
            temperature=0.1
        )

    from langchain_groq import ChatGroq

    api_key = get_groq_api_key()

    if not api_key:
        raise ValueError("GROQ_API_KEY is missing.")

    return ChatGroq(
        model="llama-3.3-70b-versatile",
        groq_api_key=api_key,
        temperature=0.1
    )


def clean_value(value):
    if value is None:
        return "Not available"

    try:
        if math.isnan(float(value)):
            return "Not available"
    except (ValueError, TypeError):
        pass

    return value


def safe_student_data(data):
    """Do not send student names or IDs to the cloud AI model."""

    return {
        key: value
        for key, value in data.items()
        if key.lower() not in ["student_name", "student_id"]
    }


def ask_llm(prompt, fallback):
    try:
        llm = get_llm()
        response = llm.invoke(prompt)
        return response.content

    except Exception as error:
        print(f"AI error: {error}")
        return fallback


def verify_student_data(state: PlacementState):

    data = state["student_data"]

    verified = {
        key: clean_value(value)
        for key, value in data.items()
    }

    return {
        "verified_data": json.dumps(
            verified,
            indent=2,
            default=str
        )
    }


def academic_agent(state: PlacementState):

    data = json.loads(state["verified_data"])
    ai_data = safe_student_data(data)

    prompt = f"""
You are an academic performance analysis agent.

Analyse the following student data:
{json.dumps(ai_data, indent=2)}

Consider:
- CGPA
- Backlogs
- Coding score
- Communication score
- Aptitude score
- Resume score
- Skill score

Give a simple and clear analysis.
Mention strengths and areas for improvement.
Use only the information provided.
Do not invent missing values.
Do not claim that a factor caused placement.
"""

    fallback = (
        "Academic analysis could not be generated. "
        "Please check the student's academic scores and skills."
    )

    return {
        "academic_analysis": ask_llm(prompt, fallback)
    }


def placement_agent(state: PlacementState):

    data = json.loads(state["verified_data"])
    ai_data = safe_student_data(data)

    prompt = f"""
You are a campus placement analysis agent.

Analyse the following student information:
{json.dumps(ai_data, indent=2)}

Consider:
- Branch
- College tier
- Python skill
- DSA skill
- ML skill
- Web development skill
- Internships
- Projects
- Placement status

Explain the student's placement profile.
Identify strengths and areas for improvement.
Use only the given data.
Do not invent company names or job details.
Do not claim correlation means causation.
"""

    fallback = (
        "Placement analysis could not be generated. "
        "Please check the student's placement information."
    )

    return {
        "placement_analysis": ask_llm(prompt, fallback)
    }


def salary_agent(state: PlacementState):

    data = json.loads(state["verified_data"])

    placed = str(data.get("placed", "")).strip().lower()
    salary = clean_value(data.get("salary_lpa"))

    if placed not in ["1", "1.0", "true", "yes"]:
        return {
            "salary_analysis": (
                "The student is not placed. "
                "Salary analysis is not applicable."
            )
        }

    if salary == "Not available" or salary == 0:
        return {
            "salary_analysis": (
                "The student is placed, but salary information "
                "is not available."
            )
        }

    ai_data = safe_student_data(data)

    prompt = f"""
You are a salary analysis agent.

Student information:
{json.dumps(ai_data, indent=2)}

The salary is recorded in LPA (Lakhs Per Annum).

Explain the student's salary information in simple words.
Mention the salary in LPA.
Do not compare with industry averages unless provided.
Do not invent salary details.
"""

    fallback = f"The student's recorded salary is {salary} LPA."

    return {
        "salary_analysis": ask_llm(prompt, fallback)
    }


def coordinator_agent(state: PlacementState):

    data = json.loads(state["verified_data"])

    student_name = data.get("student_name", "Not available")
    student_id = data.get("student_id", "Not available")
    placed = data.get("placed", "Not available")

    status = (
        "Placed"
        if str(placed).strip().lower() in ["1", "1.0", "true", "yes"]
        else "Not Placed"
        if str(placed).strip().lower() in ["0", "0.0", "false", "no"]
        else "Not available"
    )

    report = f"""
# AI-Based Student Placement Report

## 1. Student Information

- Student Name: {student_name}
- Student ID: {student_id}
- Branch: {data.get("branch", "Not available")}
- College Tier: {data.get("college_tier", "Not available")}
- Placement Status: {status}

## 2. Academic Analysis

{state["academic_analysis"]}

## 3. Placement Analysis

{state["placement_analysis"]}

## 4. Salary Analysis

{state["salary_analysis"]}

## 5. Final Summary

This report analyses the student's academic performance,
technical skills, internship experience, projects and
placement information using the available dataset.

The analysis is based only on the supplied student record.
"""

    return {"final_analysis": report}


def build_agent_graph():

    workflow = StateGraph(PlacementState)

    workflow.add_node("verify", verify_student_data)
    workflow.add_node("academic", academic_agent)
    workflow.add_node("placement", placement_agent)
    workflow.add_node("salary", salary_agent)
    workflow.add_node("coordinator", coordinator_agent)

    workflow.set_entry_point("verify")

    workflow.add_edge("verify", "academic")
    workflow.add_edge("academic", "placement")
    workflow.add_edge("placement", "salary")
    workflow.add_edge("salary", "coordinator")
    workflow.add_edge("coordinator", END)

    return workflow.compile()


def analyse_student(student_data):

    if hasattr(student_data, "to_dict"):
        student_data = student_data.to_dict()

    student_data = dict(student_data)

    graph = build_agent_graph()

    initial_state = {
        "student_data": student_data,
        "verified_data": "",
        "academic_analysis": "",
        "placement_analysis": "",
        "salary_analysis": "",
        "final_analysis": ""
    }

    result = graph.invoke(initial_state)

    return result["final_analysis"]
