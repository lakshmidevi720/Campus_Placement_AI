
import streamlit as st
import pandas as pd
import plotly.express as px

from data_processor import load_dataset, search_student
from sql_analysis import run_sql_analysis
from ml_model import train_placement_model
from agents import analyse_student
from ai_assistant import answer_placement_question


# ----------------------------------
# HELPER FUNCTION
# ----------------------------------

def get_numeric_value(value, default=0.0):

    if isinstance(value, pd.DataFrame):
        value = value.iloc[0, 0] if not value.empty else default

    elif isinstance(value, pd.Series):
        value = value.iloc[0] if not value.empty else default

    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


# ----------------------------------
# CONFIGURATION
# ----------------------------------


USE_OLLAMA = st.secrets.get("USE_OLLAMA", True)
GROQ_API_KEY = st.secrets.get("GROQ_API_KEY", "")
AI_ENABLED = bool(GROQ_API_KEY) or USE_OLLAMA
st.set_page_config(
    page_title="Campus Placement Data Analytics",
    page_icon="🎓",
    layout="wide"
)


# ----------------------------------
# PAGE TITLE
# ----------------------------------

st.title("🎓 Campus Placement Data Analytics")

st.write(
    "Analyse student placement data, explore important factors, "
    "predict placement and ask questions using AI."
)

st.divider()


# ----------------------------------
# DATASET UPLOAD
# ----------------------------------

st.header("Upload Placement Dataset")

uploaded_file = st.file_uploader(
    "Upload your CSV or Excel file",
    type=["csv", "xlsx", "xls"]
)

if uploaded_file is None:
    st.info("Please upload your placement dataset to continue.")
    st.stop()

try:
    df = load_dataset(uploaded_file)

except Exception as e:
    st.error(f"Unable to load dataset: {e}")
    st.exception(e)
    st.stop()


# ----------------------------------
# REQUIRED COLUMNS
# ----------------------------------

required_columns = [
    "student_id",
    "student_name",
    "placed"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    st.error(f"Missing required columns: {missing_columns}")
    st.stop()

st.success("Dataset uploaded successfully!")


# ----------------------------------
# DATA TYPE CONVERSION
# ----------------------------------

df["placed"] = pd.to_numeric(
    df["placed"],
    errors="coerce"
).fillna(0).astype(int)

if "salary_lpa" in df.columns:

    df["salary_lpa"] = pd.to_numeric(
        df["salary_lpa"],
        errors="coerce"
    )


# ----------------------------------
# 1. DATASET OVERVIEW
# ----------------------------------

st.header("1. Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

total_students = len(df)

placed_students = int(
    (df["placed"] == 1).sum()
)

not_placed_students = (
    total_students - placed_students
)

placement_percentage = (
    placed_students / total_students * 100
    if total_students else 0
)

col1.metric("Total Students", total_students)

col2.metric("Placed Students", placed_students)

col3.metric("Not Placed Students", not_placed_students)

col4.metric(
    "Placement Rate",
    f"{placement_percentage:.2f}%"
)


# Dataset preview
st.subheader("Dataset Preview")

st.dataframe(
    df.head(10),
    width="stretch"
)

st.write("Dataset Shape:", df.shape)

st.write("Dataset Columns:", list(df.columns))


# Missing value information
with st.expander("View Dataset Information"):

    st.write("Missing Values")

    missing_df = (
        df.isnull()
        .sum()
        .reset_index()
    )

    missing_df.columns = [
        "Column",
        "Missing Values"
    ]

    st.dataframe(
        missing_df,
        width="stretch"
    )


# ----------------------------------
# 2. SQL PLACEMENT ANALYSIS
# ----------------------------------

st.header("2. SQL Placement Analysis")

try:

    sql_results = run_sql_analysis(df)

    st.subheader("Overall Placement Analysis")

    overall = sql_results.get("overall", {})

    c1, c2, c3, c4 = st.columns(4)

    total_sql = get_numeric_value(
        overall.get("total_students"),
        total_students
    )

    placed_sql = get_numeric_value(
        overall.get("placed_students"),
        placed_students
    )

    not_placed_sql = get_numeric_value(
        overall.get("not_placed_students"),
        not_placed_students
    )

    percentage_sql = get_numeric_value(
        overall.get("placement_percentage"),
        placement_percentage
    )

    c1.metric(
        "Total Students",
        int(total_sql)
    )

    c2.metric(
        "Placed Students",
        int(placed_sql)
    )

    c3.metric(
        "Not Placed",
        int(not_placed_sql)
    )

    c4.metric(
        "Placement Percentage",
        f"{percentage_sql:.2f}%"
    )


    # ----------------------------------
    # AVERAGE SALARY
    # ----------------------------------

    salary_results = sql_results.get("salary", {})

    average_salary = get_numeric_value(
        salary_results.get("average_salary_lpa"),
        0.0
    )

    if average_salary > 0:

        st.metric(
            "Average Salary of Placed Students",
            f"{average_salary:.2f} LPA"
        )


    # ----------------------------------
    # PLACEMENT BY BRANCH
    # ----------------------------------

    if "branch" in sql_results:

        st.subheader("Placement by Branch")

        branch_df = sql_results["branch"]

        if isinstance(branch_df, pd.DataFrame) and not branch_df.empty:

            st.dataframe(
                branch_df,
                width="stretch"
            )

            if (
                "branch" in branch_df.columns
                and "placement_percentage" in branch_df.columns
            ):

                fig = px.bar(
                    branch_df,
                    x="branch",
                    y="placement_percentage",
                    title="Placement Percentage by Branch",
                    labels={
                        "branch": "Branch",
                        "placement_percentage": "Placement Percentage (%)"
                    }
                )

                st.plotly_chart(
                    fig,
                    width="stretch"
                )


    # ----------------------------------
    # PLACEMENT BY COLLEGE TIER
    # ----------------------------------

    if "college_tier" in sql_results:

        st.subheader("Placement by College Tier")

        tier_df = sql_results["college_tier"]

        if isinstance(tier_df, pd.DataFrame) and not tier_df.empty:

            st.dataframe(
                tier_df,
                width="stretch"
            )

            if (
                "college_tier" in tier_df.columns
                and "placement_percentage" in tier_df.columns
            ):

                fig = px.bar(
                    tier_df,
                    x="college_tier",
                    y="placement_percentage",
                    title="Placement Percentage by College Tier"
                )

                st.plotly_chart(
                    fig,
                    width="stretch"
                )


    # ----------------------------------
    # PLACEMENT BY CGPA
    # ----------------------------------

    if "cgpa" in sql_results:

        st.subheader("Placement by CGPA")

        cgpa_df = sql_results["cgpa"]

        if isinstance(cgpa_df, pd.DataFrame) and not cgpa_df.empty:

            st.dataframe(
                cgpa_df,
                width="stretch"
            )

            if (
                "cgpa_range" in cgpa_df.columns
                and "placement_percentage" in cgpa_df.columns
            ):

                fig = px.bar(
                    cgpa_df,
                    x="cgpa_range",
                    y="placement_percentage",
                    title="Placement Percentage by CGPA Range"
                )

                st.plotly_chart(
                    fig,
                    width="stretch"
                )


    # ----------------------------------
    # PLACEMENT BY INTERNSHIPS
    # ----------------------------------

    if "internships" in sql_results:

        st.subheader("Placement by Internships")

        internship_df = sql_results["internships"]

        if isinstance(internship_df, pd.DataFrame) and not internship_df.empty:

            st.dataframe(
                internship_df,
                width="stretch"
            )


    # ----------------------------------
    # SKILL ANALYSIS
    # ----------------------------------

    for skill in ["python_skill", "dsa_skill"]:

        if skill in sql_results:

            st.subheader(
                f"Placement by {skill.replace('_', ' ').title()}"
            )

            skill_df = sql_results[skill]

            if isinstance(skill_df, pd.DataFrame) and not skill_df.empty:

                st.dataframe(
                    skill_df,
                    width="stretch"
                )


    # ----------------------------------
    # AVERAGE SALARY BY BRANCH
    # ----------------------------------

    if "salary_by_branch" in sql_results:

        st.subheader("Average Salary by Branch")

        salary_branch_df = sql_results["salary_by_branch"]

        if (
            isinstance(salary_branch_df, pd.DataFrame)
            and not salary_branch_df.empty
        ):

            st.dataframe(
                salary_branch_df,
                width="stretch"
            )


except Exception as e:

    st.error(f"SQL analysis error: {e}")

    st.exception(e)


# ----------------------------------
# 3. PLACEMENT DISTRIBUTION
# ----------------------------------

st.header("3. Placement Distribution")

placement_counts = (
    df["placed"]
    .map({
        1: "Placed",
        0: "Not Placed"
    })
    .value_counts()
    .reset_index()
)

placement_counts.columns = [
    "Placement Status",
    "Number of Students"
]

fig = px.pie(
    placement_counts,
    names="Placement Status",
    values="Number of Students",
    title="Placed vs Not Placed Students",
    hole=0.4
)

st.plotly_chart(
    fig,
    width="stretch"
)


# ----------------------------------
# 4. MACHINE LEARNING PLACEMENT
# ----------------------------------

st.header("4. Machine Learning Placement Prediction")

if st.button("Train Placement Prediction Model"):

    with st.spinner("Training the machine learning model..."):

        try:

            ml_results = train_placement_model(df)

            st.session_state["ml_results"] = ml_results

            st.success("Model trained successfully!")

        except Exception as e:

            st.error(f"Machine learning error: {e}")


# Display model results
if "ml_results" in st.session_state:

    ml_results = st.session_state["ml_results"]

    accuracy = ml_results.get("accuracy")

    if accuracy is not None:

        accuracy_value = get_numeric_value(accuracy)

        st.metric(
            "Model Accuracy",
            f"{accuracy_value * 100:.2f}%"
        )


    # Confusion matrix
    if "confusion_matrix" in ml_results:

        st.subheader("Confusion Matrix")

        cm = ml_results["confusion_matrix"]

        cm_df = pd.DataFrame(
            cm,
            index=[
                "Actual Not Placed",
                "Actual Placed"
            ],
            columns=[
                "Predicted Not Placed",
                "Predicted Placed"
            ]
        )

        st.dataframe(
            cm_df,
            width="stretch"
        )

        fig = px.imshow(
            cm_df,
            text_auto=True,
            title="Placement Prediction Confusion Matrix",
            labels={
                "x": "Predicted",
                "y": "Actual",
                "color": "Students"
            }
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )


    # Classification report
    if "classification_report" in ml_results:

        st.subheader("Classification Report")

        st.text(
            ml_results["classification_report"]
        )


    st.caption(
        "Accuracy is measured on the test split and does not guarantee "
        "the same performance on new student data."
    )


# ----------------------------------
# 5. SEARCH STUDENT
# ----------------------------------

st.header("5. Search Student")

search_value = st.text_input(
    "Enter Student Name or Student ID"
)

if search_value.strip():

    try:

        search_results = search_student(
            df,
            search_value.strip()
        )

        if not search_results.empty:

            st.success(
                f"{len(search_results)} matching record(s) found."
            )

            st.dataframe(
                search_results,
                width="stretch"
            )

            st.subheader("AI Student Placement Analysis")

            if st.button("Generate AI Student Report"):

                if not AI_ENABLED:

                    st.info(
                        "AI Student Report is available in the local version. "
                        "The online version does not have an AI model connected."
                    )

                elif len(search_results) > 1:

                    st.warning(
                        "More than one student matched. Refine your search "
                        "to select one student."
                    )

                else:

                    student_data = search_results.iloc[0].to_dict()

                    with st.spinner("Generating student analysis..."):

                        try:

                            analysis = analyse_student(student_data)

                            st.markdown(analysis)

                        except Exception as e:

                            st.error(f"AI analysis error: {e}")


        else:

            st.warning("No matching student found.")

    except Exception as e:

        st.error(f"Student search error: {e}")


# ----------------------------------
# 6. CAMPUS PLACEMENT AI ASSISTANT
# ----------------------------------

st.header("6. Campus Placement AI Assistant")

st.write(
    "Ask questions about campus placements, salary trends, "
    "branches, CGPA, internships and skills."
)

if not AI_ENABLED:

    st.info(
        "The AI Assistant is available in the local version. "
        "The online version does not have an AI model connected."
    )

else:

    if "placement_chat" not in st.session_state:

        st.session_state.placement_chat = []


    # Display previous messages
    for message in st.session_state.placement_chat:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])


    question = st.chat_input(
        "Ask a question about campus placements..."
    )


    if question:

        st.session_state.placement_chat.append(
            {
                "role": "user",
                "content": question
            }
        )

        with st.chat_message("user"):

            st.markdown(question)


        with st.chat_message("assistant"):

            with st.spinner("Analysing placement data..."):

                try:

                    answer = answer_placement_question(
                        df,
                        question,
                        None
                    )

                    st.markdown(answer)

                except Exception as e:

                    answer = (
                        "Unable to generate an answer. "
                        f"Please check that Ollama is running. Error: {e}"
                    )

                    st.error(answer)


                st.session_state.placement_chat.append(
                    {
                        "role": "assistant",
                        "content": answer
                    }
                )


# ----------------------------------
# FOOTER
# ----------------------------------

st.divider()

st.caption(
    "Campus Placement Data Analytics | "
    "SQL • Machine Learning • Data Visualization • AI Assistant"
)
