
import streamlit as st
import pandas as pd
import plotly.express as px

from data_processor import load_dataset, search_student
from sql_analysis import run_sql_analysis
from ml_model import train_placement_model
from agents import analyse_student


st.set_page_config(
    page_title="Campus Placement Analytics",
    page_icon="🎓",
    layout="wide"
)


# -------------------------------
# LOAD DATASET
# -------------------------------

st.title("🎓 Campus Placement Data Analytics")
st.caption("SQL Analysis | Machine Learning | AI-Based Student Analysis")

st.sidebar.header("Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload placement dataset (CSV or Excel)",
    type=["csv", "xlsx", "xls"]
)

try:
    if uploaded_file is not None:
        df = load_dataset(uploaded_file)
    else:
        df = load_dataset("initial.csv")

    st.sidebar.success("Dataset loaded successfully")

except Exception as e:
    st.error(f"Unable to load dataset: {e}")
    st.info("Make sure initial.csv is inside your project folder.")
    st.stop()


required_columns = [
    "student_id", "student_name", "placed",
    "branch", "cgpa", "salary_lpa"
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    st.error(f"Missing required columns: {missing_columns}")
    st.stop()


# -------------------------------
# DATASET OVERVIEW
# -------------------------------

st.header("1. Dataset Overview")

total_students = len(df)
placed_students = int((df["placed"] == 1).sum())
not_placed_students = int((df["placed"] == 0).sum())

placement_rate = (
    placed_students / total_students * 100
    if total_students else 0
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Students", f"{total_students:,}")
col2.metric("Placed Students", f"{placed_students:,}")
col3.metric("Not Placed Students", f"{not_placed_students:,}")
col4.metric("Placement Rate", f"{placement_rate:.2f}%")

with st.expander("View Dataset"):
    st.dataframe(df, width="stretch")

with st.expander("Dataset Information"):
    st.write("Number of rows:", df.shape[0])
    st.write("Number of columns:", df.shape[1])
    st.write("Column names:", df.columns.tolist())


# -------------------------------
# SQL ANALYSIS
# -------------------------------

st.header("2. SQL Placement Analysis")

try:
    sql_results = run_sql_analysis(df)

    st.subheader("Overall Placement Statistics")
    st.dataframe(sql_results["overall"], width="stretch")

    st.subheader("Average Salary of Placed Students")
    st.dataframe(sql_results["salary"], width="stretch")

    salary_value = sql_results["salary"].iloc[0, 0]

    if pd.notna(salary_value):
        st.metric("Average Salary", f"{salary_value:.2f} LPA")

    st.subheader("Placement by Branch")
    st.dataframe(sql_results["branch"], width="stretch")

    branch_fig = px.bar(
        sql_results["branch"],
        x="branch",
        y="placement_percentage",
        title="Placement Percentage by Branch",
        text="placement_percentage"
    )
    st.plotly_chart(branch_fig, width="stretch")

    st.subheader("Placement by College Tier")
    st.dataframe(sql_results["college_tier"], width="stretch")

    tier_fig = px.bar(
        sql_results["college_tier"],
        x="college_tier",
        y="placement_percentage",
        title="Placement Percentage by College Tier",
        text="placement_percentage"
    )
    st.plotly_chart(tier_fig, width="stretch")

    st.subheader("Placement by CGPA Range")
    st.dataframe(sql_results["cgpa"], width="stretch")

    cgpa_fig = px.bar(
        sql_results["cgpa"],
        x="cgpa_range",
        y="placement_percentage",
        title="Placement Percentage by CGPA",
        text="placement_percentage"
    )
    st.plotly_chart(cgpa_fig, width="stretch")

    st.subheader("Placement by Internship Experience")
    st.dataframe(sql_results["internships"], width="stretch")

    internship_fig = px.bar(
        sql_results["internships"],
        x="internships",
        y="placement_percentage",
        title="Placement Percentage by Internships",
        text="placement_percentage"
    )
    st.plotly_chart(internship_fig, width="stretch")

    st.subheader("Placement by Python Skill")
    st.dataframe(sql_results["python_skill"], width="stretch")

    st.subheader("Placement by DSA Skill")
    st.dataframe(sql_results["dsa_skill"], width="stretch")

    st.subheader("Average Salary by Branch")
    st.dataframe(sql_results["salary_by_branch"], width="stretch")

    salary_fig = px.bar(
        sql_results["salary_by_branch"],
        x="branch",
        y="average_salary_lpa",
        title="Average Salary by Branch",
        text="average_salary_lpa"
    )
    st.plotly_chart(salary_fig, width="stretch")

except Exception as e:
    st.error(f"SQL analysis error: {e}")


# -------------------------------
# PLACEMENT VISUALIZATION
# -------------------------------

st.header("3. Placement Distribution")

status_data = pd.DataFrame({
    "Placement Status": ["Placed", "Not Placed"],
    "Students": [placed_students, not_placed_students]
})

pie_fig = px.pie(
    status_data,
    names="Placement Status",
    values="Students",
    title="Overall Placement Distribution",
    hole=0.4
)

st.plotly_chart(pie_fig, width="stretch")


# -------------------------------
# MACHINE LEARNING
# -------------------------------

st.header("4. Machine Learning Placement Prediction")

try:
    with st.spinner("Training placement prediction model..."):
        ml_result = train_placement_model(df)

    accuracy = ml_result["accuracy"]

    st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

    st.subheader("Confusion Matrix")

    matrix = pd.DataFrame(
        ml_result["confusion_matrix"],
        index=["Actual Not Placed", "Actual Placed"],
        columns=["Predicted Not Placed", "Predicted Placed"]
    )

    st.dataframe(matrix, width="stretch")

    st.subheader("Classification Report")

    report_df = pd.DataFrame(
        ml_result["classification_report"]
    ).transpose()

    st.dataframe(report_df, width="stretch")

    st.caption(
        "The model uses academic, skill and experience information. "
        "Salary and post-placement details are excluded from prediction."
    )

except Exception as e:
    st.error(f"Machine learning error: {e}")


# -------------------------------
# STUDENT SEARCH
# -------------------------------

st.header("5. Search Student")

search_value = st.text_input(
    "Enter student name or student ID"
)

if search_value.strip():

    matched_students = search_student(df, search_value.strip())

    if not matched_students.empty:

        st.success(
            f"{len(matched_students)} matching student record(s) found."
        )

        st.dataframe(matched_students, width="stretch")

        selected_index = st.selectbox(
            "Select a student for detailed analysis",
            matched_students.index,
            format_func=lambda i: (
                f"{matched_students.loc[i, 'student_name']} "
                f"({matched_students.loc[i, 'student_id']})"
            )
        )

        selected_student = matched_students.loc[selected_index]

        st.subheader("Selected Student Profile")

        profile = selected_student.to_frame(
            name="Student Details"
        )

        st.dataframe(profile, width="stretch")

        if st.button("Generate AI Student Report"):

            with st.spinner("AI agents are analysing the student..."):

                try:
                    report = analyse_student(selected_student)
                    st.session_state["student_report"] = report

                except Exception as e:
                    st.error(f"AI report error: {e}")

        if "student_report" in st.session_state:
            st.subheader("AI-Based Student Report")
            st.markdown(st.session_state["student_report"])

    else:
        st.warning("No matching student found.")


# -------------------------------
# FOOTER
# -------------------------------

st.divider()

st.caption(
    "Campus Placement Data Analytics | "
    "SQL + Machine Learning + Multi-Agent AI"
)
