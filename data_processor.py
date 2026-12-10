
import pandas as pd
from pathlib import Path


def load_dataset(source):
    if isinstance(source, (str, Path)):
        file_name = str(source)
        if file_name.lower().endswith(".csv"):
            df = pd.read_csv(source)
        else:
            df = pd.read_excel(source)
    else:
        if source.name.lower().endswith(".csv"):
            df = pd.read_csv(source)
        else:
            df = pd.read_excel(source)

    df.columns = df.columns.astype(str).str.strip()
    df = df.dropna(how="all")

    return df


def find_student_column(df):
    possible_names = [
        "student_name",
        "student name",
        "name",
        "student"
    ]

    for col in df.columns:
        if col.lower().strip() in possible_names:
            return col

    return None


def find_id_column(df):
    possible_ids = [
        "student_id",
        "student id",
        "registration number",
        "registration id",
        "reg no",
        "roll number",
        "roll no",
        "id"
    ]

    for col in df.columns:
        if col.lower().strip() in possible_ids:
            return col

    return None


def search_student(df, search_value):
    name_col = find_student_column(df)
    id_col = find_id_column(df)

    result = pd.Series(False, index=df.index)

    if name_col:
        result |= df[name_col].fillna("").astype(str).str.contains(
            search_value, case=False, regex=False
        )

    if id_col:
        result |= df[id_col].fillna("").astype(str).str.strip().str.lower().eq(
            search_value.strip().lower()
        )

    return df[result]
