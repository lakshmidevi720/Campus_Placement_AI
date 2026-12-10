
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


def train_placement_model(df):

    target = "placed"

    # Remove columns that should not be used for prediction
    excluded_columns = [
        "placed",
        "student_id",
        "student_name",
        "salary_lpa",
        "company_type",
        "job_role"
    ]

    X = df.drop(
        columns=[col for col in excluded_columns if col in df.columns]
    )

    y = pd.to_numeric(df[target], errors="coerce")

    # Keep rows with valid target values
    valid_rows = y.notna()
    X = X.loc[valid_rows]
    y = y.loc[valid_rows].astype(int)

    numeric_features = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions)
    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    return {
        "model": model,
        "accuracy": accuracy,
        "confusion_matrix": matrix,
        "classification_report": report,
        "feature_columns": X.columns.tolist()
    }


def predict_student(model, student_data):

    student_df = pd.DataFrame([student_data])

    prediction = model.predict(student_df)[0]

    probability = model.predict_proba(student_df)[0]

    placement_probability = probability[
        list(model.classes_).index(1)
    ]

    return {
        "prediction": int(prediction),
        "placement_probability": float(placement_probability)
    }
