
import pandas as pd


def load_additional_dataset(file_path="Placement_Additional_Data.csv"):
    df = pd.read_csv(file_path)

    df.columns = df.columns.astype(str).str.strip()

    return df


def analyse_additional_factors(df):

    results = {}

    # 1. Placement by CGPA
    df["CGPA_Range"] = pd.cut(
        df["CGPA"],
        bins=[0, 5, 6, 7, 8, 9, 10],
        labels=[
            "Below 5",
            "5-6",
            "6-7",
            "7-8",
            "8-9",
            "9-10"
        ],
        include_lowest=True
    )

    results["cgpa"] = (
        df.groupby("CGPA_Range", observed=False)
        .agg(
            total_students=("PlacementStatus", "count"),
            placed_students=(
                "PlacementStatus",
                lambda x: (x == "Placed").sum()
            )
        )
        .reset_index()
    )

    results["cgpa"]["placement_rate"] = (
        results["cgpa"]["placed_students"]
        / results["cgpa"]["total_students"] * 100
    ).round(2)

    # 2. Placement by Internships
    results["internships"] = (
        df.groupby("Internships")
        .agg(
            total_students=("PlacementStatus", "count"),
            placed_students=(
                "PlacementStatus",
                lambda x: (x == "Placed").sum()
            )
        )
        .reset_index()
    )

    results["internships"]["placement_rate"] = (
        results["internships"]["placed_students"]
        / results["internships"]["total_students"] * 100
    ).round(2)

    # 3. Placement by Projects
    results["projects"] = (
        df.groupby("Projects")
        .agg(
            total_students=("PlacementStatus", "count"),
            placed_students=(
                "PlacementStatus",
                lambda x: (x == "Placed").sum()
            )
        )
        .reset_index()
    )

    results["projects"]["placement_rate"] = (
        results["projects"]["placed_students"]
        / results["projects"]["total_students"] * 100
    ).round(2)

    # 4. Placement by Workshops and Certifications
    results["certifications"] = (
        df.groupby("Workshops/Certifications")
        .agg(
            total_students=("PlacementStatus", "count"),
            placed_students=(
                "PlacementStatus",
                lambda x: (x == "Placed").sum()
            )
        )
        .reset_index()
    )

    results["certifications"]["placement_rate"] = (
        results["certifications"]["placed_students"]
        / results["certifications"]["total_students"] * 100
    ).round(2)

    # 5. Placement by Soft Skills Rating
    results["soft_skills"] = (
        df.groupby("SoftSkillsRating")
        .agg(
            total_students=("PlacementStatus", "count"),
            placed_students=(
                "PlacementStatus",
                lambda x: (x == "Placed").sum()
            )
        )
        .reset_index()
    )

    results["soft_skills"]["placement_rate"] = (
        results["soft_skills"]["placed_students"]
        / results["soft_skills"]["total_students"] * 100
    ).round(2)

    return results
