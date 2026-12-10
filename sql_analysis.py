
import pandas as pd
import sqlite3


def run_sql_analysis(df):

    conn = sqlite3.connect(":memory:")

    df.to_sql("placements", conn, index=False, if_exists="replace")

    results = {}

    # 1. Overall Placement Statistics
    overall = pd.read_sql_query("""
        SELECT
            COUNT(*) AS total_students,
            SUM(placed) AS placed_students,
            COUNT(*) - SUM(placed) AS not_placed_students,
            ROUND(100.0 * SUM(placed) / COUNT(*), 2)
                AS placement_percentage
        FROM placements
    """, conn)

    results["overall"] = overall.iloc[0].to_dict()

    # 2. Average Salary of Placed Students
    salary = pd.read_sql_query("""
        SELECT
            ROUND(AVG(salary_lpa), 2) AS average_salary_lpa
        FROM placements
        WHERE placed = 1 AND salary_lpa > 0
    """, conn)

    results["salary"] = salary.iloc[0].to_dict()

    # 3. Placement by Branch
    results["branch"] = pd.read_sql_query("""
        SELECT
            branch,
            COUNT(*) AS total_students,
            SUM(placed) AS placed_students,
            ROUND(100.0 * SUM(placed) / COUNT(*), 2)
                AS placement_percentage
        FROM placements
        GROUP BY branch
        ORDER BY placement_percentage DESC
    """, conn)

    # 4. Placement by College Tier
    results["college_tier"] = pd.read_sql_query("""
        SELECT
            college_tier,
            COUNT(*) AS total_students,
            SUM(placed) AS placed_students,
            ROUND(100.0 * SUM(placed) / COUNT(*), 2)
                AS placement_percentage
        FROM placements
        GROUP BY college_tier
        ORDER BY college_tier
    """, conn)

    # 5. Placement by CGPA
    results["cgpa"] = pd.read_sql_query("""
        SELECT
            CASE
                WHEN cgpa < 6 THEN 'Below 6'
                WHEN cgpa < 7 THEN '6 to 7'
                WHEN cgpa < 8 THEN '7 to 8'
                WHEN cgpa < 9 THEN '8 to 9'
                ELSE '9 and above'
            END AS cgpa_range,
            COUNT(*) AS total_students,
            SUM(placed) AS placed_students,
            ROUND(100.0 * SUM(placed) / COUNT(*), 2)
                AS placement_percentage
        FROM placements
        GROUP BY cgpa_range
    """, conn)

    # 6. Placement by Internship Experience
    results["internships"] = pd.read_sql_query("""
        SELECT
            internships,
            COUNT(*) AS total_students,
            SUM(placed) AS placed_students,
            ROUND(100.0 * SUM(placed) / COUNT(*), 2)
                AS placement_percentage
        FROM placements
        GROUP BY internships
        ORDER BY internships
    """, conn)

    # 7. Placement by Python Skill
    results["python_skill"] = pd.read_sql_query("""
        SELECT
            python_skill,
            COUNT(*) AS total_students,
            SUM(placed) AS placed_students,
            ROUND(100.0 * SUM(placed) / COUNT(*), 2)
                AS placement_percentage
        FROM placements
        GROUP BY python_skill
        ORDER BY python_skill
    """, conn)

    # 8. Placement by DSA Skill
    results["dsa_skill"] = pd.read_sql_query("""
        SELECT
            dsa_skill,
            COUNT(*) AS total_students,
            SUM(placed) AS placed_students,
            ROUND(100.0 * SUM(placed) / COUNT(*), 2)
                AS placement_percentage
        FROM placements
        GROUP BY dsa_skill
        ORDER BY placement_percentage DESC
    """, conn)

    # 9. Average Salary by Branch
    results["salary_by_branch"] = pd.read_sql_query("""
        SELECT
            branch,
            ROUND(AVG(salary_lpa), 2) AS average_salary_lpa
        FROM placements
        WHERE placed = 1 AND salary_lpa > 0
        GROUP BY branch
        ORDER BY average_salary_lpa DESC
    """, conn)

    conn.close()

    return results
