"""Small synthetic versions of the four HR datasets, with the column names and value formats of the public files.
The values are random (with a weak signal) and carry no information about the real data; they only exercise the code."""
import os
import numpy as np
import pandas as pd


def ibm(n=400, seed=0):
    r = np.random.RandomState(seed)
    twy = r.randint(0, 40, n); yac = np.minimum(twy, r.randint(0, 30, n))
    sat = r.randint(1, 5, n); ot = r.choice(["Yes", "No"], n, p=[0.3, 0.7])
    logit = -2.0 - 0.05 * twy - 0.3 * (sat - 2.5) + 1.0 * (ot == "Yes")
    y = r.rand(n) < 1 / (1 + np.exp(-logit))
    d = pd.DataFrame({
        "Age": r.randint(18, 60, n), "Attrition": np.where(y, "Yes", "No"),
        "BusinessTravel": r.choice(["Travel_Rarely", "Travel_Frequently", "Non-Travel"], n), "DailyRate": r.randint(100, 1500, n),
        "Department": r.choice(["Sales", "Research & Development", "Human Resources"], n), "DistanceFromHome": r.randint(1, 30, n),
        "Education": r.randint(1, 6, n), "EducationField": r.choice(["Life Sciences", "Medical", "Marketing", "Other"], n),
        "EmployeeCount": 1, "EmployeeNumber": np.arange(1, n + 1), "EnvironmentSatisfaction": r.randint(1, 5, n),
        "Gender": r.choice(["Male", "Female"], n), "HourlyRate": r.randint(30, 100, n), "JobInvolvement": r.randint(1, 5, n),
        "JobLevel": r.randint(1, 6, n), "JobRole": r.choice(["Sales Executive", "Research Scientist", "Manager"], n),
        "JobSatisfaction": sat, "MaritalStatus": r.choice(["Single", "Married", "Divorced"], n),
        "MonthlyIncome": r.randint(1000, 20000, n), "MonthlyRate": r.randint(2000, 27000, n), "NumCompaniesWorked": r.randint(0, 10, n),
        "Over18": "Y", "OverTime": ot, "PercentSalaryHike": r.randint(11, 26, n), "PerformanceRating": r.choice([3, 4], n, p=[0.85, 0.15]),
        "RelationshipSatisfaction": r.randint(1, 5, n), "StandardHours": 80, "StockOptionLevel": r.randint(0, 4, n),
        "TotalWorkingYears": twy, "TrainingTimesLastYear": r.randint(0, 7, n), "WorkLifeBalance": r.randint(1, 5, n),
        "YearsAtCompany": yac, "YearsInCurrentRole": np.minimum(yac, r.randint(0, 18, n)),
        "YearsSinceLastPromotion": np.minimum(yac, r.randint(0, 15, n)), "YearsWithCurrManager": np.minimum(yac, r.randint(0, 17, n)),
    })
    return d


def jobchange(n=800, seed=1):
    r = np.random.RandomState(seed)
    exp = r.choice(["<1"] + [str(i) for i in range(1, 21)] + [">20"], n)
    ey = np.array([0 if v == "<1" else 21 if v == ">20" else int(v) for v in exp])
    logit = -0.5 - 0.08 * ey
    y = (r.rand(n) < 1 / (1 + np.exp(-logit))).astype(float)
    city = r.choice(["city_1", "city_2", "city_3"], n)
    d = pd.DataFrame({
        "enrollee_id": np.arange(n), "city": city, "city_development_index": pd.Series(city).map({"city_1": 0.62, "city_2": 0.79, "city_3": 0.92}),
        "gender": r.choice(["Male", "Female", "Other", None], n, p=[0.6, 0.2, 0.05, 0.15]),
        "relevent_experience": r.choice(["Has relevent experience", "No relevent experience"], n),
        "enrolled_university": r.choice(["no_enrollment", "Full time course", "Part time course"], n),
        "education_level": r.choice(["Graduate", "Masters", "High School", "Phd", "Primary School"], n),
        "major_discipline": r.choice(["STEM", "Business Degree", "Arts", None], n), "experience": exp,
        "company_size": r.choice(["<10", "10/49", "50-99", "100-500", None], n), "company_type": r.choice(["Pvt Ltd", "Funded Startup", None], n),
        "last_new_job": r.choice(["never", "1", "2", "3", "4", ">4", None], n), "training_hours": r.randint(1, 300, n), "target": y,
    })
    return d


def hr14999(n=800, seed=2):
    r = np.random.RandomState(seed)
    sat = np.round(r.uniform(0.09, 1, n), 2)
    y = (r.rand(n) < 1 / (1 + np.exp(-(-1 - 3 * (sat - 0.6))))).astype(int)
    d = pd.DataFrame({
        "satisfaction_level": sat, "last_evaluation": np.round(r.uniform(0.36, 1, n), 2), "number_project": r.randint(2, 8, n),
        "average_montly_hours": r.randint(96, 311, n), "time_spend_company": r.randint(2, 11, n), "Work_accident": r.choice([0, 1], n),
        "left": y, "promotion_last_5years": r.choice([0, 1], n, p=[0.97, 0.03]),
        "sales": r.choice(["sales", "technical", "support", "hr", "IT"], n), "salary": r.choice(["low", "medium", "high"], n),
    })
    return d


def babushkin(n=400, seed=3):
    r = np.random.RandomState(seed)
    d = pd.DataFrame({
        "stag": np.round(r.uniform(0.4, 180, n), 2), "event": r.choice([0, 1], n), "gender": r.choice(["m", "f"], n),
        "age": r.randint(18, 58, n), "industry": r.choice(["Retail", "IT", "Banks"], n),
        "profession": r.choice(["HR", "Sales", "IT", "Commercial"], n), "traffic": r.choice(["youjs", "rabrecNErab", "empjs"], n),
        "coach": r.choice(["no", "yes", "my head"], n), "head_gender": r.choice(["m", "f"], n),
        "greywage": r.choice(["white", "grey"], n), "way": r.choice(["bus", "car", "foot"], n),
        "extraversion": np.round(r.uniform(1, 10, n), 1), "independ": np.round(r.uniform(1, 10, n), 1),
        "selfcontrol": np.round(r.uniform(1, 10, n), 1), "anxiety": np.round(r.uniform(1, 10, n), 1),
        "novator": np.round(r.uniform(1, 10, n), 1),
    })
    return d


FILES = {"A": ("WA_Fn-UseC_-HR-Employee-Attrition.csv", ibm), "B": ("aug_train.csv", jobchange),
         "C": ("HR_comma_sep.csv", hr14999), "D": ("turnover.csv", babushkin)}


def write_all(folder):
    os.makedirs(folder, exist_ok=True)
    out = {}
    for d, (name, fn) in FILES.items():
        p = os.path.join(folder, name)
        fn().to_csv(p, index=False)
        out[d] = p
    return out
