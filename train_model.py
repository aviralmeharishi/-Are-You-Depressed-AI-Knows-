"""
Trains the depression screening model used by my_deploy.py and saves it as final_model.pkl.

The scaler and the model are saved together in one pipeline, so the app can pass
plain numbers (age 24, CGPA 7.5 ...) and they get scaled the same way as in training.
Run:  python train_model.py
"""
import pickle

import pandas as pd
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Column order the app must follow (same list is in my_deploy.py)
FEATURES = [
    "age", "male", "working", "pressure", "satisfaction", "cgpa", "sleep",
    "diet", "suicidal_thoughts", "family_history", "financial_stress", "hours", "degree",
]

SLEEP = {"Less than 5 hours": 0, "5-6 hours": 1, "7-8 hours": 2, "More than 8 hours": 3}
DIET = {"Unhealthy": 0, "Moderate": 1, "Healthy": 2}
DEGREE = {"Schooling": 0, "Undergraduate": 1, "Postgraduate": 2, "PhD": 3}
DEGREE_GROUP = {
    "Class 12": "Schooling", "PhD": "PhD",
    **{d: "Undergraduate" for d in ["B.Com", "BCA", "BA", "BBA", "BHM", "BSc", "B.Tech", "B.Pharm",
                                    "B.Arch", "BE", "BDS", "MBBS", "LLB", "B.Ed", "BAMS", "MHM"]},
    **{d: "Postgraduate" for d in ["MA", "M.Com", "M.Tech", "MBA", "MCA", "MSc", "MD",
                                   "M.Pharm", "LLM", "M.Ed", "ME"]},
}

data = pd.read_csv("depression_survey.csv")
yes = lambda col: (data[col] == "Yes").astype(int)

# Students answer academic pressure / study satisfaction, professionals answer the work ones.
# Each person has only one of the pair, so adding them gives one column for everyone.
x = pd.DataFrame({
    "age": data["Age"],
    "male": (data["Gender"] == "Male").astype(int),
    "working": (data["Working Professional or Student"] == "Working Professional").astype(int),
    "pressure": data["Academic Pressure"].fillna(0) + data["Work Pressure"].fillna(0),
    "satisfaction": data["Study Satisfaction"].fillna(0) + data["Job Satisfaction"].fillna(0),
    "cgpa": data["CGPA"].fillna(0),
    "sleep": data["Sleep Duration"].map(SLEEP),
    "diet": data["Dietary Habits"].map(DIET),
    "suicidal_thoughts": yes("Have you ever had suicidal thoughts ?"),
    "family_history": yes("Family History of Mental Illness"),
    "financial_stress": data["Financial Stress"],
    "hours": data["Work/Study Hours"],
    "degree": data["Degree"].map(DEGREE_GROUP).map(DEGREE),
})[FEATURES]
y = yes("Depression")

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=0, stratify=y
)

model = make_pipeline(StandardScaler(), AdaBoostClassifier(random_state=0))
model.fit(x_train, y_train)

pred = model.predict(x_test)
print(f"Accuracy       : {accuracy_score(y_test, pred):.3f}")
print(f"Cohen's kappa  : {cohen_kappa_score(y_test, pred):.3f}")
print(f"Recall (depr.) : {recall_score(y_test, pred):.3f}  -> missed {((pred == 0) & (y_test == 1)).sum()} of {y_test.sum()}")

with open("final_model.pkl", "wb") as f:
    pickle.dump(model, f)
print("Saved final_model.pkl")
