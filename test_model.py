
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ---------------- TEXT PREPROCESSING ----------------

def clean_text(text):
    text = str(text)
    text = text.lower()
    text = text.strip()

    return text


# ---------------- LOAD DATASET ----------------

data = pd.read_csv("expenses.csv")

data = data.dropna(subset=["description", "category"])

data["description"] = data["description"].apply(clean_text)

data["category"] = data["category"].astype(str).str.strip()

data = data[
    (data["description"] != "")
]


# ---------------- FEATURES AND LABELS ----------------

X = data["description"]
y = data["category"]


# ---------------- SPLIT DATASET ----------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ---------------- CREATE MODEL ----------------

model = Pipeline([
    (
        "vectorizer",
        CountVectorizer(
            ngram_range=(1, 2),
            min_df=1
        )
    ),
    (
        "classifier",
        MultinomialNB()
    )
])


# ---------------- TRAIN MODEL ----------------

model.fit(X_train, y_train)


# ---------------- MAKE PREDICTIONS ----------------

y_pred = model.predict(X_test)


# ---------------- MODEL ACCURACY ----------------

accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========")

print("Total Dataset Records:", len(data))

print("Training Records:", len(X_train))

print("Testing Records:", len(X_test))

print("Model Accuracy:", round(accuracy * 100, 2), "%")


# ---------------- CLASSIFICATION REPORT ----------------

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# ---------------- CONFUSION MATRIX ----------------

print("\n========== CONFUSION MATRIX ==========")

print(
    confusion_matrix(
        y_test,
        y_pred,
        labels=model.classes_
    )
)

print("\nCategory Order:")
print(model.classes_)


# ---------------- TEST NEW DESCRIPTIONS ----------------

test_descriptions = [
    "paid electricity bill",
    "bought pizza for dinner",
    "metro train ticket",
    "purchased new shoes",
    "movie ticket with friends",
    "paid internet connection",
    "coffee and sandwich",
    "fuel for my bike",
    "bought vegetables",
    "mobile phone recharge"
]


print("\n========== NEW EXPENSE PREDICTIONS ==========")

for description in test_descriptions:

    cleaned_description = clean_text(description)

    prediction = model.predict(
        [cleaned_description]
    )[0]

    print(
        f"{description} -> {prediction}"
    )
