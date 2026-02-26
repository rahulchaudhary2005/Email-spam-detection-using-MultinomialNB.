# ================================
# Spam Detection using Naive Bayes
# ================================

import pandas as pd
import numpy as np

# ML Libraries
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -----------------------------
# 1. Create Dataset
# -----------------------------

data = {
    "text": [
        "Win money now",
        "Limited time offer",
        "Meeting at 10am",
        "Project discussion tomorrow",
        "Free gift voucher",
        "Call me later",
        "Congratulations you won a lottery",
        "Urgent verify your bank account",
        "Are we meeting today?",
        "Let's complete the assignment",
        "Claim your free reward now",
        "Important update about your interview"
    ],
    "label": [1,1,0,0,1,0,1,1,0,0,1,0]  # 1 = Spam, 0 = Not Spam
}

df = pd.DataFrame(data)

# -----------------------------
# 2. Train Test Split (STRATIFIED)
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["label"],
    test_size=0.3,
    random_state=42,
    stratify=df["label"]  # 🔥 Important Fix
)

# -----------------------------
# 3. Convert Text to Numerical Features
# -----------------------------

vectorizer = TfidfVectorizer(stop_words="english")
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# -----------------------------
# 4. Train Naive Bayes Model
# -----------------------------

model = MultinomialNB()
model.fit(X_train_vec, y_train)

# -----------------------------
# 5. Make Predictions
# -----------------------------

y_pred = model.predict(X_test_vec)

# -----------------------------
# 6. Evaluation
# -----------------------------

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, zero_division=0))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

# -----------------------------
# 7. Test with Custom Email
# -----------------------------

def predict_email(text):
    text_vec = vectorizer.transform([text])
    prediction = model.predict(text_vec)[0]
    
    if prediction == 1:
        return "Spam"
    else:
        return "Not Spam"

# Example Testing
test_email = "Congratulations! You won a free iPhone. Click now!"
print("\nCustom Email Prediction:")
print(test_email, "→", predict_email(test_email))