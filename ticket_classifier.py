from typing import List, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# Tiny demo dataset: replace with real tickets later
DATA: List[Tuple[str, str]] = [
    ("Payment failed on checkout", "billing"),
    ("Card charged twice for order", "billing"),
    ("Cannot login, forgot password", "auth"),
    ("Two-factor code not working", "auth"),
    ("App crashes when opening profile", "bug"),
    ("Page not loading on mobile", "bug"),
]

PRIORITY_MAP = {
    "auth": "high",
    "billing": "medium",
    "bug": "low",
}


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1,2), stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000))
    ])


def main():
    texts, labels = zip(*DATA)
    X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.33, random_state=42)

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    print("Accuracy:", round(accuracy_score(y_test, preds), 3))
    print("\nReport:\n", classification_report(y_test, preds))

    # Priority tagging demo
    sample = [
        "Refund not processed for last month",
        "Login blocked after password reset",
        "App freezes on cart page"
    ]
    sample_pred = pipe.predict(sample)
    for text, cat in zip(sample, sample_pred):
        print(f"\nTicket: {text}\nPredicted category: {cat}\nPriority: {PRIORITY_MAP.get(cat, 'medium')}\n")


if __name__ == "__main__":
    main()
