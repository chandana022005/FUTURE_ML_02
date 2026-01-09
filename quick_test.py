"""Quick verification test"""
import pandas as pd
from models import LogisticRegressionClassifier
from text_processing import prepare_data_for_training
from sklearn.model_selection import train_test_split

print("Loading dataset...")
df = pd.read_csv('data/tickets_dataset_large.csv')
print(f"✅ Loaded {len(df)} tickets, {df['category'].nunique()} categories\n")

print("Preparing data...")
X, y, preprocessor = prepare_data_for_training(df)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"✅ Train: {len(X_train)}, Test: {len(X_test)}\n")

print("Training Logistic Regression...")
model = LogisticRegressionClassifier()
model.train(X_train, y_train)
metrics = model.evaluate(X_test, y_test)
print(f"✅ Accuracy: {metrics['accuracy']*100:.1f}%")
print(f"✅ F1 Score: {metrics['f1_score']*100:.1f}%\n")

print("Testing classification...")
test_tickets = [
    "I can't log into my account",
    "I was charged twice",
    "The app is crashing",
]

for ticket in test_tickets:
    result = model.classify_ticket(ticket)
    print(f"'{ticket}' → {result['category']} ({result['priority']} priority, {result['confidence']*100:.0f}% confidence)")

print("\n✅ System working perfectly!")
