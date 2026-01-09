"""
Ticket classification models with priority assignment
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier as RFClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle


# Priority mapping based on category
PRIORITY_MAP = {
    'billing': 'high',
    'payment': 'high',
    'security': 'high',
    'account_access': 'high',
    'password_reset': 'high',
    'data_breach': 'critical',
    'refund': 'medium',
    'shipping': 'medium',
    'product_inquiry': 'low',
    'general_question': 'low',
    'feature_request': 'low',
    'feedback': 'low',
    'bug_report': 'medium',
    'technical_issue': 'medium',
    'cancellation': 'medium'
}


class TicketClassifier:
    """Base class for ticket classification"""
    
    def __init__(self, name="Classifier"):
        self.name = name
        self.model = None
        self.vectorizer = None
        self.pipeline = None
        self.classes_ = None
    
    def build_pipeline(self, model):
        """Build sklearn pipeline"""
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=2000, ngram_range=(1, 2), 
                                      min_df=2, max_df=0.8)),
            ('classifier', model)
        ])
        return self.pipeline
    
    def train(self, X_train, y_train):
        """Train the model"""
        self.pipeline.fit(X_train, y_train)
        self.classes_ = self.pipeline.classes_
    
    def predict(self, texts):
        """Predict categories for texts"""
        return self.pipeline.predict(texts)
    
    def predict_proba(self, texts):
        """Predict probabilities"""
        if hasattr(self.pipeline.named_steps['classifier'], 'predict_proba'):
            return self.pipeline.named_steps['classifier'].predict_proba(
                self.pipeline.named_steps['tfidf'].transform(texts)
            )
        return None
    
    def get_priority(self, category):
        """Get priority level for category"""
        return PRIORITY_MAP.get(category, 'low')
    
    def classify_ticket(self, text):
        """Classify single ticket and assign priority"""
        category = self.predict([text])[0]
        priority = self.get_priority(category)
        
        # Get confidence if available
        proba = self.predict_proba([text])
        confidence = None
        if proba is not None:
            confidence = float(np.max(proba))
        
        return {
            'category': category,
            'priority': priority,
            'confidence': confidence
        }
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        y_pred = self.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision, recall, f1, support = precision_recall_fscore_support(
            y_test, y_pred, average='weighted'
        )
        
        return {
            'accuracy': round(accuracy, 4),
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'f1_score': round(f1, 4)
        }
    
    def get_classification_report(self, X_test, y_test):
        """Get detailed classification report"""
        y_pred = self.predict(X_test)
        return classification_report(y_test, y_pred)
    
    def get_confusion_matrix(self, X_test, y_test):
        """Get confusion matrix"""
        y_pred = self.predict(X_test)
        return confusion_matrix(y_test, y_pred)
    
    def save_model(self, filepath):
        """Save trained model"""
        with open(filepath, 'wb') as f:
            pickle.dump(self.pipeline, f)
    
    def load_model(self, filepath):
        """Load trained model"""
        with open(filepath, 'rb') as f:
            self.pipeline = pickle.load(f)
        self.classes_ = self.pipeline.classes_


class LogisticRegressionClassifier(TicketClassifier):
    """Logistic Regression classifier"""
    
    def __init__(self):
        super().__init__("Logistic Regression")
        model = LogisticRegression(max_iter=1000, random_state=42)
        self.build_pipeline(model)


class NaiveBayesClassifier(TicketClassifier):
    """Naive Bayes classifier"""
    
    def __init__(self):
        super().__init__("Naive Bayes")
        model = MultinomialNB(alpha=0.1)
        self.build_pipeline(model)


class RandomForestClassifier(TicketClassifier):
    """Random Forest classifier"""
    
    def __init__(self):
        super().__init__("Random Forest")
        model = RFClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        self.build_pipeline(model)


class SVMClassifier(TicketClassifier):
    """Support Vector Machine classifier"""
    
    def __init__(self):
        super().__init__("SVM")
        model = LinearSVC(random_state=42, max_iter=2000)
        self.build_pipeline(model)


def get_available_models():
    """Get list of available classifiers"""
    return {
        'Logistic Regression': LogisticRegressionClassifier,
        'Naive Bayes': NaiveBayesClassifier,
        'Random Forest': RandomForestClassifier,
        'SVM': SVMClassifier
    }


def train_and_evaluate_model(model_class, X_train, X_test, y_train, y_test):
    """Train and evaluate a model"""
    model = model_class()
    model.train(X_train, y_train)
    metrics = model.evaluate(X_test, y_test)
    return model, metrics


def compare_models(X_train, X_test, y_train, y_test):
    """Compare all available models"""
    models = get_available_models()
    results = {}
    
    for name, model_class in models.items():
        model, metrics = train_and_evaluate_model(
            model_class, X_train, X_test, y_train, y_test
        )
        results[name] = {
            'model': model,
            'metrics': metrics
        }
    
    return results
