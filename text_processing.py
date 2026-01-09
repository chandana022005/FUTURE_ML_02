"""
Text preprocessing and NLP utilities for ticket classification
"""
import re
import string
import pandas as pd
import numpy as np
from typing import List, Dict, Set
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer

# Download required NLTK data (run once)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger', quiet=True)

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer


class TextPreprocessor:
    """Text preprocessing pipeline for support tickets"""
    
    def __init__(self, lowercase=True, remove_punctuation=True, 
                 remove_stopwords=True, stem=False, lemmatize=True):
        self.lowercase = lowercase
        self.remove_punctuation = remove_punctuation
        self.remove_stopwords = remove_stopwords
        self.stem = stem
        self.lemmatize = lemmatize
        
        self.stop_words = set(stopwords.words('english'))
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()
    
    def clean_text(self, text: str) -> str:
        """Basic text cleaning"""
        if not isinstance(text, str):
            return ""
        
        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Lowercase
        if self.lowercase:
            text = text.lower()
        
        # Remove punctuation
        if self.remove_punctuation:
            text = text.translate(str.maketrans('', '', string.punctuation))
        
        return text
    
    def tokenize(self, text: str) -> List[str]:
        """Tokenize text into words"""
        tokens = word_tokenize(text)
        
        # Remove stopwords
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in self.stop_words]
        
        # Stem or lemmatize
        if self.stem:
            tokens = [self.stemmer.stem(t) for t in tokens]
        elif self.lemmatize:
            tokens = [self.lemmatizer.lemmatize(t) for t in tokens]
        
        return tokens
    
    def preprocess(self, text: str) -> str:
        """Full preprocessing pipeline"""
        text = self.clean_text(text)
        tokens = self.tokenize(text)
        return ' '.join(tokens)
    
    def preprocess_batch(self, texts: List[str]) -> List[str]:
        """Preprocess multiple texts"""
        return [self.preprocess(text) for text in texts]


def extract_features_tfidf(texts: List[str], max_features=1000, ngram_range=(1, 2)):
    """Extract TF-IDF features from texts"""
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=2,
        max_df=0.8
    )
    features = vectorizer.fit_transform(texts)
    return features, vectorizer


def extract_features_count(texts: List[str], max_features=1000, ngram_range=(1, 2)):
    """Extract count-based features from texts"""
    vectorizer = CountVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=2,
        max_df=0.8
    )
    features = vectorizer.fit_transform(texts)
    return features, vectorizer


def get_word_frequencies(texts: List[str], top_n=20) -> Dict[str, int]:
    """Get most frequent words in texts"""
    all_words = []
    for text in texts:
        all_words.extend(text.split())
    
    from collections import Counter
    word_counts = Counter(all_words)
    return dict(word_counts.most_common(top_n))


def extract_keywords(text: str, top_n=5) -> List[str]:
    """Extract key terms from a single text"""
    # Simple keyword extraction based on word length and frequency
    words = text.split()
    # Filter words with length > 3
    words = [w for w in words if len(w) > 3]
    
    from collections import Counter
    word_counts = Counter(words)
    keywords = [word for word, count in word_counts.most_common(top_n)]
    return keywords


def calculate_text_stats(text: str) -> Dict[str, any]:
    """Calculate statistics for a text"""
    words = text.split()
    chars = len(text)
    
    return {
        'char_count': chars,
        'word_count': len(words),
        'avg_word_length': np.mean([len(w) for w in words]) if words else 0,
        'sentence_count': len(re.split(r'[.!?]+', text))
    }


def load_tickets_data(filepath: str) -> pd.DataFrame:
    """Load ticket data from CSV"""
    df = pd.read_csv(filepath)
    
    # Ensure required columns exist
    required_cols = ['text', 'category']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")
    
    return df


def prepare_data_for_training(df: pd.DataFrame, text_col='text', label_col='category'):
    """Prepare data for model training"""
    # Preprocess texts
    preprocessor = TextPreprocessor()
    df['processed_text'] = preprocessor.preprocess_batch(df[text_col].tolist())
    
    # Get features and labels
    X = df['processed_text'].tolist()
    y = df[label_col].tolist()
    
    return X, y, preprocessor
