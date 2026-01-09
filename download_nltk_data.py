"""
Download required NLTK data
"""
import nltk

print("Downloading NLTK data...")

# Download required NLTK data
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('averaged_perceptron_tagger')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('punkt_tab')

print("\n✅ All NLTK data downloaded successfully!")
print("You can now run the application: streamlit run app.py")
