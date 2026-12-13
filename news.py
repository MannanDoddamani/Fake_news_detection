import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


data = pd.read_csv('current_news_fake_real_dataset_300 (1).csv')
print(data.head())
df = pd.DataFrame(data)
df['label'] = df['label'].replace({'real': 1, 'fake': 0, 'Real': 1, 'Fake': 0})
df['label'] = df['label'].astype(int)

# Combine title and text into a single feature column for better context
df['content'] = df['title'].fillna('') + " " + df['text'].fillna('')


def clean_text(text):
    text = text.lower()
    # Remove punctuation, numbers, and special characters (keep only letters and spaces)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Remove extra whitespaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

print("Cleaning text data...")
df['clean_content'] = df['content'].apply(clean_text)

# TRAIN-TEST SPLIT

X = df['clean_content']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)


# TF-IDF VECTORIZATION

# Converts raw text into numerical feature matrices using Term Frequency-Inverse Document Frequency
vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# MODEL TRAINING

print("Training Logistic Regression model...")
model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

# Predict on test data
y_pred = model.predict(X_test_tfidf)

# Evaluate performance
print("\n--- Model Evaluation ---")
print(f"Accuracy Score: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# 6. LIVE PREDICTION TEST
def predict_news(news_text):
    cleaned = clean_text(news_text)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    return "Real News" if prediction == 1 else "Fake News"

sample_headline = "Mannan does the work"
print(f"\nLive Test -> Headline: '{sample_headline}'")
print(f"Prediction: {predict_news(sample_headline)}")