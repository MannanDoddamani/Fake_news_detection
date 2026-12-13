# Fake News Detection

A machine learning project built in Python that classifies news articles as **Real** or **Fake** using Natural Language Processing (NLP) techniques, **TF-IDF Vectorization**, and **Logistic Regression**.

## 📌 Overview
This project processes news headlines and article bodies, cleans the raw text, converts it into numerical features, and trains a supervised **Logistic Regression** classifier to detect misinformation. It also includes a live prediction function to test custom news headlines.

## ⚙️ How It Works
1. **Data Preparation:** Loads the labeled dataset, maps labels (`Real` → `1`, `Fake` → `0`), and merges the `title` and `text` columns for richer context.
2. **Text Preprocessing:** Converts text to lowercase and strips punctuation, numbers, special characters, and extra whitespace using regular expressions (`re`).
3. **Train-Test Split:** Splits the cleaned dataset into **75% training** and **25% testing** sets (`random_state=42`).
4. **Feature Extraction:** Applies `TfidfVectorizer` (removing English stop words and capping at `5000` top features) to transform text into numerical matrices.
5. **Model Training & Evaluation:** Trains a `LogisticRegression` model and evaluates it using **Accuracy Score** and a full **Classification Report** (precision, recall, F1-score).
6. **Live Prediction:** Includes a `predict_news()` helper function to classify custom headlines on the fly.

## 📂 Project Structure
- `news.py` — Complete pipeline for preprocessing, training, evaluation, and live prediction.
- `current_news_fake_real_dataset_300 (1).csv` — Labeled dataset of real and fake news articles.

## 🛠️ Technologies Used
- **Python 3**
- **Pandas** — Data loading and manipulation
- **Scikit-learn** — `TfidfVectorizer`, `train_test_split`, `LogisticRegression`, and evaluation metrics
- **Regex (`re`)** — Text cleaning and normalization

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/MannanDoddamani/Fake_news_detection
   cd Fake_news_detection
   ```

2. **Install the required dependencies:**
   ```bash
   pip install pandas scikit-learn
   ```

3. **Run the script:**
   ```bash
   python news.py
   ```
