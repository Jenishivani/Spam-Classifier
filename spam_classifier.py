import pandas as pd

# Load CSV using full path
data = pd.read_csv(r"C:\Users\Jenifer Praicy\OneDrive\Documents\spamproject\spam.csv", encoding='latin-1', usecols=[0,1])

# Rename columns
data.columns = ['label','text']

# Show first 5 rows
print(data.head())
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK data (only first time)
nltk.download('stopwords')
nltk.download('wordnet')

# Initialize lemmatizer and stopwords
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# Function to clean text
def preprocess_text(text):
    text = text.lower()  # lowercase
    text = re.sub(r'[^a-z\s]', '', text)  # remove punctuation/numbers
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return " ".join(words)

# Apply preprocessing
data['clean_text'] = data['text'].apply(preprocess_text)

# Show first 5 cleaned messages
print("\nCleaned Data:")
print(data[['label','clean_text']].head())
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Convert text to numbers (TF-IDF)
tfidf = TfidfVectorizer(max_features=3000)
X = tfidf.fit_transform(data['clean_text']).toarray()

# Labels: spam=1, ham=0
y = data['label'].map({'ham':0, 'spam':1}).values

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train Naive Bayes classifier
model = MultinomialNB()
model.fit(X_train, y_train)

# Predict on test set
y_pred = model.predict(X_test)

# Evaluate
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
# Test with your own messages
def predict_message(msg):
    # Clean the message
    clean_msg = preprocess_text(msg)
    # Convert to TF-IDF numbers
    vect_msg = tfidf.transform([clean_msg]).toarray()
    # Predict
    pred = model.predict(vect_msg)
    return "Spam" if pred[0]==1 else "Ham"

# Try it out
message1 = "Congratulations! You won a free ticket to Bahamas. Reply now!"
message2 = "Hey, are we meeting tomorrow for lunch?"

print("\nMessage 1 Prediction:", predict_message(message1))
print("Message 2 Prediction:", predict_message(message2))
