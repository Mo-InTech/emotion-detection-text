import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

# Function to read our emotion data files
def read_emotion_data(filename):
    records = []
    with open(filename, 'r', encoding='utf-8') as file:
        for line_number, line_content in enumerate(file):
            try:
                sentence, feeling = line_content.strip().split(';')
                records.append({'sentence': sentence, 'feeling': feeling})
            except ValueError as e:
                print(f"Skipping bad line {line_number}: {line_content}")
    return pd.DataFrame(records)

print("Starting data load process...")

# Load our training, test, and validation datasets
training_data = read_emotion_data('data/train.txt')
testing_data = read_emotion_data('data/test.txt') 
validation_data = read_emotion_data('data/val.txt')

print(f"Training entries: {training_data.shape[0]}")
print(f"Testing entries: {testing_data.shape[0]}")
print(f"Validation entries: {validation_data.shape[0]}")

print("Beginning model training phase...")

# Setup our text vectorizer - converts words to numbers
text_to_vector = TfidfVectorizer()

# Convert sentences to numerical features for training
X_train_features = text_to_vector.fit_transform(training_data['sentence'])
y_train_labels = training_data['feeling']

# Create and train our classifier
classifier = LogisticRegression(max_iter=1000, random_state=42)
classifier.fit(X_train_features, y_train_labels)

# Check how well our model works on test data
X_test_features = text_to_vector.transform(testing_data['sentence'])
y_test_actual = testing_data['feeling']
test_predictions = classifier.predict(X_test_features)

model_accuracy = accuracy_score(y_test_actual, test_predictions)
print(f"Model test accuracy: {model_accuracy:.1%}")

# Save our trained model for later use
joblib.dump(classifier, 'emotion_model.pkl')
joblib.dump(text_to_vector, 'vectorizer.pkl')

print("Training completed successfully!")
print("Model files saved: emotion_model.pkl, vectorizer.pkl")