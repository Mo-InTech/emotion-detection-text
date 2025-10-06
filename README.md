# Emotion Detection from Text

A machine learning project that detects emotions from text input.

## Features
- Detects 6 emotions: joy, sadness, anger, fear, love, surprise
- Simple and easy to use
- Fast predictions with confidence scores

## Installation
1. Clone this repository
2. Install requirements: `pip install -r requirements.txt`
3. Download dataset from Kaggle and place in data/ folder
4. Run training: `python train.py`
5. Test predictions: `python predict.py`

## Usage
```python
from predict import analyze_sentiment, load_emotion_predictor

model, vectorizer = load_emotion_predictor()
emotion, confidence = analyze_sentiment("I'm so happy!", model, vectorizer)
print(f"Emotion: {emotion}, Confidence: {confidence:.2%}")