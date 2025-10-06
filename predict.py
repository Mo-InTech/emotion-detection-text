import joblib

def load_emotion_predictor():
    """Load our pre-trained emotion classification model"""
    try:
        trained_model = joblib.load('emotion_model.pkl')
        text_vectorizer = joblib.load('vectorizer.pkl')
        return trained_model, text_vectorizer
    except FileNotFoundError:
        print("Model files not found. Please run train.py first.")
        return None, None

def analyze_sentiment(text_input, model, vectorizer):
    """Figure out what emotion is in the text"""
    if model is None or vectorizer is None:
        return "unknown", 0.0
    
    # Convert text to same format we used in training
    text_features = vectorizer.transform([text_input])
    
    # Get the predicted emotion and how confident we are
    predicted_emotion = model.predict(text_features)[0]
    confidence_scores = model.predict_proba(text_features)
    confidence_level = confidence_scores.max()
    
    return predicted_emotion, confidence_level

# Let's test our emotion detector with some examples
if __name__ == "__main__":
    print("Loading emotion detection system...")
    
    emotion_model, feature_vectorizer = load_emotion_predictor()
    
    if emotion_model is not None:
        print("System ready! Testing with sample sentences:\n")
        
        sample_sentences = [
            "I'm feeling really great about everything today",
            "This situation makes me absolutely furious",
            "I feel so down and disappointed about what happened",
            "I absolutely adore this, it's wonderful",
            "I get really nervous thinking about that"
        ]
        
        for sentence in sample_sentences:
            emotion_result, confidence = analyze_sentiment(sentence, emotion_model, feature_vectorizer)
            print(f'Sentence: "{sentence}"')
            print(f'Detected emotion: {emotion_result} (confidence: {confidence:.1%})')
            print("-" * 50)