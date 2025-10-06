import tkinter as tk
from tkinter import ttk, scrolledtext
import joblib
from PIL import Image, ImageTk
import os

class EmotionDetectorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Emotion Detector 🎭")
        self.root.geometry("600x500")
        self.root.configure(bg='#f0f0f0')
        
        # Load the trained model
        try:
            self.model = joblib.load('emotion_model.pkl')
            self.vectorizer = joblib.load('vectorizer.pkl')
            self.model_loaded = True
        except:
            self.model_loaded = False
        
        self.create_widgets()
    
    def create_widgets(self):
        # Title
        title_label = tk.Label(self.root, text="Emotion Detector 🎭", 
                              font=('Arial', 20, 'bold'), 
                              bg='#f0f0f0', fg='#333333')
        title_label.pack(pady=20)
        
        # Description
        desc_label = tk.Label(self.root, 
                             text="Enter your text below and I'll detect the emotion!",
                             font=('Arial', 12), 
                             bg='#f0f0f0', fg='#666666')
        desc_label.pack(pady=10)
        
        # Text input area
        input_frame = tk.Frame(self.root, bg='#f0f0f0')
        input_frame.pack(pady=20, padx=50, fill='x')
        
        tk.Label(input_frame, text="Your Text:", 
                font=('Arial', 11, 'bold'), 
                bg='#f0f0f0').pack(anchor='w')
        
        self.text_input = scrolledtext.ScrolledText(input_frame, 
                                                   height=5, 
                                                   font=('Arial', 11),
                                                   wrap=tk.WORD)
        self.text_input.pack(fill='x', pady=5)
        
        # Detect button
        self.detect_button = tk.Button(self.root, 
                                      text="Detect Emotion 🔍", 
                                      font=('Arial', 12, 'bold'),
                                      bg='#4CAF50', 
                                      fg='white',
                                      command=self.detect_emotion,
                                      padx=20, 
                                      pady=10)
        self.detect_button.pack(pady=20)
        
        # Result area
        result_frame = tk.Frame(self.root, bg='#f0f0f0')
        result_frame.pack(pady=20, padx=50, fill='x')
        
        tk.Label(result_frame, text="Detection Result:", 
                font=('Arial', 11, 'bold'), 
                bg='#f0f0f0').pack(anchor='w')
        
        self.result_text = tk.Text(result_frame, 
                                  height=4, 
                                  font=('Arial', 11),
                                  wrap=tk.WORD,
                                  bg='#f8f9fa')
        self.result_text.pack(fill='x', pady=5)
        self.result_text.config(state=tk.DISABLED)
        
        # Emotion icons mapping
        self.emotion_icons = {
            'joy': '😊',
            'sadness': '😢',
            'anger': '😠',
            'fear': '😨',
            'love': '❤️',
            'surprise': '😲'
        }
    
    def detect_emotion(self):
        if not self.model_loaded:
            self.show_result("Error: Model not loaded. Please train the model first.")
            return
        
        text = self.text_input.get(1.0, tk.END).strip()
        
        if not text:
            self.show_result("Please enter some text to analyze.")
            return
        
        try:
            # Predict emotion
            text_vec = self.vectorizer.transform([text])
            emotion = self.model.predict(text_vec)[0]
            probabilities = self.model.predict_proba(text_vec)[0]
            confidence = max(probabilities)
            
            # Get emotion icon
            icon = self.emotion_icons.get(emotion, '🎭')
            
            # Create result message
            result_message = f"{icon} Emotion: {emotion.upper()}\n"
            result_message += f"📊 Confidence: {confidence:.1%}\n\n"
            result_message += f"💬 Analysis: {self.get_emotion_description(emotion)}"
            
            self.show_result(result_message)
            
        except Exception as e:
            self.show_result(f"Error during prediction: {str(e)}")
    
    def get_emotion_description(self, emotion):
        descriptions = {
            'joy': "This text expresses happiness and positive feelings!",
            'sadness': "This text shows sadness or disappointment.",
            'anger': "This text contains angry or frustrated emotions.",
            'fear': "This text expresses fear or anxiety.",
            'love': "This text shows love and affectionate feelings!",
            'surprise': "This text expresses surprise or amazement."
        }
        return descriptions.get(emotion, "Emotion detected in the text.")
    
    def show_result(self, message):
        self.result_text.config(state=tk.NORMAL)
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(1.0, message)
        self.result_text.config(state=tk.DISABLED)

def main():
    root = tk.Tk()
    app = EmotionDetectorGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()