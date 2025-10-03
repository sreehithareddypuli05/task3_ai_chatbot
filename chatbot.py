#!/usr/bin/env python3
"""
Simple AI Chatbot with NLP - Robust Fallback Version
Works even with NLTK data issues by using built-in Python text processing
"""

import sys
import subprocess
import string
import random
import re

def install_packages():
    """Install required packages"""
    packages = ['nltk', 'scikit-learn', 'numpy']
    
    for package in packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            print(f"Installing {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])

# Install packages if needed
install_packages()

# Import packages
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Initialize NLTK availability flag
NLTK_AVAILABLE = False

# Try to import NLTK components, with fallbacks
try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    
    # Try to download NLTK data
    try:
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)  # New tokenizer
        
        # Test if we can use NLTK
        nltk.data.find('corpora/stopwords')
        NLTK_AVAILABLE = True
        print("✅ NLTK data loaded successfully")
    except Exception as e:
        NLTK_AVAILABLE = False
        print(f"⚠️  NLTK data not available ({e}), using built-in text processing")
        
except ImportError as e:
    NLTK_AVAILABLE = False
    print(f"⚠️  NLTK not available ({e}), using built-in text processing")

class SimpleChatbot:
    def __init__(self):
        print("🤖 Initializing Simple AI Chatbot...")
        
        # Initialize text processing components
        self.nltk_available = NLTK_AVAILABLE
        
        if self.nltk_available:
            try:
                self.lemmatizer = WordNetLemmatizer()
                self.stop_words = set(stopwords.words('english'))
                print("✅ Using NLTK for text processing")
            except Exception as e:
                self.nltk_available = False
                print(f"⚠️  NLTK failed ({e}), switching to built-in processing")
        
        if not self.nltk_available:
            # Fallback: use basic stop words list
            self.stop_words = {
                'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 
                'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself',
                'she', 'her', 'hers', 'herself', 'it', 'its', 'itself', 'they', 'them',
                'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'this',
                'that', 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been',
                'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing',
                'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until',
                'while', 'of', 'at', 'by', 'for', 'with', 'through', 'during', 'before',
                'after', 'above', 'below', 'up', 'down', 'in', 'out', 'on', 'off', 'over',
                'under', 'again', 'further', 'then', 'once'
            }
            self.lemmatizer = None
            print("✅ Using built-in text processing")
        
        self.vectorizer = TfidfVectorizer()
        
        # Knowledge base
        self.knowledge_base = {
            "what is artificial intelligence": "Artificial Intelligence (AI) is a branch of computer science that aims to create intelligent machines that can perform tasks that typically require human intelligence, such as visual perception, speech recognition, decision-making, and language translation.",
            
            "how does machine learning work": "Machine learning is a subset of AI that enables computers to learn and improve from experience without being explicitly programmed. It uses algorithms to analyze data, identify patterns, and make predictions or decisions.",
            
            "what is natural language processing": "Natural Language Processing (NLP) is a field of AI that focuses on the interaction between computers and humans through natural language. It involves analyzing, understanding, and generating human language in a valuable way.",
            
            "what are neural networks": "Neural networks are computing systems inspired by biological neural networks. They consist of interconnected nodes (neurons) that process information and can learn to recognize patterns, classify data, and make predictions.",
            
            "what is deep learning": "Deep learning is a subset of machine learning that uses neural networks with multiple layers to analyze and learn from large amounts of data. It's particularly effective for tasks like image recognition, speech processing, and natural language understanding.",
            
            "how do chatbots work": "Chatbots work by processing user input through natural language processing, understanding the intent, and generating appropriate responses. They can use rule-based systems, machine learning, or hybrid approaches to provide relevant answers.",
            
            "what is data science": "Data science is an interdisciplinary field that uses scientific methods, algorithms, and systems to extract insights and knowledge from structured and unstructured data.",
            
            "what is the difference between ai and ml": "AI is the broader concept of machines being able to carry out tasks in a way that we would consider 'smart', while ML is a specific application of AI that focuses on the idea that machines can learn from data.",
            
            "what are applications of ai": "AI has numerous applications including healthcare diagnostics, autonomous vehicles, recommendation systems, fraud detection, virtual assistants, image and speech recognition, and predictive analytics.",
            
            "what is computer vision": "Computer vision is a field of AI that trains computers to interpret and understand visual information from the world. It involves acquiring, processing, analyzing and understanding digital images.",
            
            "hello": "Hello! I'm an AI chatbot powered by natural language processing. How can I help you today?",
            
            "hi": "Hi there! I'm here to answer your questions about AI, machine learning, and technology. What would you like to know?",
            
            "how are you": "I'm doing well, thank you for asking! I'm ready to help you with any questions you have about artificial intelligence and related topics.",
            
            "thank you": "You're welcome! I'm glad I could help. Is there anything else you'd like to know?",
            
            "goodbye": "Goodbye! It was nice chatting with you. Feel free to come back anytime if you have more questions!",
            
            "what can you do": "I can answer questions about artificial intelligence, machine learning, natural language processing, data science, and related technology topics. I use NLP techniques to understand your questions and provide relevant responses.",
        }
        
        # Process knowledge base
        self.questions = list(self.knowledge_base.keys())
        self.responses = list(self.knowledge_base.values())
        self.processed_questions = [self.preprocess_text(q) for q in self.questions]
        
        # Fit vectorizer
        self.vectorizer.fit(self.processed_questions)
        
        # Fallback responses
        self.fallback_responses = [
            "I'm not sure I understand. Could you please rephrase your question?",
            "That's an interesting question, but I don't have enough information to answer it properly.",
            "I'm still learning! Could you ask me something about AI, machine learning, or related topics?",
            "I didn't quite catch that. Could you try asking in a different way?",
            "I'm not familiar with that topic yet. Is there something else about technology or AI you'd like to know?",
        ]
        
        print("✅ Chatbot initialized successfully!")
    
    def simple_tokenize(self, text):
        """Simple tokenization using built-in Python"""
        # Remove punctuation and split
        text = re.sub(r'[^\w\s]', ' ', text)
        return text.lower().split()
    
    def simple_lemmatize(self, word):
        """Simple lemmatization - remove common suffixes"""
        suffixes = ['ing', 'ed', 'er', 'est', 'ly', 's']
        for suffix in suffixes:
            if word.endswith(suffix) and len(word) > len(suffix) + 2:
                return word[:-len(suffix)]
        return word
    
    def preprocess_text(self, text):
        """Preprocess text with fallback methods"""
        # Convert to lowercase
        text = text.lower()
        
        # Tokenize
        if self.nltk_available:
            try:
                from nltk.tokenize import word_tokenize
                tokens = word_tokenize(text)
            except Exception:
                tokens = self.simple_tokenize(text)
        else:
            tokens = self.simple_tokenize(text)
        
        # Remove stopwords and process
        processed_tokens = []
        for token in tokens:
            if token.isalnum() and token not in self.stop_words:
                if self.nltk_available and self.lemmatizer:
                    try:
                        token = self.lemmatizer.lemmatize(token)
                    except Exception:
                        token = self.simple_lemmatize(token)
                else:
                    token = self.simple_lemmatize(token)
                processed_tokens.append(token)
        
        return ' '.join(processed_tokens)
    
    def find_best_response(self, user_input, threshold=0.2):
        """Find best response using similarity"""
        try:
            processed_input = self.preprocess_text(user_input)
            input_vector = self.vectorizer.transform([processed_input])
            question_vectors = self.vectorizer.transform(self.processed_questions)
            
            similarities = cosine_similarity(input_vector, question_vectors).flatten()
            best_idx = np.argmax(similarities)
            best_similarity = similarities[best_idx]
            
            if best_similarity >= threshold:
                return self.responses[best_idx], best_similarity
            
        except Exception as e:
            print(f"⚠️  Error in similarity calculation: {e}")
        
        return None, 0.0
    
    def get_response(self, user_input):
        """Generate response"""
        if not user_input.strip():
            return "Please say something! I'm here to help."
        
        response, similarity = self.find_best_response(user_input)
        
        if response:
            return response
        else:
            return random.choice(self.fallback_responses)
    
    def chat(self):
        """Main chat loop"""
        print("\n🤖 Simple AI Chatbot with NLP")
        print("=" * 50)
        print("Hello! I'm an AI chatbot that can answer questions about")
        print("artificial intelligence, machine learning, and related topics.")
        print("Type 'quit', 'exit', or 'bye' to end our conversation.")
        print("=" * 50)
        
        while True:
            try:
                user_input = input("\nYou: ").strip()
                
                if user_input.lower() in ['quit', 'exit', 'bye', 'goodbye']:
                    print("Chatbot: Goodbye! Thanks for chatting with me. Have a great day! 👋")
                    break
                
                response = self.get_response(user_input)
                print(f"Chatbot: {response}")
                
            except KeyboardInterrupt:
                print("\n\nChatbot: Thanks for chatting! Goodbye! 👋")
                break
            except Exception as e:
                print(f"Error: {e}")

def main():
    try:
        chatbot = SimpleChatbot()
        chatbot.chat()
    except Exception as e:
        print(f"Error starting chatbot: {e}")

if __name__ == "__main__":
    main()