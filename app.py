from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import xgboost as xgb
import re
from bs4 import BeautifulSoup
from imblearn.over_sampling import SMOTE
import warnings
import base64
import io
import os
warnings.filterwarnings('ignore')

app = Flask(__name__)

class FakeJobDetectorWeb:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
        self.models = {}
        self.results = {}
        self.is_trained = False
        
    def preprocess_text(self, text):
        """Preprocess text by removing HTML, URLs, numbers, punctuation and converting to lowercase"""
        if pd.isna(text) or text == "":
            return ""
        
        # Convert to string
        text = str(text)
        
        # Remove HTML tags
        soup = BeautifulSoup(text, 'html.parser')
        text = soup.get_text()
        
        # Remove URLs
        text = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', text)
        
        # Remove numbers
        text = re.sub(r'\d+', '', text)
        
        # Remove punctuation and special characters
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def load_and_preprocess_data(self, file_path):
        """Load and preprocess the dataset"""
        print("Loading and preprocessing dataset...")
        
        # Load data
        self.df = pd.read_csv(file_path)
        
        # Handle missing values
        self.df['company_profile'] = self.df['company_profile'].fillna('No company profile available')
        self.df['description'] = self.df['description'].fillna('No description available')
        self.df['requirements'] = self.df['requirements'].fillna('No requirements available')
        
        # Preprocess text columns
        text_columns = ['title', 'location', 'company_profile', 'description', 'requirements']
        
        for col in text_columns:
            self.df[f'{col}_processed'] = self.df[col].apply(self.preprocess_text)
        
        # Combine all text features
        self.df['combined_text'] = (
            self.df['title_processed'] + ' ' +
            self.df['location_processed'] + ' ' +
            self.df['company_profile_processed'] + ' ' +
            self.df['description_processed'] + ' ' +
            self.df['requirements_processed']
        )
        
        return self.df
    
    def train_models(self, file_path):
        """Train all models"""
        try:
            # Load and preprocess data
            self.load_and_preprocess_data(file_path)
            
            # Vectorize text
            X = self.df['combined_text']
            y = self.df['fraudulent']
            X_vectorized = self.vectorizer.fit_transform(X)
            
            # Split the data
            X_train, X_test, y_train, y_test = train_test_split(
                X_vectorized, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Apply SMOTE to balance the training data
            print("Applying SMOTE to balance the dataset...")
            smote = SMOTE(random_state=42)
            X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
            
            print(f"Original training set: {X_train.shape[0]} samples")
            print(f"Balanced training set: {X_train_balanced.shape[0]} samples")
            print(f"Balanced class distribution: {np.bincount(y_train_balanced)}")
            
            # Define models with more aggressive parameters for fake detection
            models = {
                'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000, class_weight={0: 1, 1: 15}),
                'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42, class_weight={0: 1, 1: 20}, max_depth=15),
                'XGBoost': xgb.XGBClassifier(random_state=42, eval_metric='logloss', scale_pos_weight=50, max_depth=8, learning_rate=0.1, n_estimators=200)
            }
            
            # Train and evaluate each model
            for name, model in models.items():
                print("Training " + name + "...")
                
                # Train the model
                model.fit(X_train_balanced, y_train_balanced)
                
                # Make predictions
                y_pred = model.predict(X_test)
                
                # Calculate metrics
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred)
                recall = recall_score(y_test, y_pred)
                f1 = f1_score(y_test, y_pred)
                
                # Store results
                self.models[name] = model
                self.results[name] = {
                    'accuracy': float(accuracy),
                    'precision': float(precision),
                    'recall': float(recall),
                    'f1': float(f1),
                    'y_test': y_test.tolist() if hasattr(y_test, 'tolist') else list(y_test),
                    'y_pred': y_pred.tolist() if hasattr(y_pred, 'tolist') else list(y_pred)
                }
            
            self.is_trained = True
            return True, "Models trained successfully!"
            
        except Exception as e:
            return False, f"Error training models: {str(e)}"
    
    def predict_job(self, job_data):
        """Predict if a job posting is fake"""
        if not self.is_trained:
            return None, None, "Models not trained yet"
        
        try:
            # Preprocess the input data
            title = self.preprocess_text(job_data.get('title', ''))
            location = self.preprocess_text(job_data.get('location', ''))
            company_profile = self.preprocess_text(job_data.get('company_profile', ''))
            description = self.preprocess_text(job_data.get('description', ''))
            requirements = self.preprocess_text(job_data.get('requirements', ''))
            
            # Combine text
            combined_text = f"{title} {location} {company_profile} {description} {requirements}"
            
            # Vectorize
            X_vectorized = self.vectorizer.transform([combined_text])
            
            # Get predictions from all models
            predictions = {}
            probabilities = {}
            
            for name, model in self.models.items():
                pred = model.predict(X_vectorized)[0]
                prob = model.predict_proba(X_vectorized)[0]
                
                # Hybrid approach for fraud detection:
                # 1. Primary: Use whichever probability is higher (honest prediction)
                # 2. Safety: Apply conservative threshold for fraud detection
                # If fake probability is > 25%, flag as fake for safety (better safe than sorry!)
                safety_threshold = 0.25
                
                if prob[1] > prob[0]:
                    # Fake probability is higher - definitely fake
                    custom_pred = 1
                elif prob[1] > safety_threshold:
                    # Real probability is higher, but fake probability is significant
                    # In fraud detection, err on the side of caution
                    custom_pred = 1
                else:
                    # Real probability is higher and fake probability is low
                    custom_pred = 0
                
                predictions[name] = int(custom_pred)
                probabilities[name] = {
                    'real': float(prob[0]),
                    'fake': float(prob[1])
                }
            
            # Create visualization for this prediction
            visualization = self.create_prediction_visualization(probabilities)
            
            return predictions, probabilities, visualization
            
        except Exception as e:
            return None, None, f"Error making prediction: {str(e)}"
    
    def create_prediction_visualization(self, probabilities):
        """Create a visualization for individual prediction"""
        try:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            
            # Chart 1: Probability comparison across models
            models = list(probabilities.keys())
            fake_probs = [probabilities[model]['fake'] * 100 for model in models]
            real_probs = [probabilities[model]['real'] * 100 for model in models]
            
            x = np.arange(len(models))
            width = 0.35
            
            bars1 = ax1.bar(x - width/2, real_probs, width, label='Real', color='#28a745', alpha=0.8)
            bars2 = ax1.bar(x + width/2, fake_probs, width, label='Fake', color='#dc3545', alpha=0.8)
            
            ax1.set_xlabel('Models', fontweight='bold')
            ax1.set_ylabel('Probability (%)', fontweight='bold')
            ax1.set_title('Prediction Confidence by Model', fontweight='bold')
            ax1.set_xticks(x)
            ax1.set_xticklabels(models, rotation=15, ha='right')
            ax1.legend()
            ax1.grid(True, alpha=0.3, axis='y')
            ax1.set_ylim(0, 100)
            
            # Add value labels on bars
            for bars in [bars1, bars2]:
                for bar in bars:
                    height = bar.get_height()
                    ax1.text(bar.get_x() + bar.get_width()/2., height,
                            f'{height:.1f}%',
                            ha='center', va='bottom', fontsize=8)
            
            # Chart 2: Average probability pie chart
            avg_fake = np.mean(fake_probs)
            avg_real = np.mean(real_probs)
            
            colors = ['#28a745', '#dc3545']
            explode = (0.05, 0.05)
            
            ax2.pie([avg_real, avg_fake], labels=['Real', 'Fake'], autopct='%1.1f%%',
                   colors=colors, explode=explode, shadow=True, startangle=90)
            ax2.set_title('Overall Classification', fontweight='bold')
            
            plt.tight_layout()
            
            # Convert to base64
            img_buffer = io.BytesIO()
            plt.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight')
            img_buffer.seek(0)
            prediction_img = base64.b64encode(img_buffer.getvalue()).decode()
            plt.close()
            
            return prediction_img
            
        except Exception as e:
            print(f"Error creating prediction visualization: {str(e)}")
            return None
    
    def create_visualizations(self):
        """Create visualization plots"""
        if not self.is_trained:
            return None, None
        
        try:
            # Model comparison chart
            models = list(self.results.keys())
            accuracies = [self.results[model]['accuracy'] for model in models]
            precisions = [self.results[model]['precision'] for model in models]
            recalls = [self.results[model]['recall'] for model in models]
            f1_scores = [self.results[model]['f1'] for model in models]
            
            # Create comparison bar chart
            fig, ax = plt.subplots(figsize=(12, 8))
            
            x = np.arange(len(models))
            width = 0.2
            
            ax.bar(x - 1.5*width, accuracies, width, label='Accuracy', alpha=0.8)
            ax.bar(x - 0.5*width, precisions, width, label='Precision', alpha=0.8)
            ax.bar(x + 0.5*width, recalls, width, label='Recall', alpha=0.8)
            ax.bar(x + 1.5*width, f1_scores, width, label='F1-Score', alpha=0.8)
            
            ax.set_xlabel('Models')
            ax.set_ylabel('Score')
            ax.set_title('Model Performance Comparison')
            ax.set_xticks(x)
            ax.set_xticklabels(models, rotation=45)
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Convert to base64 for web display
            img_buffer = io.BytesIO()
            plt.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight')
            img_buffer.seek(0)
            comparison_img = base64.b64encode(img_buffer.getvalue()).decode()
            plt.close()
            
            # Confusion matrix for best model
            best_model = max(models, key=lambda x: self.results[x]['f1'])
            
            plt.figure(figsize=(8, 6))
            y_test = self.results[best_model]['y_test']
            y_pred = self.results[best_model]['y_pred']
            
            # Convert to numpy arrays if they're lists
            if isinstance(y_test, list):
                y_test = np.array(y_test)
            if isinstance(y_pred, list):
                y_pred = np.array(y_pred)
                
            cm = confusion_matrix(y_test, y_pred)
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=['Real', 'Fake'],
                       yticklabels=['Real', 'Fake'])
            plt.title(f'Confusion Matrix - {best_model}')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            
            # Convert to base64 for web display
            img_buffer2 = io.BytesIO()
            plt.savefig(img_buffer2, format='png', dpi=150, bbox_inches='tight')
            img_buffer2.seek(0)
            confusion_img = base64.b64encode(img_buffer2.getvalue()).decode()
            plt.close()
            
            return comparison_img, confusion_img
            
        except Exception as e:
            return None, f"Error creating visualizations: {str(e)}"

# Initialize the detector
detector = FakeJobDetectorWeb()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/train', methods=['POST'])
def train_models():
    try:
        # Check if dataset exists
        if not os.path.exists('fake_job_postings.csv'):
            return jsonify({
                'success': False,
                'message': 'Dataset not found. Please upload fake_job_postings.csv file.'
            })
        
        success, message = detector.train_models('fake_job_postings.csv')
        
        if success:
            # Create a clean results dict without arrays for JSON serialization
            clean_results = {}
            for model_name, metrics in detector.results.items():
                clean_results[model_name] = {
                    'accuracy': metrics['accuracy'],
                    'precision': metrics['precision'],
                    'recall': metrics['recall'],
                    'f1': metrics['f1']
                }
            
            return jsonify({
                'success': True,
                'message': message,
                'results': clean_results
            })
        else:
            return jsonify({
                'success': False,
                'message': message
            })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Error: {str(e)}'
        })

@app.route('/predict', methods=['POST'])
def predict():
    try:
        job_data = request.json
        
        predictions, probabilities, visualization = detector.predict_job(job_data)
        
        if predictions is None:
            return jsonify({
                'success': False,
                'message': visualization
            })
        
        return jsonify({
            'success': True,
            'predictions': predictions,
            'probabilities': probabilities,
            'visualization': visualization
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Error: {str(e)}'
        })

@app.route('/visualize')
def visualize():
    try:
        comparison_img, confusion_img = detector.create_visualizations()
        
        if comparison_img is None:
            return jsonify({
                'success': False,
                'message': confusion_img
            })
        
        return jsonify({
            'success': True,
            'comparison_chart': comparison_img,
            'confusion_matrix': confusion_img
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Error: {str(e)}'
        })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
