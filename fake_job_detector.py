import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import xgboost as xgb
import re
from bs4 import BeautifulSoup
import warnings
warnings.filterwarnings('ignore')

class FakeJobDetector:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
        self.models = {}
        self.results = {}
        
    def load_data(self, file_path):
        """Load the dataset and check for missing values"""
        print("Loading dataset...")
        self.df = pd.read_csv(file_path)
        
        print(f"Dataset shape: {self.df.shape}")
        print("\nDataset Info:")
        print(self.df.info())
        
        print("\nMissing values:")
        print(self.df.isnull().sum())
        
        print("\nTarget distribution:")
        print(self.df['fraudulent'].value_counts())
        
        return self.df
    
    def preprocess_text(self, text):
        """Preprocess text by removing HTML, URLs, numbers, punctuation and converting to lowercase"""
        if pd.isna(text):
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
    
    def preprocess_data(self):
        """Preprocess the entire dataset"""
        print("Preprocessing data...")
        
        # Handle missing values
        print("Handling missing values...")
        self.df['company_profile'] = self.df['company_profile'].fillna('No company profile available')
        self.df['description'] = self.df['description'].fillna('No description available')
        self.df['requirements'] = self.df['requirements'].fillna('No requirements available')
        
        # Preprocess text columns
        text_columns = ['title', 'location', 'company_profile', 'description', 'requirements']
        
        for col in text_columns:
            print(f"Preprocessing {col}...")
            self.df[f'{col}_processed'] = self.df[col].apply(self.preprocess_text)
        
        # Combine all text features
        self.df['combined_text'] = (
            self.df['title_processed'] + ' ' +
            self.df['location_processed'] + ' ' +
            self.df['company_profile_processed'] + ' ' +
            self.df['description_processed'] + ' ' +
            self.df['requirements_processed']
        )
        
        print("Preprocessing completed!")
        return self.df
    
    def vectorize_text(self):
        """Vectorize text using TF-IDF"""
        print("Vectorizing text with TF-IDF...")
        
        X = self.df['combined_text']
        y = self.df['fraudulent']
        
        # Fit and transform the text data
        X_vectorized = self.vectorizer.fit_transform(X)
        
        print(f"Vectorized shape: {X_vectorized.shape}")
        
        return X_vectorized, y
    
    def train_models(self, X, y):
        """Train baseline ML models"""
        print("Training models...")
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Define models
        models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'XGBoost': xgb.XGBClassifier(random_state=42, eval_metric='logloss')
        }
        
        # Train and evaluate each model
        for name, model in models.items():
            print(f"Training {name}...")
            
            # Train the model
            model.fit(X_train, y_train)
            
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
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'y_test': y_test,
                'y_pred': y_pred
            }
            
            print(f"{name} - Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
        
        return self.results
    
    def visualize_results(self):
        """Create visualizations for model comparison and confusion matrix"""
        print("Creating visualizations...")
        
        # Extract metrics for plotting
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
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Find best model based on F1 score
        best_model = max(models, key=lambda x: self.results[x]['f1'])
        print(f"\nBest model: {best_model} (F1-Score: {self.results[best_model]['f1']:.4f})")
        
        # Create confusion matrix for best model
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(
            self.results[best_model]['y_test'],
            self.results[best_model]['y_pred']
        )
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Real', 'Fake'],
                   yticklabels=['Real', 'Fake'])
        plt.title(f'Confusion Matrix - {best_model}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return best_model
    
    def run_complete_pipeline(self, file_path):
        """Run the complete pipeline"""
        print("Starting Fake Job Detection Pipeline...")
        
        # Step 1: Load data
        self.load_data(file_path)
        
        # Step 2: Preprocess data
        self.preprocess_data()
        
        # Step 3: Vectorize text
        X, y = self.vectorize_text()
        
        # Step 4: Train models
        self.train_models(X, y)
        
        # Step 5: Visualize results
        best_model = self.visualize_results()
        
        print("\nPipeline completed successfully!")
        return best_model

if __name__ == "__main__":
    # Initialize the detector
    detector = FakeJobDetector()
    
    # Run the complete pipeline
    # Note: You'll need to download the dataset from Kaggle and place it in the project directory
    try:
        best_model = detector.run_complete_pipeline('fake_job_postings.csv')
        print(f"\nBest performing model: {best_model}")
    except FileNotFoundError:
        print("Please download the dataset from Kaggle and place it as 'fake_job_postings.csv' in the project directory")
        print("Dataset URL: https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction")
