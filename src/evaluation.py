import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    precision_recall_curve, roc_curve
)
import warnings
warnings.filterwarnings('ignore')

class ModelEvaluator:
    """Class untuk evaluasi model"""
    
    def __init__(self, model, model_name="Model"):
        """
        Initialize ModelEvaluator
        
        Parameters:
        -----------
        model : object
            Model yang sudah di-training
        model_name : str
            Nama model untuk display
        """
        self.model = model
        self.model_name = model_name
        self.predictions = None
        self.probabilities = None
        
    def evaluate(self, X_test, y_test):
        """
        Evaluasi model
        
        Parameters:
        -----------
        X_test : array-like
            Test features
        y_test : array-like
            True labels
            
        Returns:
        --------
        dict: Dictionary berisi metrics
        """
        print(f"\nEVALUATING {self.model_name}")
        print("=" * 40)
        
        # Predict
        self.predictions = self.model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, self.predictions)
        precision = precision_score(y_test, self.predictions, zero_division=0)
        recall = recall_score(y_test, self.predictions, zero_division=0)
        f1 = f1_score(y_test, self.predictions, zero_division=0)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, self.predictions)
        tn, fp, fn, tp = cm.ravel()
        
        # Classification report
        report = classification_report(y_test, self.predictions, output_dict=True)
        
        # Try to get probabilities for AUC-ROC if available
        try:
            self.probabilities = self.model.predict_proba(X_test)[:, 1]
            auc_roc = roc_auc_score(y_test, self.probabilities)
        except:
            auc_roc = None
        
        # Display results
        print(f"Model: {self.model_name}")
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        if auc_roc:
            print(f"AUC-ROC:   {auc_roc:.4f}")
        
        print(f"\nConfusion Matrix:")
        print(f"           Predicted")
        print(f"          0     1")
        print(f"Actual 0  {tn:3d}   {fp:3d}")
        print(f"       1  {fn:3d}   {tp:3d}")
        
        print(f"\nClassification Report:")
        print(classification_report(y_test, self.predictions))
        
        # Store metrics
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm,
            'classification_report': report,
            'true_negative': tn,
            'false_positive': fp,
            'false_negative': fn,
            'true_positive': tp
        }
        
        if auc_roc:
            metrics['auc_roc'] = auc_roc
        
        return metrics
    
    def predict(self, X):
        """Wrapper untuk predict"""
        return self.model.predict(X)
    
    def get_predictions(self):
        """Dapatkan predictions"""
        return self.predictions
    
    def get_metrics_summary(self):
        """Dapatkan summary metrics"""
        if not hasattr(self, 'metrics'):
            raise ValueError("Model belum dievaluasi. Panggil evaluate() terlebih dahulu.")
        
        summary = {
            'Model': self.model_name,
            'Accuracy': self.metrics['accuracy'],
            'Precision': self.metrics['precision'],
            'Recall': self.metrics['recall'],
            'F1-Score': self.metrics['f1_score']
        }
        
        if 'auc_roc' in self.metrics:
            summary['AUC-ROC'] = self.metrics['auc_roc']
        
        return summary
    
    def compare_with_baseline(self, baseline_metrics):
        """
        Bandingkan dengan baseline model
        
        Parameters:
        -----------
        baseline_metrics : dict
            Metrics dari baseline model
            
        Returns:
        --------
        dict: Perbandingan metrics
        """
        comparison = {}
        
        for metric in ['accuracy', 'precision', 'recall', 'f1_score']:
            if metric in self.metrics and metric in baseline_metrics:
                improvement = self.metrics[metric] - baseline_metrics[metric]
                improvement_pct = (improvement / baseline_metrics[metric]) * 100
                
                comparison[metric] = {
                    'baseline': baseline_metrics[metric],
                    'current': self.metrics[metric],
                    'improvement': improvement,
                    'improvement_pct': improvement_pct
                }
        
        return comparison


def create_comparison_table(model_results):
    """
    Buat tabel perbandingan dari multiple models
    
    Parameters:
    -----------
    model_results : list of dict
        List berisi hasil evaluasi multiple models
        
    Returns:
    --------
    DataFrame: Tabel perbandingan
    """
    comparison_data = []
    
    for result in model_results:
        metrics = result['metrics']
        row = {
            'Model': result['name'],
            'Accuracy': metrics['accuracy'],
            'Precision': metrics['precision'],
            'Recall': metrics['recall'],
            'F1-Score': metrics['f1_score']
        }
        
        if 'auc_roc' in metrics:
            row['AUC-ROC'] = metrics['auc_roc']
        
        comparison_data.append(row)
    
    df = pd.DataFrame(comparison_data)
    
    # Sort by accuracy descending
    df = df.sort_values('Accuracy', ascending=False)
    
    return df


def print_model_comparison(comparison_df):
    """Print tabel perbandingan model dengan format yang rapi"""
    print("\n" + "=" * 70)
    print("MODEL COMPARISON TABLE")
    print("=" * 70)
    
    # Format untuk display
    display_df = comparison_df.copy()
    for col in display_df.columns:
        if col != 'Model':
            display_df[col] = display_df[col].apply(lambda x: f'{x:.4f}')
    
    print(display_df.to_string(index=False))
    print("=" * 70)
    
    # Highlight best model
    best_model = comparison_df.iloc[0]
    print(f"\nBEST MODEL: {best_model['Model']}")
    print(f"   Accuracy: {best_model['Accuracy']:.4f}")
    print(f"   F1-Score: {best_model['F1-Score']:.4f}")