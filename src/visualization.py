import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve
import os

# Set style untuk visualisasi
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class Visualizer:
    """Class untuk membuat visualisasi"""
    
    def __init__(self, save_dir='images'):
        """
        Initialize Visualizer
        
        Parameters:
        -----------
        save_dir : str
            Directory untuk menyimpan gambar
        """
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
    def plot_target_distribution(self, df, figsize=(10, 6)):
        """
        Plot distribusi target
        
        Parameters:
        -----------
        df : DataFrame
            Dataset
        figsize : tuple
            Ukuran figure
        """
        plt.figure(figsize=figsize)
        
        # Asumsi kolom terakhir adalah target
        target_col = df.iloc[:, -1]
        target_counts = target_col.value_counts()
        
        # Create subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Bar plot
        bars = ax1.bar(target_counts.index, target_counts.values, 
                      color=['skyblue', 'lightcoral'])
        ax1.set_title('Target Distribution', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Class', fontsize=12)
        ax1.set_ylabel('Count', fontsize=12)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 3,
                    f'{int(height)}', ha='center', va='bottom')
        
        # Pie chart
        colors = ['#66b3ff', '#ff9999']
        wedges, texts, autotexts = ax2.pie(target_counts.values, 
                                          labels=target_counts.index,
                                          autopct='%1.1f%%',
                                          colors=colors,
                                          startangle=90)
        
        ax2.set_title('Target Proportion', fontsize=14, fontweight='bold')
        
        # Improve autopct text
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontweight('bold')
        
        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/target_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_correlation_matrix(self, X, figsize=(12, 10)):
        """
        Plot correlation matrix
        
        Parameters:
        -----------
        X : array-like or DataFrame
            Features
        figsize : tuple
            Ukuran figure
        """
        plt.figure(figsize=figsize)
        
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        
        # Calculate correlation matrix
        corr_matrix = X.corr()
        
        # Create mask for upper triangle
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        # Plot heatmap
        sns.heatmap(corr_matrix, mask=mask, cmap='coolwarm', center=0,
                   square=True, linewidths=.5, cbar_kws={"shrink": .8})
        
        plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/correlation_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_feature_distribution(self, X, feature_indices=[0, 1, 2, 3], figsize=(12, 8)):
        """
        Plot distribusi beberapa fitur
        
        Parameters:
        -----------
        X : array-like
            Features
        feature_indices : list
            Indeks fitur yang akan diplot
        figsize : tuple
            Ukuran figure
        """
        n_features = len(feature_indices)
        n_cols = 2
        n_rows = (n_features + 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = axes.flatten()
        
        for idx, feature_idx in enumerate(feature_indices):
            if idx < len(axes):
                ax = axes[idx]
                ax.hist(X[:, feature_idx], bins=30, alpha=0.7, 
                       color='skyblue', edgecolor='black')
                ax.set_title(f'Feature {feature_idx} Distribution', fontsize=12)
                ax.set_xlabel('Value')
                ax.set_ylabel('Frequency')
                ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for idx in range(len(feature_indices), len(axes)):
            axes[idx].set_visible(False)
        
        plt.suptitle('Feature Distributions', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/feature_distributions.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_confusion_matrices(self, y_test, predictions_list, model_names, figsize=(15, 5)):
        """
        Plot multiple confusion matrices
        
        Parameters:
        -----------
        y_test : array-like
            True labels
        predictions_list : list
            List of predictions dari berbagai model
        model_names : list
            Nama-nama model
        figsize : tuple
            Ukuran figure
        """
        n_models = len(model_names)
        fig, axes = plt.subplots(1, n_models, figsize=figsize)
        
        if n_models == 1:
            axes = [axes]
        
        for idx, (y_pred, name) in enumerate(zip(predictions_list, model_names)):
            cm = confusion_matrix(y_test, y_pred)
            
            # Plot heatmap
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       ax=axes[idx], cbar=False,
                       annot_kws={"size": 14, "weight": "bold"})
            
            axes[idx].set_title(f'{name}', fontsize=14, fontweight='bold')
            axes[idx].set_xlabel('Predicted', fontsize=12)
            axes[idx].set_ylabel('Actual', fontsize=12)
            
            # Set tick labels
            axes[idx].set_xticklabels(['0', '1'])
            axes[idx].set_yticklabels(['0', '1'])
        
        plt.suptitle('Confusion Matrices', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/confusion_matrices.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_accuracy_comparison(self, model_names, accuracies, figsize=(10, 6)):
        """
        Plot perbandingan akurasi model
        
        Parameters:
        -----------
        model_names : list
            Nama-nama model
        accuracies : list
            List of accuracies
        figsize : tuple
            Ukuran figure
        """
        plt.figure(figsize=figsize)
        
        # Create bar plot
        bars = plt.bar(model_names, accuracies, 
                      color=['#4C72B0', '#55A868', '#C44E52'],
                      edgecolor='black', linewidth=1.5)
        
        plt.title('Model Accuracy Comparison', fontsize=16, fontweight='bold')
        plt.ylabel('Accuracy', fontsize=14)
        plt.ylim(0.8, 1.0)
        plt.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                    f'{acc:.4f}', ha='center', va='bottom',
                    fontsize=12, fontweight='bold')
        
        # Add horizontal line at baseline (first model)
        plt.axhline(y=accuracies[0], color='red', linestyle='--', alpha=0.5, 
                   label=f'Baseline: {accuracies[0]:.4f}')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/accuracy_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_feature_importance(self, feature_importance, top_n=15, figsize=(10, 8)):
        """
        Plot feature importance
        
        Parameters:
        -----------
        feature_importance : array-like
            Feature importance scores
        top_n : int
            Jumlah fitur teratas yang ditampilkan
        figsize : tuple
            Ukuran figure
        """
        plt.figure(figsize=figsize)
        
        # Get top N features
        indices = np.argsort(feature_importance)[-top_n:]
        values = feature_importance[indices]
        feature_labels = [f'F{i}' for i in indices]
        
        # Create horizontal bar plot
        bars = plt.barh(range(len(indices)), values, 
                       color=plt.cm.viridis(np.linspace(0.3, 0.9, len(indices))))
        
        plt.yticks(range(len(indices)), feature_labels)
        plt.xlabel('Importance Score', fontsize=14)
        plt.title(f'Top {top_n} Feature Importance', fontsize=16, fontweight='bold')
        plt.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, values)):
            width = bar.get_width()
            plt.text(width + 0.001, bar.get_y() + bar.get_height()/2.,
                    f'{val:.4f}', va='center', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_time_comparison(self, model_names, training_times, inference_times=None, 
                           figsize=(12, 6)):
        """
        Plot perbandingan waktu training dan inference
        
        Parameters:
        -----------
        model_names : list
            Nama-nama model
        training_times : list
            Waktu training untuk setiap model
        inference_times : list or None
            Waktu inference untuk setiap model
        figsize : tuple
            Ukuran figure
        """
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Training time comparison
        bars1 = axes[0].bar(model_names, training_times, 
                          color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        axes[0].set_title('Training Time Comparison', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Time (seconds)', fontsize=12)
        axes[0].set_xlabel('Model', fontsize=12)
        axes[0].grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, time_val in zip(bars1, training_times):
            height = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2., height + 0.05,
                        f'{time_val:.2f}s', ha='center', va='bottom')
        
        # Inference time comparison (jika ada)
        if inference_times:
            bars2 = axes[1].bar(model_names, inference_times,
                              color=['#96CEB4', '#FFEAA7', '#DDA0DD'])
            axes[1].set_title('Inference Time Comparison', fontsize=14, fontweight='bold')
            axes[1].set_ylabel('Time (seconds)', fontsize=12)
            axes[1].set_xlabel('Model', fontsize=12)
            axes[1].grid(axis='y', alpha=0.3)
            
            # Add value labels on bars
            for bar, time_val in zip(bars2, inference_times):
                height = bar.get_height()
                axes[1].text(bar.get_x() + bar.get_width()/2., height + 0.001,
                            f'{time_val:.3f}s', ha='center', va='bottom')
        else:
            axes[1].set_visible(False)
        
        plt.suptitle('Time Performance Comparison', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/time_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_roc_curves(self, y_test, probabilities_list, model_names, figsize=(10, 8)):
        """
        Plot ROC curves untuk multiple models
        
        Parameters:
        -----------
        y_test : array-like
            True labels
        probabilities_list : list
            List of predicted probabilities untuk setiap model
        model_names : list
            Nama-nama model
        figsize : tuple
            Ukuran figure
        """
        plt.figure(figsize=figsize)
        
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#DDA0DD']
        
        for idx, (probs, name) in enumerate(zip(probabilities_list, model_names)):
            fpr, tpr, _ = roc_curve(y_test, probs)
            roc_auc = auc(fpr, tpr)
            
            plt.plot(fpr, tpr, color=colors[idx % len(colors)], 
                    lw=2, label=f'{name} (AUC = {roc_auc:.3f})')
        
        # Plot diagonal line (random classifier)
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', alpha=0.5)
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=14)
        plt.ylabel('True Positive Rate', fontsize=14)
        plt.title('Receiver Operating Characteristic (ROC) Curves', 
                 fontsize=16, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{self.save_dir}/roc_curves.png', dpi=300, bbox_inches='tight')
        plt.show()