import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
import warnings
warnings.filterwarnings('ignore')

class KNNModel:
    """Model K-Nearest Neighbors"""
    
    def __init__(self, n_neighbors=5, weights='uniform', metric='minkowski'):
        """
        Initialize KNN Model
        
        Parameters:
        -----------
        n_neighbors : int
            Jumlah neighbors
        weights : str
            Weight function ('uniform' atau 'distance')
        metric : str
            Distance metric
        """
        self.model = KNeighborsClassifier(
            n_neighbors=n_neighbors,
            weights=weights,
            metric=metric
        )
        self.model_name = "K-Nearest Neighbors"
        
    def train(self, X_train, y_train):
        """Training model KNN"""
        print(f"\nTRAINING {self.model_name}")
        print(f"   Parameters: n_neighbors={self.model.n_neighbors}")
        
        self.model.fit(X_train, y_train)
        print(f"   Training completed")
        
        return self.model
    
    def predict(self, X):
        """Prediksi dengan model KNN"""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Prediksi probabilitas"""
        return self.model.predict_proba(X)
    
    def get_params(self):
        """Dapatkan parameter model"""
        return self.model.get_params()


class RandomForestModel:
    """Model Random Forest"""
    
    def __init__(self, n_estimators=100, max_depth=None, random_state=42):
        """
        Initialize Random Forest Model
        
        Parameters:
        -----------
        n_estimators : int
            Jumlah trees dalam forest
        max_depth : int or None
            Maximum depth of trees
        random_state : int
            Random seed
        """
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1  # Gunakan semua CPU cores
        )
        self.model_name = "Random Forest"
        
    def train(self, X_train, y_train):
        """Training model Random Forest"""
        print(f"\nTRAINING {self.model_name}")
        print(f"   Parameters: n_estimators={self.model.n_estimators}")
        
        self.model.fit(X_train, y_train)
        print(f"   Training completed")
        
        return self.model
    
    def predict(self, X):
        """Prediksi dengan model Random Forest"""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Prediksi probabilitas"""
        return self.model.predict_proba(X)
    
    def get_feature_importance(self):
        """Dapatkan feature importance"""
        if hasattr(self.model, 'feature_importances_'):
            return self.model.feature_importances_
        else:
            raise AttributeError("Model belum di-training atau tidak memiliki feature_importances_")
    
    def get_params(self):
        """Dapatkan parameter model"""
        return self.model.get_params()


class MLPModel:
    """Model Multi-Layer Perceptron (Neural Network)"""
    
    def __init__(self, hidden_layer_sizes=(64, 32), max_iter=100, 
                 activation='relu', solver='adam', random_state=42):
        """
        Initialize MLP Model
        
        Parameters:
        -----------
        hidden_layer_sizes : tuple
            Jumlah neuron di setiap hidden layer
        max_iter : int
            Maximum number of iterations
        activation : str
            Activation function ('identity', 'logistic', 'tanh', 'relu')
        solver : str
            Solver for weight optimization
        random_state : int
            Random seed
        """
        self.model = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            max_iter=max_iter,
            activation=activation,
            solver=solver,
            random_state=random_state,
            verbose=False
        )
        self.model_name = "Multi-Layer Perceptron (MLP)"
        
    def train(self, X_train, y_train):
        """Training model MLP"""
        print(f"\nTRAINING {self.model_name}")
        print(f"   Architecture: {self.model.hidden_layer_sizes}")
        print(f"   Max iterations: {self.model.max_iter}")
        
        self.model.fit(X_train, y_train)
        print(f"   Training completed")
        print(f"   Final loss: {self.model.loss_:.4f}")
        print(f"   Iterations: {self.model.n_iter_}")
        
        return self.model
    
    def predict(self, X):
        """Prediksi dengan model MLP"""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Prediksi probabilitas"""
        return self.model.predict_proba(X)
    
    def get_loss_curve(self):
        """Dapatkan loss curve selama training"""
        if hasattr(self.model, 'loss_curve_'):
            return self.model.loss_curve_
        else:
            return None
    
    def calculate_parameters(self, input_size=34):
        """
        Hitung total parameter dalam MLP
        
        Parameters:
        -----------
        input_size : int
            Jumlah fitur input
            
        Returns:
        --------
        int: Total parameter
        """
        print(f"\nMLP PARAMETER CALCULATION")
        print("=" * 40)
        
        layer_sizes = (input_size,) + self.model.hidden_layer_sizes + (1,)
        
        total_params = 0
        print(f"Architecture: {input_size}", end="")
        
        for i in range(len(layer_sizes) - 1):
            n_input = layer_sizes[i]
            n_output = layer_sizes[i + 1]
            
            # Weight parameters
            weights = n_input * n_output
            # Bias parameters
            biases = n_output
            
            layer_params = weights + biases
            total_params += layer_params
            
            print(f" → {n_output}", end="")
            
            if i < len(layer_sizes) - 2:
                print(f" →", end="")
        
        print(f"\n\nLayer-wise parameter calculation:")
        for i in range(len(layer_sizes) - 1):
            n_input = layer_sizes[i]
            n_output = layer_sizes[i + 1]
            layer_params = (n_input * n_output) + n_output
            print(f"   Layer {i+1}: ({n_input}×{n_output}) + {n_output} = {layer_params}")
        
        print(f"\n   TOTAL PARAMETERS: {total_params}")
        
        return total_params
    
    def get_params(self):
        """Dapatkan parameter model"""
        return self.model.get_params()