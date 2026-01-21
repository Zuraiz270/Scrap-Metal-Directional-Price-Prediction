"""
SHAP-based Model Explainability for Financial Predictions
=========================================================

Model interpretability using SHAP (SHapley Additive exPlanations):
- Feature importance rankings
- Individual prediction explanations
- Global model understanding
- Visualization tools

Author: Zuraiz
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Union, Any
import logging
import os

logger = logging.getLogger(__name__)

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logger.warning("SHAP not installed. Install with: pip install shap")

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


class ModelExplainer:
    """
    SHAP-based model explainer for tree-based and deep learning models.
    
    Provides:
    - Global feature importance
    - Local prediction explanations
    - Interactive visualizations
    - Feature interaction analysis
    """
    
    def __init__(
        self,
        model: Any,
        model_type: str = "tree",
        feature_names: Optional[List[str]] = None
    ):
        """
        Initialize the explainer.
        
        Args:
            model: Trained model (sklearn, XGBoost, LightGBM, CatBoost, or PyTorch)
            model_type: Type of model ("tree", "linear", "deep", "kernel")
            feature_names: List of feature names
        """
        if not SHAP_AVAILABLE:
            raise ImportError("SHAP is required. Install with: pip install shap")
        
        self.model = model
        self.model_type = model_type
        self.feature_names = feature_names
        self.explainer = None
        self.shap_values = None
        self.expected_value = None
        
        logger.info(f"Initialized ModelExplainer for {model_type} model")
    
    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        n_samples: int = 100
    ):
        """
        Fit the SHAP explainer.
        
        Args:
            X: Background data for the explainer
            n_samples: Number of samples for background (for kernel explainer)
        """
        # Convert to DataFrame if needed
        if isinstance(X, pd.DataFrame):
            self.feature_names = self.feature_names or X.columns.tolist()
            X_arr = X.values
        else:
            X_arr = X
            if self.feature_names is None:
                self.feature_names = [f"feature_{i}" for i in range(X_arr.shape[1])]
        
        # Create appropriate explainer
        if self.model_type == "tree":
            self.explainer = shap.TreeExplainer(self.model)
        elif self.model_type == "linear":
            self.explainer = shap.LinearExplainer(self.model, X_arr)
        elif self.model_type == "deep":
            background = shap.sample(X_arr, min(n_samples, len(X_arr)))
            self.explainer = shap.DeepExplainer(self.model, background)
        elif self.model_type == "kernel":
            background = shap.kmeans(X_arr, min(n_samples, len(X_arr)))
            self.explainer = shap.KernelExplainer(self.model.predict_proba, background)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        self.expected_value = getattr(self.explainer, 'expected_value', None)
        
        logger.info("SHAP explainer fitted successfully")
    
    def explain(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        class_idx: int = 1
    ) -> np.ndarray:
        """
        Compute SHAP values for the given data.
        
        Args:
            X: Data to explain
            class_idx: Class index for classification models
            
        Returns:
            SHAP values array
        """
        if self.explainer is None:
            raise ValueError("Explainer not fitted. Call fit() first.")
        
        if isinstance(X, pd.DataFrame):
            X_arr = X.values
        else:
            X_arr = X
        
        self.shap_values = self.explainer.shap_values(X_arr)
        
        # Handle multi-class output
        if isinstance(self.shap_values, list):
            self.shap_values = self.shap_values[class_idx]
        
        return self.shap_values
    
    def get_feature_importance(
        self,
        X: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        method: str = "mean_abs"
    ) -> pd.DataFrame:
        """
        Get global feature importance.
        
        Args:
            X: Data to compute importance on (if SHAP values not computed)
            method: Aggregation method ("mean_abs", "sum_abs", "mean")
            
        Returns:
            DataFrame with feature importance
        """
        if self.shap_values is None:
            if X is None:
                raise ValueError("Either compute explain() first or provide X")
            self.explain(X)
        
        if method == "mean_abs":
            importance = np.abs(self.shap_values).mean(axis=0)
        elif method == "sum_abs":
            importance = np.abs(self.shap_values).sum(axis=0)
        elif method == "mean":
            importance = self.shap_values.mean(axis=0)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Create DataFrame
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False).reset_index(drop=True)
        
        # Add rank
        importance_df['rank'] = range(1, len(importance_df) + 1)
        
        return importance_df
    
    def get_top_features(
        self,
        X: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        n: int = 20
    ) -> List[str]:
        """Get top N most important features"""
        importance_df = self.get_feature_importance(X)
        return importance_df['feature'].head(n).tolist()
    
    def explain_instance(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        idx: int = 0
    ) -> Dict:
        """
        Explain a single prediction.
        
        Args:
            X: Data containing the instance
            idx: Index of the instance to explain
            
        Returns:
            Dictionary with feature contributions
        """
        if self.shap_values is None:
            self.explain(X)
        
        instance_shap = self.shap_values[idx]
        
        if isinstance(X, pd.DataFrame):
            feature_values = X.iloc[idx].values
        else:
            feature_values = X[idx]
        
        explanation = []
        for i, (name, value, shap_val) in enumerate(zip(
            self.feature_names, feature_values, instance_shap
        )):
            explanation.append({
                'feature': name,
                'value': value,
                'shap_value': shap_val,
                'contribution': 'positive' if shap_val > 0 else 'negative'
            })
        
        # Sort by absolute SHAP value
        explanation.sort(key=lambda x: abs(x['shap_value']), reverse=True)
        
        return {
            'instance_idx': idx,
            'expected_value': self.expected_value,
            'features': explanation
        }
    
    def plot_summary(
        self,
        X: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        max_display: int = 20,
        save_path: Optional[str] = None
    ):
        """
        Plot SHAP summary plot.
        
        Args:
            X: Data for summary plot
            max_display: Maximum features to display
            save_path: Path to save the figure
        """
        if not MATPLOTLIB_AVAILABLE:
            logger.warning("Matplotlib not available for plotting")
            return
        
        if self.shap_values is None:
            if X is None:
                raise ValueError("Either compute explain() first or provide X")
            self.explain(X)
        
        if isinstance(X, pd.DataFrame):
            X_arr = X.values
        else:
            X_arr = X
        
        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            self.shap_values,
            X_arr,
            feature_names=self.feature_names,
            max_display=max_display,
            show=False
        )
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Summary plot saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_importance(
        self,
        X: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        max_display: int = 20,
        save_path: Optional[str] = None
    ):
        """
        Plot feature importance bar chart.
        
        Args:
            X: Data
            max_display: Maximum features to display
            save_path: Path to save the figure
        """
        if not MATPLOTLIB_AVAILABLE:
            logger.warning("Matplotlib not available for plotting")
            return
        
        importance_df = self.get_feature_importance(X)
        top_features = importance_df.head(max_display)
        
        plt.figure(figsize=(10, 8))
        plt.barh(
            range(len(top_features)),
            top_features['importance'].values,
            align='center'
        )
        plt.yticks(range(len(top_features)), top_features['feature'].values)
        plt.xlabel('Mean |SHAP Value|')
        plt.title('Feature Importance (SHAP)')
        plt.gca().invert_yaxis()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Importance plot saved to {save_path}")
        else:
            plt.show()
        
        plt.close()


def explain_model(
    model: Any,
    X_train: Union[np.ndarray, pd.DataFrame],
    X_test: Optional[Union[np.ndarray, pd.DataFrame]] = None,
    model_type: str = "tree",
    n_top_features: int = 20,
    save_dir: Optional[str] = None
) -> Dict:
    """
    Convenience function to explain a model.
    
    Args:
        model: Trained model
        X_train: Training data
        X_test: Test data to explain (defaults to X_train sample)
        model_type: Type of model
        n_top_features: Number of top features to return
        save_dir: Directory to save plots
        
    Returns:
        Dictionary with explanation results
    """
    explainer = ModelExplainer(model, model_type)
    
    # Use subset for fitting
    if len(X_train) > 1000:
        fit_data = X_train.sample(1000) if isinstance(X_train, pd.DataFrame) else X_train[:1000]
    else:
        fit_data = X_train
    
    explainer.fit(fit_data)
    
    # Explain
    explain_data = X_test if X_test is not None else fit_data
    explainer.explain(explain_data)
    
    # Get importance
    importance_df = explainer.get_feature_importance()
    top_features = explainer.get_top_features(n=n_top_features)
    
    # Save plots if directory provided
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        explainer.plot_summary(explain_data, save_path=os.path.join(save_dir, 'shap_summary.png'))
        explainer.plot_importance(explain_data, save_path=os.path.join(save_dir, 'shap_importance.png'))
    
    return {
        'explainer': explainer,
        'importance': importance_df,
        'top_features': top_features
    }


if __name__ == "__main__":
    # Test with a simple model
    from sklearn.ensemble import RandomForestClassifier
    
    np.random.seed(42)
    X = np.random.randn(200, 10)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    
    # Explain
    feature_names = [f"feature_{i}" for i in range(10)]
    X_df = pd.DataFrame(X, columns=feature_names)
    
    results = explain_model(
        model, X_df, model_type="tree", n_top_features=10
    )
    
    print("Top features:")
    print(results['importance'].head(10))
