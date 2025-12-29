"""
Spherical Principal Component Analysis (SPCA) for Feature Extraction
Based on the paper's approach to preserve information while minimizing dimensions
"""

import numpy as np
from typing import Tuple, Optional
from scipy.linalg import eigh
from sklearn.preprocessing import StandardScaler


class SPCA:
    """
    Spherical Principal Component Analysis
    
    This implementation enhances standard PCA by projecting data onto a unit sphere,
    which helps preserve geometric relationships and reduces information loss during
    dimensionality reduction.
    
    Attributes:
        n_components: Number of principal components to extract
        whiten: Whether to whiten the data
        components_: Principal components after fitting
        explained_variance_: Explained variance for each component
        explained_variance_ratio_: Ratio of explained variance
    """
    
    def __init__(self, n_components: int = 50, whiten: bool = True):
        """
        Initialize SPCA
        
        Args:
            n_components: Number of components to keep
            whiten: Whether to normalize variance
        """
        self.n_components = n_components
        self.whiten = whiten
        self.components_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        self.mean_ = None
        self.std_ = None
        self.scaler = StandardScaler()
        
    def fit(self, X: np.ndarray) -> 'SPCA':
        """
        Fit the SPCA model to data
        
        Args:
            X: Input data matrix of shape (n_samples, n_features)
            
        Returns:
            self
        """
        X = np.array(X, dtype=np.float64)
        n_samples, n_features = X.shape
        
        # Adjust n_components if needed
        self.n_components = min(self.n_components, n_features, n_samples)
        
        # Step 1: Standardize the data (Equation 10 in paper)
        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0)
        self.std_[self.std_ == 0] = 1  # Avoid division by zero
        
        X_standardized = (X - self.mean_) / self.std_
        
        # Step 2: Project onto unit sphere (spherical normalization)
        # This is the key difference from standard PCA
        X_spherical = self._project_to_sphere(X_standardized)
        
        # Step 3: Compute covariance matrix with spherical vectors (Equation 12)
        cov_matrix = self._compute_spherical_covariance(X_spherical)
        
        # Step 4: Compute eigenvalues and eigenvectors (Equation 13-15)
        eigenvalues, eigenvectors = eigh(cov_matrix)
        
        # Sort by eigenvalue (descending)
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # Step 5: Select top n_components (Equation 16)
        self.components_ = eigenvectors[:, :self.n_components].T
        self.explained_variance_ = eigenvalues[:self.n_components]
        
        # Calculate explained variance ratio
        total_variance = np.sum(np.abs(eigenvalues))
        if total_variance > 0:
            self.explained_variance_ratio_ = np.abs(self.explained_variance_) / total_variance
        else:
            self.explained_variance_ratio_ = np.zeros(self.n_components)
        
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform data using fitted SPCA
        
        Args:
            X: Input data matrix
            
        Returns:
            Transformed data with reduced dimensions
        """
        if self.components_ is None:
            raise ValueError("SPCA must be fitted before transform")
        
        X = np.array(X, dtype=np.float64)
        
        # Standardize using fitted parameters
        X_standardized = (X - self.mean_) / self.std_
        
        # Project to sphere
        X_spherical = self._project_to_sphere(X_standardized)
        
        # Transform using principal components
        X_transformed = X_spherical @ self.components_.T
        
        if self.whiten:
            # Whiten by scaling with explained variance
            scale = np.sqrt(np.abs(self.explained_variance_) + 1e-10)
            X_transformed = X_transformed / scale
        
        return X_transformed
    
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Fit and transform in one step
        
        Args:
            X: Input data matrix
            
        Returns:
            Transformed data
        """
        self.fit(X)
        return self.transform(X)
    
    def _project_to_sphere(self, X: np.ndarray) -> np.ndarray:
        """
        Project data points onto unit sphere
        
        This preserves geometric relationships and reduces information loss
        (Based on Equation 11 in paper)
        
        Args:
            X: Input data matrix
            
        Returns:
            Spherically projected data
        """
        # Compute L2 norm for each sample
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1  # Avoid division by zero
        
        # Project onto unit sphere
        X_spherical = X / norms
        
        return X_spherical
    
    def _compute_spherical_covariance(self, X: np.ndarray) -> np.ndarray:
        """
        Compute covariance matrix with spherical vectors
        (Equation 12 in paper)
        
        Args:
            X: Spherically projected data
            
        Returns:
            Covariance matrix
        """
        n_samples = X.shape[0]
        
        # Center the spherical data
        X_centered = X - np.mean(X, axis=0)
        
        # Compute covariance
        cov = (X_centered.T @ X_centered) / (n_samples - 1)
        
        return cov
    
    def get_feature_importance(self) -> np.ndarray:
        """
        Get feature importance scores based on component loadings
        
        Returns:
            Array of feature importance scores
        """
        if self.components_ is None:
            raise ValueError("SPCA must be fitted first")
        
        # Weight components by explained variance ratio
        weighted_components = np.abs(self.components_.T) * self.explained_variance_ratio_
        
        # Sum across components to get feature importance
        importance = np.sum(weighted_components, axis=1)
        
        # Normalize
        importance = importance / np.sum(importance)
        
        return importance
    
    def inverse_transform(self, X_transformed: np.ndarray) -> np.ndarray:
        """
        Transform data back to original space (approximate)
        
        Args:
            X_transformed: Transformed data
            
        Returns:
            Reconstructed data in original space
        """
        if self.components_ is None:
            raise ValueError("SPCA must be fitted before inverse_transform")
        
        # Reverse whitening if applied
        if self.whiten:
            scale = np.sqrt(np.abs(self.explained_variance_) + 1e-10)
            X_transformed = X_transformed * scale
        
        # Project back to original feature space
        X_reconstructed = X_transformed @ self.components_
        
        # Reverse standardization
        X_original = X_reconstructed * self.std_ + self.mean_
        
        return X_original


class IncrementalSPCA(SPCA):
    """
    Incremental version of SPCA for large datasets
    Processes data in batches to reduce memory usage
    """
    
    def __init__(self, n_components: int = 50, batch_size: int = 1000, 
                 whiten: bool = True):
        super().__init__(n_components, whiten)
        self.batch_size = batch_size
        self._running_mean = None
        self._running_var = None
        self._n_samples_seen = 0
        
    def partial_fit(self, X: np.ndarray) -> 'IncrementalSPCA':
        """
        Incrementally fit the model with a batch of data
        
        Args:
            X: Batch of input data
            
        Returns:
            self
        """
        X = np.array(X, dtype=np.float64)
        n_samples, n_features = X.shape
        
        # Update running statistics
        if self._running_mean is None:
            self._running_mean = np.zeros(n_features)
            self._running_var = np.zeros(n_features)
        
        # Online mean and variance update
        batch_mean = np.mean(X, axis=0)
        batch_var = np.var(X, axis=0)
        
        # Welford's online algorithm
        delta = batch_mean - self._running_mean
        total_samples = self._n_samples_seen + n_samples
        
        self._running_mean += delta * n_samples / total_samples
        
        m_a = self._running_var * self._n_samples_seen
        m_b = batch_var * n_samples
        m2 = m_a + m_b + delta**2 * self._n_samples_seen * n_samples / total_samples
        
        self._running_var = m2 / total_samples
        self._n_samples_seen = total_samples
        
        return self
    
    def finalize_fit(self, X: np.ndarray) -> 'IncrementalSPCA':
        """
        Finalize the model with the full dataset or a representative sample
        
        Args:
            X: Data for final fitting
            
        Returns:
            self
        """
        # Use accumulated statistics
        self.mean_ = self._running_mean
        self.std_ = np.sqrt(self._running_var)
        self.std_[self.std_ == 0] = 1
        
        # Fit using standard SPCA with computed statistics
        X = np.array(X, dtype=np.float64)
        n_samples, n_features = X.shape
        
        self.n_components = min(self.n_components, n_features, n_samples)
        
        X_standardized = (X - self.mean_) / self.std_
        X_spherical = self._project_to_sphere(X_standardized)
        cov_matrix = self._compute_spherical_covariance(X_spherical)
        
        eigenvalues, eigenvectors = eigh(cov_matrix)
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        self.components_ = eigenvectors[:, :self.n_components].T
        self.explained_variance_ = eigenvalues[:self.n_components]
        
        total_variance = np.sum(np.abs(eigenvalues))
        if total_variance > 0:
            self.explained_variance_ratio_ = np.abs(self.explained_variance_) / total_variance
        else:
            self.explained_variance_ratio_ = np.zeros(self.n_components)
        
        return self


def spca_variance_analysis(spca_model: SPCA) -> dict:
    """
    Analyze variance explained by SPCA components
    (For generating figures similar to Fig 5, 8, 10 in paper)
    
    Args:
        spca_model: Fitted SPCA model
        
    Returns:
        Dictionary with variance analysis results
    """
    if spca_model.explained_variance_ratio_ is None:
        raise ValueError("SPCA model must be fitted first")
    
    cumulative_variance = np.cumsum(spca_model.explained_variance_ratio_)
    
    return {
        'individual_variance': spca_model.explained_variance_ratio_,
        'cumulative_variance': cumulative_variance,
        'n_components': len(spca_model.explained_variance_ratio_),
        'total_variance_explained': cumulative_variance[-1] if len(cumulative_variance) > 0 else 0
    }
