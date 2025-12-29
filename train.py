"""
Main Training Script for Multimodal Phishing Detection Framework
Implements the complete pipeline from the paper:
1. Data loading and preprocessing
2. Feature extraction (SPCA)
3. Word embedding (EM-BERT)
4. Feature selection (CSOA)
5. Classification (EAI-SC-LSTM)
"""

import numpy as np
import torch
import time
import os
from typing import Dict, Tuple, Optional
import json

# Import project modules
from config import config
from data_loader import (
    SMSDataLoader, EmailDataLoader, URLDataLoader, 
    MultiSourceDataLoader, prepare_data_for_training
)
from utils import (
    URLFeatureExtractor, TextFeatureExtractor,
    normalize_features
)
from spca import SPCA, spca_variance_analysis
from csoa import CSOA, CSOAConfig, FeatureSelector
from eai_sc_lstm import EAISCLSTM, PhishingClassifier


class PhishingDetectionPipeline:
    """
    Complete phishing detection pipeline
    Implements the framework from the paper
    """
    
    def __init__(self, use_bert: bool = True, device: str = None):
        """
        Initialize the pipeline
        
        Args:
            use_bert: Whether to use BERT for word embedding
            device: Device to use (cuda/cpu)
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_bert = use_bert
        
        # Initialize components
        self.spca = None
        self.feature_selector = None
        self.classifier = None
        self.embedder = None
        
        # Store training results
        self.results = {}
        
    def _initialize_embedder(self):
        """Initialize word embedder if needed"""
        if self.use_bert and self.embedder is None:
            try:
                from embert import EMBERTWordEmbedder
                self.embedder = EMBERTWordEmbedder(device=self.device)
            except Exception as e:
                print(f"Warning: Could not initialize BERT embedder: {e}")
                self.use_bert = False
    
    def train(self, X: np.ndarray, y: np.ndarray,
              X_val: np.ndarray = None, y_val: np.ndarray = None,
              use_feature_selection: bool = True,
              n_spca_components: int = 50,
              csoa_iterations: int = 30,
              epochs: int = 100,
              batch_size: int = 128,
              verbose: bool = True) -> Dict:
        """
        Train the complete pipeline
        
        Args:
            X: Training features
            y: Training labels
            X_val: Validation features
            y_val: Validation labels
            use_feature_selection: Whether to use CSOA feature selection
            n_spca_components: Number of SPCA components
            csoa_iterations: Number of CSOA iterations
            epochs: Number of training epochs
            batch_size: Training batch size
            verbose: Whether to print progress
            
        Returns:
            Dictionary with training results
        """
        start_time = time.time()
        results = {'stages': {}}
        
        # Stage 1: Feature Extraction with SPCA
        if verbose:
            print("\n" + "="*60)
            print("Stage 1: Feature Extraction (SPCA)")
            print("="*60)
        
        stage_start = time.time()
        
        n_components = min(n_spca_components, X.shape[1], X.shape[0] - 1)
        self.spca = SPCA(n_components=n_components)
        X_spca = self.spca.fit_transform(X)
        
        if X_val is not None:
            X_val_spca = self.spca.transform(X_val)
        else:
            X_val_spca = None
        
        variance_analysis = spca_variance_analysis(self.spca)
        
        results['stages']['spca'] = {
            'time_ms': (time.time() - stage_start) * 1000,
            'input_features': X.shape[1],
            'output_features': X_spca.shape[1],
            'total_variance_explained': variance_analysis['total_variance_explained']
        }
        
        if verbose:
            print(f"  Input features: {X.shape[1]}")
            print(f"  Output features: {X_spca.shape[1]}")
            print(f"  Variance explained: {variance_analysis['total_variance_explained']:.4f}")
            print(f"  Time: {results['stages']['spca']['time_ms']:.0f}ms")
        
        # Stage 2: Feature Selection with CSOA
        if use_feature_selection:
            if verbose:
                print("\n" + "="*60)
                print("Stage 2: Feature Selection (CSOA)")
                print("="*60)
            
            stage_start = time.time()
            
            csoa_config = CSOAConfig(max_iterations=csoa_iterations)
            self.feature_selector = FeatureSelector()
            X_selected = self.feature_selector.fit_transform(
                X_spca, y, config=csoa_config, verbose=verbose
            )
            
            if X_val_spca is not None:
                X_val_selected = self.feature_selector.transform(X_val_spca)
            else:
                X_val_selected = None
            
            results['stages']['csoa'] = {
                'time_ms': (time.time() - stage_start) * 1000,
                'input_features': X_spca.shape[1],
                'selected_features': len(self.feature_selector.selected_features),
                'fitness': self.feature_selector.csoa.best_seagull.fitness
            }
            
            X_final = X_selected
            X_val_final = X_val_selected
        else:
            X_final = X_spca
            X_val_final = X_val_spca
            results['stages']['csoa'] = {'skipped': True}
        
        # Stage 3: Classification with EAI-SC-LSTM
        if verbose:
            print("\n" + "="*60)
            print("Stage 3: Classification (EAI-SC-LSTM)")
            print("="*60)
        
        stage_start = time.time()
        
        self.classifier = PhishingClassifier(
            input_size=X_final.shape[1],
            hidden_size=config.model.hidden_size,
            num_layers=config.model.num_layers,
            dropout=config.model.dropout,
            learning_rate=config.model.learning_rate,
            device=self.device
        )
        
        history = self.classifier.fit(
            X_final, y,
            X_val=X_val_final, y_val=y_val,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose
        )
        
        results['stages']['classification'] = {
            'time_ms': (time.time() - stage_start) * 1000,
            'epochs': epochs,
            'final_train_acc': history['accuracy'][-1] if history['accuracy'] else 0,
            'final_val_acc': history['val_accuracy'][-1] if history.get('val_accuracy') else 0
        }
        
        # Calculate total time
        results['total_time_ms'] = (time.time() - start_time) * 1000
        
        if verbose:
            print("\n" + "="*60)
            print("Training Complete")
            print("="*60)
            print(f"Total training time: {results['total_time_ms']:.0f}ms")
        
        self.results = results
        return results
    
    def evaluate(self, X: np.ndarray, y: np.ndarray, 
                 dataset_name: str = "Test") -> Dict:
        """
        Evaluate the model
        
        Args:
            X: Test features
            y: Test labels
            dataset_name: Name for display
            
        Returns:
            Dictionary with evaluation metrics
        """
        if self.classifier is None:
            raise ValueError("Model must be trained before evaluation")
        
        # Transform features
        X_transformed = self.spca.transform(X)
        
        if self.feature_selector is not None:
            X_transformed = self.feature_selector.transform(X_transformed)
        
        # Get metrics
        metrics = self.classifier.get_metrics(X_transformed, y)
        
        print(f"\n{dataset_name} Dataset Metrics:")
        print("-" * 40)
        print(f"  Accuracy:    {metrics['accuracy']*100:.3f}%")
        print(f"  Precision:   {metrics['precision']*100:.3f}%")
        print(f"  Recall:      {metrics['recall']*100:.3f}%")
        print(f"  F-Measure:   {metrics['f_measure']*100:.3f}%")
        print(f"  Specificity: {metrics['specificity']*100:.3f}%")
        print(f"  Sensitivity: {metrics['sensitivity']*100:.3f}%")
        print(f"  MCC:         {metrics['mcc']*100:.3f}%")
        print(f"  AUC:         {metrics['auc']:.4f}")
        print(f"  TPR:         {metrics['tpr']*100:.3f}%")
        print(f"  TNR:         {metrics['tnr']*100:.3f}%")
        print(f"  FPR:         {metrics['fpr']*100:.3f}%")
        print(f"  FNR:         {metrics['fnr']*100:.3f}%")
        
        return metrics
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions
        
        Args:
            X: Features to predict
            
        Returns:
            Predicted labels
        """
        if self.classifier is None:
            raise ValueError("Model must be trained before prediction")
        
        X_transformed = self.spca.transform(X)
        
        if self.feature_selector is not None:
            X_transformed = self.feature_selector.transform(X_transformed)
        
        return self.classifier.predict(X_transformed)
    
    def save(self, path: str):
        """Save the complete pipeline"""
        os.makedirs(path, exist_ok=True)
        
        # Save classifier
        self.classifier.save(os.path.join(path, 'classifier.pt'))
        
        # Save SPCA
        np.savez(os.path.join(path, 'spca.npz'),
                components=self.spca.components_,
                explained_variance=self.spca.explained_variance_,
                mean=self.spca.mean_,
                std=self.spca.std_)
        
        # Save feature selector indices
        if self.feature_selector is not None:
            np.save(os.path.join(path, 'selected_features.npy'),
                   self.feature_selector.selected_features)
        
        # Save results
        with open(os.path.join(path, 'results.json'), 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
    
    def load(self, path: str):
        """Load the complete pipeline"""
        # Load classifier
        self.classifier.load(os.path.join(path, 'classifier.pt'))
        
        # Load SPCA
        spca_data = np.load(os.path.join(path, 'spca.npz'))
        self.spca = SPCA(n_components=spca_data['components'].shape[0])
        self.spca.components_ = spca_data['components']
        self.spca.explained_variance_ = spca_data['explained_variance']
        self.spca.mean_ = spca_data['mean']
        self.spca.std_ = spca_data['std']
        
        # Load feature selector
        features_path = os.path.join(path, 'selected_features.npy')
        if os.path.exists(features_path):
            selected = np.load(features_path)
            self.feature_selector = FeatureSelector()
            self.feature_selector.selected_features = selected


def train_on_dataset(dataset_type: str, data_path: str = None,
                     verbose: bool = True) -> Tuple[PhishingDetectionPipeline, Dict]:
    """
    Train on a specific dataset type
    
    Args:
        dataset_type: 'sms', 'email', or 'url'
        data_path: Path to dataset file
        verbose: Whether to print progress
        
    Returns:
        Tuple of (pipeline, metrics)
    """
    print(f"\n{'='*60}")
    print(f"Training on {dataset_type.upper()} Dataset")
    print(f"{'='*60}")
    
    # Load data
    if dataset_type == 'sms':
        loader = SMSDataLoader(data_path)
        loader.load()
        X = loader.extract_features()
        y = loader.labels
    elif dataset_type == 'email':
        loader = EmailDataLoader(data_path)
        loader.load()
        X = loader.extract_features()
        y = loader.labels
    elif dataset_type == 'url':
        loader = URLDataLoader(data_path)
        X, y = loader.load_with_features()
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")
    
    # Prepare data
    X_train, X_test, y_train, y_test, scaler = prepare_data_for_training(
        X, y, test_size=0.2, random_state=42
    )
    
    if verbose:
        print(f"\nDataset Statistics:")
        print(f"  Total samples: {len(X)}")
        print(f"  Training samples: {len(X_train)}")
        print(f"  Test samples: {len(X_test)}")
        print(f"  Features: {X.shape[1]}")
        print(f"  Phishing samples: {np.sum(y == 1)} ({np.mean(y)*100:.1f}%)")
    
    # Create and train pipeline
    pipeline = PhishingDetectionPipeline(use_bert=False)
    
    training_results = pipeline.train(
        X_train, y_train,
        X_val=X_test, y_val=y_test,
        use_feature_selection=True,
        n_spca_components=50,
        csoa_iterations=30,
        epochs=100,
        batch_size=128,
        verbose=verbose
    )
    
    # Evaluate
    metrics = pipeline.evaluate(X_test, y_test, dataset_name=dataset_type.upper())
    
    return pipeline, metrics


def run_full_experiment(verbose: bool = True) -> Dict:
    """
    Run the complete experiment on all datasets
    (Replicates the experimental setup from the paper)
    
    Returns:
        Dictionary with results for all datasets
    """
    results = {}
    
    print("\n" + "="*70)
    print("MULTIMODAL PHISHING DETECTION FRAMEWORK - FULL EXPERIMENT")
    print("Based on: EM-BERT and SPCA-BASED EAI-SC-LSTM")
    print("="*70)
    
    # Train on each dataset
    for dataset_type in ['sms', 'email', 'url']:
        try:
            pipeline, metrics = train_on_dataset(dataset_type, verbose=verbose)
            results[dataset_type] = {
                'metrics': metrics,
                'training_time_ms': pipeline.results['total_time_ms']
            }
        except Exception as e:
            print(f"Error training on {dataset_type}: {e}")
            results[dataset_type] = {'error': str(e)}
    
    # Print summary
    print("\n" + "="*70)
    print("EXPERIMENT SUMMARY")
    print("="*70)
    
    print("\nAccuracy Comparison (Table 10 from paper):")
    print("-" * 50)
    print(f"{'Dataset':<15} {'Accuracy':<15} {'Precision':<15} {'F-Measure':<15}")
    print("-" * 50)
    
    for dataset, data in results.items():
        if 'metrics' in data:
            m = data['metrics']
            print(f"{dataset.upper():<15} {m['accuracy']*100:.3f}%{'':<7} "
                  f"{m['precision']*100:.3f}%{'':<7} {m['f_measure']*100:.3f}%")
    
    print("\nTraining Time Comparison (Table 5, 6, 8 from paper):")
    print("-" * 40)
    for dataset, data in results.items():
        if 'training_time_ms' in data:
            print(f"{dataset.upper():<15} {data['training_time_ms']:.0f} ms")
    
    return results


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Multimodal Phishing Detection Framework'
    )
    parser.add_argument('--dataset', type=str, default='all',
                       choices=['sms', 'email', 'url', 'all'],
                       help='Dataset to train on')
    parser.add_argument('--data-path', type=str, default=None,
                       help='Path to dataset file')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=128,
                       help='Batch size for training')
    parser.add_argument('--save-path', type=str, default=None,
                       help='Path to save trained model')
    parser.add_argument('--quiet', action='store_true',
                       help='Reduce output verbosity')
    
    args = parser.parse_args()
    
    if args.dataset == 'all':
        results = run_full_experiment(verbose=not args.quiet)
    else:
        pipeline, metrics = train_on_dataset(
            args.dataset, 
            args.data_path,
            verbose=not args.quiet
        )
        
        if args.save_path:
            pipeline.save(args.save_path)
            print(f"\nModel saved to {args.save_path}")


if __name__ == '__main__':
    main()
