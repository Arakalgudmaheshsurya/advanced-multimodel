"""
Configuration settings for the Phishing Detection Framework
Based on: "Multimodal framework for phishing attack detection and mitigation 
through behavior analysis using EM-BERT and SPCA-BASED EAI-SC-LSTM"
"""

import os
from dataclasses import dataclass
from typing import Optional

@dataclass
class ModelConfig:
    """Configuration for EAI-SC-LSTM model"""
    hidden_size: int = 128
    num_layers: int = 3
    batch_size: int = 128
    dropout: float = 0.2
    learning_rate: float = 0.001
    epochs: int = 100
    optimizer: str = "adam"
    
@dataclass
class BERTConfig:
    """Configuration for EM-BERT word embedding"""
    model_name: str = "bert-base-uncased"
    max_length: int = 256
    embedding_dim: int = 768
    
@dataclass
class SPCAConfig:
    """Configuration for Spherical PCA feature extraction"""
    n_components: int = 50
    whiten: bool = True
    
@dataclass
class CSOAConfig:
    """Configuration for Cauchy-based Seagull Optimization Algorithm"""
    population_size: int = 30
    max_iterations: int = 50
    qf: float = 2.0  # Frequency control parameter
    
@dataclass
class DataConfig:
    """Configuration for data processing"""
    train_split: float = 0.8
    test_split: float = 0.2
    random_seed: int = 42
    
@dataclass
class PathConfig:
    """Configuration for file paths"""
    base_dir: str = os.path.dirname(os.path.abspath(__file__))
    data_dir: str = os.path.join(base_dir, "data")
    model_dir: str = os.path.join(base_dir, "models")
    output_dir: str = os.path.join(base_dir, "outputs")
    
    def __post_init__(self):
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)

# Global configuration instance
class Config:
    model = ModelConfig()
    bert = BERTConfig()
    spca = SPCAConfig()
    csoa = CSOAConfig()
    data = DataConfig()
    paths = PathConfig()
    
    # Feature categories
    BEHAVIOR_FEATURES = [
        'domain_name', 'bag_of_words', 'top_level_domain', 
        'has_ip_address', 'port_number'
    ]
    
    CONTENT_FEATURES = [
        'anchor', 'u_request', 'popup', 'links_in_tags', 
        'cookies', 'iframe', 'submit', 'img_hyperlink', 
        'susp_links', 'dest_port'
    ]
    
    JAVASCRIPT_FEATURES = [
        'js_length', 'js_lines', 'js_strings', 'js_unicode',
        'js_words', 'js_comments', 'avg_string_length',
        'avg_arg_length', 'hex_octal_count', 'method_count'
    ]
    
    URL_FEATURES = [
        'length_url', 'length_hostname', 'ip', 'domain_age',
        'web_traffic', 'dns_record', 'google_index', 
        'page_rank', 'nb_www', 'port'
    ]

config = Config()
