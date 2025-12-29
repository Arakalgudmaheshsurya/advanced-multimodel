"""
Entropy MacQueen-based BERT (EM-BERT) for Word Embedding
Based on the paper's approach for enhanced word embedding using entropy-based weight initialization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Optional, Dict
import math

# Try to import transformers
try:
    from transformers import BertModel, BertTokenizer, BertConfig
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


class EntropyMacQueenInitializer:
    """
    Entropy MacQueen-based weight initialization for BERT
    Improves upon standard normal distribution initialization by considering
    data distribution and entropy (Equation 20 in paper)
    """
    
    @staticmethod
    def compute_entropy_weights(embedding_matrix: torch.Tensor) -> torch.Tensor:
        """
        Compute entropy-based weight initialization
        
        Args:
            embedding_matrix: Initial embedding matrix
            
        Returns:
            Entropy-weighted matrix
        """
        # Compute similarity matrix
        normalized = F.normalize(embedding_matrix, p=2, dim=1)
        similarity = torch.mm(normalized, normalized.t())
        
        # Convert similarity to probability distribution
        prob = F.softmax(similarity, dim=1)
        
        # Compute entropy (Equation 20)
        # I' = -1/len(eM) * sum(f(EK_i, EK_j) * log(f(EK_i, EK_j)))
        log_prob = torch.log(prob + 1e-10)
        entropy = -torch.sum(prob * log_prob, dim=1)
        
        # Normalize entropy
        entropy_normalized = (entropy - entropy.min()) / (entropy.max() - entropy.min() + 1e-10)
        
        # Apply entropy-based scaling
        scale = 1.0 + entropy_normalized.unsqueeze(1) * 0.5
        weighted_matrix = embedding_matrix * scale
        
        return weighted_matrix


class SelfAttentionWithEntropy(nn.Module):
    """
    Self-attention mechanism with entropy-based weight initialization
    Implements Equations 18-21 from the paper
    """
    
    def __init__(self, hidden_size: int, num_attention_heads: int, 
                 dropout_prob: float = 0.1):
        super().__init__()
        
        self.num_attention_heads = num_attention_heads
        self.attention_head_size = hidden_size // num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        
        # Query, Key, Value projections
        self.query = nn.Linear(hidden_size, self.all_head_size)
        self.key = nn.Linear(hidden_size, self.all_head_size)
        self.value = nn.Linear(hidden_size, self.all_head_size)
        
        self.dropout = nn.Dropout(dropout_prob)
        
        # Apply entropy-based initialization
        self._initialize_weights()
        
    def _initialize_weights(self):
        """Apply entropy-based weight initialization"""
        for module in [self.query, self.key, self.value]:
            with torch.no_grad():
                weights = module.weight.data
                entropy_weights = EntropyMacQueenInitializer.compute_entropy_weights(weights)
                module.weight.data = entropy_weights
                
    def transpose_for_scores(self, x: torch.Tensor) -> torch.Tensor:
        """Reshape tensor for multi-head attention"""
        batch_size = x.size(0)
        x = x.view(batch_size, -1, self.num_attention_heads, self.attention_head_size)
        return x.permute(0, 2, 1, 3)
    
    def forward(self, hidden_states: torch.Tensor, 
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass implementing Equation 18:
        δ = τ(qK^T / √K_dim)
        
        Args:
            hidden_states: Input tensor
            attention_mask: Optional attention mask
            
        Returns:
            Attention output
        """
        # Project to query, key, value
        query_layer = self.transpose_for_scores(self.query(hidden_states))
        key_layer = self.transpose_for_scores(self.key(hidden_states))
        value_layer = self.transpose_for_scores(self.value(hidden_states))
        
        # Calculate attention scores (Equation 18)
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        
        # Apply attention mask if provided
        if attention_mask is not None:
            attention_scores = attention_scores + attention_mask
        
        # Softmax activation (Equation 19: τ(δ) = e^K_i / Σ e^K_j)
        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)
        
        # Weighted sum of values
        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        
        # Reshape back
        batch_size = context_layer.size(0)
        context_layer = context_layer.view(batch_size, -1, self.all_head_size)
        
        return context_layer


class EMBERTEmbedding(nn.Module):
    """
    EM-BERT embedding layer with entropy-based initialization
    """
    
    def __init__(self, vocab_size: int, hidden_size: int, max_position: int = 512,
                 type_vocab_size: int = 2, dropout_prob: float = 0.1):
        super().__init__()
        
        self.word_embeddings = nn.Embedding(vocab_size, hidden_size)
        self.position_embeddings = nn.Embedding(max_position, hidden_size)
        self.token_type_embeddings = nn.Embedding(type_vocab_size, hidden_size)
        
        self.layer_norm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(dropout_prob)
        
        # Apply entropy-based initialization
        self._initialize_with_entropy()
        
    def _initialize_with_entropy(self):
        """Apply entropy-based weight initialization to embeddings"""
        with torch.no_grad():
            # Initialize word embeddings with entropy weighting
            self.word_embeddings.weight.data = EntropyMacQueenInitializer.compute_entropy_weights(
                self.word_embeddings.weight.data
            )
            
    def forward(self, input_ids: torch.Tensor, 
                token_type_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass implementing Equation 17: TV = eM(Tw)
        
        Args:
            input_ids: Token IDs
            token_type_ids: Token type IDs
            
        Returns:
            Embedded representation
        """
        seq_length = input_ids.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=input_ids.device)
        position_ids = position_ids.unsqueeze(0).expand_as(input_ids)
        
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        
        # Get embeddings
        word_embeds = self.word_embeddings(input_ids)
        position_embeds = self.position_embeddings(position_ids)
        token_type_embeds = self.token_type_embeddings(token_type_ids)
        
        # Combine embeddings
        embeddings = word_embeds + position_embeds + token_type_embeds
        embeddings = self.layer_norm(embeddings)
        embeddings = self.dropout(embeddings)
        
        return embeddings


class EMBERTEncoder(nn.Module):
    """
    EM-BERT Encoder with multiple transformer layers
    """
    
    def __init__(self, hidden_size: int = 768, num_layers: int = 12,
                 num_attention_heads: int = 12, intermediate_size: int = 3072,
                 dropout_prob: float = 0.1):
        super().__init__()
        
        self.layers = nn.ModuleList([
            EMBERTEncoderLayer(hidden_size, num_attention_heads, 
                               intermediate_size, dropout_prob)
            for _ in range(num_layers)
        ])
        
    def forward(self, hidden_states: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass through all encoder layers
        Implements Equation 21: δO = T(R + δ)
        """
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask)
        
        return hidden_states


class EMBERTEncoderLayer(nn.Module):
    """
    Single EM-BERT encoder layer
    """
    
    def __init__(self, hidden_size: int, num_attention_heads: int,
                 intermediate_size: int, dropout_prob: float):
        super().__init__()
        
        self.attention = SelfAttentionWithEntropy(hidden_size, num_attention_heads, 
                                                   dropout_prob)
        self.attention_output = nn.Linear(hidden_size, hidden_size)
        
        self.intermediate = nn.Linear(hidden_size, intermediate_size)
        self.output = nn.Linear(intermediate_size, hidden_size)
        
        self.layer_norm1 = nn.LayerNorm(hidden_size, eps=1e-12)
        self.layer_norm2 = nn.LayerNorm(hidden_size, eps=1e-12)
        
        self.dropout = nn.Dropout(dropout_prob)
        
    def forward(self, hidden_states: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass implementing residual connection (Equation 21)
        δO = T(R + δ) where R is residual connection
        """
        # Self-attention with residual
        attention_output = self.attention(hidden_states, attention_mask)
        attention_output = self.attention_output(attention_output)
        attention_output = self.dropout(attention_output)
        hidden_states = self.layer_norm1(hidden_states + attention_output)
        
        # Feed-forward with residual
        intermediate_output = F.gelu(self.intermediate(hidden_states))
        layer_output = self.output(intermediate_output)
        layer_output = self.dropout(layer_output)
        hidden_states = self.layer_norm2(hidden_states + layer_output)
        
        return hidden_states


class EMBERT(nn.Module):
    """
    Complete EM-BERT (Entropy MacQueen BERT) model
    Implements the word embedding approach from the paper
    """
    
    def __init__(self, vocab_size: int = 30522, hidden_size: int = 768,
                 num_layers: int = 6, num_attention_heads: int = 12,
                 intermediate_size: int = 3072, max_position: int = 512,
                 dropout_prob: float = 0.1):
        super().__init__()
        
        self.embeddings = EMBERTEmbedding(vocab_size, hidden_size, max_position,
                                          dropout_prob=dropout_prob)
        self.encoder = EMBERTEncoder(hidden_size, num_layers, num_attention_heads,
                                     intermediate_size, dropout_prob)
        
        self.hidden_size = hidden_size
        
    def forward(self, input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                token_type_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            token_type_ids: Token type IDs
            
        Returns:
            Encoded representations
        """
        # Get embeddings (Equation 17)
        embedded = self.embeddings(input_ids, token_type_ids)
        
        # Prepare attention mask
        if attention_mask is not None:
            attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            attention_mask = (1.0 - attention_mask) * -10000.0
        
        # Encode (Equations 18-21)
        encoded = self.encoder(embedded, attention_mask)
        
        return encoded
    
    def get_pooled_output(self, input_ids: torch.Tensor,
                          attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Get pooled output (CLS token representation)
        
        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            
        Returns:
            Pooled representation
        """
        encoded = self.forward(input_ids, attention_mask)
        return encoded[:, 0, :]  # Return CLS token


class EMBERTWordEmbedder:
    """
    High-level wrapper for EM-BERT word embedding
    Can use either custom EM-BERT or pretrained BERT with entropy modification
    """
    
    def __init__(self, model_name: str = 'bert-base-uncased', 
                 max_length: int = 256, use_pretrained: bool = True,
                 device: str = None):
        """
        Initialize the word embedder
        
        Args:
            model_name: Name of pretrained BERT model
            max_length: Maximum sequence length
            use_pretrained: Whether to use pretrained BERT
            device: Device to use (cuda/cpu)
        """
        self.max_length = max_length
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_pretrained = use_pretrained and HAS_TRANSFORMERS
        
        if self.use_pretrained:
            self.tokenizer = BertTokenizer.from_pretrained(model_name)
            self.model = BertModel.from_pretrained(model_name)
            self._apply_entropy_initialization()
        else:
            # Use custom EM-BERT
            self.tokenizer = SimpleTokenizer()
            self.model = EMBERT(vocab_size=30000, hidden_size=768, num_layers=6)
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
    def _apply_entropy_initialization(self):
        """Apply entropy-based initialization to pretrained BERT"""
        with torch.no_grad():
            # Apply to word embeddings
            word_emb = self.model.embeddings.word_embeddings.weight.data
            self.model.embeddings.word_embeddings.weight.data = \
                EntropyMacQueenInitializer.compute_entropy_weights(word_emb)
                
    def embed_text(self, text: str) -> np.ndarray:
        """
        Embed a single text
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector
        """
        return self.embed_texts([text])[0]
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Embed multiple texts
        
        Args:
            texts: List of input texts
            
        Returns:
            Array of embedding vectors
        """
        embeddings = []
        
        with torch.no_grad():
            for text in texts:
                # Tokenize
                if self.use_pretrained:
                    inputs = self.tokenizer(
                        text, 
                        return_tensors='pt',
                        max_length=self.max_length,
                        truncation=True,
                        padding='max_length'
                    )
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    
                    # Get BERT output
                    outputs = self.model(**inputs)
                    pooled = outputs.pooler_output.cpu().numpy()
                else:
                    # Use custom tokenizer and model
                    input_ids = self.tokenizer.encode(text, self.max_length)
                    input_ids = torch.tensor([input_ids]).to(self.device)
                    
                    pooled = self.model.get_pooled_output(input_ids).cpu().numpy()
                
                embeddings.append(pooled.flatten())
        
        return np.array(embeddings)
    
    def embed_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Embed texts in batches for efficiency
        
        Args:
            texts: List of input texts
            batch_size: Batch size
            
        Returns:
            Array of embedding vectors
        """
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            embeddings = self.embed_texts(batch)
            all_embeddings.append(embeddings)
        
        return np.vstack(all_embeddings)


class SimpleTokenizer:
    """
    Simple tokenizer for when transformers is not available
    """
    
    def __init__(self, vocab_size: int = 30000):
        self.vocab_size = vocab_size
        self.vocab = {}
        self.special_tokens = {
            '[PAD]': 0, '[UNK]': 1, '[CLS]': 2, '[SEP]': 3, '[MASK]': 4
        }
        
    def encode(self, text: str, max_length: int = 256) -> List[int]:
        """
        Encode text to token IDs
        
        Args:
            text: Input text
            max_length: Maximum length
            
        Returns:
            List of token IDs
        """
        # Simple character-level tokenization with hash
        tokens = [self.special_tokens['[CLS]']]
        
        for word in text.lower().split()[:max_length - 2]:
            # Hash word to vocabulary index
            token_id = hash(word) % (self.vocab_size - len(self.special_tokens))
            token_id += len(self.special_tokens)
            tokens.append(token_id)
        
        tokens.append(self.special_tokens['[SEP]'])
        
        # Pad or truncate
        if len(tokens) < max_length:
            tokens.extend([self.special_tokens['[PAD]']] * (max_length - len(tokens)))
        else:
            tokens = tokens[:max_length]
        
        return tokens


def fine_tune_embert(model: EMBERT, train_data: List[Tuple[str, int]],
                     epochs: int = 3, learning_rate: float = 2e-5,
                     batch_size: int = 32) -> EMBERT:
    """
    Fine-tune EM-BERT on specific task
    Implements Equation 23: Ftune = λpre ~ TM
    
    Args:
        model: EM-BERT model
        train_data: List of (text, label) tuples
        epochs: Number of training epochs
        learning_rate: Learning rate
        batch_size: Batch size
        
    Returns:
        Fine-tuned model
    """
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    
    # This is a simplified fine-tuning process
    # In practice, you would use proper data loading and masked LM objective
    
    for epoch in range(epochs):
        total_loss = 0
        for i in range(0, len(train_data), batch_size):
            batch = train_data[i:i + batch_size]
            # Training logic would go here
            pass
    
    model.eval()
    return model
