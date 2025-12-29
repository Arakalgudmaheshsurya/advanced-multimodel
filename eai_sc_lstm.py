"""
EAI-SC-LSTM: Explainable AI SERF CoLU Long Short-Term Memory
Based on the paper's classifier for phishing detection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, List, Dict
import math


class SERFCoLU(nn.Module):
    """
    SERF CoLU (Self-Regularized Non-Monotonic Activation with Continuously 
    differentiable Linear Unit) activation function
    
    Implements Equation 39 from the paper:
    ϑ = L_I · erf(ln(1 + (L_I)^(-(L_I + e^L_I))))
    
    This activation function helps prevent vanishing gradient problems
    in LSTM networks while maintaining smooth gradients.
    """
    
    def __init__(self):
        super().__init__()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass implementing SERF CoLU activation
        
        Args:
            x: Input tensor
            
        Returns:
            Activated tensor
        """
        # Prevent numerical instability
        x_clamped = torch.clamp(x, -10, 10)
        
        # Compute e^x term
        exp_x = torch.exp(x_clamped)
        
        # Compute the inner term: -(x + e^x)
        inner = -(x_clamped + exp_x)
        
        # Compute log(1 + x^inner) - handle negative values
        # Use softplus for stability: ln(1 + e^x) ≈ softplus(x)
        log_term = torch.log1p(torch.exp(torch.clamp(inner, -20, 20)))
        
        # Apply error function
        erf_term = torch.erf(log_term)
        
        # Final output: x * erf(log_term)
        output = x * erf_term
        
        return output


class SCLSTMCell(nn.Module):
    """
    LSTM Cell with SERF CoLU activation function
    
    Implements the gating mechanism from Equations 38-44:
    - Forget Gate (Equation 38): G_F = ϑ × [w_F(h_{s-1}, L_I) + b_F]
    - Input Gate (Equation 40): G_I = ϑ × [w_I(h_{s-1}, L_I) + b_I]
    - Output Gate (Equation 43): G_O = ϑ[w_O(h_{s-1}, L_I) + b_O]
    - Cell State Update (Equation 42): C_p = G_F * C_{p-1} + G_I * v
    """
    
    def __init__(self, input_size: int, hidden_size: int):
        """
        Initialize SC-LSTM cell
        
        Args:
            input_size: Size of input features
            hidden_size: Size of hidden state
        """
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        # Combined weight matrices for efficiency
        # [forget, input, cell, output] gates
        self.weight_ih = nn.Linear(input_size, 4 * hidden_size, bias=True)
        self.weight_hh = nn.Linear(hidden_size, 4 * hidden_size, bias=True)
        
        # SERF CoLU activation
        self.serf_colu = SERFCoLU()
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights using Xavier initialization"""
        for weight in [self.weight_ih.weight, self.weight_hh.weight]:
            nn.init.xavier_uniform_(weight)
        for bias in [self.weight_ih.bias, self.weight_hh.bias]:
            nn.init.zeros_(bias)
            # Initialize forget gate bias to 1 (helps training)
            bias.data[self.hidden_size:2*self.hidden_size].fill_(1.0)
    
    def forward(self, x: torch.Tensor, 
                hidden: Tuple[torch.Tensor, torch.Tensor]) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass for single time step
        
        Args:
            x: Input tensor of shape (batch, input_size)
            hidden: Tuple of (h_{s-1}, C_{p-1})
            
        Returns:
            Tuple of (output, (h_s, C_p))
        """
        h_prev, c_prev = hidden
        
        # Compute all gates at once
        gates = self.weight_ih(x) + self.weight_hh(h_prev)
        
        # Split into individual gates
        f_gate, i_gate, c_gate, o_gate = gates.chunk(4, dim=1)
        
        # Equation 38: Forget Gate with SERF CoLU
        # G_F = ϑ × [w_F(h_{s-1}, L_I) + b_F]
        forget_gate = self.serf_colu(f_gate)
        
        # Equation 40: Input Gate with SERF CoLU
        # G_I = ϑ × [w_I(h_{s-1}, L_I) + b_I]
        input_gate = self.serf_colu(i_gate)
        
        # Equation 41: Candidate cell state with tanh
        # v = tanh[w_v · (h_{s-1}, L_I) + b_v]
        cell_candidate = torch.tanh(c_gate)
        
        # Equation 43: Output Gate with SERF CoLU
        # G_O = ϑ[w_O(h_{s-1}, L_I) + b_O]
        output_gate = self.serf_colu(o_gate)
        
        # Equation 42: Cell State Update
        # C_p = G_F * C_{p-1} + G_I * v
        c_new = forget_gate * c_prev + input_gate * cell_candidate
        
        # Equation 44: Hidden State Update
        # h_s = G_O × tanh(C_p)
        h_new = output_gate * torch.tanh(c_new)
        
        return h_new, (h_new, c_new)


class SCLSTM(nn.Module):
    """
    Multi-layer SC-LSTM (SERF CoLU LSTM)
    """
    
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1,
                 dropout: float = 0.2, bidirectional: bool = False):
        """
        Initialize multi-layer SC-LSTM
        
        Args:
            input_size: Size of input features
            hidden_size: Size of hidden state
            num_layers: Number of LSTM layers
            dropout: Dropout probability
            bidirectional: Whether to use bidirectional LSTM
        """
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        
        # Create LSTM layers
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            layer_input_size = input_size if i == 0 else hidden_size * self.num_directions
            
            self.layers.append(SCLSTMCell(layer_input_size, hidden_size))
            
            if bidirectional:
                self.layers.append(SCLSTMCell(layer_input_size, hidden_size))
        
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        
    def forward(self, x: torch.Tensor, 
                hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass through all layers and time steps
        
        Args:
            x: Input tensor of shape (batch, seq_len, input_size)
            hidden: Initial hidden state
            
        Returns:
            Tuple of (output, (h_n, c_n))
        """
        batch_size, seq_len, _ = x.size()
        
        # Initialize hidden state if not provided
        if hidden is None:
            h_0 = torch.zeros(self.num_layers * self.num_directions, batch_size, 
                            self.hidden_size, device=x.device)
            c_0 = torch.zeros(self.num_layers * self.num_directions, batch_size, 
                            self.hidden_size, device=x.device)
        else:
            h_0, c_0 = hidden
        
        # Process through layers
        output = x
        h_n_list = []
        c_n_list = []
        
        for layer_idx in range(self.num_layers):
            # Forward direction
            h = h_0[layer_idx * self.num_directions]
            c = c_0[layer_idx * self.num_directions]
            
            forward_outputs = []
            for t in range(seq_len):
                h, (h, c) = self.layers[layer_idx * self.num_directions](output[:, t, :], (h, c))
                forward_outputs.append(h)
            
            forward_output = torch.stack(forward_outputs, dim=1)
            h_n_list.append(h)
            c_n_list.append(c)
            
            if self.bidirectional:
                # Backward direction
                h = h_0[layer_idx * self.num_directions + 1]
                c = c_0[layer_idx * self.num_directions + 1]
                
                backward_outputs = []
                for t in range(seq_len - 1, -1, -1):
                    h, (h, c) = self.layers[layer_idx * self.num_directions + 1](output[:, t, :], (h, c))
                    backward_outputs.append(h)
                
                backward_outputs.reverse()
                backward_output = torch.stack(backward_outputs, dim=1)
                h_n_list.append(h)
                c_n_list.append(c)
                
                # Concatenate forward and backward
                output = torch.cat([forward_output, backward_output], dim=2)
            else:
                output = forward_output
            
            # Apply dropout between layers (except last layer)
            if self.dropout is not None and layer_idx < self.num_layers - 1:
                output = self.dropout(output)
        
        h_n = torch.stack(h_n_list, dim=0)
        c_n = torch.stack(c_n_list, dim=0)
        
        return output, (h_n, c_n)


class ExplainableAI(nn.Module):
    """
    Explainable AI (EAI) component for model interpretability
    
    Implements Equation 45: O° = X∂ * h_s
    
    This component provides attention weights and feature importance
    scores to make the model's predictions more interpretable.
    """
    
    def __init__(self, hidden_size: int, num_classes: int = 2):
        """
        Initialize EAI component
        
        Args:
            hidden_size: Size of hidden state
            num_classes: Number of output classes
        """
        super().__init__()
        
        # Attention mechanism for explainability
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1)
        )
        
        # Feature importance layer
        self.feature_importance = nn.Linear(hidden_size, hidden_size)
        
        # Output layer
        self.output_layer = nn.Linear(hidden_size, num_classes)
        
    def forward(self, lstm_output: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass with explainability
        
        Args:
            lstm_output: Output from LSTM layer (batch, seq_len, hidden_size)
            
        Returns:
            Tuple of (predictions, explanations_dict)
        """
        # Compute attention weights (X∂)
        attention_scores = self.attention(lstm_output).squeeze(-1)
        attention_weights = F.softmax(attention_scores, dim=1)
        
        # Weighted sum of LSTM outputs
        # O° = X∂ * h_s
        context = torch.bmm(attention_weights.unsqueeze(1), lstm_output).squeeze(1)
        
        # Compute feature importance
        importance = torch.sigmoid(self.feature_importance(context))
        
        # Final output
        output = self.output_layer(context)
        
        explanations = {
            'attention_weights': attention_weights,
            'feature_importance': importance,
            'context_vector': context
        }
        
        return output, explanations


class EAISCLSTM(nn.Module):
    """
    Complete EAI-SC-LSTM model for phishing detection
    
    Architecture:
    1. Input embedding layer
    2. Multi-layer SC-LSTM
    3. Explainable AI component
    4. Output classification layer
    """
    
    def __init__(self, input_size: int, hidden_size: int = 128, 
                 num_layers: int = 3, num_classes: int = 2,
                 dropout: float = 0.2, bidirectional: bool = True):
        """
        Initialize EAI-SC-LSTM model
        
        Args:
            input_size: Number of input features
            hidden_size: Size of hidden state
            num_layers: Number of LSTM layers
            num_classes: Number of output classes (2 for phishing/legitimate)
            dropout: Dropout probability
            bidirectional: Whether to use bidirectional LSTM
        """
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes
        
        # Input projection layer
        self.input_projection = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # SC-LSTM layers
        self.sclstm = SCLSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional
        )
        
        # Output size from LSTM
        lstm_output_size = hidden_size * (2 if bidirectional else 1)
        
        # Explainable AI component
        self.eai = ExplainableAI(lstm_output_size, num_classes)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, 
                return_explanations: bool = False) -> Tuple[torch.Tensor, Optional[Dict]]:
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch, seq_len, input_size) or (batch, input_size)
            return_explanations: Whether to return explainability information
            
        Returns:
            Tuple of (logits, explanations) if return_explanations else logits
        """
        # Handle 2D input (batch, features) by adding sequence dimension
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (batch, 1, features)
        
        # Project input
        x = self.input_projection(x)
        
        # Pass through SC-LSTM
        lstm_out, _ = self.sclstm(x)
        
        # Apply EAI component
        output, explanations = self.eai(lstm_out)
        
        if return_explanations:
            return output, explanations
        return output, None
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Make predictions
        
        Args:
            x: Input tensor
            
        Returns:
            Predicted class labels
        """
        self.eval()
        with torch.no_grad():
            logits, _ = self.forward(x)
            predictions = torch.argmax(logits, dim=1)
        return predictions
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get prediction probabilities
        
        Args:
            x: Input tensor
            
        Returns:
            Class probabilities
        """
        self.eval()
        with torch.no_grad():
            logits, _ = self.forward(x)
            probas = F.softmax(logits, dim=1)
        return probas
    
    def get_explanation(self, x: torch.Tensor) -> Dict[str, np.ndarray]:
        """
        Get model explanations for input
        
        Args:
            x: Input tensor
            
        Returns:
            Dictionary with attention weights and feature importance
        """
        self.eval()
        with torch.no_grad():
            _, explanations = self.forward(x, return_explanations=True)
            
        return {
            'attention_weights': explanations['attention_weights'].cpu().numpy(),
            'feature_importance': explanations['feature_importance'].cpu().numpy()
        }


class PhishingClassifier:
    """
    High-level wrapper for the EAI-SC-LSTM classifier
    Provides training, evaluation, and prediction functionality
    """
    
    def __init__(self, input_size: int, hidden_size: int = 128,
                 num_layers: int = 3, dropout: float = 0.2,
                 learning_rate: float = 0.001, device: str = None):
        """
        Initialize the classifier
        
        Args:
            input_size: Number of input features
            hidden_size: LSTM hidden size
            num_layers: Number of LSTM layers
            dropout: Dropout rate
            learning_rate: Learning rate
            device: Device to use (cuda/cpu)
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model = EAISCLSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_classes=2,
            dropout=dropout
        ).to(self.device)
        
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.CrossEntropyLoss()
        
        self.training_history = {
            'loss': [],
            'accuracy': [],
            'val_loss': [],
            'val_accuracy': []
        }
        
    def train_epoch(self, X: np.ndarray, y: np.ndarray, 
                    batch_size: int = 128) -> Tuple[float, float]:
        """
        Train for one epoch
        
        Args:
            X: Training features
            y: Training labels
            batch_size: Batch size
            
        Returns:
            Tuple of (loss, accuracy)
        """
        self.model.train()
        
        X_tensor = torch.FloatTensor(X).to(self.device)
        y_tensor = torch.LongTensor(y).to(self.device)
        
        total_loss = 0
        correct = 0
        n_batches = 0
        
        # Create batches
        indices = torch.randperm(len(X_tensor))
        
        for i in range(0, len(X_tensor), batch_size):
            batch_idx = indices[i:i + batch_size]
            batch_X = X_tensor[batch_idx]
            batch_y = y_tensor[batch_idx]
            
            self.optimizer.zero_grad()
            
            outputs, _ = self.model(batch_X)
            loss = self.criterion(outputs, batch_y)
            
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            correct += (outputs.argmax(dim=1) == batch_y).sum().item()
            n_batches += 1
        
        avg_loss = total_loss / n_batches
        accuracy = correct / len(X_tensor)
        
        return avg_loss, accuracy
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        """
        Evaluate the model
        
        Args:
            X: Test features
            y: Test labels
            
        Returns:
            Tuple of (loss, accuracy)
        """
        self.model.eval()
        
        X_tensor = torch.FloatTensor(X).to(self.device)
        y_tensor = torch.LongTensor(y).to(self.device)
        
        with torch.no_grad():
            outputs, _ = self.model(X_tensor)
            loss = self.criterion(outputs, y_tensor)
            accuracy = (outputs.argmax(dim=1) == y_tensor).float().mean()
        
        return loss.item(), accuracy.item()
    
    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: np.ndarray = None, y_val: np.ndarray = None,
            epochs: int = 100, batch_size: int = 128,
            verbose: bool = True) -> Dict:
        """
        Train the model
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            epochs: Number of training epochs
            batch_size: Batch size
            verbose: Whether to print progress
            
        Returns:
            Training history dictionary
        """
        import time
        
        best_val_acc = 0
        best_model_state = None
        
        start_time = time.time()
        
        for epoch in range(epochs):
            epoch_start = time.time()
            
            # Train
            train_loss, train_acc = self.train_epoch(X_train, y_train, batch_size)
            
            self.training_history['loss'].append(train_loss)
            self.training_history['accuracy'].append(train_acc)
            
            # Validate
            if X_val is not None and y_val is not None:
                val_loss, val_acc = self.evaluate(X_val, y_val)
                self.training_history['val_loss'].append(val_loss)
                self.training_history['val_accuracy'].append(val_acc)
                
                # Save best model
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_model_state = self.model.state_dict().copy()
            
            epoch_time = time.time() - epoch_start
            
            if verbose and (epoch + 1) % 10 == 0:
                msg = f"Epoch {epoch + 1}/{epochs} - "
                msg += f"Loss: {train_loss:.4f}, Acc: {train_acc:.4f}"
                if X_val is not None:
                    msg += f", Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}"
                msg += f" ({epoch_time*1000:.0f}ms)"
                print(msg)
        
        total_time = time.time() - start_time
        
        if verbose:
            print(f"\nTraining completed in {total_time*1000:.0f}ms")
            print(f"Best validation accuracy: {best_val_acc:.4f}")
        
        # Restore best model
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
        
        self.training_history['training_time_ms'] = total_time * 1000
        
        return self.training_history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions
        
        Args:
            X: Input features
            
        Returns:
            Predicted labels
        """
        self.model.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        with torch.no_grad():
            predictions = self.model.predict(X_tensor)
        
        return predictions.cpu().numpy()
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Get prediction probabilities
        
        Args:
            X: Input features
            
        Returns:
            Prediction probabilities
        """
        self.model.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        with torch.no_grad():
            probas = self.model.predict_proba(X_tensor)
        
        return probas.cpu().numpy()
    
    def get_metrics(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """
        Calculate comprehensive metrics
        
        Args:
            X: Test features
            y: True labels
            
        Returns:
            Dictionary of metrics
        """
        predictions = self.predict(X)
        probabilities = self.predict_proba(X)
        
        # Calculate confusion matrix elements
        tp = np.sum((predictions == 1) & (y == 1))
        tn = np.sum((predictions == 0) & (y == 0))
        fp = np.sum((predictions == 1) & (y == 0))
        fn = np.sum((predictions == 0) & (y == 1))
        
        # Calculate metrics (Table 4 in paper)
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f_measure = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        sensitivity = recall  # Same as recall
        
        # TPR, TNR, FPR, FNR
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
        tnr = tn / (tn + fp) if (tn + fp) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
        
        # PPV and NPV
        ppv = precision  # Same as precision
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0
        
        # MCC (Matthews Correlation Coefficient)
        mcc_denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = (tp * tn - fp * fn) / mcc_denom if mcc_denom > 0 else 0
        
        # AUC
        try:
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score(y, probabilities[:, 1])
        except:
            auc = 0.0
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f_measure': f_measure,
            'specificity': specificity,
            'sensitivity': sensitivity,
            'tpr': tpr,
            'tnr': tnr,
            'fpr': fpr,
            'fnr': fnr,
            'ppv': ppv,
            'npv': npv,
            'mcc': mcc,
            'auc': auc,
            'confusion_matrix': {
                'tp': int(tp),
                'tn': int(tn),
                'fp': int(fp),
                'fn': int(fn)
            }
        }
    
    def save(self, path: str):
        """Save model to file"""
        torch.save({
            'model_state': self.model.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'training_history': self.training_history
        }, path)
    
    def load(self, path: str):
        """Load model from file"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state'])
        self.training_history = checkpoint['training_history']
