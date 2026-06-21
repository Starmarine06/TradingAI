from __future__ import annotations

import numpy as np
import pandas as pd


class NeuralNetRegressor:
    """PyTorch neural network wrapper for Numerai predictions."""

    def __init__(
        self,
        feature_cols: list[str] | None = None,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.2,
        learning_rate: float = 1e-3,
        batch_size: int = 256,
        epochs: int = 10,
        early_stopping_patience: int = 3,
        early_stopping_threshold: float = 1e-4,
    ):
        try:
            import torch
            import torch.nn as nn
        except ImportError as exc:
            raise ImportError(
                "torch is required for NeuralNetRegressor. Install with `.venv/bin/pip install torch`."
            ) from exc

        self.torch = torch
        self.nn = nn
        self._feature_cols = feature_cols
        self._hidden_dims = hidden_dims or [256, 128, 64]
        self._dropout = dropout
        self._learning_rate = learning_rate
        self._batch_size = batch_size
        self._epochs = epochs
        self._early_stopping_patience = early_stopping_patience
        self._early_stopping_threshold = early_stopping_threshold
        self._model = None
        self._input_dim = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._optimizer = None
        self._scaler = None
        self._best_val_loss = None

    def _build_model(self, input_dim: int):
        """Build the neural network architecture."""

        class NeuralNet(self.nn.Module):
            def __init__(self, input_dim, hidden_dims, dropout):
                super().__init__()
                layers = []
                prev_dim = input_dim

                for hidden_dim in hidden_dims:
                    layers.append(self.nn.Linear(prev_dim, hidden_dim))
                    layers.append(self.nn.BatchNorm1d(hidden_dim))
                    layers.append(self.nn.ReLU())
                    if dropout > 0:
                        layers.append(self.nn.Dropout(dropout))
                    prev_dim = hidden_dim

                layers.append(self.nn.Linear(prev_dim, 1))

                self.net = self.nn.Sequential(*layers)

            def forward(self, x):
                return self.net(x).squeeze(-1)

        self._model = NeuralNet(input_dim, self._hidden_dims, self._dropout)
        self._model.to(self._device)

    def fit(self, X, y, sample_weight=None, **kwargs):
        """Train the neural network."""
        X_processed = self._process_data(X, fit=True)
        y_processed = np.array(y).astype(np.float32)

        # Build model if not already built
        if self._model is None:
            self._build_model(X_processed.shape[1])

        # Setup optimizer and loss
        loss_fn = self.torch.nn.MSELoss()
        optimizer = self.torch.optim.Adam(
            self._model.parameters(), lr=self._learning_rate
        )

        # Convert to tensors
        X_tensor = self.torch.from_numpy(X_processed).float().to(self._device)
        y_tensor = self.torch.from_numpy(y_processed).float().to(self._device)

        if sample_weight is not None:
            sample_weight = np.array(sample_weight).astype(np.float32)
            weight_tensor = self.torch.from_numpy(sample_weight).float().to(self._device)
        else:
            weight_tensor = None

        # Training loop with early stopping
        patience_counter = 0
        best_loss = float("inf")

        self._model.train()
        for epoch in range(self._epochs):
            # Mini-batch training
            indices = np.arange(len(X_tensor))
            np.random.shuffle(indices)

            epoch_loss = 0
            num_batches = 0

            for i in range(0, len(indices), self._batch_size):
                batch_indices = indices[i : i + self._batch_size]
                X_batch = X_tensor[batch_indices]
                y_batch = y_tensor[batch_indices]

                optimizer.zero_grad()
                preds = self._model(X_batch)
                loss = loss_fn(preds, y_batch)

                if weight_tensor is not None:
                    loss = (loss * weight_tensor[batch_indices]).mean()

                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                num_batches += 1

            epoch_loss /= num_batches

            # Early stopping check
            if epoch_loss < best_loss - self._early_stopping_threshold:
                best_loss = epoch_loss
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= self._early_stopping_patience:
                print(
                    f"Early stopping at epoch {epoch+1}/{self._epochs}. Best loss: {best_loss:.6f}"
                )
                break

            if (epoch + 1) % max(1, self._epochs // 5) == 0:
                print(f"Epoch {epoch+1}/{self._epochs}, Loss: {epoch_loss:.6f}")

        return self

    def predict(self, X):
        """Make predictions."""
        if self._model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        X_processed = self._process_data(X, fit=False)
        X_tensor = self.torch.from_numpy(X_processed).float().to(self._device)

        self._model.eval()
        with self.torch.no_grad():
            predictions = self._model(X_tensor).cpu().numpy()

        return predictions

    def _process_data(
        self, X, fit: bool = False
    ) -> np.ndarray:
        """Convert and standardize input data."""
        # Filter features if specified
        if self._feature_cols and hasattr(X, "columns"):
            X = X[self._feature_cols]

        # Convert to numpy
        if isinstance(X, pd.DataFrame):
            X_array = X.values.astype(np.float32)
        else:
            X_array = np.array(X, dtype=np.float32)

        # Standardize features
        if fit:
            self._mean = X_array.mean(axis=0)
            self._std = X_array.std(axis=0) + 1e-8  # Avoid division by zero
            self._std[self._std == 0] = 1.0

        X_normalized = (X_array - self._mean) / self._std
        return X_normalized
