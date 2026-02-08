"""
FedAvg Baseline — Standard Federated Averaging.

No quality-based weighting, no gradient correction.
Weights proportional to dataset sizes only.
"""

import copy
import torch
import numpy as np
from collections import OrderedDict


class FedAvgServer:
    """Standard FedAvg server."""

    def __init__(self, global_model, n_clients, server_lr=1.0):
        self.global_model = global_model
        self.n_clients = n_clients
        self.server_lr = server_lr
        self.round = 0

    def compute_weights(self, dataset_sizes):
        """Uniform dataset-size proportional weights."""
        total = sum(dataset_sizes)
        if total == 0:
            return np.ones(len(dataset_sizes)) / len(dataset_sizes)
        return np.array(dataset_sizes) / total

    def aggregate(self, client_updates, dataset_sizes):
        """Average client updates weighted by dataset size."""
        weights = self.compute_weights(dataset_sizes)
        global_state = self.global_model.state_dict()

        new_state = OrderedDict()
        for name in global_state:
            new_state[name] = global_state[name].float()
            delta = torch.zeros_like(new_state[name])
            for update, w in zip(client_updates, weights):
                if name in update:
                    delta += w * update[name].float()
            new_state[name] = (new_state[name] + self.server_lr * delta
                               ).to(global_state[name].dtype)

        self.global_model.load_state_dict(new_state)
        self.round += 1
        return new_state

    def get_global_state(self):
        return copy.deepcopy(self.global_model.state_dict())


class FedAvgClient:
    """Standard FedAvg client — no gradient correction."""

    def __init__(self, client_id, model, train_loader,
                 local_lr=1e-3, local_epochs=5, device='cpu'):
        self.client_id = client_id
        self.model = copy.deepcopy(model)
        self.train_loader = train_loader
        self.local_lr = local_lr
        self.local_epochs = local_epochs
        self.device = device
        self.model.to(device)

    def train_round(self, global_state):
        """Train locally and return delta (no correction)."""
        import torch.nn as nn
        self.model.load_state_dict(global_state)
        initial_state = copy.deepcopy(global_state)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.local_lr)
        self.model.train()

        for epoch in range(self.local_epochs):
            for batch in self.train_loader:
                optimizer.zero_grad()
                timestamps = batch['timestamps'].to(self.device)
                values = batch['values'].to(self.device)
                mask = batch['mask'].to(self.device)
                targets = batch['targets'].to(self.device)

                point, lower, upper = self.model(timestamps, values, mask)
                loss = nn.functional.mse_loss(point, targets)
                loss.backward()
                optimizer.step()

        final_state = self.model.state_dict()
        delta = OrderedDict()
        for name in final_state:
            delta[name] = final_state[name].float() - initial_state[name].float()
        return delta

    @property
    def dataset_size(self):
        return len(self.train_loader.dataset)
