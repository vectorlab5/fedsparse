"""
SCAFFOLD Baseline — Stochastic Controlled Averaging for FL.

Implements gradient correction via control variates but without
HAFA quality-aware weighting (uniform dataset-size weights).
"""

import copy
import torch
import numpy as np
from collections import OrderedDict


class SCAFFOLDServer:
    """SCAFFOLD server with control variates but uniform weighting."""

    def __init__(self, global_model, n_clients, server_lr=1.0):
        self.global_model = global_model
        self.n_clients = n_clients
        self.server_lr = server_lr
        self.round = 0

        self.global_control = {
            name: torch.zeros_like(param)
            for name, param in global_model.named_parameters()
        }
        self.client_controls = {
            k: {name: torch.zeros_like(param)
                for name, param in global_model.named_parameters()}
            for k in range(n_clients)
        }

    def aggregate(self, client_updates, dataset_sizes, client_ids=None):
        """Aggregate with uniform weighting + control variates."""
        if client_ids is None:
            client_ids = list(range(len(client_updates)))

        total = sum(dataset_sizes)
        weights = np.array(dataset_sizes) / max(total, 1)

        global_state = self.global_model.state_dict()
        new_state = OrderedDict()

        for name in global_state:
            delta = torch.zeros_like(global_state[name], dtype=torch.float32)
            for update, w in zip(client_updates, weights):
                if name in update:
                    delta += w * update[name].float()
            new_state[name] = (
                global_state[name].float() + self.server_lr * delta
            ).to(global_state[name].dtype)

        self.global_model.load_state_dict(new_state)

        # Update global control
        for name in self.global_control:
            self.global_control[name] = torch.zeros_like(self.global_control[name])
            for cid, w in zip(client_ids, weights):
                self.global_control[name] += w * self.client_controls[cid][name]

        self.round += 1
        return new_state

    def get_global_state(self):
        return copy.deepcopy(self.global_model.state_dict())

    def get_control_variate(self, client_id):
        return (
            copy.deepcopy(self.client_controls[client_id]),
            copy.deepcopy(self.global_control),
        )

    def update_client_control(self, client_id, new_control):
        self.client_controls[client_id] = copy.deepcopy(new_control)
