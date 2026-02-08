"""Logging utilities for experiment tracking."""

import os
import csv
import json
from datetime import datetime


class ExperimentLogger:
    """Log metrics to CSV and JSON."""

    def __init__(self, log_dir, experiment_name):
        self.log_dir = os.path.join(log_dir, experiment_name)
        os.makedirs(self.log_dir, exist_ok=True)

        self.csv_path = os.path.join(self.log_dir, 'metrics.csv')
        self.config_path = os.path.join(self.log_dir, 'config.json')
        self.csv_writer = None
        self.csv_file = None

    def log_config(self, config):
        """Save experiment configuration."""
        with open(self.config_path, 'w') as f:
            json.dump(config, f, indent=2, default=str)

    def log_round(self, round_num, metrics):
        """Log metrics for a training round."""
        metrics['round'] = round_num
        metrics['timestamp'] = datetime.now().isoformat()

        if self.csv_file is None:
            self.csv_file = open(self.csv_path, 'w', newline='')
            self.csv_writer = csv.DictWriter(self.csv_file,
                                              fieldnames=metrics.keys())
            self.csv_writer.writeheader()

        self.csv_writer.writerow(metrics)
        self.csv_file.flush()

    def log_final(self, results):
        """Save final results."""
        path = os.path.join(self.log_dir, 'final_results.json')
        with open(path, 'w') as f:
            json.dump(results, f, indent=2, default=str)

    def close(self):
        if self.csv_file:
            self.csv_file.close()
