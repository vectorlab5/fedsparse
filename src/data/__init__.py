from .base import SparseTimeSeriesDataset, partition_data, create_federated_loaders
from .ashrae import load_ashrae, get_ashrae_config
from .beijing_aq import load_beijing_aq, get_beijing_config
from .cmapss import load_cmapss, get_cmapss_config
from .ausgrid import load_ausgrid, get_ausgrid_config

DATASET_LOADERS = {
    'ashrae': (load_ashrae, get_ashrae_config),
    'beijing_aq': (load_beijing_aq, get_beijing_config),
    'cmapss': (load_cmapss, get_cmapss_config),
    'ausgrid': (load_ausgrid, get_ausgrid_config),
}

__all__ = [
    'SparseTimeSeriesDataset', 'partition_data', 'create_federated_loaders',
    'load_ashrae', 'load_beijing_aq', 'load_cmapss', 'load_ausgrid',
    'DATASET_LOADERS',
]
