"""Modular Factored-Slot Sparse-MoE World Models & Multi-Task TC-SIGReg."""

from .datasets import (
    DEFAULT_DATASET_DIR,
    DEFAULT_STATS_JSON,
    TASK_DEFAULT_DATASETS,
    MultiTaskBalancedBatchIterator,
    OraclePushTWindowDataset,
    PixelJEPAWindowDataset,
    load_pusht_10d_stats,
    normalize_tensor,
    raw7_to_canonical10,
)
from .losses import TCSIGReg, expert_orthogonality_loss, sparse_gate_loss
from .reservoir import ResidualReservoir, TransitionReplayBuffer, temporal_residuals
from .oracle_models import (
    FactoredOraclePredictor,
    load_oracle_checkpoint,
    save_oracle_checkpoint,
)
from .pixel_models import (
    FactoredPixelEncoder,
    FactoredPixelJEPA,
    load_modular_jepa,
    save_modular_jepa,
)
from .predictors import (
    FactoredConditionalBlock,
    FactoredSlotPredictor,
    FactoredSparseAttention,
    StateSwitchedMoEFFN,
)
from .tg_datasets import (
    DOMAIN_BASE_DATASET,
    TASK_DOMAIN,
    TASK_H5_FILES,
    TRACK_SPECS,
    AnchorPixelWindowDataset,
    compute_domain_action_stats,
    get_eval_episode_ids,
)
from .tg_losses import (
    chord_smoothness_loss,
    compute_chord,
    compute_dynamic_share,
    safeguarded_ec_svreg,
    slow_svreg_loss,
    svreg,
)
from .tg_memory import GaugeAnchorReplayBuffer
from .tg_model import BNFreeGroupNormEncoder, TGJEPA, load_tg_jepa, save_tg_jepa

__all__ = [
    "DEFAULT_DATASET_DIR",
    "DEFAULT_STATS_JSON",
    "TASK_DEFAULT_DATASETS",
    "MultiTaskBalancedBatchIterator",
    "OraclePushTWindowDataset",
    "PixelJEPAWindowDataset",
    "load_pusht_10d_stats",
    "normalize_tensor",
    "raw7_to_canonical10",
    "TCSIGReg",
    "ResidualReservoir",
    "TransitionReplayBuffer",
    "temporal_residuals",
    "expert_orthogonality_loss",
    "sparse_gate_loss",
    "FactoredOraclePredictor",
    "load_oracle_checkpoint",
    "save_oracle_checkpoint",
    "FactoredPixelEncoder",
    "FactoredPixelJEPA",
    "load_modular_jepa",
    "save_modular_jepa",
    "FactoredConditionalBlock",
    "FactoredSlotPredictor",
    "FactoredSparseAttention",
    "StateSwitchedMoEFFN",
]
