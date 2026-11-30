from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Config:
    seed: int = 42

    # --- benchmark data: SentNoB (noisy Bangla comments; 0 neutral, 1 positive, 2 negative), official splits ---
    local_dirs: list = field(default_factory=lambda: ["/kaggle/input"])   # Train.csv / Val.csv / Test.csv anywhere here
    hf_repo: str = "khondoker/SentNoB"
    labels: tuple = ("neutral", "positive", "negative")
    normalize: bool = True

    # --- features: sentence embeddings (cached in the bucket) ---
    embedder: str = "intfloat/multilingual-e5-base"
    embed_batch: int = 64

    # --- active-learning simulation (modAL) ---
    strategies: tuple = ("random", "least_confidence", "margin", "entropy", "ranked_batch")
    seeds: int = 5
    init_labels: int = 20                  # stratified random start
    batch: int = 20                        # labels added per round
    budget: int = 1000                     # labels at the end
    C: float = 2.0                         # logistic regression inverse regularisation
    targets: tuple = (0.90, 0.95)          # "labels needed to reach 90 % / 95 % of the full-data macro-F1"

    # --- outputs ---
    work_dir: str = "/kaggle/working/annotator"
    hub_model_repo: str = ""               # e.g. "your-hf-user/bangla-sentiment-active-learning"
    hub_space_repo: str = ""               # e.g. "your-hf-user/bangla-smart-annotator"  (Streamlit Space)
    hf_token_secret: str = "HF_TOKEN"

    # --- caches in your GCS bucket (embeddings, finished simulation runs) -> resume after a crash ---
    project_id: str = ""
    bucket: str = ""
    bucket_location: str = "US"
    gcs_prefix: str = "active-learning"
    run_name: str = "main"
    local_store: str = ""

    def to_dict(self):
        return asdict(self)
