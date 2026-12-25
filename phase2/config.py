import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (override via AMCL_DATA_DIR / AMCL_OUT_DIR in Colab or WSL)
# ---------------------------------------------------------------------------
PHASE2_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PHASE2_DIR.parent

DATA_DIR = Path(os.environ.get("AMCL_DATA_DIR", str(PROJECT_ROOT / "datasets")))
OUTPUT_DIR = Path(os.environ.get("AMCL_OUT_DIR", str(PHASE2_DIR / "outputs")))
PARQUET_DIR = OUTPUT_DIR / "parquet"
ARTIFACTS_DIR = OUTPUT_DIR / "artifacts"
CHECKPOINTS_DIR = OUTPUT_DIR / "checkpoints"
RESULTS_DIR = OUTPUT_DIR / "results"
PLOTS_DIR = OUTPUT_DIR / "plots"

DATASETS = {
    "NF-CICIDS2018-v3": DATA_DIR / "NF-CICIDS2018-v3" / "data" / "NF-CICIDS2018-v3.csv",
    "NF-UNSW-NB15-v3": DATA_DIR / "NF-UNSW-NB15-v3" / "data" / "NF-UNSW-NB15-v3.csv",
    "NF-BoT-IoT-v3": DATA_DIR / "NF-BoT-IoT-v3" / "data" / "NF-BoT-IoT-v3.csv",
    "NF-ToN-IoT-v3": DATA_DIR / "NF-ToN-IoT-v3" / "data" / "NF-ToN-IoT-v3.csv",
}

SOURCE_DATASETS = [
    "NF-CICIDS2018-v3",
    "NF-UNSW-NB15-v3",
    "NF-BoT-IoT-v3",
]
BLIND_TARGET_DATASET = "NF-ToN-IoT-v3"

SEEDS = [42, 123, 2026]

# ---------------------------------------------------------------------------
# Temporal hygiene & splitting constants (from EDA Findings 3, 7, 9, 15)
# ---------------------------------------------------------------------------
SESSION_GAP_MS = 60_000   # 60s idle gap resets rolling buffers
PURGE_MS = 120_000        # 120s purge buffer around 70/30 split boundary
WIN_5S_MS = 5_000
WIN_60S_MS = 60_000
K_NEIGHBORS = 16
MAX_NEIGHBOR_AGE_MS = 60_000

# Train-only caps to prevent BoT-IoT / clone dominance
BOT_IOT_TRAIN_CAP_PER_ATTACK = 50_000
MAX_TRAIN_DUP_REPEATS = 5_000

# ---------------------------------------------------------------------------
# Exact Vetted 42-Feature Schema
# ---------------------------------------------------------------------------
DROP_COLS = [
    "IPV4_SRC_ADDR",
    "IPV4_DST_ADDR",
    "FLOW_START_MILLISECONDS",
    "FLOW_END_MILLISECONDS",
    "L4_SRC_PORT",
    "L4_DST_PORT",
    "MIN_TTL",
    "MAX_TTL",
    "L7_PROTO",
    "ICMP_TYPE",
    "ICMP_IPV4_TYPE",
    "TCP_WIN_MAX_IN",
    "TCP_WIN_MAX_OUT",
    "PROTOCOL",
    "TCP_FLAGS",
    "CLIENT_TCP_FLAGS",
    "FTP_COMMAND_RET_CODE",
    "DNS_QUERY_ID",
    "DNS_QUERY_TYPE",
    "DNS_TTL_ANSWER",
    "SRC_TO_DST_IAT_MIN",
]

BINARY_FLAG_PROTO_COLS = [
    "is_tcp",
    "is_udp",
    "flag_syn",
    "flag_ack",
]

CONTINUOUS_FLOW_COLS = [
    "DST_TO_SRC_IAT_AVG",
    "DST_TO_SRC_IAT_MAX",
    "DST_TO_SRC_IAT_STDDEV",
    "SRC_TO_DST_IAT_AVG",
    "SRC_TO_DST_IAT_MAX",
    "SRC_TO_DST_IAT_STDDEV",
    "DURATION_IN",
    "DURATION_OUT",
    "FLOW_DURATION_MILLISECONDS",
    "IN_BYTES",
    "OUT_BYTES",
    "IN_PKTS",
    "OUT_PKTS",
    "SRC_TO_DST_SECOND_BYTES",
    "DST_TO_SRC_SECOND_BYTES",
    "LONGEST_FLOW_PKT",
    "SHORTEST_FLOW_PKT",
    "MIN_IP_PKT_LEN",
    "MAX_IP_PKT_LEN",
    "RETRANSMITTED_IN_BYTES",
    "RETRANSMITTED_IN_PKTS",
    "RETRANSMITTED_OUT_BYTES",
    "RETRANSMITTED_OUT_PKTS",
    "NUM_PKTS_UP_TO_128_BYTES",
    "NUM_PKTS_128_TO_256_BYTES",
    "NUM_PKTS_256_TO_512_BYTES",
    "NUM_PKTS_512_TO_1024_BYTES",
    "NUM_PKTS_1024_TO_1514_BYTES",
]

SINGLE_FLOW_COLS = BINARY_FLAG_PROTO_COLS + CONTINUOUS_FLOW_COLS  # 32

CAUSAL_CONTEXT_COLS = [
    "dst_5s_iat_stddev_mean",
    "dst_5s_unique_dst_port_ratio",
    "dst_5s_dt_cv",
    "dst_5s_log_flow_count",
    "dst_5s_syn_ratio",
    "dst_60s_dt_cv",
    "dst_60s_unique_dst_port_ratio",
    "dst_60s_log_flow_count",
    "dst_60s_syn_ratio",
    "dst_60s_ack_ratio",
]  # 10

ALL_MODEL_COLS = SINGLE_FLOW_COLS + CAUSAL_CONTEXT_COLS  # 42

# Heavy-tailed non-negative columns transformed with log1p before RobustScaler
LOG1P_COLS = list(CONTINUOUS_FLOW_COLS)
SCALED_CLIP = (-10.0, 10.0)

# Raw CSV columns required during causal feature engineering
RAW_READ_COLS = [
    "IPV4_DST_ADDR",
    "L4_DST_PORT",
    "FLOW_START_MILLISECONDS",
    "FLOW_END_MILLISECONDS",
    "PROTOCOL",
    "TCP_FLAGS",
    "Label",
    "Attack",
] + CONTINUOUS_FLOW_COLS

# ---------------------------------------------------------------------------
# Canonical Attack Families & Zero-Day Protocols
# ---------------------------------------------------------------------------
CANONICAL_FAMILIES = [
    "Benign",
    "DoS/DDoS",
    "Scanning/Recon",
    "BruteForce",
    "Web/Injection",
    "Backdoor/Bot",
    "Dataset-Specific/Other",
]
FAMILY_TO_ID = {fam: idx for idx, fam in enumerate(CANONICAL_FAMILIES)}

CANONICAL_ATTACK_MAP = {
    "Benign": "Benign",
    "DDOS_attack-HOIC": "DoS/DDoS",
    "DDoS_attacks-LOIC-HTTP": "DoS/DDoS",
    "DDOS_attack-LOIC-UDP": "DoS/DDoS",
    "DoS_attacks-SlowHTTPTest": "DoS/DDoS",
    "DoS_attacks-Hulk": "DoS/DDoS",
    "DoS_attacks-GoldenEye": "DoS/DDoS",
    "DoS_attacks-Slowloris": "DoS/DDoS",
    "DoS": "DoS/DDoS",
    "DDoS": "DoS/DDoS",
    "ddos": "DoS/DDoS",
    "dos": "DoS/DDoS",
    "Reconnaissance": "Scanning/Recon",
    "scanning": "Scanning/Recon",
    "FTP-BruteForce": "BruteForce",
    "SSH-Bruteforce": "BruteForce",
    "Brute_Force_-Web": "BruteForce",
    "password": "BruteForce",
    "Brute_Force_-XSS": "Web/Injection",
    "SQL_Injection": "Web/Injection",
    "xss": "Web/Injection",
    "injection": "Web/Injection",
    "Bot": "Backdoor/Bot",
    "Infilteration": "Backdoor/Bot",
    "Backdoor": "Backdoor/Bot",
    "Theft": "Dataset-Specific/Other",
    "Exploits": "Dataset-Specific/Other",
    "Fuzzers": "Dataset-Specific/Other",
    "Generic": "Dataset-Specific/Other",
    "Shellcode": "Dataset-Specific/Other",
    "Analysis": "Dataset-Specific/Other",
    "Worms": "Dataset-Specific/Other",
    "mitm": "Dataset-Specific/Other",
    "ransomware": "Dataset-Specific/Other",
}

Z1_HOLDOUT = {
    ("NF-CICIDS2018-v3", "Brute_Force_-Web"),
    ("NF-CICIDS2018-v3", "Brute_Force_-XSS"),
    ("NF-CICIDS2018-v3", "SQL_Injection"),
    ("NF-CICIDS2018-v3", "Infilteration"),
    ("NF-UNSW-NB15-v3", "Backdoor"),
    ("NF-UNSW-NB15-v3", "Analysis"),
    ("NF-UNSW-NB15-v3", "Shellcode"),
}
Z2_HOLDOUT_FAMILY = "Scanning/Recon"
Z3_HOLDOUT_DATASET = "NF-UNSW-NB15-v3"

# ---------------------------------------------------------------------------
# AMCL-SetProto Hyperparameters
# ---------------------------------------------------------------------------
MODEL_CFG = {
    "flow_in_dim": 32,
    "set_in_dim": 33,
    "ctx_in_dim": 10,
    "flow_dim": 64,
    "set_dim": 64,
    "ctx_dim": 32,
    "embed_dim": 64,
    "num_heads": 4,
    "set_layers": 2,
    "dropout": 0.15,
    "gate_tau": 1.0,
}

MEMORY_CFG = {
    "k_benign": 20,
    "k_attack": 16,
    "lambdas": (0.50, 0.35, 0.15),
    "score_gamma": 5.0,
}

LOSS_CFG = {
    "focal_gamma": 2.0,
    "focal_alpha": 0.25,
    "w_supcon": 0.30,
    "w_coral": 0.10,
    "w_gate_reg": 0.01,
    "supcon_temp": 0.10,
}
