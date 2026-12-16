from pathlib import Path

# Project paths (resolved relative to EDA/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT.parent / "datasets"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"

# NetFlow v3 dataset registry
DATASETS = {
    "NF-CICIDS2018-v3": {
        "data": DATA_DIR / "NF-CICIDS2018-v3" / "data" / "NF-CICIDS2018-v3.csv",
        "features": DATA_DIR / "NF-CICIDS2018-v3" / "data" / "NetFlow_v3_Features.csv",
    },
    "NF-BoT-IoT-v3": {
        "data": DATA_DIR / "NF-BoT-IoT-v3" / "data" / "NF-BoT-IoT-v3.csv",
        "features": DATA_DIR / "NF-BoT-IoT-v3" / "data" / "NetFlow_v3_Features.csv",
    },
    "NF-UNSW-NB15-v3": {
        "data": DATA_DIR / "NF-UNSW-NB15-v3" / "data" / "NF-UNSW-NB15-v3.csv",
        "features": DATA_DIR / "NF-UNSW-NB15-v3" / "data" / "NetFlow_v3_Features.csv",
    },
    "NF-ToN-IoT-v3": {
        "data": DATA_DIR / "NF-ToN-IoT-v3" / "data" / "NF-ToN-IoT-v3.csv",
        "features": DATA_DIR / "NF-ToN-IoT-v3" / "data" / "NetFlow_v3_Features.csv",
    },
}

# ---------------------------------------------------------------------------
# Exhaustive NetFlow v3 column categorization (55 columns total)
# Every column in the CSV must appear in EXACTLY ONE group below.
# ---------------------------------------------------------------------------

# 1. Target labels (2)
LABEL_COLS = [
    "Label",
    "Attack",
]

# 2. Flow identifiers (2) - never use directly as model features
ID_COLS = [
    "IPV4_SRC_ADDR",
    "IPV4_DST_ADDR",
]

# 3. Timestamps (2) - use for chronological sorting & windowing only
TIMESTAMP_COLS = [
    "FLOW_START_MILLISECONDS",
    "FLOW_END_MILLISECONDS",
]

# 4. Environment / testbed-specific artifacts (6) - high cross-dataset shortcut risk
ARTIFACT_COLS = [
    "L4_SRC_PORT",
    "L4_DST_PORT",
    "L7_PROTO",
    "MIN_TTL",
    "MAX_TTL",
    "DNS_QUERY_ID",
]

# 5. Core behavioral features (35) - candidate domain-general features
PROTOCOL_AND_FLAGS_COLS = [
    "PROTOCOL",
    "TCP_FLAGS",
    "CLIENT_TCP_FLAGS",
    "SERVER_TCP_FLAGS",
    "TCP_WIN_MAX_IN",
    "TCP_WIN_MAX_OUT",
    "ICMP_TYPE",
    "ICMP_IPV4_TYPE",
    "DNS_QUERY_TYPE",
    "DNS_TTL_ANSWER",
    "FTP_COMMAND_RET_CODE",
]

VOLUME_AND_THROUGHPUT_COLS = [
    "IN_BYTES",
    "OUT_BYTES",
    "IN_PKTS",
    "OUT_PKTS",
    "FLOW_DURATION_MILLISECONDS",
    "DURATION_IN",
    "DURATION_OUT",
    "SRC_TO_DST_SECOND_BYTES",
    "DST_TO_SRC_SECOND_BYTES",
    "SRC_TO_DST_AVG_THROUGHPUT",
    "DST_TO_SRC_AVG_THROUGHPUT",
]

RETRANSMISSION_COLS = [
    "RETRANSMITTED_IN_BYTES",
    "RETRANSMITTED_IN_PKTS",
    "RETRANSMITTED_OUT_BYTES",
    "RETRANSMITTED_OUT_PKTS",
]

PACKET_SIZE_COLS = [
    "LONGEST_FLOW_PKT",
    "SHORTEST_FLOW_PKT",
    "MIN_IP_PKT_LEN",
    "MAX_IP_PKT_LEN",
    "NUM_PKTS_UP_TO_128_BYTES",
    "NUM_PKTS_128_TO_256_BYTES",
    "NUM_PKTS_256_TO_512_BYTES",
    "NUM_PKTS_512_TO_1024_BYTES",
    "NUM_PKTS_1024_TO_1514_BYTES",
]

# 6. NetFlow v3 inter-arrival time (IAT) features (8)
V3_IAT_COLS = [
    "SRC_TO_DST_IAT_MIN",
    "SRC_TO_DST_IAT_MAX",
    "SRC_TO_DST_IAT_AVG",
    "SRC_TO_DST_IAT_STDDEV",
    "DST_TO_SRC_IAT_MIN",
    "DST_TO_SRC_IAT_MAX",
    "DST_TO_SRC_IAT_AVG",
    "DST_TO_SRC_IAT_STDDEV",
]

CORE_BEHAVIORAL_COLS = (
    PROTOCOL_AND_FLAGS_COLS
    + VOLUME_AND_THROUGHPUT_COLS
    + RETRANSMISSION_COLS
    + PACKET_SIZE_COLS
)

# All candidate modeling features (excludes labels, IDs, timestamps, and artifacts)
MODEL_FEATURE_COLS = CORE_BEHAVIORAL_COLS + V3_IAT_COLS

# Complete group registry for exhaustive verification
COLUMN_GROUPS = {
    "LABEL_COLS": LABEL_COLS,
    "ID_COLS": ID_COLS,
    "TIMESTAMP_COLS": TIMESTAMP_COLS,
    "ARTIFACT_COLS": ARTIFACT_COLS,
    "PROTOCOL_AND_FLAGS_COLS": PROTOCOL_AND_FLAGS_COLS,
    "VOLUME_AND_THROUGHPUT_COLS": VOLUME_AND_THROUGHPUT_COLS,
    "RETRANSMISSION_COLS": RETRANSMISSION_COLS,
    "PACKET_SIZE_COLS": PACKET_SIZE_COLS,
    "V3_IAT_COLS": V3_IAT_COLS,
}

# Default chunk size for streaming large CSVs
DEFAULT_CHUNK_SIZE = 500_000

# All 49 numeric features (tested equally in the empirical feature audit)
ALL_NUMERIC_COLS = ARTIFACT_COLS + CORE_BEHAVIORAL_COLS + V3_IAT_COLS

# Default source vs blind target split (keeps target locked out of feature EDA)
SOURCE_DATASETS = [
    "NF-CICIDS2018-v3",
    "NF-UNSW-NB15-v3",
    "NF-BoT-IoT-v3",
]
BLIND_TARGET_DATASET = "NF-ToN-IoT-v3"

# ---------------------------------------------------------------------------
# Canonical attack-family mapping (derived from outputs/tables/attack_distribution.csv)
# Note: Keeps exact original spelling/casing (e.g., "Infilteration", "Backdoor").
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

CANONICAL_ATTACK_MAP = {
    # Benign
    "Benign": "Benign",
    # DoS / DDoS (present in all 4 datasets)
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
    # Scanning / Reconnaissance
    "Reconnaissance": "Scanning/Recon",
    "scanning": "Scanning/Recon",
    # Brute Force / Password attacks
    "FTP-BruteForce": "BruteForce",
    "SSH-Bruteforce": "BruteForce",
    "Brute_Force_-Web": "BruteForce",
    "password": "BruteForce",
    # Web / Injection
    "Brute_Force_-XSS": "Web/Injection",
    "SQL_Injection": "Web/Injection",
    "xss": "Web/Injection",
    "injection": "Web/Injection",
    # Backdoor / Bot / Persistence
    "Bot": "Backdoor/Bot",
    "Infilteration": "Backdoor/Bot",
    "Backdoor": "Backdoor/Bot",
    # Dataset-specific / unique / harder-to-align classes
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
