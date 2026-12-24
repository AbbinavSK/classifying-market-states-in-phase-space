"""Every parameter and path of the pipeline. Nothing is set anywhere else."""

import os
from math import ceil

# ---------------------------------------------------------------- paths
ROOT = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(ROOT, "data", "raw")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
RESULTS_DIR = os.path.join(ROOT, "results")
COMPARE_DIR = os.path.join(RESULTS_DIR, "compare")
REPORTS_DIR = os.path.join(ROOT, "reports")
# the Yahoo lookups of an interrupted AI download, reused by the next run
AI_LOOKUPS = os.path.join(ROOT, "outputs", "ai_lookups.pkl")
# hashed into params.json: every stage stops when one has changed
CACHE_SOURCES = ["src/data.py", "src/eigen.py", "src/features.py"]


def processed_dir(market, scale):
    return os.path.join(PROCESSED_DIR, market, scale)


def results_dir(market, scale):
    return os.path.join(RESULTS_DIR, market, scale)


# ---------------------------------------------------------------- data
DATA_START = "2001-01-01"  # the period src/download.py asks for; the last day is included
DATA_END = "2026-11-30"
MARKETS = {
    "SP500": {"prices": "SP500_ClosingPrice_347.csv"},
    # 8 days into its file, so its epochs are S&P 500 epochs
    "AI": {"prices": "AI_ClosingPrice_100.csv", "first date": "2021-01-14"},
}
INDEX_FILE = "Index_Close.csv"  # ^GSPC, which dates the market conditions of every market
INDEX_START = "1995-01-03"  # a year before the dot-com era, so the running peak has history
VIX_FILE = "VIX.csv"  # daily VIX closes, for validation only
VIX_CRISIS = 30  # an epoch is a VIX crisis when the VIX close on its last trading day is above this
VALIDATION_MARKETS = ["SP500"]  # validation.csv and the VIX validation of Part 4
AI_DATA_START = "2021-01-04"  # the first trading day of the AI panel
AI_CAP_DATE = "2020-12-31"  # the AI basket is fixed on this day; its month's dollar volume ranks
AI_PREFILTER_CAP = 1e9  # a candidate below today's cap is not looked up (saves Yahoo calls)
AI_PREFILTER_IPO = 2020  # a candidate listed after this year is not looked up
AI_TIERS = {
    "CORE": ["Semiconductors", "Semiconductor Equipment & Materials"],
    "GROWTH": [
        "Communication Equipment",
        "Computer Hardware",
        "Electronic Components",
        "Electrical Equipment & Parts",
        "Utilities - Independent Power Producers",
    ],
    "SOFTWARE": ["Software - Infrastructure"],
}
AI_PLATFORMS = ["MSFT", "GOOGL", "AMZN", "META", "ORCL", "IBM"]  # CORE whatever their industry
AI_N = 100  # by mean daily dollar volume in the month of AI_CAP_DATE
# Yahoo's industry of today; Yahoo has survivors only
TECH_INDUSTRIES = [
    "Software - Application",
    "Software - Infrastructure",
    "Information Technology Services",
    "Semiconductors",
    "Semiconductor Equipment & Materials",
    "Communication Equipment",
    "Computer Hardware",
    "Consumer Electronics",
    "Electronic Components",
    "Electronics & Computer Distribution",
    "Scientific & Technical Instruments",
    "Solar",
    "Internet Content & Information",
    "Internet Retail",
    "Telecom Services",
    "Electronic Gaming & Multimedia",
]
TECH_N = 100  # by mean daily dollar volume in the calendar month before the era
TECH_ERAS = {"TECH_DOTCOM": ("1996-01-02", "2002-12-31")}
TECH_PREFILTER_IPO = {"TECH_DOTCOM": 1995}  # a candidate listed after this year is not looked up
# the Yahoo lookups of an interrupted tech download, reused by the next run
TECH_LOOKUPS = os.path.join(ROOT, "outputs", "tech_lookups.pkl")
MARKETS["TECH_DOTCOM"] = {"prices": f"TECH_DOTCOM_ClosingPrice_{TECH_N}.csv"}
BUBBLE_MARKETS = ["TECH_DOTCOM", "AI"]  # the dot-com bubble against the AI boom

# ---------------------------------------------------------------- scales
# epoch length M and shift in trading days, both at the 22/5 overlap ratio
SCALES = {"1M": (22, 5), "1Q": (66, 15)}
CLIP = 1e-8  # x and y are clipped here before log10


def block_length(scale):
    # 5 x the epochs one window spans
    M, shift = SCALES[scale]
    return 5 * ceil(M / shift)


def k_max(n_epochs):
    return min(8, n_epochs // 15)


# ---------------------------------------------------------------- features
CORR_THRESHOLD = 0.65  # pairs this correlated join the spanning tree
# the reference papers' features (Samal et al. 2021, Kulkarni et al. 2024)
FEATURES = [
    "Index_Returns",
    "mu",
    "GARCH_Volatility",
    "Markowitz_Risk",
    "Network_Entropy",
    "Communication_Efficiency",
    "Forman_Ricci_Edge",
    "Persistent_Entropy",
    "L1-norm",
    "L2-norm",
]
# they track x and y, which is meant
EIGEN_FEATURES = ["Hm", "Hgr"]
MAIN_FEATURES = FEATURES + EIGEN_FEATURES
# "mu" is the comparator: every algorithm and k fitted on mu alone
FEATURE_SETS = {"main": MAIN_FEATURES, "mu": ["mu"]}

# ---------------------------------------------------------------- Part 4: states
PCA_VARIANCE = 0.95  # the share of variance the principal components keep
ALGORITHMS = ["kmeans", "gmm", "hmm"]
K_VALUES = [2, 3, 4]
RANDOM_STATE = 42  # GaussianMixture and KMeans; bootstrap resample b is seeded with b
KMEANS_N_INIT = 10
GMM_N_INIT = 10
HMM_N_ITER = 200  # EM iterations per HMM fit
HMM_N_SEEDS = 10  # seeds 0 ... HMM_N_SEEDS-1, the highest log-likelihood kept
K_RULE_BIC = 10  # the smallest k within this of the minimum BIC
B_F1 = 1000  # resamples of the main minus mu intervals
SEED_REPEATS = 10  # repeat r: random_state r, HMM seeds from (r+1) x HMM_N_SEEDS
TRANSITION_STEPS = [1, 5]  # 5 is the next window that shares no days
OOS_FIRST_YEAR = 2018  # walk-forward: refitted before each calendar year from this one
OOS_SPLIT_DATE = "2018-01-01"  # and once before this date

# ---------------------------------------------------------------- Part 5: market conditions and trajectories
# a crisis when any day of the window is, else the condition of more than half of its days, else unclassified
CONDITIONS = ["normal", "bubble", "crisis", "recovery", "unclassified"]
CRISIS_DRAWDOWN = 0.15  # below the running peak, or in a recovery below the highs since its trough (nested)
BUBBLE_MONTHS = 12  # the run-up into a crisis peak (not a nested one) ...
BUBBLE_RISE = 0.15  # ... when the index rose at least this much over it (dated with hindsight)
TRAJECTORY_CELL = "gmm"  # the main cell of Parts 5 to 7, chosen after the first results
TRAJECTORY_K = 3
PATH_STEP = 5  # windows that share no days
B_PERIODS = 1000  # resamples of the crisis state's share and stay
BENCHMARK_MIN_COUNT = 10  # a paired interval is uninformative below this denominator ...
BENCHMARK_MIN_VALID = 0.95  # ... or this share of resamples defining both ratios, or with no width

# ---------------------------------------------------------------- Part 6: the risk score
GRANGER_MAX_LAG = 4  # in steps of the series thinned at PATH_STEP

# ---------------------------------------------------------------- section 7: the AI subsystem
SUBSYSTEM = "AI"  # against SUBSYSTEM_MARKET on their shared epochs
SUBSYSTEM_MARKET = "SP500"
