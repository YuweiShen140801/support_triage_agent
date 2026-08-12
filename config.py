"""Central configuration. Every tunable lives here, not scattered in code."""
import os

ROOT = os.path.dirname(os.path.abspath(__file__))

MODEL = os.environ.get("AGENT_MODEL", "claude-sonnet-4-6")

# Reliability
RETRY_MAX_ATTEMPTS = int(os.environ.get("RETRY_MAX_ATTEMPTS", 4))
RETRY_BASE_DELAY_S = float(os.environ.get("RETRY_BASE_DELAY_S", 0.5))
BREAKER_FAILURE_THRESHOLD = int(os.environ.get("BREAKER_FAILURE_THRESHOLD", 5))
BREAKER_RECOVERY_S = float(os.environ.get("BREAKER_RECOVERY_S", 30))

# Cost control
BUDGET_USD_PER_RUN = float(os.environ.get("BUDGET_USD_PER_RUN", 0.50))
CACHE_TTL_S = float(os.environ.get("CACHE_TTL_S", 3600))
CACHE_SEMANTIC = os.environ.get("CACHE_SEMANTIC", "false").lower() == "true"
CACHE_SIMILARITY_THRESHOLD = float(os.environ.get("CACHE_SIMILARITY_THRESHOLD", 0.95))

# Agent
MAX_TOOL_ITERATIONS = int(os.environ.get("MAX_TOOL_ITERATIONS", 5))
MAX_CRITIQUE_ROUNDS = int(os.environ.get("MAX_CRITIQUE_ROUNDS", 1))

# Retrieval — alpha=1.0 (BM25 only) is the measured optimum; see
# eval/run_retrieval_eval.py alpha sweep before changing this.
RETRIEVAL_ALPHA = float(os.environ.get("RETRIEVAL_ALPHA", 1.0))
RETRIEVAL_TOP_K = int(os.environ.get("RETRIEVAL_TOP_K", 3))

# Paths
KB_DIR = os.path.join(ROOT, "data", "knowledge_base")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
TRACE_LOG = os.path.join(ROOT, "logs", "traces.ndjson")

MCP_TICKET_SERVER = "mcp_integration.servers.ticket_server"
