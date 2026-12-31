"""Observability service for tracking retrieval analytics and metrics."""

import json
import logging
from datetime import datetime, timezone
from typing import Any

from app.config.settings import settings

logger = logging.getLogger(__name__)

# Log file configuration
LOGS_DIR = settings.base_dir / "logs"
RETRIEVAL_LOG_FILE = LOGS_DIR / "retrieval_logs.json"
MAX_LOG_FILE_SIZE_MB = 100  # Max size before warning


class RetrievalLog:
    """Represents a single retrieval event."""

    def __init__(
        self,
        query: str,
        retrieval_type: str = "semantic",
        retrieved_chunks: int = 0,
        similarity: float = 0.0,
        latency_ms: int = 0,
        answer_generated: bool = False,
        citations: int = 0,
        refused: bool = False,
    ):
        """Initialize a retrieval log entry.

        Args:
            query: The user's question
            retrieval_type: Retrieval method used (semantic, semantic+llm, etc.)
            retrieved_chunks: Number of chunks retrieved
            similarity: Embedding similarity of the top result
            latency_ms: Time taken for entire operation in milliseconds
            answer_generated: Whether an answer was successfully generated
            citations: Number of citations in final response
            refused: Whether the reply was "I don't know" rather than an answer
        """
        self.timestamp = datetime.now(timezone.utc).isoformat()
        self.query = query
        self.retrieval_type = retrieval_type
        self.retrieved_chunks = retrieved_chunks
        self.similarity = round(similarity, 3)
        self.latency_ms = int(latency_ms)
        self.answer_generated = answer_generated
        self.citations = citations
        self.refused = refused

    def to_dict(self) -> dict[str, Any]:
        """Convert log entry to dictionary."""
        return {
            "timestamp": self.timestamp,
            "query": self.query,
            "retrieval_type": self.retrieval_type,
            "retrieved_chunks": self.retrieved_chunks,
            "similarity": self.similarity,
            "latency_ms": self.latency_ms,
            "answer_generated": self.answer_generated,
            "citations": self.citations,
            "refused": self.refused,
        }


class ObservabilityService:
    """Service for tracking and storing retrieval analytics."""

    @staticmethod
    def _check_log_file_size() -> bool:
        """Check if log file exceeds max size."""
        if not RETRIEVAL_LOG_FILE.exists():
            return True

        try:
            size_mb = RETRIEVAL_LOG_FILE.stat().st_size / (1024 * 1024)
            if size_mb > MAX_LOG_FILE_SIZE_MB:
                logger.warning(
                    f"Retrieval log file size ({size_mb:.1f}MB) exceeds "
                    f"limit ({MAX_LOG_FILE_SIZE_MB}MB). Consider archiving."
                )
            return True
        except Exception as e:
            logger.warning(f"Failed to check log file size: {e}")
            return True

    @staticmethod
    def write_log(log_entry: RetrievalLog) -> bool:
        """Write a retrieval log entry to file.

        Args:
            log_entry: RetrievalLog object to write

        Returns:
            True if successful, False otherwise
        """
        try:
            RETRIEVAL_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
            ObservabilityService._check_log_file_size()

            # Append to JSON Lines format (one JSON object per line)
            with open(RETRIEVAL_LOG_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_entry.to_dict()) + "\n")

            return True
        except Exception as e:
            logger.error(f"Failed to write retrieval log: {e}")
            return False

    @staticmethod
    def track_query(
        query: str,
        retrieval_type: str = "semantic",
        retrieved_chunks: int = 0,
        similarity: float = 0.0,
        latency_ms: int = 0,
        answer_generated: bool = False,
        citations: int = 0,
        refused: bool = False,
    ) -> bool:
        """Track a query and its retrieval metrics.

        Args:
            query: User's question
            retrieval_type: Method used (semantic, semantic+llm, etc.)
            retrieved_chunks: Number of chunks retrieved
            similarity: Embedding similarity of the top result
            latency_ms: Operation latency in milliseconds
            answer_generated: Whether answer was generated
            citations: Number of citations
            refused: Whether the reply was "I don't know" rather than an answer

        Returns:
            True if successfully logged
        """
        log_entry = RetrievalLog(
            query=query,
            retrieval_type=retrieval_type,
            retrieved_chunks=retrieved_chunks,
            similarity=similarity,
            latency_ms=latency_ms,
            answer_generated=answer_generated,
            citations=citations,
            refused=refused,
        )

        success = ObservabilityService.write_log(log_entry)

        if success:
            logger.debug(
                f"Tracked query: {query[:50]}... (latency: {latency_ms}ms, "
                f"similarity: {similarity:.3f})"
            )

        return success

    @staticmethod
    def read_all_logs() -> list[dict[str, Any]]:
        """Read all retrieval logs from file.

        Returns:
            List of log dictionaries, empty list if file doesn't exist
        """
        if not RETRIEVAL_LOG_FILE.exists():
            return []

        logs: list[dict[str, Any]] = []

        try:
            with open(RETRIEVAL_LOG_FILE, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        logs.append(json.loads(line))
                    except json.JSONDecodeError:
                        logger.warning(f"Skipping malformed log line: {line[:100]}")
                        continue
        except Exception as e:
            logger.error(f"Failed to read retrieval logs: {e}")

        return logs

    @staticmethod
    def get_metrics() -> dict[str, Any]:
        """Calculate overall metrics from all logs.

        Returns:
            Dictionary with aggregated metrics
        """
        logs = ObservabilityService.read_all_logs()

        if not logs:
            return {
                "total_queries": 0,
                "avg_latency_ms": 0.0,
                "avg_similarity": 0.0,
                "successful_answers": 0,
                "refused_answers": 0,
                "failed_answers": 0,
                "success_rate": 0.0,
                "top_retrieval_method": "N/A",
                "avg_retrieved_chunks": 0.0,
                "avg_citations": 0.0,
            }

        total = len(logs)
        refused = sum(1 for log in logs if log.get("refused", False))
        successful = sum(1 for log in logs if log.get("answer_generated", False) and not log.get("refused", False))

        retrieval_methods = {}
        latencies = []
        similarities = []
        chunks_list = []
        citations_list = []

        for log in logs:
            latencies.append(log.get("latency_ms", 0))
            similarities.append(log.get("similarity", 0.0))
            chunks_list.append(log.get("retrieved_chunks", 0))
            citations_list.append(log.get("citations", 0))

            method = log.get("retrieval_type", "unknown")
            retrieval_methods[method] = retrieval_methods.get(method, 0) + 1

        # Find most common retrieval method
        top_method = max(retrieval_methods, key=retrieval_methods.get) if retrieval_methods else "N/A"

        return {
            "total_queries": total,
            "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            "avg_similarity": round(sum(similarities) / len(similarities), 3) if similarities else 0.0,
            "successful_answers": successful,
            "refused_answers": refused,
            "failed_answers": total - successful - refused,
            "success_rate": round((successful / total * 100), 1) if total > 0 else 0.0,
            "top_retrieval_method": top_method,
            "avg_retrieved_chunks": round(sum(chunks_list) / len(chunks_list), 2) if chunks_list else 0.0,
            "avg_citations": round(sum(citations_list) / len(citations_list), 2) if citations_list else 0.0,
            "retrieval_methods": retrieval_methods,
        }

    @staticmethod
    def calculate_average_latency() -> float:
        """Calculate average latency across all queries.

        Returns:
            Average latency in milliseconds
        """
        logs = ObservabilityService.read_all_logs()
        if not logs:
            return 0.0

        latencies = [log.get("latency_ms", 0) for log in logs]
        return round(sum(latencies) / len(latencies), 2)

    @staticmethod
    def calculate_average_similarity() -> float:
        """Calculate average similarity across all queries.

        Returns:
            Average similarity (0.0-1.0)
        """
        logs = ObservabilityService.read_all_logs()
        if not logs:
            return 0.0

        similarities = [log.get("similarity", 0.0) for log in logs]
        return round(sum(similarities) / len(similarities), 3)

    @staticmethod
    def get_recent_queries(limit: int = 10) -> list[dict[str, Any]]:
        """Get most recent query logs.

        Args:
            limit: Maximum number of recent queries to return

        Returns:
            List of recent log entries
        """
        logs = ObservabilityService.read_all_logs()
        return logs[-limit:] if logs else []

    @staticmethod
    def clear_logs() -> bool:
        """Clear all logs (useful for testing).

        Returns:
            True if successful
        """
        try:
            if RETRIEVAL_LOG_FILE.exists():
                RETRIEVAL_LOG_FILE.unlink()
            return True
        except Exception as e:
            logger.error(f"Failed to clear logs: {e}")
            return False
