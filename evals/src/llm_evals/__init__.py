"""llm-evals: text-to-SQL execution accuracy, LLM-as-a-judge, judge calibration and run comparison."""
from . import agreement, bias, compare, judge, sql
from .runner import evaluate_sql_predictions, read_jsonl, summarise, summary_markdown, write_jsonl

__version__ = "0.1.0"
__all__ = ["agreement", "bias", "compare", "judge", "sql", "evaluate_sql_predictions", "read_jsonl", "summarise",
           "summary_markdown", "write_jsonl"]
