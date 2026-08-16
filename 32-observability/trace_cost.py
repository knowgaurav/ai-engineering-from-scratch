"""OTel GenAI semantic spans, 3-dimension cost attribution and HTTP 429 budget cut-off.

All spans and integer microdollar amounts are illustrative local fixtures.
"""

from collections import Counter
import json

# (span_id, parent_id, step, model, start_ms, end_ms, in_tok, cached_tok, out_tok, cost_micro_usd, finish_reason)
TRACE_SPANS = [
    ("sp-1", "req-42", "retrieve_tool", "tool/qdrant", 0, 100, 0, 0, 0, 100, "ok"),
    ("sp-2", "req-42", "analyze_logs", "gemini-2.5-flash", 100, 500, 3200, 2400, 280, 1400, "stop"),
    ("sp-3", "req-42", "analyze_metrics", "gemini-2.5-flash", 100, 700, 4100, 2400, 350, 1800, "stop"),
    ("sp-4", "req-42", "synthesize", "gemini-2.5-flash", 700, 1000, 5000, 2400, 420, 2200, "stop"),
]


class BudgetGuard:
    """Checks 3 alert/enforcement levels BEFORE making the next LLM call."""

    def __init__(self, user_24h_limit, feature_limit, step_limit):
        self.user_24h_limit = user_24h_limit
        self.feature_limit = feature_limit
        self.step_limit = step_limit
        self.by_user = Counter()
        self.by_feature = Counter()
        self.by_step = Counter()

    def pre_call_check(self, user_id, feature, step, est_cost):
        if self.by_user[user_id] + est_cost > self.user_24h_limit:
            return 429, f"429 Too Many Requests: user {user_id} 24h budget exceeded"
        if self.by_feature[feature] + est_cost > self.feature_limit:
            return 429, f"429 Too Many Requests: feature {feature} budget exceeded"
        if self.by_step[step] + est_cost > self.step_limit:
            return 429, f"429 Too Many Requests: step {step} spend-rate alert"
        return 200, "allowed"

    def record(self, user_id, feature, step, cost):
        self.by_user[user_id] += cost
        self.by_feature[feature] += cost
        self.by_step[step] += cost


def run_trace(spans, user_id, feature, guard):
    jsonl_records = []
    for sp_id, parent, step, model, start, end, in_tok, cached, out_tok, cost, finish in spans:
        status, note = guard.pre_call_check(user_id, feature, step, cost)
        if status == 429:
            print("BLOCKED BEFORE CALL:", note)
            break
        guard.record(user_id, feature, step, cost)
        span = {
            "trace_id": "req-42",
            "span_id": sp_id,
            "parent_span_id": parent,
            "user_id": user_id,
            "feature_name": feature,
            "step": step,
            "gen_ai.system": "google" if model.startswith("gemini") else "internal",
            "gen_ai.request.model": model,
            "gen_ai.usage.input_tokens": in_tok,
            "gen_ai.usage.cached_input_tokens": cached,
            "gen_ai.usage.output_tokens": out_tok,
            "gen_ai.response.finish_reason": finish,
            "duration_ms": end - start,
            "cost_usd_micro": cost,
        }
        jsonl_records.append(json.dumps(span))
        print(jsonl_records[-1])

    executed = spans[: len(jsonl_records)]
    if executed:
        elapsed = max(s[5] for s in executed) - min(s[4] for s in executed)
        summed = sum(s[5] - s[4] for s in executed)
        print(f"Elapsed critical path: {elapsed} ms (sum of parallel spans: {summed} ms)")
    print("Spend by user:", dict(guard.by_user))
    print("Spend by feature:", dict(guard.by_feature))
    print("Spend by step:", dict(guard.by_step))


if __name__ == "__main__":
    # Set feature budget to 5000 microdollars so the final step triggers a pre-call HTTP 429.
    guard = BudgetGuard(user_24h_limit=10_000, feature_limit=5_000, step_limit=2_500)
    run_trace(TRACE_SPANS, user_id="usr_anon_7", feature="incident-triage", guard=guard)
