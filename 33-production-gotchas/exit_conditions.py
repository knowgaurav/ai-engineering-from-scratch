"""Production failure modes: scheduling, negotiation and DB pool isolation.

Demonstrates:
1. Meeting scheduler: busy/free privacy, multi-slot offers, unchanged-state loop exit
   and stale calendar recheck before booking.
2. Negotiation agent: hard discount cap (15%), max turns/walkaway and say-vs-commit check.
3. Agent swarm DB protection: separate agent pool + SQL comment tagging + circuit cut-off.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class SlotProposal:
    slot: str
    calendar_revision: int


def redact_calendar(raw_events):
    """Expose only busy/free slots—never meeting titles or attendees."""
    return [{"slot": ev["slot"], "status": "busy"} for ev in raw_events]


def schedule_meeting(proposals, live_available, limit=4):
    seen = set()
    for step, req in enumerate(proposals, 1):
        if step > limit:
            return "Stopped: max scheduling iterations reached."
        if req in seen:
            return "Stopped: repeated unchanged calendar state. Ask for wider constraints."
        seen.add(req)
        # Recheck live availability right before booking (guards against stale state).
        if req.slot in live_available:
            live_available.remove(req.slot)
            return f"Booked {req.slot} after live recheck."
        print("  Slot unavailable on live recheck:", req)
    return "Stopped: no candidate slots available."


class NegotiationGuard:
    """Separates what the LLM says from what the system commits."""

    def __init__(self, max_discount_pct=15, max_turns=3):
        self.max_discount_pct = max_discount_pct
        self.max_turns = max_turns
        self.turns = 0

    def evaluate_offer(self, proposed_pct, text_claim_pct):
        self.turns += 1
        if self.turns > self.max_turns:
            return "WALKAWAY: max negotiation turns reached; end politely."
        if text_claim_pct > self.max_discount_pct:
            return (
                f"BLOCKED SAY-VS-COMMIT: draft promised {text_claim_pct}% "
                f"(cap {self.max_discount_pct}%); rewrite without committing."
            )
        if proposed_pct > self.max_discount_pct:
            return f"DENIED TOOL COMMIT: {proposed_pct}% exceeds {self.max_discount_pct}% cap."
        return f"COMMITTED {proposed_pct}% discount (turn {self.turns}/{self.max_turns})."


class IsolatedDBPool:
    """Keep agent queries on a dedicated pool and tag SQL with agent_id for attribution."""

    def __init__(self, agent_cap=2):
        self.agent_cap = agent_cap
        self.agent_active = 0
        self.killed_agents = set()

    def run_agent_query(self, agent_id, sql):
        if agent_id in self.killed_agents:
            return f"CIRCUIT OPEN: {agent_id} disabled; user DB pool unaffected."
        if self.agent_active >= self.agent_cap:
            self.killed_agents.add(agent_id)
            return f"POOL EXHAUSTED ({self.agent_active}/{self.agent_cap}): cut off {agent_id}."
        self.agent_active += 1
        tagged_sql = f"/* agent_id={agent_id} */ {sql}"
        return f"Executed on agent read-replica pool: {tagged_sql}"


if __name__ == "__main__":
    print("1) Calendar privacy redaction:")
    raw = [{"slot": "Thu 20:00", "title": "Interview with DataBricks", "attendee": "Recruiter"}]
    print(" ", redact_calendar(raw))

    print("2) Scheduling loop detection & stale-slot recheck:")
    first = SlotProposal("Mon 10:00", 1)
    second = SlotProposal("Tue 14:00", 1)
    print(" ", schedule_meeting([first, second, first], set()))
    live = {"Tue 14:00"}
    print(" ", schedule_meeting([first, second], live))
    print(" ", schedule_meeting([second], live))  # Stale duplicate booking blocked.

    print("3) Negotiation cap, say-vs-commit & walkaway:")
    guard = NegotiationGuard(max_discount_pct=15, max_turns=3)
    print(" ", guard.evaluate_offer(proposed_pct=10, text_claim_pct=10))
    print(" ", guard.evaluate_offer(proposed_pct=15, text_claim_pct=20))  # False promise caught!
    print(" ", guard.evaluate_offer(proposed_pct=15, text_claim_pct=15))
    print(" ", guard.evaluate_offer(proposed_pct=15, text_claim_pct=15))  # Walkaway on turn 4.

    print("4) Agent swarm DB pool isolation:")
    pool = IsolatedDBPool(agent_cap=2)
    print(" ", pool.run_agent_query("sql-agent-1", "SELECT count(*) FROM orders"))
    print(" ", pool.run_agent_query("sql-agent-2", "SELECT count(*) FROM invoices"))
    print(" ", pool.run_agent_query("sql-agent-3", "SELECT * FROM events"))
    print(" ", pool.run_agent_query("sql-agent-3", "SELECT * FROM events"))
