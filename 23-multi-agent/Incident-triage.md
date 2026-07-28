# Incident triage under a 90-second deadline

[Specialists](README.md) · [Coordination](../24-coordination/README.md) · [Human approval](../22-human-approval/README.md)

The design separates the first useful response from slower root-cause confirmation. The initial ticket can contain a hypothesis without authorizing a production change.

![Order the incident evidence](diagrams/23-multi-agent-project.png)

> [!question]- What changes if the release came after the first timeout?
> It cannot explain the onset of earlier timeouts. Revisit earlier events and record uncertainty before recommending action.

[Visual review](../Visual-Review.md#Project%2023%20%C2%B7%20Incident%20triage%20under%20a%2090-second%20deadline) · [Worked example](../Python.md#23-01)

## Estimate before choosing workers

5,000 alerts per day average 0.058 per second. A 50× burst produces about 2.9 per second. Threefold headroom gives a planning target of roughly ten per second. At four to six model calls per incident that is 40–60 calls per second before deduplication.

At ten incidents per second, a sustained 90-second service time implies 900 concurrent incidents. That is a stress scenario. A 90-second p99 objective is not a measured average. Measure actual service time and duplicate rate before provisioning.

## Fast path

1. Normalize the source payload. Keep service, priority, condition, timestamp and source ID.
2. Deduplicate a burst by service and condition within a time window. Persist accepted events before acknowledging them.
3. Reserve worker capacity for urgent incidents. The example targets p99 first action within 90 seconds for P1 and five minutes for P2.
4. Fan out read-only checks against metrics, logs, release history, feature flags, runbooks and similar incidents.
5. Write the hypothesis, confidence, cited evidence, missing checks and runbook references to the ticket. Say whether any action was taken.

## Follow-up path

A critic reviews the initial diagnosis and records corrections as ticket updates. The on-call engineer can ask questions without repeating the full investigation. For an approved intervention, use a narrow executor and recheck the original symptom. Escalate when evidence is conflicting or the deadline approaches.

[Run the local timeline example](incident.py) and move the release after the first timeout. The conclusion should change even if the set of events is unchanged.
