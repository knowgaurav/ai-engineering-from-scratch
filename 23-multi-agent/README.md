---
aliases: ["23 · Multi-Agent Architectures", "Handoffs"]
tags: [ai/multi-agent]
---

# 23 · Multi-Agent Architectures

Use multiple agents when investigations can run independently, require different tools or benefit from separate contexts. Coordination adds calls, latency and opportunities for disagreement.

![Who owns the next action?](diagrams/23-multi-agent-concept.png)

> [!question]- A specialist returns a finding to the coordinator. Was that a handoff?
> That was delegation. The coordinator still owns synthesis. In a handoff, the receiving agent takes over the next decision.

[Visual review](../Visual-Review.md#Chapter%2023%20%C2%B7%20Multi-Agent%20Architectures) · [Worked example](../Python.md#23-02)

## Topics and examples

> [!example]- Six examples at a glance
> ![Specialists · six ways to share](diagrams/23-multi-agent-examples.png)
>
> **Open code** · [01](../Python.md#23-01) · [02](../Python.md#23-02) · [03](../Python.md#23-03) · [04](../Python.md#23-04) · [05](../Python.md#23-05) · [06](../Python.md#23-06)

1. [Combine observations from parallel specialists](../Python.md#23-01) · [incident.py](incident.py)
2. [Transfer evidence without sharing private context](../Python.md#23-02) · [handoff.py](handoff.py)
3. [Reassign a task when evidence is missing](../Python.md#23-03) · [supervisor.py](supervisor.py)
4. [Resolve conflicting updates to shared findings](../Python.md#23-04) · [blackboard.py](blackboard.py)
5. [Coordinate research, critique and synthesis](../Python.md#23-05) · [research.py](research.py)
6. **[Delegate to isolated LangChain agents as tools](../Python.md#23-06)** · [specialist_agents.py](specialist_agents.py)

Each specialist receives one service name. Only its final answer reaches the coordinator. [All examples](../Python.md#ch23)

## Revision notes

### Compare the patterns

| Pattern | Who owns the next step? |
|---|---|
| Orchestrator and specialists | A coordinator splits the request and combines specialist outputs. |
| Supervisor and workers | A supervisor inspects partial results and can reassign work. |
| Handoff | A new agent accepts responsibility along with a concise state summary. |
| Critic and refiner | A critic flags defects against a rubric. A refiner revises within a round limit. |
| Mixture of Agents | One layer proposes answers. A later layer synthesizes several candidates. |
| Blackboard | Participants read and update a common workspace of findings. |

### Worked example

For an incident, dispatch parallel research on metrics, logs and deployment history. Each specialist returns a timestamp, source and observation. The coordinator compares the timelines and identifies plausible causes. A critic checks whether the evidence supports a proposed intervention before it goes to the on-call engineer.

![Multi-Agent Architectures · worked example](diagrams/flow.svg)

Dynamic spawning helps when the number of subtasks emerges during investigation. Cap depth, workers and total spend. Keep simple requests on a single path.

### What to pass between workers

A research coordinator hands a plan to independent workers, waits for reports, asks a critic to find missing evidence and passes the critique into synthesis. Avoid concatenating entire worker histories. A useful worker contract contains a subquestion, result, evidence and unresolved gap. [Incident triage](Incident-triage.md) separates time-critical investigation from later refinement.

## Interview questions

**Why isolate specialist contexts?**  
Each worker needs fewer irrelevant facts and can have narrower tool access.

**When is a handoff different from delegation?**  
A handoff transfers ownership. A delegated worker reports back to the original owner.

**What limits parallel speedup?**  
The slowest required branch, shared capacity and final synthesis still take time.

## Quick revision

- Split independent work.
- Assign ownership.
- Synthesize evidence before action.

**Related** · [Agentic Design Patterns](../20-agent-patterns/README.md) · [Multi-Agent Coordination](../24-coordination/README.md)

---

[← Previous](../22-human-approval/README.md) · [Home](../README.md) · [Quick review](../Review.md) · [Next →](../24-coordination/README.md)
