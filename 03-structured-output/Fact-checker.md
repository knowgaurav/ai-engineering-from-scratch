# Design an article fact-checker

[Back to reliability](README.md) · [Voting](../02-prompting/README.md) · [Recovery](../21-durable-agents/README.md)

**Question.** Given an article containing 5–30 factual claims, how do you report supported, refuted and unverifiable claims even when some calls fail? The first design uses model knowledge only. Agreement between models cannot establish ground truth.

![Count only valid votes](diagrams/03-structured-output-project.png)

> [!question]- One yes and two timeouts arrive. Can the summary mark the claim true?
> No. This example needs two qualifying votes. Keep the claim unresolved and retry only the missing samples.

[Visual review](../Visual-Review.md#Project%2003%20%C2%B7%20Design%20an%20article%20fact-checker) · [Worked example](../Python.md#03-05)

## Size the workload

Budget one extraction, K independent checks for each of N claims and one synthesis. With N = 20 and K = 3, that is **62 logical calls**. Ten concurrent articles imply 620 calls, not necessarily 620 simultaneous requests. At one article per minute the steady-state average is just over one call per second. Bursts and provider limits drive the queue design.

The design targets a median below 90 seconds and a 90th percentile below three minutes for 20 claims. Rough storage per article is 20 KB of claim records plus 120 KB of raw votes, before indexing and replication.

![Vote aggregation and capacity](diagrams/case.svg)

## Walk through failures

1. **Ingest.** Derive an article key from the content and pipeline version. Return a completed report on replay. Persist the work request with the article using an outbox so a failed publish can recover.
2. **Extract.** Distinguish facts from predictions and opinions. Keep a standalone statement and the original character interval. Assign IDs in code.
3. **Verify.** Use a fresh conversation per sample. Separate batch requests preserve isolation. Combining all claims in one prompt risks omissions. Persist results by article, claim and sample so only missing work retries.
4. **Vote.** The example requires two qualifying votes out of three. One yes and two timeouts remain unverifiable. This threshold is an example policy. Calibrate it against labelled claims.
5. **Synthesize.** Use low temperature, preserve the verdicts and show the evidence span. The summary cannot change the vote ledger.

## Try it

Run [the checker](fact_checker.py) locally, then change the missing vote condition to drop two responses. Compare the two reports. The script exercises one article. Queueing, persistence and backpressure are design extensions.
