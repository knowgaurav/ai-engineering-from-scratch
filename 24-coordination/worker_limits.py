"""Enforce fan-out and concurrency limits."""

import asyncio


async def simulate(limit, max_workers):
    slots = asyncio.Semaphore(max_workers)
    active = peak = 0

    async def worker(name):
        nonlocal active, peak
        async with slots:
            active += 1
            peak = max(peak, active)
            try:
                await asyncio.sleep(0.001)
            finally:
                active -= 1
            return name

    work = [f"region-{i}" for i in range(8)]
    done = await asyncio.gather(*(worker(n) for n in work[:limit]))
    print("Finished", done, "peak", peak, "deferred", work[limit:])


asyncio.run(simulate(5, 2))
