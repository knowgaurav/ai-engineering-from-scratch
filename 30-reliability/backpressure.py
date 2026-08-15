"""Bound in-flight work with a semaphore."""

import asyncio


async def run(slots):
    gate = asyncio.Semaphore(slots)
    active = peak = 0

    async def call():
        nonlocal active, peak
        async with gate:
            active += 1
            peak = max(active, peak)
            try:
                await asyncio.sleep(0.005)
            finally:
                active -= 1

    await asyncio.gather(*(call() for _ in range(8)))
    print("limit", slots, "peak", peak)


for slots in [2, 4]:
    asyncio.run(run(slots))
