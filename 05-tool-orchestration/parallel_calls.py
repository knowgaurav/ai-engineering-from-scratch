"""Only the inventory lookup should run twice."""

import asyncio
from collections import Counter

attempts = Counter()


async def lookup(field):
    attempts[field] += 1
    if field == "stock" and attempts[field] == 1:
        await asyncio.sleep(0.2)
    return {"price": 19, "stock": 4}[field]


async def fetch(field, slots):
    for _ in range(2):
        try:
            async with slots:
                return field, await asyncio.wait_for(lookup(field), timeout=0.05)
        except asyncio.TimeoutError:
            continue
        except KeyError:
            return field, "unknown field"
    return field, "unavailable"


async def main():
    slots = asyncio.Semaphore(2)
    fields = ["price", "stock"]
    jobs = [fetch(field, slots) for field in fields]
    results = await asyncio.wait_for(asyncio.gather(*jobs), timeout=1)
    print("Merged results:", dict(results))
    print("Attempts:", dict(attempts))


if __name__ == "__main__":
    asyncio.run(main())
