"""Enforce discount ceilings before committing."""

from decimal import Decimal, InvalidOperation


def allowed(request, cap=Decimal("10")):
    try:
        value = Decimal(request)
        return (
            value.is_finite()
            and 0 <= value <= cap
            and value == value.quantize(Decimal(".01"))
        )
    except InvalidOperation:
        return False


for pct in ["0", "9.99", "10", "10.01", "-5", "NaN", "unknown"]:
    print(pct, "accept" if allowed(pct) else "reject")
