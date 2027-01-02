"""Booking limits for a reservation system."""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from airline_rm.api.errors import ScenarioError

CONTRACT_VERSION = 1


@dataclass(frozen=True, slots=True)
class BookingControls:
    """Nested limits of one cabin. Classes are ordered from most to least valuable.

    ``limits[i]`` is the most seats that class ``i`` and all cheaper classes may hold together,
    so ``limits[0]`` is the number of seats that may be sold at all.
    """

    departure_key: str
    cabin: str
    physical_capacity: int
    authorised_total: int
    class_codes: tuple[str, ...]
    limits: tuple[int, ...]
    control_version: int

    def __post_init__(self) -> None:
        if len(self.class_codes) != len(self.limits) or not self.limits:
            raise ScenarioError("need one limit per class and at least one class")
        if len(set(self.class_codes)) != len(self.class_codes):
            raise ScenarioError("class codes must be unique")
        if self.limits[0] != self.authorised_total:
            raise ScenarioError("the first limit must equal the authorised total")
        if self.limits[-1] < 0 or any(
            a < b for a, b in zip(self.limits, self.limits[1:], strict=False)
        ):
            raise ScenarioError("limits must be non-negative and must not increase")
        if self.physical_capacity < 0 or self.control_version < 1:
            raise ScenarioError("need a non-negative capacity and a positive version")

    @classmethod
    def from_protection(
        cls,
        *,
        departure_key: str,
        cabin: str,
        physical_capacity: int,
        authorised_total: int,
        class_codes: Sequence[str],
        protection: Sequence[int],
        control_version: int,
    ) -> "BookingControls":
        """Turn cumulative protection levels ``y_1 <= y_2 <= ...`` into limits.

        ``protection`` has one entry fewer than there are classes. A level above the authorised
        total closes the classes below it.
        """
        limits = [authorised_total]
        for level in protection:
            limits.append(max(0, min(limits[-1], authorised_total - level)))
        return cls(
            departure_key,
            cabin,
            physical_capacity,
            authorised_total,
            tuple(class_codes),
            tuple(limits),
            control_version,
        )

    def to_json(self, *, generated_at: str) -> str:
        """Contract read by reservation systems. ``generated_at`` is an ISO 8601 time."""
        body = asdict(self)
        codes, limits = body.pop("class_codes"), body.pop("limits")
        body["classes"] = [
            {"code": c, "rank": i, "limit": b}
            for i, (c, b) in enumerate(zip(codes, limits, strict=True), 1)
        ]
        header = {"contract_version": CONTRACT_VERSION, "nesting": "standard"}
        return json.dumps(header | body | {"generated_at": generated_at}, sort_keys=True)
