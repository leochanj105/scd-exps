"""Functional task templates and concrete functional tasks.

Nothing in this module receives or produces typing data.
"""
from __future__ import annotations

import collections
import dataclasses
import random
from typing import Iterable, Mapping, Sequence

from .lang import OPERATIONS, Expr, call_count, expr_depth, format_expr, parse_expr, rename_vars, used_ops
from .seeding import seed_for


@dataclasses.dataclass(frozen=True)
class Variable:
    name: str
    meaning: str


@dataclasses.dataclass(frozen=True)
class TaskTemplate:
    name: str
    family: str
    roles: tuple[Variable, ...]
    descriptions: tuple[str, ...]
    reference: Expr


def template(name: str, family: str, roles: Mapping[str, str], description: str,
             reference: str, paraphrase: str | None = None) -> TaskTemplate:
    return TaskTemplate(name, family, tuple(Variable(k, v) for k, v in roles.items()),
                        (description,) if paraphrase is None else (description, paraphrase),
                        parse_expr(reference, roles, OPERATIONS))


# All inputs are independent integers. Tasks explicitly specify order when
# bounds might be reversed, and never assume undeclared relations/inequalities.
TEMPLATES: tuple[TaskTemplate, ...] = (
    template("purchase_total", "finance",
             {"price": "price per item", "quantity": "number of items",
              "discount": "absolute discount on the order", "shipping": "shipping fee"},
             "Find the final amount to pay for the order after the discount, including shipping.",
             "add(sub(mul(price, quantity), discount), shipping)",
             "Compute the full billed amount; apply the discount to the merchandise subtotal and include the shipping fee."),
    template("better_profit", "finance",
             {"revenue_a": "revenue of business A", "cost_a": "cost of business A",
              "revenue_b": "revenue of business B", "cost_b": "cost of business B"},
             "Return the profit of whichever business makes more profit.",
             "max(sub(revenue_a, cost_a), sub(revenue_b, cost_b))",
             "Determine the larger net gain across the two businesses."),
    template("budget_remaining", "finance",
             {"budget": "available budget", "unit_cost": "cost per item", "count": "number of items"},
             "Find the unspent budget after purchasing the specified items.",
             "sub(budget, mul(unit_cost, count))"),
    template("two_category_total", "finance",
             {"price_a": "price per item of category A", "count_a": "quantity of category A",
              "price_b": "price per item of category B", "count_b": "quantity of category B"},
             "Find the total merchandise cost across both categories.",
             "add(mul(price_a, count_a), mul(price_b, count_b))"),
    template("allocation_cap", "resources",
             {"capacity": "total resource capacity", "used": "already occupied capacity", "request": "requested amount"},
             "Return the smaller of the outstanding request and the remaining capacity; do not additionally clamp negative values.",
             "min(sub(capacity, used), request)",
             "Limit the requested allocation by the signed remaining capacity."),
    template("combined_surplus", "resources",
             {"supply_a": "supply at site A", "supply_b": "supply at site B",
              "demand_a": "demand at site A", "demand_b": "demand at site B"},
             "Compute the net surplus across both sites after meeting their combined demand.",
             "sub(add(supply_a, supply_b), add(demand_a, demand_b))"),
    template("shared_bottleneck", "resources",
             {"workers": "number of workers", "rate": "capacity per worker", "material": "available material units"},
             "Find the achievable production, limited by either total worker capacity or the material available.",
             "min(mul(workers, rate), material)"),
    template("service_route", "resources",
             {"route_a": "first route capacity", "route_b": "second route capacity",
              "backup": "backup capacity available only after choosing a route"},
             "Choose the route with greater capacity, then include the backup capacity.",
             "add(max(route_a, route_b), backup)"),
    template("range_two", "statistics",
             {"x": "first reading", "y": "second reading"},
             "Return the spread between the two readings, regardless of which one is larger.",
             "sub(max(x, y), min(x, y))",
             "Find the absolute difference between the readings."),
    template("range_three", "statistics",
             {"x": "first reading", "y": "second reading", "z": "third reading"},
             "Find the range of the three readings: their highest value minus their lowest value.",
             "sub(max(x, max(y, z)), min(x, min(y, z)))"),
    template("median_three", "statistics",
             {"x": "first reading", "y": "second reading", "z": "third reading"},
             "Return the middle value when the three readings are ordered, including ties.",
             "max(min(x, y), min(max(x, y), z))"),
    template("higher_of_pair_sums", "statistics",
             {"a": "first observation of group A", "b": "second observation of group A",
              "c": "first observation of group B", "d": "second observation of group B"},
             "Identify which group has the greater total and return that total.",
             "max(add(a, b), add(c, d))"),
    template("weakest_best", "statistics",
             {"a": "first option in group A", "b": "second option in group A",
              "c": "first option in group B", "d": "second option in group B"},
             "Take the strongest option in each group, then report the weaker of those two winners.",
             "min(max(a, b), max(c, d))"),
    template("squared_error", "math",
             {"prediction": "predicted value", "actual": "observed value"},
             "Return the squared prediction error.",
             "mul(sub(prediction, actual), sub(prediction, actual))"),
    template("weighted_difference", "math",
             {"a": "first value", "b": "second value", "weight": "scaling factor"},
             "Return the signed distance from the second value to the first, scaled by the given weight.",
             "mul(sub(a, b), weight)"),
    template("difference_of_products", "math",
             {"a": "first factor of the first product", "b": "second factor of the first product",
              "c": "first factor of the second product", "d": "second factor of the second product"},
             "Find how much the product of the first pair exceeds the product of the second pair (signed).",
             "sub(mul(a, b), mul(c, d))"),
    template("square_of_sum", "math",
             {"x": "first value", "y": "second value"},
             "Combine the two values by addition and return the square of their combined value.",
             "mul(add(x, y), add(x, y))"),
    template("rectangle_excess", "geometry",
             {"width": "rectangle width", "height": "rectangle height", "covered": "already covered area"},
             "Return the rectangle's total area less the already covered area.",
             "sub(mul(width, height), covered)"),
    template("larger_rectangle", "geometry",
             {"width_a": "width of rectangle A", "height_a": "height of rectangle A",
              "width_b": "width of rectangle B", "height_b": "height of rectangle B"},
             "Return the area of the larger rectangle, comparing the products of dimensions even for signed inputs.",
             "max(mul(width_a, height_a), mul(width_b, height_b))"),
    template("clamp_in_order", "control",
             {"value": "initial value", "lower": "lower threshold", "upper": "upper threshold"},
             "First raise the value to at least the lower threshold, then cap the result at the upper threshold. Apply these operations in that order.",
             "min(max(value, lower), upper)"),
    template("offset_then_cap", "control",
             {"value": "initial value", "offset": "adjustment", "limit": "upper cap"},
             "Apply the adjustment to the value before limiting the result to the cap.",
             "min(add(value, offset), limit)"),
    template("prioritized_floor", "control",
             {"value": "initial value", "penalty": "amount deducted", "floor": "minimum permitted result"},
             "Deduct the penalty, but return the floor if the resulting value would be below it.",
             "max(sub(value, penalty), floor)"),
    template("bounded_gain", "control",
             {"value": "baseline", "gain": "increment", "upper": "upper threshold",
              "lower": "lower threshold"},
             "Add the increment, cap the result at the upper threshold, then raise it to at least the lower threshold, in that order.",
             "max(min(add(value, gain), upper), lower)"),
    template("time_savings", "scheduling",
             {"old_a": "old duration of stage A", "old_b": "old duration of stage B",
              "new_a": "new duration of stage A", "new_b": "new duration of stage B"},
             "Return the signed total time saved when the two consecutive stages switch from their old durations to their new durations.",
             "sub(add(old_a, old_b), add(new_a, new_b))"),
    template("parallel_then_serial", "scheduling",
             {"a": "duration of first parallel job", "b": "duration of second parallel job",
              "followup": "duration of the subsequent serial job"},
             "Two jobs start simultaneously. A follow-up job begins when both finish. Return the total elapsed time.",
             "add(max(a, b), followup)"),
    template("best_parallel_plan", "scheduling",
             {"a": "duration of first job in plan A", "b": "duration of second job in plan A",
              "c": "duration of first job in plan B", "d": "duration of second job in plan B"},
             "Each plan runs its two jobs in parallel. Find the completion time of the plan that finishes sooner.",
             "min(max(a, b), max(c, d))"),
    template("scaled_total", "production",
             {"batch_a": "units in batch A", "batch_b": "units in batch B",
              "copies": "number of repetitions"},
             "Both batches are produced once in every repetition. Return the total number of units across all repetitions.",
             "mul(add(batch_a, batch_b), copies)"),
    template("capped_purchase", "finance",
             {"price": "price per item", "quantity": "number of items",
              "discount": "absolute order discount", "cap": "maximum charge"},
             "Find the charge for the items after the discount, subject to the maximum charge.",
             "min(sub(mul(price, quantity), discount), cap)"),
    template("capped_net_capacity", "resources",
             {"total": "stock before reserve", "reserve": "reserved units",
              "rate": "output per available unit", "demand": "demand cap"},
             "Use the unreserved stock to produce output at the given rate, but limit the result to demand.",
             "min(mul(sub(total, reserve), rate), demand)"),
    template("scaled_clamp", "control",
             {"value": "initial value", "lower": "lower threshold", "upper": "upper threshold",
              "factor": "output scaling factor"},
             "Raise the initial value to at least the lower threshold, cap it at the upper threshold, then scale that result.",
             "mul(min(max(value, lower), upper), factor)"),
    template("capped_best_net", "finance",
             {"a": "first gross amount", "b": "second gross amount",
              "fee": "fee charged on either option", "cap": "maximum payout"},
             "Choose the better of the two payouts after deducting the fee from each, then apply the payout cap.",
             "min(max(sub(a, fee), sub(b, fee)), cap)"),
    template("weighted_spread", "statistics",
             {"x": "first reading", "y": "second reading", "weight": "scaling factor"},
             "Return the absolute difference of the readings multiplied by the scaling factor.",
             "mul(max(sub(x, y), sub(y, x)), weight)"),
    template("unused_output_capacity", "production",
             {"units": "input units", "rate": "output per input unit",
              "waste": "units wasted", "capacity": "maximum accepted output"},
             "Calculate the signed net output after waste. Limit the accepted output to the capacity, then report capacity left unused. Do not floor negative intermediate values.",
             "sub(capacity, min(sub(mul(units, rate), waste), capacity))"),
    template("reserved_route", "resources",
             {"primary": "capacity of the primary source", "supplement": "capacity of its supplement",
              "alternate": "capacity of an alternative source", "reserve": "units reserved after the choice"},
             "Choose between combining the primary source with its supplement and using the alternative source alone. Take the greater capacity, deduct the reserve, then ensure the result is at least the primary source's capacity.",
             "max(sub(max(add(primary, supplement), alternate), reserve), primary)"),
    template("signed_time_overrun", "scheduling",
             {"a": "duration of the first parallel job", "b": "duration of the second parallel job",
              "followup": "duration of the subsequent serial job", "deadline": "time budget"},
             "The first two jobs start together and the follow-up waits for both. Return the signed amount by which their total elapsed time exceeds the time budget.",
             "sub(add(max(a, b), followup), deadline)"),
    template("worst_squared_error", "statistics",
             {"a": "first forecast", "b": "second forecast", "actual": "observed value"},
             "Return the squared error of whichever forecast has the larger absolute error.",
             "max(mul(sub(a, actual), sub(a, actual)), mul(sub(b, actual), sub(b, actual)))"),
)


@dataclasses.dataclass(frozen=True)
class FunctionalTask:
    template: str
    family: str
    variables: tuple[Variable, ...]
    description: str
    reference: Expr
    domain_min: int
    domain_max: int
    test_samples: int  # 0 means exhaustive
    test_seed: int

    def to_dict(self) -> dict:
        return {
            "template": self.template,
            "family": self.family,
            "variables": [dataclasses.asdict(v) for v in self.variables],
            "description": self.description,
            "reference_expr": format_expr(self.reference),
            "domain": {"min": self.domain_min, "max": self.domain_max},
            "evaluation": {"mode": "exhaustive" if not self.test_samples else "sampled",
                           "samples": self.test_samples, "seed": self.test_seed},
        }

    @classmethod
    def from_dict(cls, d: dict) -> FunctionalTask:
        vs = tuple(Variable(**v) for v in d["variables"])
        return cls(d["template"], d["family"], vs, d["description"],
                   parse_expr(d["reference_expr"], [v.name for v in vs], OPERATIONS),
                   d["domain"]["min"], d["domain"]["max"],
                   d["evaluation"]["samples"], d["evaluation"]["seed"])


def make_functional_task(t: TaskTemplate, seed: int, *, variable_style: str,
                         distractor_vars: int, domain_min: int, domain_max: int,
                         test_samples: int) -> FunctionalTask:
    rng = random.Random(seed)
    names = [v.name for v in t.roles]
    if variable_style == "opaque":
        names = [f"v{i+1}" for i in range(len(t.roles))]
        rng.shuffle(names)
    mapping = dict(zip((v.name for v in t.roles), names))
    variables = [Variable(mapping[v.name], v.meaning) for v in t.roles]
    for i in range(distractor_vars):
        variables.append(Variable(f"unused_{i+1}", "unrelated extra input; not needed for the task"))
    # Shuffle declarations independent of type assignments.
    rng.shuffle(variables)
    return FunctionalTask(t.name, t.family, tuple(variables), rng.choice(t.descriptions),
                          rename_vars(t.reference, mapping), domain_min, domain_max,
                          test_samples, seed_for(seed, "functional-tests"))


# ---------- Template selection ----------

def eligible_templates(*, templates: Iterable[str] | None, min_calls: int, max_calls: int,
                       min_depth: int, max_depth: int, min_vars: int, max_vars: int,
                       ops: Iterable[str]) -> list[TaskTemplate]:
    explicit = set(templates or ())
    known = {t.name for t in TEMPLATES}
    unknown = explicit - known
    if unknown:
        raise ValueError(f"Unknown template(s): {', '.join(sorted(unknown))}")
    return [
        t for t in TEMPLATES
        if (not explicit or t.name in explicit)
        and min_calls <= call_count(t.reference) <= max_calls
        and min_depth <= expr_depth(t.reference) <= max_depth
        and min_vars <= len(t.roles) <= max_vars
        and used_ops(t.reference) <= set(ops)
    ]


def sample_templates(choices: Sequence[TaskTemplate], cases: int, seed: int,
                     sampling: str) -> list[TaskTemplate]:
    rng = random.Random(seed)
    chosen: list[TaskTemplate] = []
    # Choose without replacement within each cycle; large requested sets may
    # repeat templates, not imply novel functional ground truth.
    while len(chosen) < cases:
        if sampling == "uniform":
            cycle = list(choices)
            rng.shuffle(cycle)
        else:
            buckets = collections.defaultdict(list)
            for t in choices:
                buckets[(call_count(t.reference), expr_depth(t.reference))].append(t)
            for bucket in buckets.values():
                rng.shuffle(bucket)
            cycle = []
            while any(buckets.values()):
                keys = [key for key, bucket in buckets.items() if bucket]
                rng.shuffle(keys)
                cycle.extend(buckets[key].pop() for key in keys)
        chosen.extend(cycle)
    return chosen[:cases]
