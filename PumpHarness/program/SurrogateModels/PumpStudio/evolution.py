"""Import only the project's numerical NSGA functions, without the torch runtime."""
from __future__ import annotations
import math
import numpy as np
from typing import Sequence
from common import ROOT

def _constraint_dominates(
    objectives_a: np.ndarray,
    violation_a: float,
    objectives_b: np.ndarray,
    violation_b: float,
) -> bool:
    feasible_a = math.isfinite(violation_a) and violation_a <= 1e-12
    feasible_b = math.isfinite(violation_b) and violation_b <= 1e-12
    if feasible_a != feasible_b:
        return feasible_a
    if not feasible_a:
        return violation_a < violation_b
    return bool(np.all(objectives_a <= objectives_b) and np.any(objectives_a < objectives_b))


def non_dominated_sort(objectives: np.ndarray, violations: np.ndarray) -> list[list[int]]:
    count = int(objectives.shape[0])
    dominates: list[list[int]] = [[] for _ in range(count)]
    dominated_count = np.zeros(count, dtype=int)
    fronts: list[list[int]] = [[]]
    for i in range(count):
        for j in range(i + 1, count):
            i_dominates = _constraint_dominates(objectives[i], float(violations[i]), objectives[j], float(violations[j]))
            j_dominates = _constraint_dominates(objectives[j], float(violations[j]), objectives[i], float(violations[i]))
            if i_dominates:
                dominates[i].append(j)
                dominated_count[j] += 1
            elif j_dominates:
                dominates[j].append(i)
                dominated_count[i] += 1
    fronts[0] = [index for index in range(count) if dominated_count[index] == 0]
    rank = 0
    while rank < len(fronts) and fronts[rank]:
        next_front: list[int] = []
        for i in fronts[rank]:
            for j in dominates[i]:
                dominated_count[j] -= 1
                if dominated_count[j] == 0:
                    next_front.append(j)
        if next_front:
            fronts.append(next_front)
        rank += 1
    return fronts


def _crowding_distance(front: Sequence[int], objectives: np.ndarray) -> dict[int, float]:
    if not front:
        return {}
    distance = {int(index): 0.0 for index in front}
    if len(front) <= 2:
        return {int(index): float("inf") for index in front}
    for objective_index in range(objectives.shape[1]):
        ordered = sorted(front, key=lambda index: objectives[index, objective_index])
        distance[int(ordered[0])] = distance[int(ordered[-1])] = float("inf")
        minimum = objectives[ordered[0], objective_index]
        maximum = objectives[ordered[-1], objective_index]
        span = maximum - minimum
        if not math.isfinite(float(span)) or span <= 1e-15:
            continue
        for position in range(1, len(ordered) - 1):
            index = int(ordered[position])
            distance[index] += float(
                (objectives[ordered[position + 1], objective_index] - objectives[ordered[position - 1], objective_index])
                / span
            )
    return distance


def _select_population(candidates: Sequence[OptimizationCandidate], size: int) -> tuple[list[int], np.ndarray, np.ndarray]:
    objectives = np.asarray([candidate.objectives for candidate in candidates], dtype=float)
    violations = np.asarray([candidate.constraint_violation for candidate in candidates], dtype=float)
    fronts = non_dominated_sort(objectives, violations)
    selected: list[int] = []
    ranks = np.full(len(candidates), fill_value=len(candidates), dtype=int)
    crowding = np.zeros(len(candidates), dtype=float)
    for rank, front in enumerate(fronts):
        for index in front:
            ranks[index] = rank
        distances = _crowding_distance(front, objectives)
        for index, value in distances.items():
            crowding[index] = value
        remaining = size - len(selected)
        if remaining <= 0:
            break
        if len(front) <= remaining:
            selected.extend(front)
        else:
            selected.extend(sorted(front, key=lambda index: crowding[index], reverse=True)[:remaining])
            break
    return selected, ranks, crowding


def _latin_hypercube(rng: np.random.Generator, population_size: int, dimensions: int) -> np.ndarray:
    samples = np.empty((population_size, dimensions), dtype=float)
    for dimension in range(dimensions):
        samples[:, dimension] = (rng.permutation(population_size) + rng.random(population_size)) / population_size
    return samples


