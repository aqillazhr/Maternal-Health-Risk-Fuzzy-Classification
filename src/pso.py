"""Constrained PSO optimization for the Checkpoint 8 Mamdani model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from src.mamdani import FEATURES, GaussianConfig, MamdaniInference


CLASS_TO_ORDINAL = {"low risk": 0, "mid risk": 1, "high risk": 2}
ORDINAL_TO_SCORE = np.array([20.0, 50.0, 80.0])
DISPLAY_CLASSES = ("Low Risk", "Mid Risk", "High Risk")


@dataclass(frozen=True)
class PSOSettings:
    """Fixed Checkpoint 8 PSO settings."""

    swarm_size: int = 30
    max_iterations: int = 100
    seeds: tuple[int, ...] = (11, 21, 42, 73, 101)
    inertia: float = 0.7298
    cognitive: float = 1.49618
    social: float = 1.49618
    alpha: float = 0.5
    local_particles: int = 20
    global_particles: int = 10
    local_noise_fraction: float = 0.05
    minimum_sigma_fraction: float = 0.05
    maximum_sigma_fraction: float = 0.50
    maximum_initialization_proposals: int = 1_000_000

    def __post_init__(self) -> None:
        if self.swarm_size != self.local_particles + self.global_particles:
            raise ValueError("local and global particle counts must sum to swarm_size")
        if self.swarm_size < 2 or self.max_iterations < 1 or len(self.seeds) < 5:
            raise ValueError("Checkpoint 8 requires a valid swarm, iterations, and at least five seeds")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")


@dataclass(frozen=True)
class FeasibleBounds:
    """Parameter bounds and measurement-granularity center gaps."""

    feature_min: np.ndarray
    feature_max: np.ndarray
    minimum_center_gap: np.ndarray

    @property
    def feature_range(self) -> np.ndarray:
        return self.feature_max - self.feature_min

    @property
    def sigma_min(self) -> np.ndarray:
        return 0.05 * self.feature_range

    @property
    def sigma_max(self) -> np.ndarray:
        return 0.50 * self.feature_range


def validate_labels(labels: np.ndarray) -> np.ndarray:
    """Map case-insensitive Status labels to ordinal indices without mutating source data."""
    normalized = np.char.strip(np.char.lower(np.asarray(labels, dtype=str)))
    unexpected = sorted(set(normalized) - set(CLASS_TO_ORDINAL))
    if unexpected:
        raise ValueError(f"unexpected target labels: {unexpected}")
    return np.asarray([CLASS_TO_ORDINAL[value] for value in normalized], dtype=np.int64)


def validate_s2_parameters(
    centers: np.ndarray,
    sigmas: np.ndarray,
    bounds: FeasibleBounds,
) -> dict[str, np.ndarray | bool]:
    """Return a detailed S2 compatibility audit; never repairs S2."""
    centers = np.asarray(centers, dtype=float)
    sigmas = np.asarray(sigmas, dtype=float)
    center_in_bounds = (centers >= bounds.feature_min[:, None]) & (
        centers <= bounds.feature_max[:, None]
    )
    center_ordered = np.diff(centers, axis=1) >= bounds.minimum_center_gap[:, None]
    sigma_in_bounds = (sigmas >= bounds.sigma_min[:, None]) & (
        sigmas <= bounds.sigma_max[:, None]
    )
    return {
        "center_in_bounds": center_in_bounds,
        "center_ordered_with_minimum_gap": center_ordered,
        "sigma_in_bounds": sigma_in_bounds,
        "fully_feasible": bool(
            center_in_bounds.all() and center_ordered.all() and sigma_in_bounds.all()
        ),
    }


def _is_feasible(
    centers: np.ndarray,
    sigmas: np.ndarray,
    bounds: FeasibleBounds,
) -> bool:
    return bool(
        np.isfinite(centers).all()
        and np.isfinite(sigmas).all()
        and np.all(centers >= bounds.feature_min[:, None])
        and np.all(centers <= bounds.feature_max[:, None])
        and np.all(np.diff(centers, axis=1) >= bounds.minimum_center_gap[:, None])
        and np.all(sigmas >= bounds.sigma_min[:, None])
        and np.all(sigmas <= bounds.sigma_max[:, None])
    )


def initialize_swarm(
    s2_centers: np.ndarray,
    s2_sigmas: np.ndarray,
    bounds: FeasibleBounds,
    seed: int,
    settings: PSOSettings,
) -> tuple[np.ndarray, dict[str, int]]:
    """Build local/global candidates with rejection sampling, excluding exact S2."""
    rng = np.random.default_rng(seed)
    candidates: list[np.ndarray] = []
    local_proposals = 0
    while len(candidates) < settings.local_particles:
        local_proposals += 1
        if local_proposals > settings.maximum_initialization_proposals:
            raise RuntimeError(
                f"Could not initialize {settings.local_particles} feasible local particles "
                f"for seed={seed} within the proposal limit"
            )
        noise_scale = settings.local_noise_fraction * bounds.feature_range[:, None]
        centers = s2_centers + rng.normal(0.0, noise_scale, size=s2_centers.shape)
        sigmas = s2_sigmas + rng.normal(0.0, noise_scale, size=s2_sigmas.shape)
        if _is_feasible(centers, sigmas, bounds):
            candidates.append(np.stack([centers, sigmas]))

    global_proposals = 0
    while len(candidates) < settings.swarm_size:
        global_proposals += 1
        if global_proposals > settings.maximum_initialization_proposals:
            raise RuntimeError(
                f"Could not initialize {settings.global_particles} feasible global particles "
                f"for seed={seed} within the proposal limit"
            )
        centers = np.sort(
            rng.uniform(
                bounds.feature_min[:, None],
                bounds.feature_max[:, None],
                size=s2_centers.shape,
            ),
            axis=1,
        )
        sigmas = rng.uniform(bounds.sigma_min[:, None], bounds.sigma_max[:, None], size=s2_sigmas.shape)
        if _is_feasible(centers, sigmas, bounds):
            candidates.append(np.stack([centers, sigmas]))

    swarm = np.stack(candidates)
    if swarm.shape != (settings.swarm_size, 2, len(FEATURES), 3):
        raise AssertionError("initialized swarm has an unexpected shape")
    if not all(_is_feasible(particle[0], particle[1], bounds) for particle in swarm):
        raise AssertionError("initialization emitted an infeasible particle")
    if any(
        np.array_equal(particle[0], s2_centers) and np.array_equal(particle[1], s2_sigmas)
        for particle in swarm
    ):
        raise AssertionError("exact S2 must remain a separate baseline, not a PSO particle")
    return swarm, {"local_proposals": local_proposals, "global_proposals": global_proposals}


def _ordinal_predictions(scores: np.ndarray) -> np.ndarray:
    """Map fixed Mamdani score thresholds to ordinal class indices."""
    return np.where(scores < 35.0, 0, np.where(scores < 65.0, 1, 2)).astype(np.int64)


def metric_summary(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Compute class metrics and ordinal class-distance MAE."""
    y_pred = _ordinal_predictions(scores)
    precision, recall, _, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0)),
        "ordinal_mae": float(np.mean(np.abs(y_pred - y_true))),
    }
    for index, label in enumerate(("low", "mid", "high")):
        result[f"precision_{label}"] = float(precision[index])
        result[f"recall_{label}"] = float(recall[index])
    return result


def evaluate_parameters(
    values: np.ndarray,
    y_true: np.ndarray,
    centers: np.ndarray,
    sigmas: np.ndarray,
    inference_factory: Callable[[GaussianConfig], MamdaniInference],
) -> tuple[float, dict[str, float], np.ndarray]:
    """Evaluate one parameter vector and return composite train fitness and metrics."""
    engine = inference_factory(GaussianConfig(centers=centers, sigmas=sigmas))
    result = engine.infer(values)
    if result.uncovered.any() or not np.isfinite(result.centroid).all():
        raise FloatingPointError("Mamdani inference returned uncovered/non-finite samples during optimization")
    metrics = metric_summary(y_true, result.centroid)
    target_scores = ORDINAL_TO_SCORE[y_true]
    mse_scaled = float(np.mean((result.centroid - target_scores) ** 2) / (100.0**2))
    fitness = 0.5 * mse_scaled + 0.5 * (1.0 - metrics["macro_f1"])
    metrics["mse_scaled"] = mse_scaled
    metrics["fitness_j"] = fitness
    metrics["mean_score"] = float(np.mean(result.centroid))
    metrics["max_rule_firing_mean"] = float(np.mean(result.max_rule_firing))
    return fitness, metrics, result.centroid


def _reflect_bounds(
    values: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reflect a proposed position into bounds (no clipping), returning boundary flags."""
    width = upper - lower
    if np.any(width <= 0):
        raise ValueError("all parameter bounds must have positive width")
    offset = np.mod(values - lower, 2.0 * width)
    reflected = lower + np.where(offset <= width, offset, 2.0 * width - offset)
    outside = (values < lower) | (values > upper)
    return reflected, outside


def _repair_proposal(
    current: np.ndarray,
    velocity: np.ndarray,
    proposed: np.ndarray,
    bounds: FeasibleBounds,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Reflect scalar bounds and reject center triplets violating ordering/gap."""
    position = proposed.copy()
    new_velocity = velocity.copy()
    rejected_center_groups = 0
    reflected_parameters = 0
    for feature_index in range(len(FEATURES)):
        center_lower = np.full(3, bounds.feature_min[feature_index])
        center_upper = np.full(3, bounds.feature_max[feature_index])
        center_values, center_outside = _reflect_bounds(
            position[0, feature_index], center_lower, center_upper
        )
        sigma_lower = np.full(3, bounds.sigma_min[feature_index])
        sigma_upper = np.full(3, bounds.sigma_max[feature_index])
        sigma_values, sigma_outside = _reflect_bounds(
            position[1, feature_index], sigma_lower, sigma_upper
        )
        reflected_parameters += int(center_outside.sum() + sigma_outside.sum())
        new_velocity[0, feature_index, center_outside] *= -0.5
        new_velocity[1, feature_index, sigma_outside] *= -0.5
        if np.all(np.diff(center_values) >= bounds.minimum_center_gap[feature_index]):
            position[0, feature_index] = center_values
        else:
            position[0, feature_index] = current[0, feature_index]
            new_velocity[0, feature_index] = 0.0
            rejected_center_groups += 1
        position[1, feature_index] = sigma_values
    return position, new_velocity, reflected_parameters, rejected_center_groups


def run_pso_seed(
    train_x: np.ndarray,
    train_y: np.ndarray,
    s2_centers: np.ndarray,
    s2_sigmas: np.ndarray,
    bounds: FeasibleBounds,
    seed: int,
    settings: PSOSettings,
    inference_factory: Callable[[GaussianConfig], MamdaniInference],
    progress: Callable[[str], None] | None = None,
    initial_swarm: np.ndarray | None = None,
    initialization_proposals: dict[str, int] | None = None,
) -> dict[str, object]:
    """Run one constrained PSO seed using train_fit only for all fitness updates."""
    rng = np.random.default_rng(seed)
    if initial_swarm is None:
        swarm, proposal_counts = initialize_swarm(s2_centers, s2_sigmas, bounds, seed, settings)
    else:
        swarm = np.asarray(initial_swarm, dtype=float).copy()
        proposal_counts = dict(initialization_proposals or {})
        if swarm.shape != (settings.swarm_size, 2, len(FEATURES), 3):
            raise ValueError("initial_swarm has an unexpected shape")
        if not all(_is_feasible(particle[0], particle[1], bounds) for particle in swarm):
            raise ValueError("initial_swarm contains an infeasible particle")
    velocities = np.zeros_like(swarm)
    current_fitness = np.empty(settings.swarm_size, dtype=float)
    for particle_index, particle in enumerate(swarm):
        current_fitness[particle_index] = evaluate_parameters(
            train_x, train_y, particle[0], particle[1], inference_factory
        )[0]
    personal_positions = swarm.copy()
    personal_fitness = current_fitness.copy()
    best_index = int(np.argmin(personal_fitness))
    global_position = personal_positions[best_index].copy()
    global_fitness = float(personal_fitness[best_index])
    history = [{
        "seed": seed,
        "iteration": 0,
        "global_best_fitness_train": global_fitness,
        "mean_current_fitness_train": float(np.mean(current_fitness)),
        "reflected_parameter_count": 0,
        "rejected_center_group_count": 0,
    }]

    lower = np.stack(
        [
            np.repeat(bounds.feature_min[:, None], 3, axis=1),
            np.repeat(bounds.sigma_min[:, None], 3, axis=1),
        ]
    )
    upper = np.stack(
        [
            np.repeat(bounds.feature_max[:, None], 3, axis=1),
            np.repeat(bounds.sigma_max[:, None], 3, axis=1),
        ]
    )
    lower_vector = lower.reshape(-1)
    upper_vector = upper.reshape(-1)
    for iteration in range(1, settings.max_iterations + 1):
        reflected_count = 0
        rejected_group_count = 0
        current_flat = swarm.reshape(settings.swarm_size, -1)
        personal_flat = personal_positions.reshape(settings.swarm_size, -1)
        global_flat = global_position.reshape(-1)
        r1 = rng.random(current_flat.shape)
        r2 = rng.random(current_flat.shape)
        velocity_flat = velocities.reshape(settings.swarm_size, -1)
        velocity_flat = (
            settings.inertia * velocity_flat
            + settings.cognitive * r1 * (personal_flat - current_flat)
            + settings.social * r2 * (global_flat[None, :] - current_flat)
        )
        proposed_flat = current_flat + velocity_flat
        proposed_swarm = proposed_flat.reshape(swarm.shape)
        repaired = np.empty_like(swarm)
        repaired_velocities = np.empty_like(velocities)
        for particle_index in range(settings.swarm_size):
            (
                repaired[particle_index],
                repaired_velocities[particle_index],
                n_reflected,
                n_rejected,
            ) = _repair_proposal(
                swarm[particle_index], velocity_flat[particle_index].reshape(2, 4, 3),
                proposed_swarm[particle_index], bounds,
            )
            reflected_count += n_reflected
            rejected_group_count += n_rejected
        swarm = repaired
        velocities = repaired_velocities
        if not all(_is_feasible(particle[0], particle[1], bounds) for particle in swarm):
            raise AssertionError(f"infeasible particle after update at seed={seed}, iteration={iteration}")

        current_fitness = np.empty(settings.swarm_size, dtype=float)
        for particle_index, particle in enumerate(swarm):
            current_fitness[particle_index] = evaluate_parameters(
                train_x, train_y, particle[0], particle[1], inference_factory
            )[0]
        improved = current_fitness < personal_fitness
        personal_positions[improved] = swarm[improved]
        personal_fitness[improved] = current_fitness[improved]
        best_index = int(np.argmin(personal_fitness))
        if personal_fitness[best_index] < global_fitness:
            global_fitness = float(personal_fitness[best_index])
            global_position = personal_positions[best_index].copy()
        history.append({
            "seed": seed,
            "iteration": iteration,
            "global_best_fitness_train": global_fitness,
            "mean_current_fitness_train": float(np.mean(current_fitness)),
            "reflected_parameter_count": reflected_count,
            "rejected_center_group_count": rejected_group_count,
        })
        if progress and iteration % 20 == 0:
            progress(f"seed={seed}, iterasi={iteration}/{settings.max_iterations}, train J={global_fitness:.6f}")

    best_fitness, best_train_metrics, _ = evaluate_parameters(
        train_x, train_y, global_position[0], global_position[1], inference_factory
    )
    return {
        "seed": seed,
        "centers": global_position[0].copy(),
        "sigmas": global_position[1].copy(),
        "best_train_fitness": best_fitness,
        "best_train_metrics": best_train_metrics,
        "history": history,
        "initialization_proposals": proposal_counts,
        "all_parameters_feasible": _is_feasible(global_position[0], global_position[1], bounds),
    }
