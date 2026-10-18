"""Time-to-Collision (TTC) between pairs of road users."""
import numpy as np


def time_to_collision(rel_distance: float, closing_speed: float) -> float:
    """TTC = distance / closing speed; infinite when the gap is not closing."""
    if closing_speed <= 0:
        return float("inf")
    return rel_distance / closing_speed


def ttc_2d(dx, dy, dvx, dvy, radius: float = 2.5):
    """Vectorised 2D TTC under constant velocity.

    d = position of B minus A, dv = velocity of B minus A (arrays, metres and m/s).
    Each vehicle is a circle; they 'collide' when centres are closer than `radius`.
    Solves |d + dv*t| = radius for the smallest t >= 0. inf when they never get that close.
    """
    dx, dy, dvx, dvy = map(np.asarray, (dx, dy, dvx, dvy))
    a = dvx**2 + dvy**2
    b = 2 * (dx * dvx + dy * dvy)
    c = dx**2 + dy**2 - radius**2
    disc = b**2 - 4 * a * c
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (-b - np.sqrt(disc)) / (2 * a)
    ttc = np.where((disc >= 0) & (a > 1e-9) & (t >= 0), t, np.inf)
    return np.where(c <= 0, 0.0, ttc)   # already overlapping
