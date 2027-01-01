"""The CLI specifies a single-process batch budget, shared by all training ranks."""
from math import gcd


def positive(value):
    value = int(value)
    if value < 1:
        raise ValueError("expected a positive integer")
    return value


def add_batch_args(parser):
    parser.add_argument("--batch-size", type=positive, default=4,
                        help="microbatch size before distribution (default 4)")
    parser.add_argument("--gradient-accumulation-steps", type=positive, default=8,
                        help="single-process accumulation count (default 8, shared across ranks)")


def local_batch(batch_size, accumulation, world):
    """Parallelize accumulation first, then split a microbatch if needed."""
    parallel = gcd(accumulation, world)
    split = world // parallel
    if batch_size % split:
        raise ValueError(f"effective batch {batch_size * accumulation} must be divisible by {world} ranks")
    return batch_size // split, accumulation // parallel
