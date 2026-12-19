def estimate_kv_cache(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    context_length: int,
    bytes_per_value: int = 2,
) -> float:
    """Estimate raw KV cache storage in MiB for one sequence."""

    parameters = [
        num_layers,
        num_kv_heads,
        head_dim,
        context_length,
        bytes_per_value,
    ]

    if any(value <= 0 for value in parameters):
        raise ValueError("All parameters must be positive.")

    key_value_elements = (
        2
        * num_layers
        * num_kv_heads
        * head_dim
        * context_length
    )

    total_bytes = key_value_elements * bytes_per_value

    return total_bytes / (1024 ** 2)


def main() -> None:
    """Compare KV cache requirements across context lengths."""

    contexts = [
        1024,
        2048,
        4096,
        8192,
        16384,
        32768,
        40960,
        65536,
        131072,
        262144,
    ]

    print(f"{'Context':>12} {'Cache (MiB)':>15} {'Cache (GiB)':>15}")
    print("-" * 45)

    for context in contexts:

        memory_mib = estimate_kv_cache(
            num_layers=36,
            num_kv_heads=8,
            head_dim=128,
            context_length=context,
            bytes_per_value=2,
        )

        memory_gib = memory_mib / 1024

        print(
            f"{context:>12,} "
            f"{memory_mib:>15,.2f} "
            f"{memory_gib:>15,.3f}"
        )


if __name__ == "__main__":
    main()