def estimate_parameters(
    vocab_size: int,
    d_model: int,
    d_ff: int,
    num_layers: int,
) -> dict[str, int]:
    """Estimate parameters for a simplified decoder-only transformer."""

    embedding_params = vocab_size * d_model

    attention_params = 4 * d_model * d_model

    feedforward_params = 2 * d_model * d_ff

    block_params = attention_params + feedforward_params

    transformer_params = num_layers * block_params

    output_params = d_model * vocab_size

    total_params = (
        embedding_params
        + transformer_params
        + output_params
    )

    return {
        "embedding": embedding_params,
        "attention_per_block": attention_params,
        "feedforward_per_block": feedforward_params,
        "parameters_per_block": block_params,
        "all_transformer_blocks": transformer_params,
        "output_projection": output_params,
        "total": total_params,
    }


def estimate_weight_memory(
    num_parameters: int,
    bits_per_parameter: int,
) -> float:
    """Return theoretical weight storage in decimal GB."""

    if type(num_parameters) is not int or num_parameters <= 0:
        raise ValueError("Parameter count must be a positive integer.")

    if type(bits_per_parameter) is not int or bits_per_parameter not in (4, 8, 16, 32):
        raise ValueError("Bit width must be 4, 8, 16 or 32.")

    total_bits = num_parameters * bits_per_parameter

    total_bytes = total_bits / 8

    return total_bytes / 1_000_000_000

    

def main() -> None:
    """Display estimated transformer parameter counts."""

    result = estimate_parameters(
        vocab_size=10_000,
        d_model=512,
        d_ff=2_048,
        num_layers=6,
    )

    result2 = estimate_parameters(
        vocab_size=32_000,
        d_model=1_024,
        d_ff=4_096,
        num_layers=12,
    )

    results = [result,result2]

    for result in results:

        for component, count in result.items():
            print(f"{component:<30} {count:>15,}")

        print()
        print(f"Model size: {result['total'] / 1_000_000:.2f}M")

        print('\n\n')
        print('-'*100)
        print('\n\n')

if __name__ == "__main__":
    main()