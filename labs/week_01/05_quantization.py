"""Simulate symmetric quantization without bit packing or Q4_K_M encoding."""

from math import isfinite


def quantize_weights(weights: list[float], bits: int) -> tuple[list[int], float]:
    """Return integer codes and one shared scale for the entire list."""
    if type(bits) is not int or bits not in (4, 8):
        raise ValueError("Choose 4 or 8 bits for this experiment.")
    if not weights or not all(isfinite(w) for w in weights):
        raise ValueError("Provide a nonempty list of finite weights.")

    # Symmetric ranges are -7 to 7 for 4 bits and -127 to 127 for 8 bits.
    q_max = 2 ** (bits - 1) - 1
    peak = max(abs(w) for w in weights)
    if peak == 0:
        # A scale of 1 reconstructs every zero exactly and avoids division by zero.
        return [0] * len(weights), 1.0

    scale = peak / q_max
    codes = [round(w / scale) for w in weights]
    return codes, scale


def dequantize_weights(quantized_weights: list[int], scale: float) -> list[float]:
    """Reconstruct approximate weights from integer codes."""
    if not isfinite(scale) or scale <= 0:
        raise ValueError("Scale must be finite and positive.")
    return [code * scale for code in quantized_weights]


def main() -> None:
    """Compare reconstruction errors at two bit widths."""
    weights = [-0.91, -0.42, 0.13, 0.57, 0.98]
    for bits in (4, 8):
        codes, scale = quantize_weights(weights, bits)
        restored = dequantize_weights(codes, scale)
        print(f"\n{bits}-bit quantization | scale = {scale:.8f}")
        print(" Original    Code    Restored    Absolute error")
        errors = []
        for original, code, value in zip(weights, codes, restored, strict=True):
            error = abs(original - value)
            errors.append(error)
            print(f"{original:9.2f} {code:7d} {value:11.6f} {error:17.6f}")

        mae = sum(errors) / len(errors)
        print(f"Mean absolute error: {mae:.6f}")


if __name__ == "__main__":
    main()
