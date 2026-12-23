"""Compare tightly packed 256 by 256 RGBA8 captures."""
PIXELS = 256 * 256


def compare_rgba(actual, baseline, channel_tolerance=3, max_bad_fraction=0.001):
    if len(actual) != PIXELS * 4 or len(baseline) != PIXELS * 4:
        raise ValueError("Expected two 256 by 256 RGBA8 images")
    if not 0 <= channel_tolerance <= 255 or not 0 <= max_bad_fraction <= 1:
        raise ValueError("Invalid visual tolerance")
    bad = 0
    error = 0
    for i in range(0, len(actual), 4):
        differences = [abs(actual[i + c] - baseline[i + c]) for c in range(4)]
        error += sum(differences)
        bad += max(differences) > channel_tolerance
    fraction = bad / PIXELS
    return {"bad_pixels": bad, "bad_fraction": fraction, "mean_channel_error": error / len(actual),
            "pass": fraction <= max_bad_fraction}
