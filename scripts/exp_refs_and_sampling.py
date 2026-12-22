"""Cross reference clips with two sampling presets at fixed segmentation."""
from eval_profiles import BASELINE, run


if __name__ == "__main__":
    run({
        "baseline": BASELINE,
        "lively": dict(temperature=0.95, top_p=0.95, repetition_penalty=1.2),
    }, multi=True)
