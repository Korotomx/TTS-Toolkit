"""Run a single local api_v2 worker using a private copy of the inference YAML."""
import argparse
import os
from pathlib import Path
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("port", type=int, nargs="?", default=9880)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("invalid port")
    import yaml

    runtime = Path(os.environ["TTS_RUNTIME"]).resolve()
    if not (runtime / "api_v2.py").is_file():
        parser.error("missing api_v2.py under TTS_RUNTIME")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    custom = cfg["custom"]
    for key in ("t2s_weights_path", "vits_weights_path", "bert_base_path", "cnhuhbert_base_path"):
        path = Path(custom[key])
        if not path.is_absolute() or not path.exists():
            parser.error(f"custom.{key} must point to an existing absolute path")
    os.chdir(runtime)
    sys.path.insert(0, str(runtime))
    host = "127.0.0.1"
    with tempfile.TemporaryDirectory() as tmp:
        # Some upstream versions persist changes when switching checkpoints.
        config = Path(tmp) / "infer.yaml"
        config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        sys.argv = ["api_v2.py", "-c", str(config), "-a", host, "-p", str(args.port)]
        import torch
        import uvicorn
        import api_v2

        # Lazy imports may restore autotuning between requests.
        torch.backends.cudnn.benchmark = False
        original_run = api_v2.tts_pipeline.run

        def run_without_benchmark(inputs):
            torch.backends.cudnn.benchmark = False
            return original_run(inputs)

        api_v2.tts_pipeline.run = run_without_benchmark
        uvicorn.run(api_v2.APP, host=host, port=args.port, workers=1, access_log=False)


if __name__ == "__main__":
    main()
