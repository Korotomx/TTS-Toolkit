"""Render training configs. Only --train starts GPU jobs."""

import argparse
import json

import yaml
from prepare_gptsovits import (
    CODE,
    CORPORA,
    MODELS,
    ROOT,
    TEMPLATE,
    VERSION,
    G,
    rows,
    upstream,
    verify,
)


def configs(run):
    data = run / "dataset"
    weights = run / "weights"
    common = {"batch_size": 2, "if_save_every_weights": True, "if_save_latest": False}
    s2 = json.loads(TEMPLATE.read_text())
    s2["train"].update(
        common,
        epochs=12,
        fp16_run=True,
        text_low_lr_rate=0.4,
        pretrained_s2G=str(G),
        pretrained_s2D=str(MODELS / "v2Pro/s2Dv2ProPlus.pth"),
        save_every_epoch=1,
        gpu_numbers="0",
        grad_ckpt=False,
        lora_rank="32",
    )
    s2["data"]["exp_dir"] = str(data)
    s2["model"]["version"] = VERSION
    s2.update(
        s2_ckpt_dir=str(run / "logs"),
        save_weight_dir=str(weights / "SoVITS"),
        name=run.name,
        version=VERSION,
    )
    s1 = yaml.safe_load((CODE / "configs/s1longer-v2.yaml").read_text())
    s1["train"].update(
        common,
        epochs=20,
        precision="16-mixed",
        save_every_n_epoch=1,
        if_dpo=False,
        half_weights_save_dir=str(weights / "GPT"),
        exp_name=run.name,
    )
    s1.update(
        pretrained_s1=str(MODELS / "s1v3.ckpt"),
        train_semantic_path=str(data / "6-name2semantic.tsv"),
        train_phoneme_path=str(data / "2-name2text.txt"),
        output_dir=str(run / "logs" / f"logs_s1_{VERSION}"),
    )
    return s2, s1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--corpus", choices=CORPORA, default="ljspeech")
    args = parser.parse_args()
    run = ROOT / "runs" / (args.corpus + "_s42")
    s2, s1 = configs(run)
    if not args.train:
        print(json.dumps(s2, indent=2), yaml.safe_dump(s1))
        return
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    data = run / "dataset"
    verify(data, rows(args.corpus), CORPORA[args.corpus][0])
    for model in (G, s2["train"]["pretrained_s2D"], s1["pretrained_s1"]):
        with open(model, "rb") as f:
            if not f.read(1):
                raise ValueError(model)
    (run / "weights").mkdir(exist_ok=True)
    (data / f"logs_s2_{VERSION}").mkdir(exist_ok=True)
    for stage, flag, filename, config, folder, pattern in [
        (
            "s2",
            "--config",
            "s2.json",
            json.dumps(s2, indent=2),
            "SoVITS",
            run.name + "_e12_s*.pth",
        ),
        (
            "s1",
            "--config_file",
            "s1.yaml",
            yaml.safe_dump(s1),
            "GPT",
            run.name + "-e20.ckpt",
        ),
    ]:
        export = run / "weights" / folder
        export.mkdir(exist_ok=True)
        path = run / "logs" / filename
        path.write_text(config)
        upstream(run, stage + "_train", flag, path)
        if not any(p.stat().st_size for p in export.glob(pattern)):
            raise RuntimeError(f"Missing final export {pattern}")


if __name__ == "__main__":
    main()
