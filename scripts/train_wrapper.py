#!/usr/bin/env python3
"""单卡 v2ProPlus 预处理与训练。仅使用标准库调度上游脚本。"""
import argparse
from collections import deque
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys

VERSION = "v2ProPlus"
HEADER = "item_name\tsemantic_audio\n"
BERT = "chinese-roberta-wwm-ext-large"
HUBERT = "chinese-hubert-base"
SV = "sv/pretrained_eres2netv2w24s4ep4.ckpt"
G = "v2Pro/s2Gv2ProPlus.pth"
D = "v2Pro/s2Dv2ProPlus.pth"
S1 = "s1v3.ckpt"
LID = "fast_langdetect/lid.176.bin"


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def valid(path):
    return path.is_file() and path.stat().st_size > 0


def write(path, content):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf8")
    tmp.replace(path)


def yaml_config(template, train, root):
    # 本地模板为两级映射，保留其他节。JSON 标量也是合法 YAML 标量。
    raw = template.read_text(encoding="utf8")
    head, sep, tail = raw.partition("\noptimizer:")
    check(head.startswith("train:\n") and sep, "s1 模板结构变化，请检查 train 节")
    lines = [line for line in head.splitlines() if line.strip().split(":")[0] not in train]
    lines.extend(f"  {k}: {json.dumps(v, ensure_ascii=False)}" for k, v in train.items())
    return "\n".join(lines) + sep + tail.rstrip() + "\n" + "".join(
        f"{k}: {json.dumps(str(v), ensure_ascii=False)}\n" for k, v in root.items())


class Run:
    def __init__(self, a):
        self.a = a
        self.repo = a.repo.resolve()
        self.code = self.repo / "GPT_SoVITS"
        self.python = Path(sys.executable)
        self.models = (a.models or self.code / "pretrained_models").resolve()
        self.exp = a.exp_dir.resolve()
        self.data = a.dataset_dir.resolve()
        self.state_dir = self.exp / "state"
        self.template = self.code / "configs/s2v2ProPlus.json"
        self.text = self.exp / "2-name2text.txt"
        self.semantic = self.exp / "6-name2semantic.tsv"
        self.env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, [self.repo, self.code])),
                        PYTHONHASHSEED="0", PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1",
                        TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled", version=VERSION,
                        _CUDA_VISIBLE_DEVICES="0", CUDA_VISIBLE_DEVICES="0", hz="25hz",
                        is_half="True", i_part="0", all_parts="1", exp_name=a.exp_name,
                        inp_text=str(self.data / "train.list"), inp_wav_dir=str(self.data / "wav"),
                        opt_dir=str(self.exp), bert_pretrained_dir=str(self.models / BERT),
                        cnhubert_base_dir=str(self.models / HUBERT), sv_path=str(self.models / SV),
                        pretrained_s2G=str(self.models / G), s2config_path=str(self.template))

    def preflight(self):
        required = [G, D, S1, SV, LID, BERT + "/tokenizer.json", HUBERT + "/preprocessor_config.json"]
        required += [f"{d}/{f}" for d in (BERT, HUBERT) for f in ("config.json", "pytorch_model.bin")]
        missing = [f for f in required if not valid(self.models / f)]
        check(not missing, "缺少本地预训练文件 " + ", ".join(missing))
        check(valid(self.python), f"解释器不存在 {self.python}")
        manifest = self.data / "train.list"
        print("repo", self.repo, "data", self.data, "exp", self.exp)
        if self.a.dry_run and not manifest.exists():
            print("尚无 train.list，仅预览命令，跳过数据检查")
            return
        content = manifest.read_bytes()
        digest = hashlib.sha256(content)
        self.names = set()
        for line in content.decode().splitlines():
            name, speaker, lang, text = line.split("|")
            wav = self.data / "wav" / name
            check(re.fullmatch(r"[\w-]+\.wav", name) and name not in self.names and valid(wav)
                  and (speaker, lang) == ("speaker", "zh") and text.strip(), f"清单或音频错误 {name}")
            self.names.add(name)
            digest.update(wav.read_bytes())
        check(self.names, "空训练集")
        stamp = self.exp / "dataset.sha256"
        if stamp.exists():
            check(stamp.read_text() == digest.hexdigest(), "训练数据已变，请更换 --exp-dir")
        elif not self.a.dry_run:
            check(not any(self.exp.glob("logs_s*")) and not any(self.exp.glob("[2-7]-*")),
                  "旧实验缺少数据指纹，请更换 --exp-dir")
            write(stamp, digest.hexdigest())
        print("训练条数", len(self.names))

    def run(self, script, *args, guard=False):
        log = self.state_dir / (Path(script).stem + ".log")
        cmd = [str(self.python), "-s", "GPT_SoVITS/" + script, *map(str, args)]
        print(shlex.join(cmd), "日志", log, flush=True)
        if self.a.dry_run:
            return
        tail = deque(maxlen=20)
        fallback = False
        with log.open("a", encoding="utf8") as out:
            print("\n$", shlex.join(cmd), file=out, flush=True)
            with subprocess.Popen(cmd, cwd=self.repo, env=self.env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, errors="replace",
                                  start_new_session=True) as proc:
                try:
                    for line in proc.stdout:
                        out.write(line)
                        out.flush()
                        tail.append(line)
                        if guard and not fallback and re.search(
                                r"start training from epoch 1\b|loaded pretrained |ckpt_path: None", line):
                            fallback = True
                            os.killpg(proc.pid, signal.SIGTERM)
                    code = proc.wait()
                except BaseException:
                    if proc.poll() is None:
                        os.killpg(proc.pid, signal.SIGTERM)
                    raise
        check(not fallback and code == 0,
              f"{script} 退出码 {code}，续训回退={fallback}，日志 {log}\n"
              + "".join(tail) + "\n显存不足时先停 TTS，再把相应 batch 降至 1，已有断点请用新实验目录。")

    def table_ok(self, path, semantic=False, part=False):
        if not valid(path):
            return False
        raw = path.read_text(encoding="utf8")
        if semantic and not part:
            if not raw.startswith(HEADER):
                return False
            raw = raw[len(HEADER):]
        rows = [line.split("\t") for line in raw.splitlines()]
        return (len(rows) == len(self.names) and {r[0] for r in rows} == self.names
                and all(len(r) == (2 if semantic else 4) and r[1].strip() for r in rows))

    def missing(self, folder):
        suffix = "" if folder == "5-wav32k" else ".pt"
        return {n for n in self.names if not valid(self.exp / folder / (n + suffix))}

    def verify(self):
        for folder in ("3-bert", "4-cnhubert", "5-wav32k", "7-sv_cn"):
            missing = self.missing(folder)
            print(folder, len(self.names) - len(missing), "/", len(self.names))
            check(not missing, f"{folder} 缺失 {sorted(missing)[:5]}，检查 {self.state_dir}")
        for path in (self.text, self.semantic):
            check(self.table_ok(path, path == self.semantic), f"{path} 不完整，检查 {self.state_dir}")
            print(path.name, len(self.names))

    def prep(self):
        steps = [("1-get-text", ["3-bert"], self.text),
                 ("2-get-hubert-wav32k", ["4-cnhubert", "5-wav32k"], None),
                 ("2-get-sv", ["7-sv_cn"], None),
                 ("3-get-semantic", [], self.semantic)]
        for step, folders, table in steps:
            script = "prepare_datasets/" + step + ".py"
            if self.a.dry_run:
                self.run(script)
                continue
            semantic = table == self.semantic
            for folder in folders:
                for name in self.missing(folder):
                    suffix = "" if folder == "5-wav32k" else ".pt"
                    (self.exp / folder / (name + suffix)).unlink(missing_ok=True)
                    if folder == "5-wav32k":
                        (self.exp / "4-cnhubert" / (name + ".pt")).unlink(missing_ok=True)
            incomplete = any(self.missing(f) for f in folders)
            if not incomplete and (not table or self.table_ok(table, semantic)):
                print("复用", step)
                continue
            if table:
                part = table.with_stem(table.stem + "-0")
                part.unlink(missing_ok=True)
            self.run(script)
            check(not any(self.missing(f) for f in folders), f"{step} 特征不完整，检查 {self.state_dir}/{step}.log")
            if table:
                check(self.table_ok(part, semantic, True), f"{part} 不完整，检查 {self.state_dir}/{step}.log")
                write(table, (HEADER if semantic else "") + part.read_text(encoding="utf8").rstrip("\n") + "\n")
        if not self.a.dry_run:
            self.verify()

    def state(self, stage, ckpt, weights):
        name = self.a.exp_name
        if stage == "s2":
            pairs = []
            for prefix in ("G", "D"):
                paths = {int(f.stem[2:]): f for f in ckpt.glob(prefix + "_*.pth")}
                pairs.append(paths)
            check(pairs[0].keys() == pairs[1].keys(), "G/D 断点不配对，请检查 " + str(ckpt))
            step = max(pairs[0], default=None)
            latest = [] if step is None else [d[step] for d in pairs]
            pattern = re.escape(name) + r"_e(\d+)_s(\d+)\.pth"
            exports = [(int(m[1]), f) for f in weights.glob(name + "_e*_s*.pth")
                       if (m := re.fullmatch(pattern, f.name))]
            check(not exports or (latest and all(int(f.stem.rsplit("_s", 1)[1]) in pairs[0]
                                                 for _, f in exports)), "已有同名权重与断点冲突")
        else:
            candidates = [(int(m[1]), int(m[2]), f) for f in ckpt.glob("*.ckpt")
                          if (m := re.fullmatch(r"epoch=(\d+)-step=(\d+)\.ckpt", f.name))]
            latest = [max(candidates)[2]] if candidates else []
            exports = [(int(m[1]), f) for f in weights.glob(name + "-e*.ckpt")
                       if (m := re.fullmatch(re.escape(name) + r"-e(\d+)\.ckpt", f.name))]
            check(not exports or (latest and max(exports)[0] <= max(candidates)[0] + 1),
                  "已有同名 GPT 权重领先于断点，拒绝覆盖")
        check(all(valid(f) for f in latest), "空断点")
        return latest, max(exports) if exports else (0, None)

    def train(self, stage):
        a = self.a
        s2 = stage == "s2"
        output = self.exp / f"logs_{stage}_{VERSION}"
        ckpt = output if s2 else output / "ckpt"
        weights = self.exp / "weights" / stage
        config = self.exp / ("config_s2.json" if s2 else "config_s1.yaml")
        train = dict(batch_size=getattr(a, stage + "_batch"), epochs=getattr(a, stage + "_epochs"),
                     if_save_every_weights=True, if_save_latest=False)
        if s2:
            cfg = json.loads(self.template.read_text())
            cfg["train"].update(train, fp16_run=True, text_low_lr_rate=.4, pretrained_s2G=str(self.models / G),
                                pretrained_s2D=str(self.models / D), save_every_epoch=1, gpu_numbers="0",
                                grad_ckpt=False, lora_rank="32")
            cfg["data"]["exp_dir"] = str(self.exp)
            cfg["model"]["version"] = VERSION
            cfg.update(s2_ckpt_dir=str(self.exp), save_weight_dir=str(weights), name=a.exp_name, version=VERSION)
            content = json.dumps(cfg, indent=2)
        else:
            train.update(precision="16-mixed", save_every_n_epoch=1, if_dpo=False,
                         half_weights_save_dir=str(weights), exp_name=a.exp_name)
            content = yaml_config(self.code / "configs/s1longer-v2.yaml", train,
                                  dict(pretrained_s1=self.models / S1, train_semantic_path=self.semantic,
                                       train_phoneme_path=self.text, output_dir=output))
        if not a.dry_run:
            self.verify()
            ckpt.mkdir(parents=True, exist_ok=True)
            weights.mkdir(parents=True, exist_ok=True)
        latest, export = self.state(stage, ckpt, weights)
        check(latest or not getattr(a, stage + "_resume"), f"要求续训但未找到 {ckpt} 断点")
        if latest:
            check(valid(config), "续训缺原配置")
            old = config.read_text()
            check((json.loads(old)["name"] == a.exp_name if s2 else
                   f"  exp_name: {json.dumps(a.exp_name, ensure_ascii=False)}" in old.splitlines()),
                  "实验名与已有配置不一致")
            batch = json.loads(old)["train"]["batch_size"] if s2 else int(re.search(r"  batch_size: (\d+)", old)[1])
            check(batch == train["batch_size"], "续训改变 batch 可能覆盖旧断点，请使用新实验目录")
        print(stage, train["epochs"], "epochs, batch", train["batch_size"], "断点", latest, "导出", weights)
        if not a.dry_run:
            write(config, content)
        self.run(stage + "_train.py", "--config" if s2 else "--config_file", config, guard=bool(latest))
        if not a.dry_run:
            latest, (epoch, weight) = self.state(stage, ckpt, weights)
            check(latest and weight and valid(weight) and epoch >= train["epochs"],
                  f"未找到预期断点或导出权重，检查 {self.state_dir}/{stage}_train.log")
            result = "\n".join(map(str, [weight, *latest])) + "\n"
            write(self.state_dir / (stage + "_latest.txt"), result)
            print(result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["prep", "s2", "s1", "all"])
    p.add_argument("--exp-name", default="run")
    for key in ("dataset-dir", "exp-dir", "repo"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--models", type=Path, help="本地预训练模型根目录")
    for stage, epochs in [("s2", 6), ("s1", 8)]:
        p.add_argument(f"--{stage}-epochs", type=int, default=epochs)
        p.add_argument(f"--{stage}-batch", type=int, default=2)
        p.add_argument(f"--{stage}-resume", action="store_true", help="要求已有断点")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if not re.fullmatch(r"[\w-]+", a.exp_name) or min(a.s1_batch, a.s2_batch, a.s1_epochs, a.s2_epochs) < 1:
        p.error("实验名仅允许字母、数字、下划线和连字符，batch 和 epochs 须为正数")
    job = Run(a)
    if not a.dry_run:
        job.state_dir.mkdir(parents=True, exist_ok=True)
        lock = (job.state_dir / "run.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    job.preflight()
    for stage in (["prep", "s2", "s1"] if a.stage == "all" else [a.stage]):
        if stage == "prep":
            job.prep()
        else:
            job.train(stage)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        sys.exit(f"错误 {exc}")
