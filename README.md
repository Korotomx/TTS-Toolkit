# 单说话人 TTS 微调实验工具箱

用于自录或已授权的角色语音实验。围绕 GPT-SoVITS，把中文录音清洗、分层留出、特征验收、单卡微调、本地推理和配对评测串起来。可以分别回答「训练到哪一轮」「换参考有没有用」「停顿从哪里来」。工具由实际实验脚本精简而来，历史数字仅作排障示范。

## 运行前

- Linux 或 WSL、Bash、Python 3.10+。先激活与本地 GPT-SoVITS 兼容的 Python 环境。训练使用 Linux 文件锁、单张 CUDA 卡和混合精度。独立测量只需 Python 和 NumPy。
- 清洗另需 SciPy、SoundFile、libsndfile 和 pyloudnorm。服务使用 PyYAML、PyTorch、Uvicorn 及上游完整依赖。可用本地轮包目录补齐工具依赖，版本须兼容上游。
- 自备含 `api_v2.py` 和 `GPT_SoVITS/` 的可信上游副本。训练适配 v2ProPlus，要求有 `configs/s2v2ProPlus.json`、`configs/s1longer-v2.yaml` 和相应训练入口；脚本针对 GPT-SoVITS `main` 的 `6d51ffc`（2026-11-12）核验，其他版本可能需要适配。预训练目录默认在上游的 `GPT_SoVITS/pretrained_models`，需备齐 BERT、HuBERT、说话人编码器、语种识别文件和 S1、S2 G/D 权重。以训练预检列出的文件布局为准。不同上游版本的模板和热切接口可能不同。
- 私有工作区与上游都放在本仓库外。清洗报告含转写，运行产物、模型、命令历史和服务输出都按私有资料处理。仅加载可信权重，仅在受信任的本机运行，避免其他客户端同时换权重。

## 快速开始

从仓库根目录执行。将下面的路径替换为真实绝对路径。`TTS_RUNTIME` 直接指向上游仓库根目录。已有环境可跳过安装命令。

```bash
export TTS_RUNTIME=/path/to/GPT-SoVITS
export WORK=/path/to/private-work
mkdir -p "$WORK"
python3 -m pip install --no-index --find-links /path/to/wheels numpy scipy soundfile pyloudnorm PyYAML
```

**第一步**　按[自录示例](examples/README.md)准备输入。若只想体验评测，可以直接用已有授权模型和手工留出清单，从第三步开始。

```bash
python3 scripts/prepare_dataset.py --manifest "$WORK/input.json" --output "$WORK/clean" --holdout 2
python3 scripts/audit_metrics.py "$WORK/ref.wav"
```

**第二步**　使用足量数据训练。先在命令末尾加 `--dry-run` 检查路径与计划，它仍需要本地模型和模板。正式运行前停掉推理服务。

```bash
python3 scripts/train_wrapper.py all --repo "$TTS_RUNTIME" --dataset-dir "$WORK/clean" \
  --exp-dir "$WORK/run1" --s2-batch 2 --s1-batch 2 --s2-epochs 6 --s1-epochs 8
```

导出在 `$WORK/run1/weights/s1` 和 `$WORK/run1/weights/s2`。可将 `all` 换成 `prep`、`s2`、`s1` 分段验收。

**第三步**　复制 [YAML 示例](configs/example_config.yaml) 到 `$WORK/infer.yaml`，填入两份匹配的推理权重和两个编码器目录的绝对路径。YAML 不展开环境变量。若上游要求完整模板，将示例的 custom 节合并到私有模板。启动后等待加载完成。

```bash
bash scripts/start_tts.sh "$WORK/infer.yaml" 9880
```

**第四步**　在另一终端激活相同环境，设置同一个 WORK。参考转写必须与录音逐字相符。下列命令使用当前模型，分别做单参考基线和多参考交叉比较。输出目录必须尚不存在。加 `--dry-run` 可离线读取音频并核对计划数量。

```bash
python3 scripts/eval_profiles.py --holdout "$WORK/clean/holdout.list" \
  --ref "$WORK/ref.wav" --prompt-text '窗边的薄荷长出了两片新叶子。' --out "$WORK/base"
python3 scripts/exp_refs_and_sampling.py --holdout "$WORK/clean/holdout.list" \
  --refs "$WORK/refs.list" --seed 42 --cut cut0 --interval 0.3 --out "$WORK/grid"
```

两条命令均可追加多个 `--profile "LABEL=GPT_PATH,VITS_PATH"`。例如设置好各权重环境变量后，追加 `--profile "early=$S1_E6,$S2_E6" --profile "late=$S1_E8,$S2_E6"`。需要上游的 `/set_gpt_weights`、`/set_sovits_weights`、`/set_refer_audio` 都返回成功。若热切失败，使用各自的私有 YAML 分别重启，省略该参数并分目录评测。默认请求本机 9880 端口，使用 `--port` 修改。

查看输出的 `metrics.json`，先看失败数，再比较配对误差和盲听偏好。完整步骤见[流程](docs/01_pipeline.md)、[排障](docs/02_pitfalls_and_fixes.md)、[评测](docs/03_evaluation.md)、[优化顺序](docs/04_optimization_playbook.md)与[发布检查](docs/05_leak_check.md)。

## 授权与责任

原创代码和文档均采用 [MIT](LICENSE)。请确认说话人同意和训练、合成、展示的许可范围。工具不提供数据或模型，不保证声音相似度和特定硬件性能。详见 [NOTICE](NOTICE.md)。
