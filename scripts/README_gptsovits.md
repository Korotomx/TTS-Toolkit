# 公开语料 v2ProPlus 单卡微调

从 /mnt/d/tts_paper/TTS-Toolkit 执行。若脚本已放在 /mnt/d/tts_paper/scripts，改从 /mnt/d/tts_paper 执行。沿用 runtime 的 venv 与预训练模型。运行时工作目录在临时目录内，训练数据仅来自 manifest 的 D_ft。

```bash
cd /mnt/d/tts_paper/TTS-Toolkit
source $HOME/rosy_voice_runtime/venv/bin/activate
python -B scripts/train_job.py  # 只打印配置
OMP_NUM_THREADS=4 python -B scripts/prepare_gptsovits.py --limit 5 --offline-smoke
```

离线干跑会挑选五条无同形异音词的句子，运行上游内置英语词典和 G2P。它跳过初始化时会被替换的 NLTK 词典和这些句子不依赖的词性标注。每次新建 /tmp/gptsovits-*，正式任务不会使用这些产物。实测 CPU 约 35 秒。英文不生成 3-bert。语义提取时上游会忽略额外的 sv_emb、ge_to512、prelu 权重，extract_latent 只接收 HuBERT 特征。

正式英文处理需要联网补齐 NLTK 数据。先在已激活环境运行以下命令，确认正常后再启动后台任务。

```bash
python -m nltk.downloader cmudict averaged_perceptron_tagger averaged_perceptron_tagger_eng
python -B scripts/prepare_gptsovits.py --limit 5
```

## 正式任务

```bash
cd /mnt/d/tts_paper/TTS-Toolkit
source $HOME/rosy_voice_runtime/venv/bin/activate
run=/mnt/d/tts_paper/runs/ljspeech_s42
mkdir -p "$run/logs"
nohup env OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 bash -c 'python -B scripts/prepare_gptsovits.py && python -B scripts/train_job.py --train' >"$run/logs/job.log" 2>&1 </dev/null &
echo $!
```

300 条录音转为 dataset/wav 下的单声道 32 kHz PCM16。dataset/train.list 每行格式为 `文件名.wav|说话人|en|文本`。核验音素表、HuBERT、32 kHz 音频、SV、语义表与 D_ft 一致后才开始训练。单卡 GPU 0，SoVITS 12 轮、GPT 20 轮，batch 2，混合精度。每轮导出到 weights/SoVITS 和 weights/GPT，阶段日志和配置在 logs，借助符号链接将 SoVITS 断点与 train.log 归入 logs，恢复断点在 logs/logs_s2_v2ProPlus 与 logs/logs_s1_v2ProPlus。已有 dataset/wav 或 weights 时相应阶段拒绝重复创建，失败后请先归档整个运行目录。仅完成预处理后可单独运行 `python -B scripts/train_job.py --train`。

预处理粗估 5–35 分钟。按每轮约 150 个 batch、两阶段合计约 4800 步，假设每步 0.3–2 秒，计算约 24–160 分钟，另计每轮读写断点时间。未实测 GPU，建议按首轮日志校准并预留充足磁盘。

复用于 THCHS-30 时，两个脚本均加 `--corpus thchs30`，后台日志目录相应改为 thchs30_s42。使用 100 条中文 D_ft，要求有 BERT 特征，无需英文离线选项。s42 指 manifest 切分，训练沿用上游模板随机种子。
