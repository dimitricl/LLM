#!/bin/zsh
# Jarvis v3: 900-step SFT from anneal_a, then the evaluations. Resumes if interrupted.
# Needs data/sft/packed_v9_jarvis3 (scripts/build_jarvis_v9_facts.py).
#   nohup scripts/run_jarvis_v3.sh > logs/jarvis3_run.log 2>&1 &
set -e
export MLX_ENABLE_TF32=0 MLX_USE_CUDA_GRAPHS=0  # CUDA only, ignored on Metal
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
PY=.venv/bin/python
OUT=runs/sft_v9_jarvis3
D=data/sft/packed_v9_jarvis3
R=logs/jarvis3_results.txt
step() { echo "[$(date +%H:%M:%S)] $*"; }

resume=()
[[ -d $OUT/checkpoints/latest ]] && resume=(--resume $OUT/checkpoints/latest)

step "training"
$PY -m tinyllm.sft_train \
  --base-config runs/pretrain_v9/config.json \
  --base-checkpoint runs/sft_v9_anneal_a/checkpoints/best \
  --train-tokens $D/train.tokens.bin --train-mask $D/train.mask.bin \
  --val-tokens $D/val.tokens.bin --val-mask $D/val.mask.bin \
  --replay-bin data/v9/pretrain/tokenized/train.bin --replay-ratio 0.10 \
  --output-dir $OUT --steps 900 --micro-batch 4 --grad-accum 8 --lr 1e-5 \
  --weight-decay 0.01 --grad-clip 1.0 --eval-interval 100 --eval-batches 20 --save-interval 100 \
  --log-interval 25 --seed 42 --dtype bfloat16 $resume >> logs/jarvis3_train.log 2>&1

step "evaluation"
{
  echo "== neutral bench with tools, seeds 1-3 (jarvis2: 20, 19, 20)"
  for s in 1 2 3; do
    $PY scripts/bench_neutral.py --backend tinyllm_run --model $OUT:best --tools --max-tokens 160 \
      --seed $s --json-out logs/neutral_j3_s$s.json | grep -E "^  [a-zé_]+ +[0-9]+/[0-9]+|^Score"
  done
  echo "== chat regression (jarvis2: 18/21)"
  $PY scripts/chat_regression.py --run-dir $OUT --seed 42 | tail -25
  echo "== knowledge probe (jarvis2 chat: picks 15/40, says 2/40)"
  $PY scripts/probe_knowledge.py --base ~/backups/tinyllm/pretrain_v9_best \
    --chat $OUT/checkpoints/best --verbose
} > $R 2>&1
step "DONE: results in $R"
