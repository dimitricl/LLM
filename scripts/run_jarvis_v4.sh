#!/bin/zsh
# Jarvis v4: SFT from anneal_a for basic conversation, then evaluations and int8 export.
# Needs data/sft/packed_v9_jarvis4 (scripts/build_jarvis_v9_conv.py). Resumes if interrupted.
#   nohup scripts/run_jarvis_v4.sh > logs/jarvis4_run.log 2>&1 &
# Pass bar, set before training:
#   conversation judge >= 22/38 at T=0 (jarvis2 and jarvis3: 8), neutral calcul >= 6/8 and
#   ignorance >= 3/4 on two seeds out of three, facts said in chat >= 8/40, regression >= 17/21.
set -e
export MLX_ENABLE_TF32=0 MLX_USE_CUDA_GRAPHS=0  # CUDA only, ignored on Metal
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
PY=.venv/bin/python
OUT=runs/sft_v9_jarvis4
D=data/sft/packed_v9_jarvis4
R=logs/jarvis4_results.txt
BUNDLE=exports/tinyllm-v9-jarvis4/tinyllm-v9
step() { echo "[$(date +%H:%M:%S)] $*"; }

resume=()
[[ -d $OUT/checkpoints/latest ]] && resume=(--resume $OUT/checkpoints/latest)

step "training"
$PY -m tinyllm.sft_train \
  --base-config runs/pretrain_v9/config.json \
  --base-checkpoint runs/sft_v9_anneal_a/checkpoints/best \
  --train-tokens $D/train.tokens.bin --train-mask $D/train.mask.bin \
  --val-tokens $D/val.tokens.bin --val-mask $D/val.mask.bin \
  --replay-bin data/v9/pretrain/tokenized/train.bin --replay-ratio 0.10 --context-len 320 \
  --output-dir $OUT --steps 2400 --micro-batch 4 --grad-accum 8 --lr 1e-5 \
  --weight-decay 0.01 --grad-clip 1.0 --eval-interval 200 --eval-batches 40 --save-interval 200 \
  --log-interval 25 --seed 42 --dtype bfloat16 $resume >> logs/jarvis4_train.log 2>&1

step "export int8"
tmp=$(mktemp -d)
$PY -m tinyllm.quantize --run-dir $OUT --bits 8 --out $tmp/q8 > /dev/null
mkdir -p $BUNDLE
$PY scripts/fp16_embeddings.py $tmp/q8/model.safetensors $BUNDLE/model.safetensors
cp $tmp/q8/config.json $tmp/q8/tokenizer.json $BUNDLE/
rm -rf $tmp

step "evaluation"
{
  echo "== conversation judge (jarvis2 and jarvis3: 8/38 at T=0)"
  python3 scripts/eval_conversation.py --model-dir $BUNDLE --verbose --json-out logs/judge_j4.json
  echo "== neutral bench with tools, seeds 1-3 (jarvis2: 20, 19, 20 ; jarvis3: 16, 19, 15)"
  for s in 1 2 3; do
    $PY scripts/bench_neutral.py --backend tinyllm_run --model $OUT:best --tools --max-tokens 160 \
      --seed $s --json-out logs/neutral_j4_s$s.json | grep -E "^  [a-zé_]+ +[0-9]+/[0-9]+|^Score"
  done
  echo "== chat regression (jarvis2: 18/21 ; jarvis3: 16/21)"
  $PY scripts/chat_regression.py --run-dir $OUT --seed 42 | tail -30
  echo "== knowledge probe (chat says: jarvis2 2/40, jarvis3 10/40)"
  $PY scripts/probe_knowledge.py --base ~/backups/tinyllm/pretrain_v9_best \
    --chat $OUT/checkpoints/best --verbose
} > $R 2>&1
step "DONE: results in $R"
