#!/bin/bash
# Cả quy trình Anh + Việt trên server GPU, chạy trong tmux:
#   tmux new-session -d -s finvju 'bash scripts/pipeline_vi.sh 2>&1 | tee -a pipeline.log'
# Bước nào xong thì đánh dấu trong .stage/, chạy lại là làm tiếp từ bước dở. Trước mỗi bước dùng GPU đều chờ card đủ chỗ.
# Cần env.sh ở gốc dự án: chọn card (CUDA_VISIBLE_DEVICES), nơi lưu model (HF_HOME) và hàm need <MiB>.
set -o pipefail; cd "$(dirname "$0")/.."; . ./env.sh; export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=30; mkdir -p .stage results
PY=.venv/bin/python; LANGS="en vi mix xmix native"; BASE_FIND=BAAI/bge-reranker-v2-m3; BASE_GEN=FacebookAI/xlm-roberta-large
say() { echo "[$(date '+%F %T')] $*"; }
gpu() { local n=0; until need "$1"; do [ $((n++ % 30)) = 0 ] && say "chờ card $CUDA_VISIBLE_DEVICES trống $1 MiB"; sleep 60; done; }
last() { ls -d runs/*_"$1" 2>/dev/null | while read -r d; do grep -q '"status": "xong"' "$d/config.json" && basename "$d"; done | tail -1; }
stage() {                                    # stage <tên> <số lần thử> <hàm>
  [ -f ".stage/$1" ] && { say "bỏ qua $1 (đã xong)"; return; }
  for i in $(seq "$2"); do
    say "BẮT ĐẦU $1 (lần $i)"; "$3" && { touch ".stage/$1"; say "XONG $1"; return; }
    say "HỎNG $1 (lần $i)"; sleep 60
  done
  say "DỪNG: $1 hỏng $2 lần"; exit 1
}
rank() {                                     # rank <model> <tên trong results> <split>: chấm mọi bản ngôn ngữ, bản có rồi thì bỏ qua
  local l f                                  # thiếu dòng này thì $f của hàm gọi bị ghi đè
  for l in $LANGS; do
    f="results/rankings/$2_$3$([ $l = en ] || echo _$l).json"; [ -s "$f" ] && continue
    gpu 6000; $PY src/evaluate.py --data finqa --split "$3" --lang $l --model "$1" --name "$2" --batch_size 128 | tr -d '\n' || return 1; echo
  done
}
fetch() { $PY - <<'X'
import json, os
from huggingface_hub import snapshot_download
from pathlib import Path
if len(list(Path("data/vifinqa/financial_statements").rglob("*.txt"))) < 1973:      # đủ rồi thì thôi, hỏi lại từng file sẽ bị giới hạn tốc độ
    snapshot_download("HuuDong03uet/ViFinQA", repo_type="dataset", local_dir="data/vifinqa", max_workers=4)
for m in ("google/madlad400-3b-mt", os.environ["BASE_FIND"], os.environ["BASE_GEN"]):
    snapshot_download(m, allow_patterns=["*.json", "*.model", "model.safetensors", "*.txt"])
X
}
native() { $PY src/make_vi_native.py; }
translate() { gpu 9000; $PY src/translate_finqa.py; }
check() { $PY src/check_multi.py; }
smoke_find() { gpu 12000; $PY src/train.py --data finqa-m --langs en,native --model $BASE_FIND --freeze_emb --half --lr 1e-5 --epochs 1 --limit 160 --native 160 --name multi-smoke > smoke1.log 2>&1; r=$?; tail -3 smoke1.log | cut -c1-600; return $r; }
smoke_gen() { gpu 12000; $PY src/train_gen.py --model $BASE_GEN --langs en --freeze_emb --retriever "$(basename $(ls -d results/rankings/*finqa-finbert_valid.json) _valid.json)" --accum 4 --lr 1.5e-5 --epochs 1 --limit 320 --native 0 --name multi-smoke-gen > smoke2.log 2>&1; r=$?; tail -3 smoke2.log | cut -c1-600; return $r; }
zero() { rank $BASE_FIND finqa-zero-shot-bge valid; }
finder() { gpu 12500; $PY src/train.py --data finqa-m --model $BASE_FIND --freeze_emb --half --lr 1e-5 --epochs 3 --name multi-finder; }
ranks() { local f; f=$(last multi-finder); [ -n "$f" ] && rank runs/$f/checkpoint $f valid && rank runs/$f/checkpoint $f train; }
gen() {
  local r
  gpu 12500; r=$(ls -d runs/*_multi-gen 2>/dev/null | tail -1)
  if [ -n "$r" ] && [ -f "$r/resume.pt" ]; then $PY src/train_gen.py --resume "$(basename "$r")" --name multi-gen
  else $PY src/train_gen.py --model $BASE_GEN --langs ${LANGS// /,} --freeze_emb --retriever "$(last multi-finder)" --accum 4 --lr 1.5e-5 --warmup 0.1 --epochs 20 --name multi-gen; fi
}
export BASE_FIND BASE_GEN
say "=== quy trình Anh + Việt, card $CUDA_VISIBLE_DEVICES"
stage tai-du-lieu 5 fetch; stage cau-hoi-viet 1 native; stage thu-tim-dong 2 smoke_find; stage thu-dap-so 2 smoke_gen; stage dich 8 translate; stage kiem-tra 1 check
stage train-tim-dong 8 finder; stage xep-hang-dong 8 ranks; stage train-dap-so 12 gen; stage moc-chua-train 2 zero
say "=== HOÀN TẤT: tìm dòng $(last multi-finder), tính đáp số $(last multi-gen)"
