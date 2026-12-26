#!/bin/bash
set -eu
cd "$(dirname "$0")"/..
fetch() {
  local dir="data/models/$2" file
  mkdir -p "$dir/1_Pooling"
  for file in config.json model.safetensors special_tokens_map.json tokenizer.json tokenizer_config.json vocab.txt ${3:-}; do
    if ! test -s "$dir/$file"; then
      curl -fLsS --retry 4 "https://huggingface.co/$1/resolve/$2/$file" -o "$dir/$file.part"
      mv "$dir/$file.part" "$dir/$file"
    fi
  done
}
fetch sentence-transformers/all-MiniLM-L6-v2 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 '1_Pooling/config.json modules.json config_sentence_transformers.json sentence_bert_config.json'
fetch cross-encoder/ms-marco-MiniLM-L-6-v2 233902d25c440f23af6f7d6e94d2946bac0bee0a
