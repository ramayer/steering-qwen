#!/bin/zsh
# cv.sh BIN SCALE "question" [VECTOR] -> answer text (greedy, thinking skipped). NTOK sets max tokens.
BIN=$1; SCALE=$2; Q=$3
V=${4:-/private/tmp/claude-501/s/476237444061/scratchpad/cvec/prompt-contrast-greedy.allrec.raw.gguf}
M=~/models/qwen4-gsq/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
P=$'<|im_start|>user\n'"$Q"$'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
args=(-m $M -ngl 99 -c 4096 --temp 0 -n ${NTOK:-400} -no-cnv --no-display-prompt -p "$P")
if [[ $SCALE != 0 ]]; then
  args+=(--control-vector-scaled "$V:$SCALE" --control-vector-layer-range 4 39)
fi
$BIN "${args[@]}" 2>/dev/null
