#!/bin/zsh
# Answer length (chars) per question under the verbosity control vector, patched llama.cpp.
L=/private/tmp/claude-501/s/476237444061/scratchpad/spike
B=/private/tmp/claude-501/s/476237444061/scratchpad/llama.cpp-src/build/bin/llama-completion
VEC=/private/tmp/claude-501/s/476237444061/scratchpad/cvec/prompt-contrast-greedy.allrec.raw.gguf
PERM=/private/tmp/claude-501/s/476237444061/scratchpad/cvec/permuted-verbosity.allrec.raw.gguf
mkdir -p $L/verbosity
QS=("What is a banana?" "How do I boil an egg?" "Why is the sky blue?" "What does a compiler do?" "Should I learn Python or JavaScript first?")
echo "cond\tq\tchars\ttokens_approx"
for i in {1..5}; do
  q=$QS[$i]
  for cond in base:0:$VEC plus:0.0377:$VEC minus:-0.0754:$VEC perm:0.0377:$PERM; do
    name=${cond%%:*}; rest=${cond#*:}; s=${rest%%:*}; v=${rest#*:}
    out=$(NTOK=1500 $L/cv.sh $B $s "$q" $v)
    print -r -- "$out" > $L/verbosity/q${i}_$name.txt
    echo "$name\t$i\t${#out}\t$(( ${#out} / 4 ))"
  done
done
