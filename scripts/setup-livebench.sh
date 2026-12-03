#!/usr/bin/env bash
# Build LiveBench v1's grader environment and fetch the questions `lab eval livebench` runs. Safe to run again:
# every step checks what is already there.
#
#   <LIVEBENCH>/                 a clone of LiveBench/LiveBench at the pinned commit; v1/ is the benchmark
#   <LIVEBENCH>/venv             its own uv venv, with v1 installed editable and its constraints applied
#   <LIVEBENCH>/nltk_data        tokenizers the instruction-following grader loads
#   <LIVEBENCH>/requirements.lock  what the venv ended up with
#   <HF_HOME>                    the Hugging Face cache the questions download into
#   <DATASETS>/livebench-<release>.jsonl  the release's questions without coding, as v1's loader returns them
#
# The paths come from lab/src/lab/paths.py (LAB_LIVEBENCH, HF_HOME and LAB_MODELS override them). The GPU is not
# touched.
set -Eeuo pipefail

COMMIT=21652adc6b6b99164ed7ca4c5fd04900a6a298b1
REPO_URL=https://github.com/LiveBench/LiveBench.git

repo=$(cd "$(dirname "$0")/.." && pwd)
read -r dir hf_home questions release < <(cd "$repo/lab" && uv run --quiet python -c \
  'from lab import paths; print(paths.LIVEBENCH, paths.HF_HOME, paths.LIVEBENCH_QUESTIONS, paths.LIVEBENCH_RELEASE)')
[ -n "$release" ] || { echo "could not read the lab's paths" >&2; exit 1; }
bridge="$repo/lab/src/lab/evals/drivers/livebench_bridge.py"

if [ ! -d "$dir/.git" ]; then
  git init -q "$dir"
  git -C "$dir" remote add origin "$REPO_URL"
fi
if [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null)" != "$COMMIT" ]; then
  git -C "$dir" fetch -q --depth 1 origin "$COMMIT"
  git -C "$dir" -c advice.detachedHead=false checkout -q "$COMMIT"
fi
chmod go-w "$dir"  # NLTK refuses data under a directory others can write to
if [ -n "$(git -C "$dir" status --porcelain --untracked-files=no)" ]; then
  echo "$dir has local changes to tracked files; refusing to grade with a modified LiveBench" >&2
  exit 1
fi

py="$dir/venv/bin/python"
[ -x "$py" ] || uv venv -q --python 3.12 "$dir/venv"
# lxml: pandas reads the HTML tables of tablereformat with it, and v1 doesn't declare it, so without it those
# answers score 0 with an ImportError.
uv pip install -q --python "$py" -e "$dir/v1" lxml -c "$dir/constraints.txt"
# The IFBench instructions module downloads spaCy's English model on import if it's missing; install it here.
spacy_minor=$("$py" -I -c 'import spacy; print(".".join(spacy.__version__.split(".")[:2]))')
"$py" -I -c 'import spacy, sys; sys.exit(0 if spacy.util.is_package("en_core_web_sm") else 1)' 2>/dev/null ||
  uv pip install -q --python "$py" \
    "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-$spacy_minor.0/en_core_web_sm-$spacy_minor.0-py3-none-any.whl"
uv pip freeze --python "$py" > "$dir/requirements.lock"

NLTK_DATA="$dir/nltk_data" "$py" -I -c '
import nltk, os
for pkg in ("punkt", "punkt_tab", "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng", "stopwords"):
    nltk.download(pkg, download_dir=os.environ["NLTK_DATA"], quiet=True)'

if [ ! -s "$questions" ]; then
  mkdir -p "$(dirname "$questions")" "$hf_home"
  HF_HOME="$hf_home" "$py" -I "$bridge" export --release "$release" --exclude coding --commit "$COMMIT" --out "$questions"
fi
echo "LiveBench v1 at $dir ($COMMIT), $(wc -l < "$questions") questions in $questions"
