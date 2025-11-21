# TuneLLM

This repository is the main resource for finetuning LLMs (Large Language Models) in vulnerability detection.

For this task, we use a Java dataset named ProjectKB, which is available via the provided link. This dataset includes real-world vulnerabilities collected from various GitHub projects.

## Steps to Finetune Models

1. **Install Requirements**
```sh
pip install -r requirements.txt
```
2. **Finetune and Evaluate Llama-3**

```sh
	python3 -B TuneLLama/finetunellama.py
	```
3. **Tune and Evaluate DeepSeek**

```sh
	python -B TuneDeepSeek/tunedeepseek.py
	```
4. **Tune and Evaluate Gemma**
```sh
	python3 -B TuneGemma/tuneGemma.py
	```





Fix error

clear the cashe with loaded models

rm -rf ~/.cache/unsloth ~/.cache/triton
python3 -m pip uninstall -y triton

python3 - <<'EOF'
try:
    import triton
except ImportError:
    print("✅ Triton removed, safe to train now.")
EOF









conda activate


in  ./Rosmael/

source miniconda3/bin/activate  # to activate the miniconda

conda create --name py310_env python=3.10.18

conda activate py310_env


conda install --file requirements.txt




# currently for I am using new for llama