"""python scripts/rank_sweep.py --config configs/qwen_coder_0.5b_t4.yaml --ranks 8 16 64"""
from lora_lab.cli import sweep_main

if __name__ == "__main__":
    sweep_main()
