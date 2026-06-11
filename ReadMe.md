
# 1. Install dependencies
pip install transformers torch accelerate sentencepiece \
            huggingface_hub seaborn matplotlib tqdm

# 2. Authenticate with HF
python -c "from huggingface_hub import login; login()"

# 3. Re-run your simulation with gemma3:12b via Ollama as normal
#    Save governance rule texts to a log file

# 4. Parse your logs (adjust parse_logs.py to match your format)
python parse_logs.py your_simulation_log.json

# 5. Run extraction (first run downloads ~24GB — subsequent runs are instant)
python extract_hidden.py

# 6. Generate figures
pip install seaborn
python visualise.py





from transformers import AutoProcessor, AutoModelForMultimodalLM

processor = AutoProcessor.from_pretrained("google/gemma-4-12B-it")
model = AutoModelForMultimodalLM.from_pretrained("google/gemma-4-12B-it")