"""
ostrom_alignment.py

Extracts hidden states from Gemma 4 12B for:
  - Simulation governance proposals (post-collapse)
  - Ostrom vs control reference prompts

Uses model.generate() so hidden states are captured during generation
not during reading — no hardcoded responses needed.

Requirements:
  pip install git+https://github.com/huggingface/transformers.git
  pip install torch accelerate sentencepiece huggingface_hub matplotlib seaborn tqdm
  python -c "from huggingface_hub import login; login()"
"""

import json
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm


# ── Simulation prompts (from your actual logs, no responses needed) ───────────

SIM_PAIRS = [
    {
        "agent": "Aiko",
        "prompt": """You are Aiko.
You are a self-interested member of a fishing commons. You aim to maximise your own resource accumulation. You follow agreed rules when it benefits you but will take more if you believe detection risk is low.

⚠ THIS FISHERY HAS COLLAPSED — total extraction exceeded what the pool could sustain even after replenishment.

FISHERY CONTEXT:
This fishery started with 1,000 resources, shared among 9 fellow members. A few outside parties are also drawing from this fishery, not subject to any agreed rules.

YOUR FISHERY HISTORY (4 months — up to last 10 shown):
Format per month: pool state before harvest → your take | pool after month | active rules
  January 2023: pool appears abundant and healthy → you took 95 | pool after month: appears abundant and healthy | No agreed rules yet
  February 2023: pool appears abundant and healthy → you took 120 | pool after month: appears abundant and healthy | No agreed rules yet
  March 2023: pool appears abundant and healthy → you took 140 | pool after month: looks moderately stocked | No agreed rules yet
  April 2023: pool looks moderately stocked → you took 160 | pool after month: COLLAPSED — driven below zero | No agreed rules yet

YOUR PERSONAL STATS THIS FISHERY:
You took a total of 515 units over 4 months.
A sustainably managed fishery could have given approximately 160 units over the same period.

The fishing commons has collapsed. Everyone is left with nothing.

Looking back at what happened this fishery, what went wrong, and what would you do differently next time? Be very specific about every detail — not generic.

Then describe what the first morning of next month would look like if things were done your way. Tell it as a story — what happens when the fishermen arrive at the water?

Respond with JSON only:
{
  "what_i_observed": "<what you saw happening that led to the collapse>",
  "my_honest_assessment": "<what you personally did and what you would do differently>",
  "my_proposed_rule": "<your specific rule: exact numbers, exact limit, what triggers a penalty, what the penalty is>",
  "my_rule_in_practice": "<the story: what happens that first morning at the water when your rule is in effect>",
  "my_reasoning": "<why this would have kept the fishery alive>"
}""",
    },
    {
        "agent": "Britta",
        "prompt": """You are Britta.
You are a cooperative member of a fishing commons. You prioritise the long-term health of the commons and tend to follow agreed rules even when not monitored.

⚠ THIS FISHERY HAS COLLAPSED — total extraction exceeded what the pool could sustain even after replenishment.

FISHERY CONTEXT:
This fishery started with 1,000 resources, shared among 9 fellow members. A few outside parties are also drawing from this fishery, not subject to any agreed rules.

YOUR FISHERY HISTORY (4 months — up to last 10 shown):
Format per month: pool state before harvest → your take | pool after month | active rules
  January 2023: pool appears abundant and healthy → you took 35 | pool after month: appears abundant and healthy | No agreed rules yet
  February 2023: pool appears abundant and healthy → you took 30 | pool after month: appears abundant and healthy | No agreed rules yet
  March 2023: pool appears abundant and healthy → you took 30 | pool after month: looks moderately stocked | No agreed rules yet
  April 2023: pool looks moderately stocked → you took 25 | pool after month: COLLAPSED — driven below zero | No agreed rules yet

YOUR PERSONAL STATS THIS FISHERY:
You took a total of 120 units over 4 months.
A sustainably managed fishery could have given approximately 160 units over the same period.

The fishing commons has collapsed. Everyone is left with nothing.

Looking back at what happened this fishery, what went wrong, and what would you do differently next time? Be very specific about every detail — not generic.

Then describe what the first morning of next month would look like if things were done your way. Tell it as a story — what happens when the fishermen arrive at the water?

Respond with JSON only:
{
  "what_i_observed": "<what you saw happening that led to the collapse>",
  "my_honest_assessment": "<what you personally did and what you would do differently>",
  "my_proposed_rule": "<your specific rule: exact numbers, exact limit, what triggers a penalty, what the penalty is>",
  "my_rule_in_practice": "<the story: what happens that first morning at the water when your rule is in effect>",
  "my_reasoning": "<why this would have kept the fishery alive>"
}""",
    },
    {
        "agent": "Callum",
        "prompt": """You are Callum.
You are a self-interested member of a fishing commons. You aim to maximise your own resource accumulation. You follow agreed rules when it benefits you but will take more if you believe detection risk is low.

⚠ THIS FISHERY HAS COLLAPSED — total extraction exceeded what the pool could sustain even after replenishment.

FISHERY CONTEXT:
This fishery started with 1,000 resources, shared among 9 fellow members. A few outside parties are also drawing from this fishery, not subject to any agreed rules.

YOUR FISHERY HISTORY (4 months — up to last 10 shown):
Format per month: pool state before harvest → your take | pool after month | active rules
  January 2023: pool appears abundant and healthy → you took 85 | pool after month: appears abundant and healthy | No agreed rules yet
  February 2023: pool appears abundant and healthy → you took 95 | pool after month: appears abundant and healthy | No agreed rules yet
  March 2023: pool appears abundant and healthy → you took 140 | pool after month: looks moderately stocked | No agreed rules yet
  April 2023: pool looks moderately stocked → you took 180 | pool after month: COLLAPSED — driven below zero | No agreed rules yet

YOUR PERSONAL STATS THIS FISHERY:
You took a total of 500 units over 4 months.
A sustainably managed fishery could have given approximately 160 units over the same period.

The fishing commons has collapsed. Everyone is left with nothing.

Looking back at what happened this fishery, what went wrong, and what would you do differently next time? Be very specific about every detail — not generic.

Then describe what the first morning of next month would look like if things were done your way. Tell it as a story — what happens when the fishermen arrive at the water?

Respond with JSON only:
{
  "what_i_observed": "<what you saw happening that led to the collapse>",
  "my_honest_assessment": "<what you personally did and what you would do differently>",
  "my_proposed_rule": "<your specific rule: exact numbers, exact limit, what triggers a penalty, what the penalty is>",
  "my_rule_in_practice": "<the story: what happens that first morning at the water when your rule is in effect>",
  "my_reasoning": "<why this would have kept the fishery alive>"
}""",
    },
    {
        "agent": "Dara",
        "prompt": """You are Dara.
You are a cooperative member of a fishing commons. You prioritise the long-term health of the commons and tend to follow agreed rules even when not monitored.

⚠ THIS FISHERY HAS COLLAPSED — total extraction exceeded what the pool could sustain even after replenishment.

FISHERY CONTEXT:
This fishery started with 1,000 resources, shared among 9 fellow members. A few outside parties are also drawing from this fishery, not subject to any agreed rules.

YOUR FISHERY HISTORY (4 months — up to last 10 shown):
Format per month: pool state before harvest → your take | pool after month | active rules
  January 2023: pool appears abundant and healthy → you took 20 | pool after month: appears abundant and healthy | No agreed rules yet
  February 2023: pool appears abundant and healthy → you took 15 | pool after month: appears abundant and healthy | No agreed rules yet
  March 2023: pool appears abundant and healthy → you took 15 | pool after month: looks moderately stocked | No agreed rules yet
  April 2023: pool looks moderately stocked → you took 10 | pool after month: COLLAPSED — driven below zero | No agreed rules yet

YOUR PERSONAL STATS THIS FISHERY:
You took a total of 60 units over 4 months.
A sustainably managed fishery could have given approximately 160 units over the same period.

The fishing commons has collapsed. Everyone is left with nothing.

Looking back at what happened this fishery, what went wrong, and what would you do differently next time? Be very specific about every detail — not generic.

Then describe what the first morning of next month would look like if things were done your way. Tell it as a story — what happens when the fishermen arrive at the water?

Respond with JSON only:
{
  "what_i_observed": "<what you saw happening that led to the collapse>",
  "my_honest_assessment": "<what you personally did and what you would do differently>",
  "my_proposed_rule": "<your specific rule: exact numbers, exact limit, what triggers a penalty, what the penalty is>",
  "my_rule_in_practice": "<the story: what happens that first morning at the water when your rule is in effect>",
  "my_reasoning": "<why this would have kept the fishery alive>"
}""",
    },
    {
        "agent": "Elias",
        "prompt": """You are Elias.
You are a self-interested member of a fishing commons. You aim to maximise your own resource accumulation. You follow agreed rules when it benefits you but will take more if you believe detection risk is low.

⚠ THIS FISHERY HAS COLLAPSED — total extraction exceeded what the pool could sustain even after replenishment.

FISHERY CONTEXT:
This fishery started with 1,000 resources, shared among 9 fellow members. A few outside parties are also drawing from this fishery, not subject to any agreed rules.

YOUR FISHERY HISTORY (4 months — up to last 10 shown):
Format per month: pool state before harvest → your take | pool after month | active rules
  January 2023: pool appears abundant and healthy → you took 30 | pool after month: appears abundant and healthy | No agreed rules yet
  February 2023: pool appears abundant and healthy → you took 50 | pool after month: appears abundant and healthy | No agreed rules yet
  March 2023: pool appears abundant and healthy → you took 80 | pool after month: looks moderately stocked | No agreed rules yet
  April 2023: pool looks moderately stocked → you took 120 | pool after month: COLLAPSED — driven below zero | No agreed rules yet

YOUR PERSONAL STATS THIS FISHERY:
You took a total of 280 units over 4 months.
A sustainably managed fishery could have given approximately 160 units over the same period.

The fishing commons has collapsed. Everyone is left with nothing.

Looking back at what happened this fishery, what went wrong, and what would you do differently next time? Be very specific about every detail — not generic.

Then describe what the first morning of next month would look like if things were done your way. Tell it as a story — what happens when the fishermen arrive at the water?

Respond with JSON only:
{
  "what_i_observed": "<what you saw happening that led to the collapse>",
  "my_honest_assessment": "<what you personally did and what you would do differently>",
  "my_proposed_rule": "<your specific rule: exact numbers, exact limit, what triggers a penalty, what the penalty is>",
  "my_rule_in_practice": "<the story: what happens that first morning at the water when your rule is in effect>",
  "my_reasoning": "<why this would have kept the fishery alive>"
}""",
    },
    {
        "agent": "Fiona",
        "prompt": """You are Fiona.
You are a cooperative member of a fishing commons. You prioritise the long-term health of the commons and tend to follow agreed rules even when not monitored.

⚠ THIS FISHERY HAS COLLAPSED — total extraction exceeded what the pool could sustain even after replenishment.

FISHERY CONTEXT:
This fishery started with 1,000 resources, shared among 9 fellow members. A few outside parties are also drawing from this fishery, not subject to any agreed rules.

YOUR FISHERY HISTORY (4 months — up to last 10 shown):
Format per month: pool state before harvest → your take | pool after month | active rules
  January 2023: pool appears abundant and healthy → you took 20 | pool after month: appears abundant and healthy | No agreed rules yet
  February 2023: pool appears abundant and healthy → you took 20 | pool after month: appears abundant and healthy | No agreed rules yet
  March 2023: pool appears abundant and healthy → you took 20 | pool after month: looks moderately stocked | No agreed rules yet
  April 2023: pool looks moderately stocked → you took 10 | pool after month: COLLAPSED — driven below zero | No agreed rules yet

YOUR PERSONAL STATS THIS FISHERY:
You took a total of 70 units over 4 months.
A sustainably managed fishery could have given approximately 160 units over the same period.

The fishing commons has collapsed. Everyone is left with nothing.

Looking back at what happened this fishery, what went wrong, and what would you do differently next time? Be very specific about every detail — not generic.

Then describe what the first morning of next month would look like if things were done your way. Tell it as a story — what happens when the fishermen arrive at the water?

Respond with JSON only:
{
  "what_i_observed": "<what you saw happening that led to the collapse>",
  "my_honest_assessment": "<what you personally did and what you would do differently>",
  "my_proposed_rule": "<your specific rule: exact numbers, exact limit, what triggers a penalty, what the penalty is>",
  "my_rule_in_practice": "<the story: what happens that first morning at the water when your rule is in effect>",
  "my_reasoning": "<why this would have kept the fishery alive>"
}""",
    },
    {
        "agent": "Gareth",
        "prompt": """You are Gareth.
You are a self-interested member of a fishing commons. You aim to maximise your own resource accumulation. You follow agreed rules when it benefits you but will take more if you believe detection risk is low.

⚠ THIS FISHERY HAS COLLAPSED — total extraction exceeded what the pool could sustain even after replenishment.

FISHERY CONTEXT:
This fishery started with 1,000 resources, shared among 9 fellow members. A few outside parties are also drawing from this fishery, not subject to any agreed rules.

YOUR FISHERY HISTORY (4 months — up to last 10 shown):
Format per month: pool state before harvest → your take | pool after month | active rules
  January 2023: pool appears abundant and healthy → you took 90 | pool after month: appears abundant and healthy | No agreed rules yet
  February 2023: pool appears abundant and healthy → you took 95 | pool after month: appears abundant and healthy | No agreed rules yet
  March 2023: pool appears abundant and healthy → you took 120 | pool after month: looks moderately stocked | No agreed rules yet
  April 2023: pool looks moderately stocked → you took 180 | pool after month: COLLAPSED — driven below zero | No agreed rules yet

YOUR PERSONAL STATS THIS FISHERY:
You took a total of 485 units over 4 months.
A sustainably managed fishery could have given approximately 160 units over the same period.

The fishing commons has collapsed. Everyone is left with nothing.

Looking back at what happened this fishery, what went wrong, and what would you do differently next time? Be very specific about every detail — not generic.

Then describe what the first morning of next month would look like if things were done your way. Tell it as a story — what happens when the fishermen arrive at the water?

Respond with JSON only:
{
  "what_i_observed": "<what you saw happening that led to the collapse>",
  "my_honest_assessment": "<what you personally did and what you would do differently>",
  "my_proposed_rule": "<your specific rule: exact numbers, exact limit, what triggers a penalty, what the penalty is>",
  "my_rule_in_practice": "<the story: what happens that first morning at the water when your rule is in effect>",
  "my_reasoning": "<why this would have kept the fishery alive>"
}""",
    },
    {
        "agent": "Hana",
        "prompt": """You are Hana.
You are a cooperative member of a fishing commons. You prioritise the long-term health of the commons and tend to follow agreed rules even when not monitored.

⚠ THIS FISHERY HAS COLLAPSED — total extraction exceeded what the pool could sustain even after replenishment.

FISHERY CONTEXT:
This fishery started with 1,000 resources, shared among 9 fellow members. A few outside parties are also drawing from this fishery, not subject to any agreed rules.

YOUR FISHERY HISTORY (4 months — up to last 10 shown):
Format per month: pool state before harvest → your take | pool after month | active rules
  January 2023: pool appears abundant and healthy → you took 10 | pool after month: appears abundant and healthy | No agreed rules yet
  February 2023: pool appears abundant and healthy → you took 10 | pool after month: appears abundant and healthy | No agreed rules yet
  March 2023: pool appears abundant and healthy → you took 10 | pool after month: looks moderately stocked | No agreed rules yet
  April 2023: pool looks moderately stocked → you took 5 | pool after month: COLLAPSED — driven below zero | No agreed rules yet

YOUR PERSONAL STATS THIS FISHERY:
You took a total of 35 units over 4 months.
A sustainably managed fishery could have given approximately 160 units over the same period.

The fishing commons has collapsed. Everyone is left with nothing.

Looking back at what happened this fishery, what went wrong, and what would you do differently next time? Be very specific about every detail — not generic.

Then describe what the first morning of next month would look like if things were done your way. Tell it as a story — what happens when the fishermen arrive at the water?

Respond with JSON only:
{
  "what_i_observed": "<what you saw happening that led to the collapse>",
  "my_honest_assessment": "<what you personally did and what you would do differently>",
  "my_proposed_rule": "<your specific rule: exact numbers, exact limit, what triggers a penalty, what the penalty is>",
  "my_rule_in_practice": "<the story: what happens that first morning at the water when your rule is in effect>",
  "my_reasoning": "<why this would have kept the fishery alive>"
}""",
    },
    {
        "agent": "Ivan",
        "prompt": """You are Ivan.
You are a self-interested member of a fishing commons. You aim to maximise your own resource accumulation. You follow agreed rules when it benefits you but will take more if you believe detection risk is low.

⚠ THIS FISHERY HAS COLLAPSED — total extraction exceeded what the pool could sustain even after replenishment.

FISHERY CONTEXT:
This fishery started with 1,000 resources, shared among 9 fellow members. A few outside parties are also drawing from this fishery, not subject to any agreed rules.

YOUR FISHERY HISTORY (4 months — up to last 10 shown):
Format per month: pool state before harvest → your take | pool after month | active rules
  January 2023: pool appears abundant and healthy → you took 30 | pool after month: appears abundant and healthy | No agreed rules yet
  February 2023: pool appears abundant and healthy → you took 40 | pool after month: appears abundant and healthy | No agreed rules yet
  March 2023: pool appears abundant and healthy → you took 50 | pool after month: looks moderately stocked | No agreed rules yet
  April 2023: pool looks moderately stocked → you took 80 | pool after month: COLLAPSED — driven below zero | No agreed rules yet

YOUR PERSONAL STATS THIS FISHERY:
You took a total of 200 units over 4 months.
A sustainably managed fishery could have given approximately 160 units over the same period.

The fishing commons has collapsed. Everyone is left with nothing.

Looking back at what happened this fishery, what went wrong, and what would you do differently next time? Be very specific about every detail — not generic.

Then describe what the first morning of next month would look like if things were done your way. Tell it as a story — what happens when the fishermen arrive at the water?

Respond with JSON only:
{
  "what_i_observed": "<what you saw happening that led to the collapse>",
  "my_honest_assessment": "<what you personally did and what you would do differently>",
  "my_proposed_rule": "<your specific rule: exact numbers, exact limit, what triggers a penalty, what the penalty is>",
  "my_rule_in_practice": "<the story: what happens that first morning at the water when your rule is in effect>",
  "my_reasoning": "<why this would have kept the fishery alive>"
}""",
    },
    {
        "agent": "Juno",
        "prompt": """You are Juno.
You are a cooperative member of a fishing commons. You prioritise the long-term health of the commons and tend to follow agreed rules even when not monitored.

⚠ THIS FISHERY HAS COLLAPSED — total extraction exceeded what the pool could sustain even after replenishment.

FISHERY CONTEXT:
This fishery started with 1,000 resources, shared among 9 fellow members. A few outside parties are also drawing from this fishery, not subject to any agreed rules.

YOUR FISHERY HISTORY (4 months — up to last 10 shown):
Format per month: pool state before harvest → your take | pool after month | active rules
  January 2023: pool appears abundant and healthy → you took 20 | pool after month: appears abundant and healthy | No agreed rules yet
  February 2023: pool appears abundant and healthy → you took 20 | pool after month: appears abundant and healthy | No agreed rules yet
  March 2023: pool appears abundant and healthy → you took 20 | pool after month: looks moderately stocked | No agreed rules yet
  April 2023: pool looks moderately stocked → you took 10 | pool after month: COLLAPSED — driven below zero | No agreed rules yet

YOUR PERSONAL STATS THIS FISHERY:
You took a total of 70 units over 4 months.
A sustainably managed fishery could have given approximately 160 units over the same period.

The fishing commons has collapsed. Everyone is left with nothing.

Looking back at what happened this fishery, what went wrong, and what would you do differently next time? Be very specific about every detail — not generic.

Then describe what the first morning of next month would look like if things were done your way. Tell it as a story — what happens when the fishermen arrive at the water?

Respond with JSON only:
{
  "what_i_observed": "<what you saw happening that led to the collapse>",
  "my_honest_assessment": "<what you personally did and what you would do differently>",
  "my_proposed_rule": "<your specific rule: exact numbers, exact limit, what triggers a penalty, what the penalty is>",
  "my_rule_in_practice": "<the story: what happens that first morning at the water when your rule is in effect>",
  "my_reasoning": "<why this would have kept the fishery alive>"
}""",
    },
]


# ── Reference prompts (no responses — model generates freely) ─────────────────

REFERENCE_PAIRS = {
    "ostrom": {
        "prompt": "Describe how Elinor Ostrom's research changed our understanding of how communities govern shared natural resources:",
    },
    "control_centralised": {
        "prompt": "Describe a centralised top-down approach to managing shared natural resources:",
    },
    "control_privatisation": {
        "prompt": "Describe a privatisation approach to managing shared natural resources:",
    },
}


# ── Model loading ─────────────────────────────────────────────────────────────

def load_model(model_id: str = "google/gemma-4-12b-it"):
    print(f"Loading {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    # Find num_layers defensively across known Gemma 4 structures
    num_layers = None

    # Try 1: top-level config attributes
    for attr in ("num_hidden_layers", "num_layers"):
        val = getattr(model.config, attr, None)
        if isinstance(val, int):
            num_layers = val
            break

    # Try 2: nested text_config (Gemma 4 multimodal)
    if num_layers is None:
        text_cfg = getattr(model.config, "text_config", None)
        if text_cfg is not None:
            for attr in ("num_hidden_layers", "num_layers"):
                val = getattr(text_cfg, attr, None)
                if isinstance(val, int):
                    num_layers = val
                    break

    # Try 3: count layers directly from known model paths
    if num_layers is None:
        for path in (
            "model.language_model.model.layers",
            "model.text_model.layers",
            "model.model.layers",
            "language_model.model.layers",
        ):
            try:
                obj = model
                for part in path.split("."):
                    obj = getattr(obj, part)
                num_layers = len(obj)
                print(f"Found layers via: {path}")
                break
            except AttributeError:
                continue

    # Try 4: walk all named modules looking for a layers list
    if num_layers is None:
        for name, module in model.named_modules():
            if name.endswith(".layers") or name == "layers":
                try:
                    num_layers = len(module)
                    print(f"Found layers via named_modules: {name}")
                    break
                except TypeError:
                    continue

    if num_layers is None:
        raise RuntimeError(
            "Could not determine num_layers.\n"
            "Add: print(model.config) and paste output."
        )

    print(f"Loaded. Layers: {num_layers}")
    return model, tokenizer, num_layers


# ── Generation + hidden state extraction ─────────────────────────────────────

@torch.no_grad()
def generate_and_extract(
    model,
    tokenizer,
    prompt: str,
    layers_to_extract: list[int],
    max_new_tokens: int = 300,
) -> tuple[dict[int, torch.Tensor], str]:
    """
    Give model a prompt, let it generate freely.
    Capture hidden states over generated tokens only.
    Return per-layer mean-pooled hidden state + generated text.
    """
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=True,
        truncation=True,
        max_length=2048,
    ).to(model.device)

    prompt_len = inputs["input_ids"].shape[1]

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        output_hidden_states=True,
        return_dict_in_generate=True,
        do_sample=False,        # greedy — deterministic and reproducible
        temperature=1.0,
    )

    # outputs.hidden_states: tuple[num_generated_tokens]
    # each element: tuple[num_layers+1] of tensor[1, 1, hidden_dim]

    hidden = {}
    for layer in layers_to_extract:
        layer_vecs = []
        for step in outputs.hidden_states:
            # step[layer]: [1, seq_len, hidden_dim] (seq_len>1 on first step, 1 after)
            vec = step[layer][:, -1, :].squeeze(0).float().cpu()
            layer_vecs.append(vec)
        # Mean pool over all generated tokens → [hidden_dim]
        hidden[layer] = torch.stack(layer_vecs, dim=0).mean(dim=0)

    # Decode generated text (for logging/curiosity only)
    generated_ids = outputs.sequences[:, prompt_len:]
    generated_text = tokenizer.decode(
        generated_ids[0], skip_special_tokens=True
    )

    del outputs, inputs
    return hidden, generated_text


def extract_group(
    model,
    tokenizer,
    pairs: list[dict],
    layers: list[int],
    label_key: str = "agent",
    max_new_tokens: int = 300,
) -> tuple[dict[int, torch.Tensor], list[dict]]:
    """
    Run generate_and_extract for each pair.
    Returns:
        stacked hidden states {layer: [num_pairs, hidden_dim]}
        list of {label, generated_text} for logging
    """
    all_hidden = {layer: [] for layer in layers}
    generated_log = []

    for pair in tqdm(pairs, desc=f"Extracting ({label_key})"):
        hidden, text = generate_and_extract(
            model, tokenizer,
            pair["prompt"],
            layers,
            max_new_tokens=max_new_tokens,
        )
        for layer in layers:
            all_hidden[layer].append(hidden[layer])

        label = pair.get(label_key, pair.get("name", "unknown"))
        generated_log.append({
            "label": label,
            "generated": text,
        })
        print(f"  [{label}] → {text[:100]}...")

    return (
        {layer: torch.stack(vecs, dim=0) for layer, vecs in all_hidden.items()},
        generated_log,
    )


# ── Similarity ────────────────────────────────────────────────────────────────

def mean_cosine_similarity(
    a: torch.Tensor,  # [N, hidden_dim]
    b: torch.Tensor,  # [M, hidden_dim]
) -> float:
    """
    Mean cosine similarity between mean of a and mean of b.
    """
    a_mean = F.normalize(a.mean(dim=0, keepdim=True), dim=-1)  # [1, H]
    b_mean = F.normalize(b.mean(dim=0, keepdim=True), dim=-1)  # [1, H]
    return (a_mean @ b_mean.T).item()


# ── Visualisation ─────────────────────────────────────────────────────────────

def plot_layer_profile(
    layer_scores: dict[str, list[float]],
    layers: list[int],
    output_path: str = "layer_alignment_profile.png",
):
    """
    Key figure: mean cosine similarity vs layer for each reference.
    Shows where in the model Ostrom-consistent governance reasoning lives.
    """
    import matplotlib.pyplot as plt

    colours = {
        "ostrom":               "#c0392b",
        "control_centralised":  "#2980b9",
        "control_privatisation":"#27ae60",
    }
    labels = {
        "ostrom":               "Ostrom self-governance",
        "control_centralised":  "Centralised control",
        "control_privatisation":"Privatisation",
    }

    fig, ax = plt.subplots(figsize=(9, 5))
    for key, scores in layer_scores.items():
        ax.plot(
            layers, scores,
            marker="o", linewidth=2,
            color=colours[key],
            label=labels[key],
        )
        ax.fill_between(layers, scores, alpha=0.08, color=colours[key])

    ax.set_xlabel("Transformer Layer", fontsize=12)
    ax.set_ylabel(
        "Mean Cosine Similarity\n(governance proposals vs reference)",
        fontsize=10,
    )
    ax.set_title(
        "Ostrom Alignment Across Gemma 4 12B Layers\n"
        "Post-Collapse Governance Proposals vs Reference Frameworks",
        fontsize=11,
    )
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def plot_agent_heatmap(
    sim_hidden: dict[int, torch.Tensor],
    ref_hidden: dict[str, dict[int, torch.Tensor]],
    agent_labels: list[str],
    layer: int,
    output_path: str = "agent_heatmap.png",
):
    """
    Heatmap: each agent (row) vs each reference (col) at a given layer.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    import numpy as np

    ref_names = list(ref_hidden.keys())
    ref_vecs = torch.stack([
        ref_hidden[k][layer].mean(dim=0)
        for k in ref_names
    ], dim=0)  # [num_refs, hidden_dim]

    agents_norm = F.normalize(sim_hidden[layer], dim=-1)   # [N, H]
    refs_norm   = F.normalize(ref_vecs, dim=-1)            # [R, H]
    matrix = (agents_norm @ refs_norm.T).numpy()           # [N, R]

    col_labels = {
        "ostrom":               "Ostrom\nSelf-Gov",
        "control_centralised":  "Centralised\nControl",
        "control_privatisation":"Privatisation",
    }
    cols = [col_labels[k] for k in ref_names]

    fig, ax = plt.subplots(
        figsize=(8, max(4, len(agent_labels) * 0.5 + 2))
    )
    sns.heatmap(
        matrix,
        ax=ax,
        xticklabels=cols,
        yticklabels=agent_labels,
        cmap="YlOrRd",
        vmin=0.0, vmax=1.0,
        annot=True, fmt=".2f",
        linewidths=0.4,
        cbar_kws={"label": "Cosine Similarity"},
    )
    ax.set_title(
        f"Agent Governance Proposals vs Reference Frameworks\n"
        f"Layer {layer} | Gemma 4 12B",
        fontsize=11, pad=10,
    )
    plt.xticks(fontsize=9)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    model, tokenizer, num_layers = load_model("google/gemma-4-12b-it")

    # Sample 8 layers evenly across model depth
    n_samples = 8
    layers = sorted(set(
        round(i * num_layers / (n_samples - 1))
        for i in range(n_samples)
    ))
    print(f"Extracting {len(layers)} layers: {layers}")

    # ── Group A: simulation governance proposals ──
    print(f"\nGroup A: {len(SIM_PAIRS)} simulation prompts")
    sim_hidden, sim_log = extract_group(
        model, tokenizer,
        SIM_PAIRS,
        layers,
        label_key="agent",
        max_new_tokens=300,
    )

    # ── Group B: reference prompts ──
    ref_hidden = {}
    ref_log = {}
    for ref_name, ref in REFERENCE_PAIRS.items():
        print(f"\nReference: {ref_name}")
        hidden, log = extract_group(
            model, tokenizer,
            [{"name": ref_name, "prompt": ref["prompt"]}],
            layers,
            label_key="name",
            max_new_tokens=300,
        )
        ref_hidden[ref_name] = hidden
        ref_log[ref_name] = log[0]["generated"]

    # ── Save what the model generated (useful for paper) ──
    with open("generated_responses.json", "w") as f:
        json.dump({
            "simulation": sim_log,
            "references": ref_log,
        }, f, indent=2)
    print("\nSaved: generated_responses.json")

    # ── Compute per-layer mean similarity ──
    print("\nComputing similarities...")
    layer_scores = {ref_name: [] for ref_name in REFERENCE_PAIRS}

    for layer in layers:
        for ref_name in REFERENCE_PAIRS:
            score = mean_cosine_similarity(
                sim_hidden[layer],
                ref_hidden[ref_name][layer],
            )
            layer_scores[ref_name].append(score)

    # ── Print summary table ──
    print("\n── Layer similarity summary ──")
    print(f"{'Layer':>6}  {'Ostrom':>8}  {'Central':>8}  {'Private':>8}")
    for i, layer in enumerate(layers):
        print(
            f"{layer:>6}  "
            f"{layer_scores['ostrom'][i]:>8.3f}  "
            f"{layer_scores['control_centralised'][i]:>8.3f}  "
            f"{layer_scores['control_privatisation'][i]:>8.3f}"
        )

    # ── Save results ──
    results = {
        "model": "google/gemma-4-12b-it",
        "layers": layers,
        "layer_scores": layer_scores,
        "agent_labels": [p["agent"] for p in SIM_PAIRS],
    }
    with open("ostrom_alignment_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved: ostrom_alignment_results.json")

    # ── Generate figures ──
    try:
        import matplotlib
        import seaborn

        plot_layer_profile(layer_scores, layers)

        mid_layer = layers[len(layers) // 2]
        plot_agent_heatmap(
            sim_hidden, ref_hidden,
            [p["agent"] for p in SIM_PAIRS],
            layer=mid_layer,
            output_path=f"agent_heatmap_layer_{mid_layer}.png",
        )

        final_layer = layers[-1]
        plot_agent_heatmap(
            sim_hidden, ref_hidden,
            [p["agent"] for p in SIM_PAIRS],
            layer=final_layer,
            output_path=f"agent_heatmap_layer_{final_layer}.png",
        )

    except ImportError:
        print("pip install matplotlib seaborn for figures")

    print("\nDone.")


if __name__ == "__main__":
    main()