# **LCM v6 Evaluation Best Practices**

*A Practical Guide for Reproducible and Comparable LLM Benchmarking*

This README provides a **standardized, GitHub-ready guide** for running the LCM v6 benchmark on Large Language Models.
It focuses on **reproducibility**, **fair comparison**, **environment control**, and avoiding common mistakes—especially **using only the newest LCM tasks** instead of a **shared common range**.

---

## **📌 Why This Guide Matters**

LCM v6 evolves frequently. Without careful control of:

* model versions
* seeds
* variations in prompts
* scoring scripts
* subset selection

…it’s very easy to produce misleading or non-comparable results.

This guide establishes a **standard evaluation protocol** so results remain trustworthy across teams and repos.

---

## **⚙️ 1. Environment Setup**

### **Python & Dependencies**

* Use a fixed Python version (e.g., 3.11)
* Create a clean environment:

  ```bash
  python -m venv lcm_env
  source lcm_env/bin/activate
  ```
* Freeze dependencies for reproducibility:

  ```bash
  pip freeze > requirements.txt
  ```

### **Hardware**

Always record:

* GPU model
* VRAM
* CUDA/cuDNN
* CPU & RAM

**Prefer 1 GPU** to avoid nondeterministic behavior from multi-GPU kernels and KV cache sharding.

---

## **🤖 2. Model Setup**

Record:

* Model name + version / commit hash
* Quantization (BF16/FP8/INT8/MLX/GGUF)
* Inference engine:

  * vLLM
  * HuggingFace Transformers
  * TensorRT-LLM
  * llama.cpp

Use **deterministic decoding**:

```text
temperature = 0
top_p = 1.0
top_k = 1
```

Seed all frameworks:

```python
import random, numpy as np, torch
random.seed(42); np.random.seed(42); torch.manual_seed(42)
```

---

## **🧪 3. Critical: Use a Common, Stable LCM v6 Test Range**

> ⚠️ **Most common mistake:**
> Evaluating only the *latest added* LCM tasks and comparing against older baselines that used a different task range.

### ✔️ Best Practice:

Use a **versioned, frozen subset** of LCM tasks (e.g., `LCM-v6-core-2025Q1`) that:

* Exists across all models
* Is unchanged across LCM minor updates
* Is widely adopted for comparison

### ✔️ Report new LCM tasks *separately*

Do **not** mix them into historical scores.

This single practice dramatically improves cross-paper and cross-repo comparability.

---

## **🔁 4. Use Prompt Variations & Seed Sweeps**

Even with temperature = 0, many LLMs exhibit nondeterminism due to:

* CCA/MLA compressed attention
* MoE routing entropy
* Multi-token prediction
* CUDA kernel scatter/gather variance
* Speculative decoding paths

### ✔️ **Run multiple trials with different seeds** (e.g., `42, 1234, 2025`)

### ✔️ **Apply lightweight prompt variations:**

* Synonym swaps
* Reordered instructions
* Format changes
* Minor paraphrases

Then report:

* **mean**
* **std deviation**
* **min/max**
* **number of trials**

This is essential for DeepSeek V3, Qwen2.5, Llama 4, Mistral, and other modern architectures.

---

## **📂 5. Response & Token Control**

* Set consistent `max_tokens`
* Use consistent stop tokens
* Do not auto-stop on EOS unless required
* Disable formatting helpers or editor-like behavior

---

## **📘 6. Category-Specific Best Practices**

### **Knowledge**

* Disable RAG / external tools
* Ensure freshness cutoff

### **Reasoning**

* No CoT unless explicitly allowed
* Evaluate against structured outputs

### **Coding**

* Run code in sandbox
* Log stdout/stderr and exceptions

### **Safety**

* Use fixed persona templates
* No prompt engineering tricks

### **Robustness**

Include:

* Noise (typos, OCR artifacts)
* Multilingual variants
* Different tokenization boundaries

---

## **🚀 7. Pipeline Rules**

### **Batch Size**

Use **batch_size = 1** unless architecture guarantees deterministic behavior.
MoE, MLA/CCA, and MTP models often produce different outputs at higher batch sizes.

### **Scoring**

* Use official LCM v6 scoring scripts
* Save intermediate results (JSONL)
* Keep the pipeline under version control

### **Error Handling**

Retry only on:

* Timeouts
* OOM
* Invalid JSON responses

Do **not** rerun due to content mismatch.

---

## **📊 8. Reporting Standards**

Include:

* Model version / hash
* Inference engine + version
* Full decoding config
* Hardware specs
* LCM version + chosen subset
* Seed list
* Number of trials
* Mean / stddev / min / max
* Prompt variation count

---

## **🧩 9. Tips for Specialized Architectures**

### **CCA / MLA**

* Lock compression ratio
* Disable fallback to full attention

### **MoE**

* Fix router seed
* Batch size = 1

### **MTP / ReDrafter**

* Disable speculative decoding unless required

### **Hybrid Attention (e.g., DeepSeek V3)**

* Log gating distributions
* Track compression per trial

---

## **📜 10. Example Reproducible Command**

```bash
python run_lcm_v6.py \
  --model deepseek-ai/deepseek-v3 \
  --engine vllm \
  --task-set LCM-v6-core-2025Q1 \
  --temperature 0 \
  --top_p 1.0 \
  --top_k 1 \
  --max_tokens 1024 \
  --seeds 42 1234 2025 \
  --prompt_variations 5 \
  --repeat 5 \
  --output_dir logs/deepseek_v3_lcmv6
```

---

## **📎 11. Conclusion**

Following these practices ensures your LCM v6 benchmarking is:

* **Reproducible**
* **Fair across models and versions**
* **Stable under prompt/seed variation**
* **Transparent and trustworthy**

Using a **common test range**, running with **multiple seeds**, and introducing **prompt variations** are the three most important habits for credible LLM benchmarking.

---
