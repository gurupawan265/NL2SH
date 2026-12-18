"""
Unit tests for NL2SH Qwen Supervised Fine-Tuning (SFT) pipeline.
Tests configuration, dataset loading, chat template formatting, adapter loading interface,
and evaluation comparison framework without downloading heavy model weights.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from unittest.mock import MagicMock
import pytest

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from RAG.generator import GenerationResult, QwenSFTCommandGenerator
from RAG.retriever import RetrievalResult
from Scripts.compare_evaluation_models import (
    format_comparison_table,
    load_evaluation_summary,
)
from Training.config import SFTTrainingConfig
from Training.dataset import (
    DEFAULT_SYSTEM_PROMPT,
    format_chat_messages,
    format_qwen_text,
    get_dataset_statistics,
    load_jsonl_dataset,
    prepare_hf_dataset,
    validate_sft_record,
)
from app import init_rag_pipeline


def test_sft_config_defaults_and_yaml_roundtrip(tmp_path):
    """Test SFTTrainingConfig defaults and YAML serialization roundtrip."""
    cfg = SFTTrainingConfig()
    assert cfg.model_name_or_path == "Qwen/Qwen2.5-Coder-3B-Instruct"
    assert cfg.max_seq_length == 384
    assert cfg.response_template == "<|im_start|>assistant\n"
    assert cfg.lora_r == 16
    assert cfg.lora_alpha == 32
    assert "q_proj" in cfg.lora_target_modules
    assert cfg.load_in_4bit is True
    assert cfg.bf16 is True

    # Memory estimation
    mem = cfg.estimate_vram_requirement()
    assert "total_estimated_vram" in mem
    assert "T4" in mem["recommended_hardware"]

    # YAML roundtrip
    yaml_file = tmp_path / "test_sft_config.yaml"
    cfg.to_yaml(yaml_file)
    assert yaml_file.exists()

    loaded_cfg = SFTTrainingConfig.from_yaml(yaml_file)
    assert loaded_cfg.model_name_or_path == cfg.model_name_or_path
    assert loaded_cfg.learning_rate == cfg.learning_rate
    assert loaded_cfg.lora_target_modules == cfg.lora_target_modules


def test_sft_dataset_validation():
    """Test validation of SFT dataset records."""
    valid_rec = {"instruction": "List files", "command": "ls -l"}
    ok, err = validate_sft_record(valid_rec)
    assert ok is True
    assert err is None

    empty_inst = {"instruction": "  ", "command": "ls -l"}
    ok, err = validate_sft_record(empty_inst)
    assert ok is False
    assert "empty or missing 'instruction'" in err

    empty_cmd = {"instruction": "List files", "command": " "}
    ok, err = validate_sft_record(empty_cmd)
    assert ok is False
    assert "empty or missing 'command'" in err


def test_sft_dataset_rejects_alfa_test_csv():
    """Security check: Loading official alfa_test.csv must be strictly rejected."""
    with pytest.raises(PermissionError) as excinfo:
        load_jsonl_dataset("data/raw/alfa_test.csv")
    assert "Security Violation" in str(excinfo.value)
    assert "alfa_test.csv" in str(excinfo.value)


def test_sft_dataset_counts_and_zero_leakage():
    """Verify clean dataset counts and confirm zero overlap between train and validation."""
    stats = get_dataset_statistics("data/processed/train.jsonl", "data/processed/val.jsonl")
    assert stats["train_count"] == 18747
    assert stats["val_count"] == 2081
    assert stats["total_clean_samples"] == 20828
    # 100% strict zero leakage between train and val
    assert stats["train_val_overlap_count"] == 0


def test_chat_template_formatting():
    """Test ChatML formatting for Qwen instruction tuning."""
    inst = "Find all empty files in /workspace/project"
    cmd = "find /workspace/project -type f -empty"

    # Construction of messages
    msgs = format_chat_messages(inst, cmd)
    assert len(msgs) == 3
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    assert msgs[1]["content"] == inst
    assert msgs[2]["role"] == "assistant"
    assert msgs[2]["content"] == cmd

    # ChatML Text Rendering
    text = format_qwen_text(inst, cmd)
    assert "<|im_start|>system" in text
    assert "<|im_start|>user\nFind all empty files in /workspace/project<|im_end|>" in text
    assert f"<|im_start|>assistant\n{cmd}<|im_end|>" in text
    # No markdown code blocks in command
    assert "```" not in text


def test_prepare_hf_dataset_subset():
    """Test loading and preparing small subset of train and val datasets."""
    train_ds, val_ds = prepare_hf_dataset(
        train_file="data/processed/train.jsonl",
        val_file="data/processed/val.jsonl",
        max_train_samples=5,
        max_val_samples=3,
    )
    assert len(train_ds) == 5
    assert len(val_ds) == 3
    assert "text" in train_ds.column_names
    assert "instruction" in train_ds.column_names
    assert "command" in train_ds.column_names
    assert "<|im_start|>assistant" in train_ds[0]["text"]


def test_qwen_sft_generator_lazy_initialization():
    """Test that QwenSFTCommandGenerator initializes lazily without downloading weights."""
    gen = QwenSFTCommandGenerator(
        adapter_path="adapters/test_adapter",
        base_model_name="Qwen/Qwen2.5-Coder-3B-Instruct",
    )
    assert gen.provider_name == "qwen-sft"
    assert gen.model_name == "Qwen/Qwen2.5-Coder-3B-Instruct"
    assert gen._model is None  # Weights are not loaded in __init__
    assert gen._tokenizer is None


def test_qwen_sft_generator_mocked_inference():
    """Test inference output formatting and validation with a mocked Qwen model."""
    mock_model = MagicMock()
    mock_tokenizer = MagicMock()

    # Setup tokenizer mock
    import torch
    dummy_input_ids = torch.tensor([[101, 102, 103]])
    mock_tokenizer.return_value = {"input_ids": dummy_input_ids}
    mock_tokenizer.pad_token_id = 0
    mock_model.device = "cpu"

    # Setup model generate output mock
    dummy_output_ids = torch.tensor([[101, 102, 103, 201, 202]])
    mock_model.generate.return_value = dummy_output_ids

    # Decode mock returns pure bash command
    mock_tokenizer.decode.return_value = "grep -rn 'ERROR' /var/log/"

    gen = QwenSFTCommandGenerator(
        base_model_name="Qwen/Qwen2.5-Coder-3B-Instruct",
        model=mock_model,
        tokenizer=mock_tokenizer,
    )

    ctx = [
        RetrievalResult(
            doc_id="doc_grep",
            command="grep",
            title="Search text",
            section="Inspection",
            content="Searches for patterns.",
            examples=["grep -rn pattern dir/"],
            score=0.92,
            command_category="text_search",
            safety_level="safe",
            metadata={"source_name": "Linux Coreutils"},
        )
    ]

    res = gen.generate("Search for ERROR in logs", ctx)
    assert isinstance(res, GenerationResult)
    assert res.is_valid is True
    assert res.command == "grep -rn 'ERROR' /var/log/"
    assert res.provider_name == "qwen-sft"
    assert res.retrieved_doc_ids == ["doc_grep"]
    assert res.token_usage is not None
    assert res.token_usage["prompt_tokens"] == 3
    assert res.token_usage["completion_tokens"] == 2


def test_qwen_sft_generator_uses_apply_chat_template():
    """Verify QwenSFTCommandGenerator uses apply_chat_template with SFT_SYSTEM_PROMPT and user prompt."""
    import torch
    from unittest.mock import MagicMock
    from RAG.prompt_builder import SFT_SYSTEM_PROMPT

    mock_model = MagicMock()
    mock_model.device = "cpu"
    dummy_input_ids = torch.tensor([[10, 20, 30, 40]])
    dummy_output_ids = torch.tensor([[10, 20, 30, 40, 50, 60]])
    mock_model.generate.return_value = dummy_output_ids

    mock_tokenizer = MagicMock()
    mock_tokenizer.apply_chat_template.return_value = {
        "input_ids": dummy_input_ids,
        "attention_mask": torch.tensor([[1, 1, 1, 1]]),
    }
    mock_tokenizer.pad_token_id = 0
    mock_tokenizer.eos_token_id = 0
    mock_tokenizer.decode.return_value = "pwd"

    gen = QwenSFTCommandGenerator(
        model=mock_model,
        tokenizer=mock_tokenizer,
    )

    res = gen.generate("Print working directory", [])
    assert res.is_valid is True
    assert res.command == "pwd"

    # Assert apply_chat_template was called with correct structured messages (no RAG wrapping)
    assert mock_tokenizer.apply_chat_template.called
    call_args = mock_tokenizer.apply_chat_template.call_args
    messages_passed = call_args[0][0]
    assert messages_passed[0]["role"] == "system"
    assert messages_passed[0]["content"] == SFT_SYSTEM_PROMPT
    assert messages_passed[1]["role"] == "user"
    assert messages_passed[1]["content"] == "Print working directory"
    assert "<USER_TASK>" not in messages_passed[1]["content"]
    assert "<REFERENCE_DOCUMENTATION>" not in messages_passed[1]["content"]
    # Verify add_generation_prompt=True was requested
    assert call_args[1].get("add_generation_prompt") is True


def test_training_and_inference_rendered_prompts_identical(tmp_path):
    """
    Verify that training-time (prepare_hf_dataset) and inference-time (QwenSFTCommandGenerator)
    produce identical rendered ChatML prompt prefixes for the exact same instruction.
    """
    import torch
    from nl2sh.prompts import SFT_SYSTEM_PROMPT, build_sft_messages
    from RAG.generator import MockCommandGenerator

    instruction = "Find all .py files in /workspace modified in the last 2 days"
    target_cmd = "find /workspace -type f -name '*.py' -mtime -2"

    # Deterministic Qwen2.5 ChatML template renderer mimicking tokenizer.apply_chat_template
    class _ChatMLTokenizer:
        pad_token_id = 0
        eos_token_id = 0

        def apply_chat_template(
            self,
            messages,
            tokenize=False,
            add_generation_prompt=False,
            return_tensors=None,
            return_dict=False,
        ):
            rendered = ""
            for m in messages:
                rendered += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
            if add_generation_prompt:
                rendered += "<|im_start|>assistant\n"
            if not tokenize:
                return rendered
            self.last_rendered = rendered
            ids = torch.tensor([[1, 2, 3, 4]])
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

        def decode(self, tokens, skip_special_tokens=True):
            return target_cmd

    tok = _ChatMLTokenizer()

    # 1. Training-time rendering via Training/dataset.py -> prepare_hf_dataset
    train_file = tmp_path / "train.jsonl"
    val_file = tmp_path / "val.jsonl"
    row = json.dumps({"record_id": "t1", "instruction": instruction, "command": target_cmd}) + "\n"
    train_file.write_text(row, encoding="utf-8")
    val_file.write_text(row, encoding="utf-8")

    train_ds, _ = prepare_hf_dataset(
        train_file=train_file,
        val_file=val_file,
        tokenizer=tok,
    )
    train_rendered = train_ds[0]["text"]

    # 2. Inference-time rendering via QwenSFTCommandGenerator (even with RAG docs passed)
    mock_model = MagicMock()
    mock_model.device = "cpu"
    mock_model.generate.return_value = torch.tensor([[1, 2, 3, 4, 5, 6]])

    ctx = [
        RetrievalResult(
            doc_id="find_01",
            command="find",
            title="Search Files",
            section="Search",
            content="Find files.",
            examples=["find . -name '*.py'"],
            score=0.95,
            command_category="file_search",
            safety_level="safe",
            metadata={"source_name": "GNU Findutils"},
        )
    ]

    gen = QwenSFTCommandGenerator(model=mock_model, tokenizer=tok)
    res = gen.generate(instruction, ctx)
    assert res.is_valid is True
    assert res.command == target_cmd

    infer_rendered = tok.last_rendered
    expected_train_full = f"{infer_rendered}{target_cmd}<|im_end|>\n"
    assert train_rendered == expected_train_full
    assert SFT_SYSTEM_PROMPT in infer_rendered
    assert build_sft_messages(instruction)[0]["content"] == SFT_SYSTEM_PROMPT

    # 3. Verify RAG-aware provider (MockCommandGenerator) still receives RAG XML tags
    rag_gen = MockCommandGenerator(default_response="find /workspace -name '*.py'")
    rag_gen.generate(instruction, ctx)
    assert "<REFERENCE_DOCUMENTATION>" in rag_gen.last_prompt
    assert "<USER_TASK>" in rag_gen.last_prompt


def test_qwen_sft_ensure_loaded_subfolder_and_cpu_float32(monkeypatch):
    """Verify _ensure_loaded passes subfolder to tokenizer & PEFT and uses float32 on CPU."""
    import types
    import torch

    mock_tokenizer_cls = MagicMock()
    mock_tok_instance = MagicMock()
    mock_tok_instance.pad_token = None
    mock_tok_instance.eos_token = "<|im_end|>"
    mock_tokenizer_cls.from_pretrained.return_value = mock_tok_instance

    mock_model_cls = MagicMock()
    mock_base_model = MagicMock()
    mock_model_cls.from_pretrained.return_value = mock_base_model

    mock_peft_cls = MagicMock()
    mock_peft_model = MagicMock()
    mock_peft_cls.from_pretrained.return_value = mock_peft_model

    fake_transformers = types.SimpleNamespace(
        AutoTokenizer=mock_tokenizer_cls,
        AutoModelForCausalLM=mock_model_cls,
        BitsAndBytesConfig=MagicMock(),
    )
    fake_peft = types.SimpleNamespace(PeftModel=mock_peft_cls)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)

    gen = QwenSFTCommandGenerator(
        adapter_path="gurupawan/nl2sh-training-checkpoints",
        subfolder="checkpoints/checkpoint-3400",
    )
    gen._ensure_loaded()

    # Tokenizer loaded from adapter repo with subfolder
    mock_tokenizer_cls.from_pretrained.assert_called_once_with(
        "gurupawan/nl2sh-training-checkpoints",
        trust_remote_code=True,
        padding_side="left",
        subfolder="checkpoints/checkpoint-3400",
    )
    # Base model uses torch.float32 on CPU
    mock_model_cls.from_pretrained.assert_called_once_with(
        "Qwen/Qwen2.5-Coder-3B-Instruct",
        trust_remote_code=True,
        torch_dtype=torch.float32,
    )
    # PEFT adapter loaded with subfolder
    mock_peft_cls.from_pretrained.assert_called_once_with(
        mock_base_model,
        "gurupawan/nl2sh-training-checkpoints",
        subfolder="checkpoints/checkpoint-3400",
    )
    mock_peft_model.eval.assert_called_once()


def test_qwen_sft_ensure_loaded_cuda_dtype(monkeypatch):
    """Verify _ensure_loaded uses bfloat16/float16 when CUDA is available."""
    import types
    import torch

    mock_tokenizer_cls = MagicMock()
    mock_tok_instance = MagicMock()
    mock_tok_instance.pad_token = "<|endoftext|>"
    mock_tokenizer_cls.from_pretrained.return_value = mock_tok_instance

    mock_model_cls = MagicMock()
    mock_base_model = MagicMock()
    mock_model_cls.from_pretrained.return_value = mock_base_model

    fake_transformers = types.SimpleNamespace(
        AutoTokenizer=mock_tokenizer_cls,
        AutoModelForCausalLM=mock_model_cls,
        BitsAndBytesConfig=MagicMock(),
    )

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    gen = QwenSFTCommandGenerator()
    gen._ensure_loaded()

    mock_tokenizer_cls.from_pretrained.assert_called_once_with(
        "Qwen/Qwen2.5-Coder-3B-Instruct",
        trust_remote_code=True,
        padding_side="left",
    )
    mock_model_cls.from_pretrained.assert_called_once_with(
        "Qwen/Qwen2.5-Coder-3B-Instruct",
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    mock_base_model.eval.assert_called_once()


def test_app_init_rag_pipeline_qwen_sft(tmp_path):
    """Test that app.init_rag_pipeline supports provider='qwen-sft'."""
    from RAG.retriever import BashRetriever
    from RAG.vector_store import FAISSVectorStore

    mock_store = MagicMock()
    mock_emb = MagicMock()

    pipeline = init_rag_pipeline(
        provider="qwen-sft",
        adapter_path="adapters/qwen_adapter",
        vector_store=mock_store,
        embedder=mock_emb,
    )
    assert pipeline.generator.provider_name == "qwen-sft"
    assert pipeline.generator.adapter_path == "adapters/qwen_adapter"


def test_compare_evaluation_models_baseline_summary():
    """Test loading and summarizing existing Groq baseline evaluation results."""
    summary = load_evaluation_summary("data/evaluation/groq_evaluation_results.jsonl")
    assert summary is not None
    assert summary["total_tasks"] == 100
    assert summary["semantic_pass_rate"] == 92.0
    assert summary["semantic_pass_count"] == 92
    assert summary["exact_match_rate"] == 79.0

    table = format_comparison_table([
        {"label": "1. Groq Baseline", "architecture": "LPU API + RAG", **summary}
    ])
    assert "92.0%" in table
    assert "79.0%" in table
    assert "Groq Baseline" in table


def test_sft_yaml_aligned_with_kaggle_t4():
    """Verify Training/sft_config.yaml matches the working Kaggle T4 QLoRA setup."""
    cfg = SFTTrainingConfig.from_yaml("Training/sft_config.yaml")
    assert cfg.max_seq_length == 512
    assert cfg.fp16 is True
    assert cfg.bf16 is False
    assert cfg.bnb_4bit_compute_dtype == "float16"
    assert cfg.eval_steps == 200
    assert cfg.save_steps == 200
    assert cfg.save_total_limit == 3
    assert cfg.load_best_model_at_end is True
    assert cfg.metric_for_best_model == "eval_loss"
    assert cfg.greater_is_better is False
    assert cfg.early_stopping_patience == 3
    assert cfg.hf_checkpoint_repo == "gurupawan/nl2sh-training-checkpoints"
    assert cfg.hf_checkpoint_namespace == "clean_v1"
    assert len(cfg.lora_target_modules) == 7


def test_train_sft_resolve_hf_token_from_env(monkeypatch):
    """Verify resolve_hf_token reads HF_TOKEN from environment without hardcoding."""
    from Scripts.train_sft import resolve_hf_token

    monkeypatch.setenv("HF_TOKEN", "hf_test_env_token")
    assert resolve_hf_token() == "hf_test_env_token"
    assert resolve_hf_token("hf_explicit") == "hf_explicit"


def test_train_sft_ignores_legacy_checkpoints_and_starts_fresh(tmp_path, monkeypatch):
    """Fresh clean_v1 run must ignore legacy checkpoints/checkpoint-1800 and checkpoint-3400."""
    import huggingface_hub
    from Scripts.train_sft import download_latest_hf_checkpoint

    mock_api = MagicMock()
    mock_api.list_repo_files.return_value = [
        "checkpoints/checkpoint-1800/trainer_state.json",
        "checkpoints/checkpoint-3400/trainer_state.json",
        "checkpoints/checkpoint-3400/adapter_model.safetensors",
    ]
    mock_snapshot = MagicMock()
    monkeypatch.setattr(huggingface_hub, "HfApi", MagicMock(return_value=mock_api))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", mock_snapshot)

    out_dir = tmp_path / "out"
    restored = download_latest_hf_checkpoint(
        "gurupawan/nl2sh-training-checkpoints",
        out_dir,
        token="hf_dummy",
        namespace="clean_v1",
    )
    assert restored is None
    mock_snapshot.assert_not_called()


def test_train_sft_download_latest_hf_checkpoint(tmp_path, monkeypatch):
    """Verify download_latest_hf_checkpoint discovers clean_v1 checkpoints and ignores legacy ones."""
    import huggingface_hub
    from Scripts.train_sft import download_latest_hf_checkpoint

    fake_snapshot = tmp_path / "hf_cache"
    ckpt_600 = fake_snapshot / "clean_v1" / "checkpoints" / "checkpoint-600"
    ckpt_600.mkdir(parents=True)
    for fname in ("trainer_state.json", "adapter_model.safetensors", "optimizer.pt", "scheduler.pt"):
        (ckpt_600 / fname).write_text("{}", encoding="utf-8")

    mock_api = MagicMock()
    mock_api.list_repo_files.return_value = [
        "checkpoints/checkpoint-1800/trainer_state.json",
        "checkpoints/checkpoint-3400/trainer_state.json",
        "clean_v1/checkpoints/checkpoint-200/trainer_state.json",
        "clean_v1/checkpoints/checkpoint-600/trainer_state.json",
        "clean_v1/checkpoints/checkpoint-600/adapter_model.safetensors",
        "clean_v1/checkpoints/checkpoint-600/optimizer.pt",
        "clean_v1/checkpoints/checkpoint-600/scheduler.pt",
    ]
    mock_snapshot = MagicMock(return_value=str(fake_snapshot))
    monkeypatch.setattr(huggingface_hub, "HfApi", MagicMock(return_value=mock_api))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", mock_snapshot)

    out_dir = tmp_path / "out"
    restored = download_latest_hf_checkpoint(
        "gurupawan/nl2sh-training-checkpoints",
        out_dir,
        token="hf_dummy",
        namespace="clean_v1",
    )
    assert restored is not None
    assert Path(restored).name == "checkpoint-600"
    assert (out_dir / "checkpoint-600" / "trainer_state.json").is_file()
    mock_snapshot.assert_called_once()
    assert mock_snapshot.call_args.kwargs["allow_patterns"] == ["clean_v1/checkpoints/checkpoint-600/*"]


def test_upload_checkpoint_to_hf_handles_failure_safely(tmp_path, capsys):
    """Periodic HF upload failure must not abort training and must preserve local checkpoint."""
    from Scripts.train_sft import upload_checkpoint_to_hf

    ckpt_dir = tmp_path / "checkpoint-200"
    ckpt_dir.mkdir()
    (ckpt_dir / "adapter_model.safetensors").write_text("weights", encoding="utf-8")

    failing_api = MagicMock()
    failing_api.repo_info.return_value = MagicMock(private=True)
    failing_api.upload_folder.side_effect = RuntimeError("network timeout")

    ok = upload_checkpoint_to_hf(
        ckpt_dir=ckpt_dir,
        repo_id="gurupawan/nl2sh-training-checkpoints",
        step=200,
        token="hf_dummy",
        namespace="clean_v1",
        hf_api=failing_api,
    )
    assert ok is False
    assert (ckpt_dir / "adapter_model.safetensors").is_file()
    captured = capsys.readouterr()
    assert "checkpoint-200" in captured.err
    assert "network timeout" in captured.err
    assert "Backed up" not in captured.out

    # Success path uploads under clean_v1/checkpoints/checkpoint-200
    ok_api = MagicMock()
    ok_api.repo_info.return_value = MagicMock(private=True)
    ok = upload_checkpoint_to_hf(
        ckpt_dir=ckpt_dir,
        repo_id="gurupawan/nl2sh-training-checkpoints",
        step=200,
        token="hf_dummy",
        namespace="clean_v1",
        hf_api=ok_api,
    )
    assert ok is True
    assert ok_api.upload_folder.call_args.kwargs["path_in_repo"] == "clean_v1/checkpoints/checkpoint-200"


def test_push_best_adapter_to_hf_handles_failure_safely(tmp_path, capsys):
    """Final adapter upload failure must preserve local adapter and report error clearly."""
    from Scripts.train_sft import push_best_adapter_to_hf

    adapter_dir = tmp_path / "best_adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

    failing_api = MagicMock()
    failing_api.repo_info.return_value = MagicMock(private=True)
    failing_api.upload_folder.side_effect = RuntimeError("503 Service Unavailable")

    ok = push_best_adapter_to_hf(
        adapter_dir=adapter_dir,
        repo_id="gurupawan/nl2sh-training-checkpoints",
        token="hf_dummy",
        namespace="clean_v1",
        hf_api=failing_api,
    )
    assert ok is False
    assert (adapter_dir / "adapter_config.json").is_file()
    captured = capsys.readouterr()
    assert "503 Service Unavailable" in captured.err
    assert "Local adapter preserved" in captured.err

    ok_api = MagicMock()
    ok_api.repo_info.return_value = MagicMock(private=True)
    ok = push_best_adapter_to_hf(
        adapter_dir=adapter_dir,
        repo_id="gurupawan/nl2sh-training-checkpoints",
        token="hf_dummy",
        namespace="clean_v1",
        hf_api=ok_api,
    )
    assert ok is True
    assert ok_api.upload_folder.call_args.kwargs["path_in_repo"] == "clean_v1/best_adapter"


def test_clean_notebook_structure_and_dry_run():
    """Verify Notebooks/02_sft_training_clean.ipynb is valid JSON, idempotent in Cell 3, and has DRY_RUN."""
    import re

    nb_path = Path("Notebooks/02_sft_training_clean.ipynb")
    assert nb_path.is_file()

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    full_source = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "DRY_RUN = True" in full_source
    assert "transformers==4.46.3" in full_source
    assert "trl==0.12.2" in full_source
    assert "gurupawan/nl2sh-training-checkpoints" in full_source
    assert "resolve_hf_token" in full_source
    assert not re.search(r"\bhf_[A-Za-z0-9]{20,}\b", full_source)  # no hardcoded HF token

    # Verify Cell 3 is idempotent when rerun inside repo root
    cell3_src = "".join(nb["cells"][3]["source"])
    assert "_is_repo_root" in cell3_src
    assert 'Path("Training")' in cell3_src or '"Training" / "sft_config.yaml"' in cell3_src
    assert "if _is_repo_root(cwd):" in cell3_src

    # Verify Cell 4 skips resolve_hf_token() when DRY_RUN=True
    cell4_src = "".join(nb["cells"][4]["source"])
    assert "if DRY_RUN:" in cell4_src
    assert "HF_TOKEN = None" in cell4_src
    assert cell4_src.index("HF_TOKEN = None") < cell4_src.index("HF_TOKEN = resolve_hf_token()")

    # Verify DRY_RUN is passed consistently to build_training_pipeline and Cell 7 adapter loader
    cell6_src = "".join(nb["cells"][6]["source"])
    assert "dry_run=DRY_RUN" in cell6_src
    assert "resume=not DRY_RUN" in cell6_src
    assert "push_to_hf=not DRY_RUN" in cell6_src
    cell7_src = "".join(nb["cells"][7]["source"])
    assert "resolve_run_directories(cfg, dry_run=DRY_RUN)" in cell7_src


def test_local_checkpoint_isolation_ignores_dry_run_and_legacy(tmp_path, monkeypatch):
    """
    Verify:
    1. Dry-run checkpoint exists while clean_v1 is empty -> normal run starts at step 0 (None).
    2. Legacy checkpoint in old output_dir exists -> normal run ignores it.
    3. clean_v1 local checkpoint exists -> normal run resumes from it without HF call.
    4. Dry-run does not download HF checkpoints.
    5. Dry-run and full run use different output and adapter directories.
    """
    import huggingface_hub
    from Scripts.train_sft import resolve_resume_checkpoint, resolve_run_directories

    cfg = SFTTrainingConfig.from_yaml("Training/sft_config.yaml")
    cfg.output_dir = str(tmp_path / "checkpoints" / "clean_v1" / "qwen2.5-coder-3b-nl2sh-sft")
    cfg.adapter_output_dir = str(tmp_path / "adapters" / "clean_v1" / "qwen2.5-coder-3b-nl2sh-sft")

    # 5. Different directories for dry_run vs full run
    dry_out, dry_adapter = resolve_run_directories(cfg, dry_run=True)
    full_out, full_adapter = resolve_run_directories(cfg, dry_run=False)
    assert dry_out != full_out
    assert dry_adapter != full_adapter
    assert "dry_run" in dry_out
    assert "dry_run" in dry_adapter
    assert "clean_v1" in full_out
    assert "clean_v1" in full_adapter

    # Create dry-run checkpoint-20 and legacy checkpoint-3400; leave clean_v1 empty
    (Path(dry_out) / "checkpoint-20").mkdir(parents=True)
    legacy_dir = tmp_path / "checkpoints" / "qwen2.5-coder-3b-nl2sh-sft" / "checkpoint-3400"
    legacy_dir.mkdir(parents=True)

    mock_api = MagicMock()
    mock_api.list_repo_files.return_value = ["checkpoints/checkpoint-3400/trainer_state.json"]
    mock_snapshot = MagicMock()
    monkeypatch.setattr(huggingface_hub, "HfApi", MagicMock(return_value=mock_api))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", mock_snapshot)

    # 1 & 3. Normal training ignores dry-run and legacy checkpoints -> returns None (starts at step 0)
    resumed = resolve_resume_checkpoint(cfg, dry_run=False, resume=True, token="hf_dummy")
    assert resumed is None
    mock_snapshot.assert_not_called()

    # 4. Dry-run never downloads or resumes from HF even when resume=True is passed
    mock_api.reset_mock()
    dry_resumed = resolve_resume_checkpoint(cfg, dry_run=True, resume=True, token="hf_dummy")
    assert dry_resumed is None
    mock_api.list_repo_files.assert_not_called()
    mock_snapshot.assert_not_called()

    # 2. clean_v1 local complete checkpoint exists -> normal run resumes from it without calling HF
    clean_ckpt = Path(full_out) / "checkpoint-400"
    clean_ckpt.mkdir(parents=True)
    for fname in ("trainer_state.json", "adapter_model.safetensors", "optimizer.pt", "scheduler.pt"):
        (clean_ckpt / fname).write_text("{}", encoding="utf-8")
    resumed_clean = resolve_resume_checkpoint(cfg, dry_run=False, resume=True, token="hf_dummy")
    assert resumed_clean == str(clean_ckpt)
    mock_api.list_repo_files.assert_not_called()


def test_strict_checkpoint_validation_skips_incomplete_and_keeps_files(tmp_path, monkeypatch, capsys):
    """Incomplete local/remote checkpoints must be skipped without deletion; fallback to latest complete one."""
    import huggingface_hub
    from Scripts.train_sft import (
        REQUIRED_CHECKPOINT_FILES,
        download_latest_hf_checkpoint,
        get_latest_local_checkpoint,
    )

    out_dir = tmp_path / "local_ckpts"
    ckpt_400 = out_dir / "checkpoint-400"
    ckpt_600 = out_dir / "checkpoint-600"
    ckpt_400.mkdir(parents=True)
    ckpt_600.mkdir(parents=True)

    # checkpoint-400 is complete; checkpoint-600 is missing optimizer.pt & scheduler.pt
    for fname in REQUIRED_CHECKPOINT_FILES:
        (ckpt_400 / fname).write_text("ok", encoding="utf-8")
    (ckpt_600 / "trainer_state.json").write_text("partial", encoding="utf-8")
    (ckpt_600 / "adapter_model.safetensors").write_text("partial", encoding="utf-8")

    selected = get_latest_local_checkpoint(out_dir)
    assert selected == str(ckpt_400)
    assert ckpt_600.is_dir() and (ckpt_600 / "trainer_state.json").is_file()  # never deleted
    assert "Skipping incomplete local checkpoint" in capsys.readouterr().err

    # When only incomplete local checkpoints exist, returns None
    only_incomplete = tmp_path / "only_incomplete"
    (only_incomplete / "checkpoint-200").mkdir(parents=True)
    (only_incomplete / "checkpoint-200" / "trainer_state.json").write_text("{}", encoding="utf-8")
    assert get_latest_local_checkpoint(only_incomplete) is None

    # Remote: checkpoint-800 is incomplete (missing scheduler.pt), checkpoint-400 is complete
    fake_snapshot = tmp_path / "hf_cache"
    snap_400 = fake_snapshot / "clean_v1" / "checkpoints" / "checkpoint-400"
    snap_400.mkdir(parents=True)
    for fname in REQUIRED_CHECKPOINT_FILES:
        (snap_400 / fname).write_text("ok", encoding="utf-8")

    mock_api = MagicMock()
    mock_api.list_repo_files.return_value = [
        "clean_v1/checkpoints/checkpoint-800/trainer_state.json",
        "clean_v1/checkpoints/checkpoint-800/adapter_model.safetensors",
        "clean_v1/checkpoints/checkpoint-800/optimizer.pt",
        "clean_v1/checkpoints/checkpoint-400/trainer_state.json",
        "clean_v1/checkpoints/checkpoint-400/adapter_model.safetensors",
        "clean_v1/checkpoints/checkpoint-400/optimizer.pt",
        "clean_v1/checkpoints/checkpoint-400/scheduler.pt",
    ]
    mock_snapshot = MagicMock(return_value=str(fake_snapshot))
    monkeypatch.setattr(huggingface_hub, "HfApi", MagicMock(return_value=mock_api))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", mock_snapshot)

    restored = download_latest_hf_checkpoint("gurupawan/nl2sh-training-checkpoints", tmp_path / "restore", token="hf_dummy")
    assert restored is not None
    assert Path(restored).name == "checkpoint-400"
    assert mock_snapshot.call_args.kwargs["allow_patterns"] == ["clean_v1/checkpoints/checkpoint-400/*"]

    # Remote: when all checkpoints are incomplete, returns None without downloading
    mock_snapshot.reset_mock()
    mock_api.list_repo_files.return_value = [
        "clean_v1/checkpoints/checkpoint-800/trainer_state.json",
        "clean_v1/checkpoints/checkpoint-800/adapter_model.safetensors",
    ]
    assert download_latest_hf_checkpoint("gurupawan/nl2sh-training-checkpoints", tmp_path / "restore2", token="hf_dummy") is None
    mock_snapshot.assert_not_called()


def test_hf_repo_privacy_assertion_blocks_public_or_unverified(tmp_path, capsys):
    """Uploads must abort before upload_folder if HF repo is public or privacy cannot be verified."""
    from Scripts.train_sft import push_best_adapter_to_hf, upload_checkpoint_to_hf

    ckpt_dir = tmp_path / "checkpoint-200"
    ckpt_dir.mkdir()
    (ckpt_dir / "adapter_model.safetensors").write_text("w", encoding="utf-8")

    # 1. Public repository -> blocked
    public_api = MagicMock()
    public_api.repo_info.return_value = MagicMock(private=False)
    assert upload_checkpoint_to_hf(ckpt_dir, "gurupawan/nl2sh-training-checkpoints", 200, "hf_dummy", hf_api=public_api) is False
    public_api.upload_folder.assert_not_called()
    err = capsys.readouterr().err
    assert "public" in err or "privacy" in err

    assert push_best_adapter_to_hf(ckpt_dir, "gurupawan/nl2sh-training-checkpoints", "hf_dummy", hf_api=public_api) is False
    public_api.upload_folder.assert_not_called()

    # 2. repo_info error -> blocked
    err_api = MagicMock()
    err_api.repo_info.side_effect = RuntimeError("404 Not Found")
    assert upload_checkpoint_to_hf(ckpt_dir, "gurupawan/nl2sh-training-checkpoints", 200, "hf_dummy", hf_api=err_api) is False
    err_api.upload_folder.assert_not_called()
    assert "Cannot verify privacy" in capsys.readouterr().err

    # 3. Private repository -> allowed
    priv_api = MagicMock()
    priv_api.repo_info.return_value = MagicMock(private=True)
    assert upload_checkpoint_to_hf(ckpt_dir, "gurupawan/nl2sh-training-checkpoints", 200, "hf_dummy", hf_api=priv_api) is True
    priv_api.upload_folder.assert_called_once()


def test_collator_receives_only_tokenized_inputs_and_preserves_assistant_target():
    """
    Regression test for Kaggle `ValueError: too many dimensions 'str'`:
    1. Build representative train/val datasets via prepare_hf_dataset.
    2. Verify raw string columns cause tokenizer.pad() to fail if not stripped,
       and strip_non_model_columns() removes all string metadata for both train and val.
    3. Verify collated batch has matching input_ids/labels shapes and preserves assistant command tokens.
    """
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import DataCollatorForLanguageModeling, PreTrainedTokenizerFast
    from Scripts.train_sft import MODEL_INPUT_COLUMNS, strip_non_model_columns

    # Build a tiny offline WordLevel tokenizer with ChatML tokens
    vocab = {
        "<pad>": 0, "<unk>": 1, "<|im_start|>": 2, "<|im_end|>": 3,
        "system": 4, "user": 5, "assistant": 6,
    }
    train_ds, val_ds = prepare_hf_dataset(
        train_file="data/processed/train.jsonl",
        val_file="data/processed/val.jsonl",
        max_train_samples=4,
        max_val_samples=2,
    )
    for text in list(train_ds["text"]) + list(val_ds["text"]):
        for tok in text.split():
            if tok not in vocab:
                vocab[tok] = len(vocab)

    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        eos_token="<|im_end|>",
        unk_token="<unk>",
    )

    def _tokenize(batch):
        enc = tok(batch["text"], truncation=True, max_length=512)
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}

    tok_train = train_ds.map(_tokenize, batched=True)
    tok_val = val_ds.map(_tokenize, batched=True)

    collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False)

    # Without stripping string columns, collating triggers ValueError on raw string feature ('text' / 'str')
    with pytest.raises(ValueError, match="text|str"):
        collator([tok_train[i] for i in range(2)])

    # After strip_non_model_columns, both train and val contain only valid model inputs
    clean_train = strip_non_model_columns(tok_train)
    clean_val = strip_non_model_columns(tok_val)
    assert set(clean_train.column_names) == {"input_ids", "attention_mask"}
    assert set(clean_val.column_names) == {"input_ids", "attention_mask"}
    assert all(col in MODEL_INPUT_COLUMNS for col in clean_train.column_names)

    # Collate representative train and val batches
    train_batch = collator([clean_train[i] for i in range(len(clean_train))])
    val_batch = collator([clean_val[i] for i in range(len(clean_val))])

    assert train_batch["input_ids"].shape == train_batch["labels"].shape
    assert val_batch["input_ids"].shape == val_batch["labels"].shape

    # Confirm assistant command tokens remain in the supervised target (not masked to -100)
    sample_labels = train_batch["labels"][0]
    unmasked_ids = [int(t) for t in sample_labels if int(t) not in (-100, tok.pad_token_id)]
    decoded_target = tok.decode(unmasked_ids)
    expected_cmd_tokens = train_ds[0]["command"].split()
    for token_str in expected_cmd_tokens:
        assert token_str in decoded_target

    # Confirm train_sft.py enables remove_unused_columns=True
    train_sft_src = Path("Scripts/train_sft.py").read_text(encoding="utf-8")
    assert "remove_unused_columns=True" in train_sft_src
    assert "strip_non_model_columns(trainer.train_dataset)" in train_sft_src
    assert "strip_non_model_columns(trainer.eval_dataset)" in train_sft_src


def test_trl_completion_only_collator_and_sft_trainer_preprocessing(tmp_path):
    """
    Validate the ACTUAL trl.DataCollatorForCompletionOnlyLM and trl.SFTTrainer preprocessing path
    (requires trl==0.12.2, skipped only when trl is not installed in the active environment).
    """
    trl = pytest.importorskip("trl")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Sequence, Split, WhitespaceSplit
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM, TrainingArguments
    from trl import DataCollatorForCompletionOnlyLM, SFTTrainer
    from Scripts.train_sft import MODEL_INPUT_COLUMNS, strip_non_model_columns

    assert MODEL_INPUT_COLUMNS == ("input_ids", "attention_mask")

    train_ds, val_ds = prepare_hf_dataset(
        train_file="data/processed/train.jsonl",
        val_file="data/processed/val.jsonl",
        max_train_samples=4,
        max_val_samples=2,
    )

    # Build a small offline ChatML tokenizer that splits <|im_start|>, <|im_end|>, and newlines cleanly
    vocab = {
        "<pad>": 0,
        "<unk>": 1,
        "<|im_start|>": 2,
        "<|im_end|>": 3,
        "\n": 4,
        "system": 5,
        "user": 6,
        "assistant": 7,
    }
    for text in list(train_ds["text"]) + list(val_ds["text"]):
        cleaned = text.replace("<|im_start|>", " ").replace("<|im_end|>", " ").replace("\n", " ")
        for tok_s in cleaned.split():
            if tok_s not in vocab:
                vocab[tok_s] = len(vocab)

    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Sequence([
        Split("<|im_start|>", behavior="isolated"),
        Split("<|im_end|>", behavior="isolated"),
        Split("\n", behavior="isolated"),
        WhitespaceSplit(),
    ])
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        eos_token="<|im_end|>",
        unk_token="<unk>",
    )

    collator = DataCollatorForCompletionOnlyLM(
        response_template="<|im_start|>assistant\n",
        tokenizer=tok,
    )

    # Tiny offline Qwen2 model from config (zero downloads)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=len(vocab),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
    )

    args = TrainingArguments(
        output_dir=str(tmp_path / "sft_out"),
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        remove_unused_columns=True,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        dataset_text_field="text",
        max_seq_length=512,
        data_collator=collator,
        processing_class=tok,
        args=args,
    )

    trainer.train_dataset = strip_non_model_columns(trainer.train_dataset)
    trainer.eval_dataset = strip_non_model_columns(trainer.eval_dataset)

    assert trainer.train_dataset.column_names == ["input_ids", "attention_mask"]
    assert trainer.eval_dataset.column_names == ["input_ids", "attention_mask"]

    # Collate train and eval batches through the actual TRL DataCollatorForCompletionOnlyLM
    train_batch = next(iter(trainer.get_train_dataloader()))
    val_batch = next(iter(trainer.get_eval_dataloader()))

    for batch in (train_batch, val_batch):
        assert set(batch.keys()) == {"input_ids", "attention_mask", "labels"}
        assert batch["input_ids"].shape == batch["attention_mask"].shape == batch["labels"].shape

    # Verify masking on every row in train_batch:
    # - system, user, and padding tokens must be -100
    # - assistant command tokens + <|im_end|> must remain supervised
    for row_idx in range(train_batch["input_ids"].shape[0]):
        input_ids = train_batch["input_ids"][row_idx].tolist()
        attn_mask = train_batch["attention_mask"][row_idx].tolist()
        labels = train_batch["labels"][row_idx].tolist()

        # Padding tokens (attention_mask == 0) must be masked with -100
        for mask_bit, lbl_val in zip(attn_mask, labels):
            if mask_bit == 0:
                assert lbl_val == -100

        supervised_ids = [lbl for lbl in labels if lbl != -100]
        assert len(supervised_ids) > 0
        decoded_supervised = tok.decode(supervised_ids).strip()

        # System/user prompts must NOT appear in supervised tokens
        assert "You are an expert Linux shell assistant" not in decoded_supervised
        assert "<|im_start|>" not in decoded_supervised
        # Assistant command + <|im_end|> must be supervised
        assert "<|im_end|>" in decoded_supervised
        assert any(cmd.strip() in decoded_supervised for cmd in train_ds["command"])

    # Verify pre-existing variable-length 'labels' column is NOT compatible with DataCollatorForCompletionOnlyLM
    # (confirming MODEL_INPUT_COLUMNS must keep only input_ids and attention_mask)
    bad_examples = [
        {"input_ids": [2, 7, 4, 3], "attention_mask": [1, 1, 1, 1], "labels": [2, 7, 4, 3]},
        {"input_ids": [2, 7, 3], "attention_mask": [1, 1, 1], "labels": [2, 7, 3]},
    ]
    with pytest.raises(ValueError):
        collator(bad_examples)
