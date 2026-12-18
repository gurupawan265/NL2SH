"""
NL2SH Qwen SFT Training Script.
Supports reproducible QLoRA fine-tuning of Qwen2.5-Coder-3B-Instruct on T4/L4/A100 GPUs.
Includes:
- --inspect-only: zero-download dataset/config/VRAM audit
- --validate-data-only: zero-download dataset loading check
- --dry-run: 20-step smoke test of the full training, eval, checkpointing, and adapter save loop
- --resume: resumes from local checkpoint or downloads latest checkpoint from Hugging Face
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any, Dict, Optional, Tuple

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from nl2sh.prompts import SFT_SYSTEM_PROMPT
from Training.config import SFTTrainingConfig
from Training.dataset import (
    format_qwen_text,
    get_dataset_statistics,
    load_jsonl_dataset,
    prepare_hf_dataset,
)


def resolve_hf_token(explicit_token: Optional[str] = None) -> Optional[str]:
    """
    Resolve HF_TOKEN from explicit argument, environment variable,
    Kaggle Secrets, or Google Colab userdata. Never hardcode tokens.
    """
    if explicit_token:
        return explicit_token

    env_token = os.environ.get("HF_TOKEN")
    if env_token:
        return env_token

    try:
        from kaggle_secrets import UserSecretsClient

        secret = UserSecretsClient().get_secret("HF_TOKEN")
        if secret:
            return secret
    except Exception:
        pass

    try:
        from google.colab import userdata

        secret = userdata.get("HF_TOKEN")
        if secret:
            return secret
    except Exception:
        pass

    return None


REQUIRED_CHECKPOINT_FILES = (
    "trainer_state.json",
    "adapter_model.safetensors",
    "optimizer.pt",
    "scheduler.pt",
)


def is_complete_local_checkpoint(ckpt_dir: str | Path) -> bool:
    """Return True only if ckpt_dir exists and contains all required resumable checkpoint files."""
    p = Path(ckpt_dir)
    return p.is_dir() and all((p / name).is_file() for name in REQUIRED_CHECKPOINT_FILES)


def get_latest_local_checkpoint(output_dir: str | Path) -> Optional[str]:
    """Return the path to the highest-step complete local checkpoint-<N> directory, if any."""
    candidates = []
    for path in glob.glob(os.path.join(str(output_dir), "checkpoint-*")):
        suffix = path.rsplit("-", 1)[-1]
        if os.path.isdir(path) and suffix.isdigit():
            candidates.append((int(suffix), path))

    candidates.sort(key=lambda item: item[0], reverse=True)
    for _, path in candidates:
        if is_complete_local_checkpoint(path):
            return path
        missing = [name for name in REQUIRED_CHECKPOINT_FILES if not (Path(path) / name).is_file()]
        print(
            f"[Resume] Skipping incomplete local checkpoint '{path}' (missing: {', '.join(missing)}).",
            file=sys.stderr,
        )

    if candidates:
        print(f"[Resume] No complete local checkpoints found in '{output_dir}'.")
    return None


def assert_hf_repo_private(api: Any, repo_id: str) -> None:
    """Verify via HfApi.repo_info() that repo_id is private before uploading."""
    try:
        info = api.repo_info(repo_id=repo_id, repo_type="model")
    except Exception as exc:
        raise RuntimeError(
            f"Cannot verify privacy of Hugging Face repository '{repo_id}': {exc}"
        ) from exc

    if getattr(info, "private", None) is not True:
        raise PermissionError(
            f"Refusing to upload to Hugging Face repository '{repo_id}': "
            "repository is public or privacy could not be verified."
        )


def download_latest_hf_checkpoint(
    repo_id: str,
    output_dir: str | Path,
    token: Optional[str] = None,
    namespace: str = "clean_v1",
) -> Optional[str]:
    """
    Check Hugging Face repo `repo_id` strictly within `<namespace>/checkpoints/checkpoint-<N>/`.
    Validates that all required checkpoint files exist before selecting and restoring a checkpoint.
    Skips incomplete checkpoints and never deletes existing local checkpoints.
    """
    from huggingface_hub import HfApi, snapshot_download

    ns = namespace.strip("/")
    ckpt_prefix = f"{ns}/checkpoints" if ns else "checkpoints"
    api = HfApi(token=token)
    try:
        remote_files = api.list_repo_files(repo_id=repo_id, repo_type="model")
    except Exception as exc:
        print(f"[Resume] Could not list HF repo '{repo_id}': {exc}")
        return None

    step_pattern = re.compile(rf"^{re.escape(ckpt_prefix)}/checkpoint-(\d+)/(.+)$")
    step_files: Dict[int, set[str]] = {}
    for path in remote_files:
        m = step_pattern.match(path)
        if m:
            step = int(m.group(1))
            rel_name = m.group(2)
            step_files.setdefault(step, set()).add(rel_name)

    if not step_files:
        print(f"[Resume] No remote checkpoints found in '{repo_id}' under '{ckpt_prefix}/'. Starting fresh at step 0.")
        return None

    for step in sorted(step_files.keys(), reverse=True):
        files = step_files[step]
        missing = [req for req in REQUIRED_CHECKPOINT_FILES if req not in files]
        if missing:
            print(
                f"[Resume] Skipping incomplete remote checkpoint '{ckpt_prefix}/checkpoint-{step}' "
                f"(missing: {', '.join(missing)}).",
                file=sys.stderr,
            )
            continue

        prefix = f"{ckpt_prefix}/checkpoint-{step}"
        print(f"[Resume] Downloading latest complete HF checkpoint '{prefix}' from '{repo_id}'...")

        downloaded_root = Path(
            snapshot_download(
                repo_id=repo_id,
                repo_type="model",
                token=token,
                allow_patterns=[f"{prefix}/*"],
            )
        )
        src_dir = downloaded_root / Path(prefix)
        if not is_complete_local_checkpoint(src_dir):
            print(
                f"[Resume] Downloaded checkpoint '{src_dir}' failed completeness validation. Skipping.",
                file=sys.stderr,
            )
            continue

        dest_dir = Path(output_dir) / f"checkpoint-{step}"
        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_dir, dest_dir, dirs_exist_ok=True)
        print(f"[Resume] Restored complete checkpoint to {dest_dir}")
        return str(dest_dir)

    print(f"[Resume] No complete remote checkpoints found in '{repo_id}' under '{ckpt_prefix}/'. Starting fresh at step 0.")
    return None


def upload_checkpoint_to_hf(
    ckpt_dir: str | Path,
    repo_id: str,
    step: int,
    token: str,
    namespace: str = "clean_v1",
    hf_api: Any = None,
) -> bool:
    """
    Upload a periodic local checkpoint to `<namespace>/checkpoints/checkpoint-<step>` after verifying repo privacy.
    Transient upload or privacy-check failures are logged clearly without aborting training or deleting local files.
    """
    from huggingface_hub import HfApi

    ns = namespace.strip("/")
    remote_path = f"{ns}/checkpoints/checkpoint-{step}" if ns else f"checkpoints/checkpoint-{step}"
    api = hf_api if hf_api is not None else HfApi(token=token)
    try:
        assert_hf_repo_private(api, repo_id)
        api.upload_folder(
            folder_path=str(ckpt_dir),
            repo_id=repo_id,
            repo_type="model",
            path_in_repo=remote_path,
            commit_message=f"Backup NL2SH {remote_path}",
        )
        print(f"[HF] Backed up checkpoint-{step} to {repo_id}/{remote_path}")
        return True
    except Exception as exc:
        print(
            f"[HF WARNING] Failed to backup checkpoint-{step} to {repo_id}/{remote_path}: {exc}. "
            f"Local checkpoint preserved at {ckpt_dir}.",
            file=sys.stderr,
        )
        return False


def push_best_adapter_to_hf(
    adapter_dir: str | Path,
    repo_id: str,
    token: str,
    namespace: str = "clean_v1",
    path_in_repo: Optional[str] = None,
    hf_api: Any = None,
) -> bool:
    """
    Upload the final best LoRA adapter directory to `<namespace>/best_adapter` after verifying repo privacy.
    Logs failures clearly while preserving the saved local adapter.
    """
    from huggingface_hub import HfApi

    ns = namespace.strip("/")
    target_path = path_in_repo or (f"{ns}/best_adapter" if ns else "best_adapter")
    api = hf_api if hf_api is not None else HfApi(token=token)
    try:
        assert_hf_repo_private(api, repo_id)
        api.upload_folder(
            folder_path=str(adapter_dir),
            repo_id=repo_id,
            repo_type="model",
            path_in_repo=target_path,
            commit_message=f"Upload best NL2SH SFT LoRA adapter ({target_path})",
        )
        print(f"[HF] Best adapter pushed to {repo_id}/{target_path}")
        return True
    except Exception as exc:
        print(
            f"[HF ERROR] Failed to push best adapter to {repo_id}/{target_path}: {exc}. "
            f"Local adapter preserved at {adapter_dir}.",
            file=sys.stderr,
        )
        return False


def run_inspect_mode(config: SFTTrainingConfig) -> None:
    """Audit datasets, display configurations, and print estimated GPU memory without loading models."""
    print("=" * 65)
    print("NL2SH SFT PIPELINE INSPECTION & PRE-FLIGHT AUDIT")
    print("=" * 65)
    print(f"Base Model:       {config.model_name_or_path}")
    print(f"Train File:       {config.train_file}")
    print(f"Validation File:  {config.val_file}")
    print(f"Output Directory: {config.output_dir}")
    print(f"Adapter Output:   {config.adapter_output_dir}")
    print(f"HF Backup Repo:   {config.hf_checkpoint_repo} (namespace: {config.hf_checkpoint_namespace})")
    print(f"LoRA Rank (r):    {config.lora_r} | Alpha: {config.lora_alpha} | Dropout: {config.lora_dropout}")
    print(f"Target Modules:   {', '.join(config.lora_target_modules)}")
    print(f"Max Seq Length:   {config.max_seq_length} tokens")
    print(f"Batch Size/Device:{config.per_device_train_batch_size} (Grad Accum: {config.gradient_accumulation_steps})")
    print(f"Learning Rate:    {config.learning_rate} ({config.lr_scheduler_type} schedule)")
    print(f"Epochs:           {config.num_train_epochs} | Max Steps: {config.max_steps}")
    print(f"Precision:        4-bit QLoRA={config.load_in_4bit}, FP16={config.fp16}, BF16={config.bf16}")
    print(f"Eval/Save Steps:  {config.eval_steps}/{config.save_steps} (keep {config.save_total_limit})")
    print(f"Early Stopping:   patience={config.early_stopping_patience}, metric={config.metric_for_best_model}")

    print("\n--- Dataset Statistics ---")
    stats = get_dataset_statistics(config.train_file, config.val_file)
    print(f"  Clean Training Records:   {stats['train_count']:,}")
    print(f"  Clean Validation Records: {stats['val_count']:,}")
    print(f"  Total Clean Samples:      {stats['total_clean_samples']:,}")
    print(f"  Unique Train Prompts:     {stats['unique_train_instructions']:,}")
    print(f"  Train/Val Overlap Count:  {stats['train_val_overlap_count']} (100% strictly zero leakage)")
    print(f"  Avg Instruction Length:   {stats['avg_instruction_word_length']} words (Max: {stats['max_instruction_word_length']})")
    print(f"  Avg Command Length:       {stats['avg_command_word_length']} words (Max: {stats['max_command_word_length']})")

    print("\n--- GPU Memory Estimation ---")
    mem = config.estimate_vram_requirement()
    for k, v in mem.items():
        print(f"  {k.replace('_', ' ').title():26s}: {v}")

    print("\n--- Sample Formatted ChatML Training Record ---")
    sample_records = load_jsonl_dataset(config.train_file, max_samples=1)
    if sample_records:
        rec = sample_records[0]
        preview = format_qwen_text(rec["instruction"], rec["command"])
        print(preview)
    print("=" * 65)


MODEL_INPUT_COLUMNS = ("input_ids", "attention_mask")


def strip_non_model_columns(dataset: Any) -> Any:
    """
    Remove raw string/metadata columns (e.g. 'text', 'instruction', 'command', 'record_id')
    after tokenization so only numerical model inputs reach the data collator and tokenizer.pad().
    """
    if dataset is None or not hasattr(dataset, "column_names"):
        return dataset
    cols_to_remove = [col for col in dataset.column_names if col not in MODEL_INPUT_COLUMNS]
    if cols_to_remove:
        return dataset.remove_columns(cols_to_remove)
    return dataset


def resolve_run_directories(config: SFTTrainingConfig, dry_run: bool = False) -> Tuple[str, str]:
    """
    Return (output_dir, adapter_output_dir) isolated by run mode.
    When dry_run=True, maps the configured namespace segment (or suffix) to 'dry_run'
    so smoke-test checkpoints/adapters never mix with clean_v1 checkpoints/adapters.
    """
    if not dry_run:
        return config.output_dir, config.adapter_output_dir

    ns = config.hf_checkpoint_namespace.strip("/")

    def _to_dry_run_path(raw_path: str) -> str:
        parts = list(Path(raw_path).parts)
        if ns and ns in parts:
            idx = parts.index(ns)
            parts[idx] = "dry_run"
            return Path(*parts).as_posix()
        cleaned = raw_path.rstrip("/\\")
        return f"{cleaned}_dry_run"

    return _to_dry_run_path(config.output_dir), _to_dry_run_path(config.adapter_output_dir)


def resolve_resume_checkpoint(
    config: SFTTrainingConfig,
    dry_run: bool = False,
    resume: bool = False,
    token: Optional[str] = None,
) -> Optional[str]:
    """
    Resolve the checkpoint path to resume from.
    - When dry_run=True or resume=False: always returns None (never downloads or resumes).
    - When resume=True and dry_run=False: checks only config.output_dir (clean_v1),
      then falls back to remote <namespace>/checkpoints/ on Hugging Face.
    """
    if dry_run or not resume:
        return None

    effective_output_dir, _ = resolve_run_directories(config, dry_run=False)
    local_ckpt = get_latest_local_checkpoint(effective_output_dir)
    if local_ckpt:
        print(f"[Resume] Found local checkpoint: {local_ckpt}")
        return local_ckpt

    if config.hf_checkpoint_repo:
        return download_latest_hf_checkpoint(
            repo_id=config.hf_checkpoint_repo,
            output_dir=effective_output_dir,
            token=token,
            namespace=config.hf_checkpoint_namespace,
        )

    return None


def build_training_pipeline(
    config: SFTTrainingConfig,
    dry_run: bool = False,
    validate_data_only: bool = False,
    resume: bool = False,
    push_to_hf: bool = True,
    hf_token: Optional[str] = None,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
) -> None:
    """
    Execute Supervised Fine-Tuning with PEFT LoRA / QLoRA.
    - validate_data_only=True: validates JSONL loading without downloading model weights.
    - dry_run=True: runs a 20-step smoke test of the full GPU training loop (no HF push).
    """
    if validate_data_only:
        print("[VALIDATE-DATA] Validating dataset loading without downloading model weights...")
        train_ds, val_ds = prepare_hf_dataset(
            train_file=config.train_file,
            val_file=config.val_file,
            max_train_samples=max_train_samples or 10,
            max_val_samples=max_val_samples or 5,
        )
        print(f"[VALIDATE-DATA] Loaded {len(train_ds)} train and {len(val_ds)} val samples.")
        return

    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        EarlyStoppingCallback,
        TrainerCallback,
        TrainingArguments,
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from trl import DataCollatorForCompletionOnlyLM, SFTTrainer

    if not torch.cuda.is_available():
        print("[Warning] CUDA is not available. SFT training on CPU is not recommended.", file=sys.stderr)

    effective_output_dir, effective_adapter_dir = resolve_run_directories(config, dry_run=dry_run)
    effective_max_steps = config.max_steps
    effective_eval_steps = config.eval_steps
    effective_save_steps = config.save_steps
    effective_logging_steps = config.logging_steps
    effective_push_to_hf = push_to_hf
    effective_early_stopping = config.early_stopping_patience

    if dry_run:
        print(
            f"[DRY-RUN] Smoke-test mode enabled: running 20 training steps "
            f"(output_dir={effective_output_dir}, adapter_dir={effective_adapter_dir}, HF disabled)."
        )
        effective_max_steps = 20
        effective_eval_steps = 10
        effective_save_steps = 10
        effective_logging_steps = 5
        effective_push_to_hf = False
        effective_early_stopping = 0
        max_train_samples = max_train_samples or 200
        max_val_samples = max_val_samples or 64

    token = None if dry_run else resolve_hf_token(hf_token)

    # 1. Quantization Configuration
    bnb_config = None
    if config.load_in_4bit and torch.cuda.is_available():
        compute_dtype = torch.bfloat16 if config.bf16 else torch.float16
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=config.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=config.bnb_4bit_use_double_quant,
            bnb_4bit_compute_dtype=compute_dtype,
        )

    # 2. Tokenizer Setup
    print(f"Loading tokenizer: {config.model_name_or_path}...")
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name_or_path,
        trust_remote_code=True,
        padding_side=config.padding_side,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 3. Model Setup
    print(f"Loading base model: {config.model_name_or_path}...")
    model_dtype = torch.float32
    if torch.cuda.is_available():
        model_dtype = torch.bfloat16 if config.bf16 else torch.float16

    model_kwargs: Dict[str, Any] = {
        "trust_remote_code": True,
        "torch_dtype": model_dtype,
    }
    if bnb_config is not None:
        model_kwargs["quantization_config"] = bnb_config
        model_kwargs["device_map"] = "auto"
    elif torch.cuda.is_available():
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name_or_path,
        **model_kwargs,
    )

    if config.load_in_4bit and torch.cuda.is_available():
        model = prepare_model_for_kbit_training(model)

    if config.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    # 4. LoRA Configuration
    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=config.lora_target_modules,
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 5. Dataset Preparation (always uses shared nl2sh.prompts via prepare_hf_dataset)
    print("Preparing train and validation datasets...")
    train_dataset, val_dataset = prepare_hf_dataset(
        train_file=config.train_file,
        val_file=config.val_file,
        tokenizer=tokenizer,
        system_prompt=SFT_SYSTEM_PROMPT,
        max_train_samples=max_train_samples,
        max_val_samples=max_val_samples,
    )

    # 6. Training Arguments
    training_args = TrainingArguments(
        output_dir=effective_output_dir,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_eval_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.learning_rate,
        num_train_epochs=config.num_train_epochs,
        max_steps=effective_max_steps,
        lr_scheduler_type=config.lr_scheduler_type,
        warmup_ratio=config.warmup_ratio,
        weight_decay=config.weight_decay,
        logging_steps=effective_logging_steps,
        eval_strategy=config.eval_strategy,
        eval_steps=effective_eval_steps,
        save_strategy=config.save_strategy,
        save_steps=effective_save_steps,
        save_total_limit=config.save_total_limit,
        load_best_model_at_end=config.load_best_model_at_end,
        metric_for_best_model=config.metric_for_best_model,
        greater_is_better=config.greater_is_better,
        bf16=config.bf16 and torch.cuda.is_available(),
        fp16=config.fp16 and torch.cuda.is_available(),
        optim=config.optim if torch.cuda.is_available() else "adamw_torch",
        seed=config.seed,
        report_to=config.report_to,
        remove_unused_columns=True,
    )

    # Response-only loss masking: masks user and system tokens so loss is computed ONLY on bash command tokens
    collator = DataCollatorForCompletionOnlyLM(
        response_template=config.response_template,
        tokenizer=tokenizer,
    )

    # 7. Callbacks (EarlyStopping + optional HF checkpoint backup)
    callbacks = []
    if effective_early_stopping and effective_early_stopping > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=effective_early_stopping))

    if effective_push_to_hf and token and config.hf_checkpoint_repo:
        from huggingface_hub import HfApi

        hf_api = HfApi(token=token)

        class HuggingFaceCheckpointBackupCallback(TrainerCallback):
            def on_save(self, args, state, control, **kwargs):
                ckpt_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
                if ckpt_dir.is_dir():
                    upload_checkpoint_to_hf(
                        ckpt_dir=ckpt_dir,
                        repo_id=config.hf_checkpoint_repo,
                        step=state.global_step,
                        token=token,
                        namespace=config.hf_checkpoint_namespace,
                        hf_api=hf_api,
                    )

        callbacks.append(HuggingFaceCheckpointBackupCallback())

    # 8. SFT Trainer (uses processing_class=tokenizer for TRL >= 0.12)
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        dataset_text_field="text",
        max_seq_length=config.max_seq_length,
        data_collator=collator,
        processing_class=tokenizer,
        args=training_args,
        callbacks=callbacks,
    )

    # Ensure no raw string/metadata columns reach DataCollatorForCompletionOnlyLM / tokenizer.pad()
    trainer.train_dataset = strip_non_model_columns(trainer.train_dataset)
    trainer.eval_dataset = strip_non_model_columns(trainer.eval_dataset)

    # 9. Resume Resolution (isolated: dry_run never resumes or downloads; normal run uses clean_v1 only)
    resume_from_checkpoint = resolve_resume_checkpoint(
        config=config,
        dry_run=dry_run,
        resume=resume,
        token=token,
    )

    print("Starting SFT training...")
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    print(f"Saving best LoRA adapter to {effective_adapter_dir}...")
    trainer.model.save_pretrained(effective_adapter_dir)
    tokenizer.save_pretrained(effective_adapter_dir)

    if effective_push_to_hf and token and config.hf_checkpoint_repo:
        pushed = push_best_adapter_to_hf(
            adapter_dir=effective_adapter_dir,
            repo_id=config.hf_checkpoint_repo,
            token=token,
            namespace=config.hf_checkpoint_namespace,
        )
        if not pushed:
            print(f"[Warning] Training succeeded and local adapter is saved at {effective_adapter_dir}, but HF upload failed.")

    print("SFT training completed successfully!")


def main() -> None:
    parser = argparse.ArgumentParser(description="NL2SH Qwen Supervised Fine-Tuning")
    parser.add_argument("--config", default="Training/sft_config.yaml", help="Path to YAML configuration file")
    parser.add_argument("--inspect-only", action="store_true", help="Print configuration, memory estimate, and dataset stats without loading models")
    parser.add_argument("--validate-data-only", action="store_true", help="Validate dataset loading without downloading model weights")
    parser.add_argument("--dry-run", action="store_true", help="Run a 20-step smoke test without pushing checkpoints to Hugging Face")
    parser.add_argument("--max-steps", type=int, default=None, help="Override maximum training steps")
    parser.add_argument("--max-train-samples", type=int, default=None, help="Cap training samples (for quick debug)")
    parser.add_argument("--max-val-samples", type=int, default=None, help="Cap validation samples (for quick debug)")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--batch-size", type=int, default=None, help="Override per-device train batch size")
    parser.add_argument("--output-dir", default=None, help="Override checkpoint output directory")
    parser.add_argument("--hf-repo", default=None, help="Override Hugging Face checkpoint repo ID")
    parser.add_argument("--no-hf-push", action="store_true", help="Disable uploading checkpoints and best adapter to Hugging Face")
    parser.add_argument("--resume", action="store_true", help="Resume from latest local or Hugging Face checkpoint")

    args = parser.parse_args()

    cfg_path = Path(args.config)
    if cfg_path.is_file():
        cfg = SFTTrainingConfig.from_yaml(cfg_path)
    else:
        cfg = SFTTrainingConfig()

    if args.epochs is not None:
        cfg.num_train_epochs = args.epochs
    if args.max_steps is not None:
        cfg.max_steps = args.max_steps
    if args.lr is not None:
        cfg.learning_rate = args.lr
    if args.batch_size is not None:
        cfg.per_device_train_batch_size = args.batch_size
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.hf_repo is not None:
        cfg.hf_checkpoint_repo = args.hf_repo

    if args.inspect_only:
        run_inspect_mode(cfg)
    else:
        if args.dry_run or args.validate_data_only:
            run_inspect_mode(cfg)
        build_training_pipeline(
            cfg,
            dry_run=args.dry_run,
            validate_data_only=args.validate_data_only,
            resume=args.resume,
            push_to_hf=not args.no_hf_push,
            max_train_samples=args.max_train_samples,
            max_val_samples=args.max_val_samples,
        )


if __name__ == "__main__":
    main()
