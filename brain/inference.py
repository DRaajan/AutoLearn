"""
Inference Pipeline for the AutoLearn Brain.

Handles the complete flow:
Input text -> Tokenize -> Classify -> Retrieve memory ->
Encode -> Decode (autoregressive) -> Parse action plan
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .config import BrainConfig, SPECIAL_TOKENS, TASK_TYPE_TOKENS
from .model import AutoLearnBrain
from .tokenizer import BPETokenizer
from .memory import MemoryManager, EpisodicRecord
from .action_parser import ActionPlan, parse_action_plan, action_plan_to_text
from .trainer import IncrementalTrainer, TrainingExample
from .utils import get_device, load_checkpoint, count_parameters, model_size_mb

logger = logging.getLogger(__name__)


class InferencePipeline:
    """
    Complete inference pipeline from natural language to action plan.

    Manages the brain model, tokenizer, memory, and incremental learning.
    """

    def __init__(self, config: BrainConfig = None):
        self.config = config or BrainConfig()
        self.device = get_device(self.config)

        # Initialize components
        self.tokenizer = BPETokenizer(self.config)
        self.brain: Optional[AutoLearnBrain] = None
        self.memory = MemoryManager(self.config)
        self.trainer = IncrementalTrainer(self.config)

        self._initialized = False

    def initialize(self):
        """
        Initialize the pipeline: load tokenizer, model, and memory.

        If no checkpoint exists, creates a fresh model (requires bootstrap
        training before useful inference).
        """
        # Load tokenizer
        if self.config.tokenizer_path.exists():
            self.tokenizer.load()
        else:
            logger.warning(
                "No trained tokenizer found. Run bootstrap first."
            )
            return

        # Create or load model
        self.brain = AutoLearnBrain(self.config)

        try:
            load_checkpoint(self.brain, self.config, device=self.device)
            logger.info("Loaded existing brain checkpoint")
        except FileNotFoundError:
            logger.warning(
                "No brain checkpoint found. Model is untrained. "
                "Run bootstrap training first."
            )

        self.brain = self.brain.to(self.device)
        self.brain.eval()

        logger.info(
            f"Brain initialized: {count_parameters(self.brain):,} params, "
            f"{model_size_mb(self.brain):.1f} MB"
        )

        self._initialized = True

    def is_ready(self) -> bool:
        """Check if the pipeline is ready for inference."""
        return (
            self._initialized
            and self.brain is not None
            and self.tokenizer._initialized
        )

    def plan(self, task_text: str) -> ActionPlan:
        """
        Generate an action plan from a natural language task description.

        This is the main entry point for the neural brain.
        """
        if not self.is_ready():
            logger.warning("Brain not initialized, using fallback parser")
            from .action_parser import _parse_fallback
            plan = _parse_fallback(task_text)
            return plan if plan else ActionPlan(
                intent="unknown", raw_text=task_text
            )

        start_time = time.time()

        # 1. Classify task type
        task_type, task_type_id = self._classify_task(task_text)

        # 2. Get preliminary task vector for memory retrieval
        task_vector = self._get_task_vector(task_text, task_type_id)

        # 3. Retrieve memory context
        memory_context = self.memory.retrieve_context(
            task_vector, task_type
        )
        memory_text = self.memory.format_memory_text(memory_context)

        # 4. Prepare full input
        task_type_token = TASK_TYPE_TOKENS.get(task_type, "[T:PROGRAM]")
        input_text = f"{memory_text} [TASK] {task_type_token} {task_text} [/TASK]"
        src_tokens = self.tokenizer.encode(input_text)

        # Truncate to max_seq_len
        if len(src_tokens) > self.config.max_seq_len:
            src_tokens = src_tokens[-self.config.max_seq_len:]

        # 5. Encode
        src_tensor = torch.tensor(
            [src_tokens], dtype=torch.long, device=self.device
        )
        task_type_tensor = torch.tensor(
            [task_type_id], dtype=torch.long, device=self.device
        )

        with torch.no_grad():
            encoder_out = self.brain.encode(src_tensor, task_type_tensor)

        # 6. Decode autoregressively
        decoded_text = self._generate(encoder_out)

        # 7. Parse action plan
        plan = parse_action_plan(decoded_text)
        plan.confidence = max(plan.confidence, 0.3)

        # Store source/target tokens for potential learning
        plan._src_tokens = src_tokens
        plan._tgt_tokens = self.tokenizer.encode(decoded_text)
        plan._task_type_id = task_type_id
        plan._task_vector = task_vector

        elapsed = time.time() - start_time
        logger.info(
            f"Plan generated in {elapsed:.2f}s: "
            f"intent={plan.intent}, {len(plan.steps)} steps, "
            f"method={plan.parse_method}"
        )

        return plan

    def learn(
        self,
        task_text: str,
        plan: ActionPlan,
        execution_result: Dict,
    ):
        """
        Learn from a completed task execution.

        Updates:
        1. Episodic memory with the task record
        2. Semantic memory with concept embeddings
        3. Neural weights via incremental training
        """
        if not self.is_ready():
            return

        success = execution_result.get("success", False)
        reward = 1.0 if success else -0.5

        # Get task vector
        task_vector = getattr(plan, "_task_vector", None)
        if task_vector is None:
            task_vector = np.zeros(self.config.d_model, dtype=np.float32)

        # Store in episodic memory
        episode = EpisodicRecord.create(
            task_text=task_text,
            task_type=plan.intent,
            task_vector=task_vector,
            action_plan=plan.raw_text,
            execution_success=success,
            execution_output=str(execution_result.get("output", ""))[:500],
            reward_signal=reward,
            duration=execution_result.get("duration", 0.0),
        )
        self.memory.store_episode(episode)

        # Incremental neural learning
        src_tokens = getattr(plan, "_src_tokens", None)
        tgt_tokens = getattr(plan, "_tgt_tokens", None)
        task_type_id = getattr(plan, "_task_type_id", 0)

        if src_tokens and tgt_tokens:
            loss = self.trainer.learn_from_task(
                self.brain,
                src_tokens,
                tgt_tokens,
                task_type_id,
                reward,
                self.device,
            )
            logger.debug(f"Incremental learning: loss={loss:.4f}")

        # Save memory periodically
        if self.memory.episodic.size() % 10 == 0:
            self.memory.save()

    def _classify_task(self, task_text: str) -> Tuple[str, int]:
        """Classify task type using the neural classifier + fallback rules."""
        task_type = "programming"  # default
        task_type_id = 2  # [T:PROGRAM]

        # Rule-based classification (fast, reliable)
        text_lower = task_text.lower()
        classification_rules = {
            "file_operation": (
                ["create file", "make file", "write file", "read file",
                 "delete file", "copy file", "move file", "rename",
                 "create folder", "create directory", "organize", "sort files"],
                0,
            ),
            "system_command": (
                ["run", "execute", "start service", "stop service",
                 "check process", "kill process", "system command"],
                1,
            ),
            "programming": (
                ["create project", "build", "code", "program", "script",
                 "develop", "implement", "web app", "api", "function"],
                2,
            ),
            "data_analysis": (
                ["analyze", "data", "statistics", "visualize", "plot",
                 "chart", "csv", "dataset", "report"],
                3,
            ),
            "hardware_interaction": (
                ["record", "microphone", "camera", "screenshot", "audio",
                 "listen", "capture", "photo"],
                4,
            ),
            "self_modification": (
                ["improve yourself", "modify yourself", "self-modify",
                 "upgrade", "evolve", "add capability"],
                5,
            ),
            "learning": (
                ["learn", "train", "study", "practice"],
                6,
            ),
            "communication": (
                ["send", "email", "message", "notify", "alert"],
                7,
            ),
            "search": (
                ["search", "find", "locate", "look for", "grep"],
                8,
            ),
            "install": (
                ["install", "pip install", "add package", "dependency"],
                9,
            ),
        }

        best_score = 0
        for t_type, (keywords, t_id) in classification_rules.items():
            score = sum(1 for kw in keywords if kw in text_lower)
            if score > best_score:
                best_score = score
                task_type = t_type
                task_type_id = t_id

        # If brain is available, also use neural classifier
        if self.brain is not None:
            try:
                tokens = self.tokenizer.encode(task_text)
                if len(tokens) > self.config.max_seq_len:
                    tokens = tokens[:self.config.max_seq_len]

                src = torch.tensor(
                    [tokens], dtype=torch.long, device=self.device
                )
                with torch.no_grad():
                    enc_out = self.brain.encode(src)
                    logits = self.brain.task_classifier(enc_out)
                    neural_type_id = logits.argmax(dim=-1).item()
                    neural_confidence = F.softmax(logits, dim=-1).max().item()

                # Use neural classification if confident
                if neural_confidence > 0.7:
                    task_type_id = neural_type_id
                    # Reverse lookup
                    id_to_type = {v: k for k, (_, v) in classification_rules.items()}
                    task_type = id_to_type.get(neural_type_id, task_type)
            except Exception as e:
                logger.debug(f"Neural classification fallback: {e}")

        return task_type, task_type_id

    def _get_task_vector(
        self, task_text: str, task_type_id: int
    ) -> np.ndarray:
        """Get a d_model-dimensional task vector for memory operations."""
        if self.brain is None:
            return np.zeros(self.config.d_model, dtype=np.float32)

        tokens = self.tokenizer.encode(task_text)
        if len(tokens) > self.config.max_seq_len:
            tokens = tokens[:self.config.max_seq_len]

        src = torch.tensor([tokens], dtype=torch.long, device=self.device)
        tt = torch.tensor([task_type_id], dtype=torch.long, device=self.device)

        with torch.no_grad():
            enc_out = self.brain.encode(src, tt)
            task_vec = self.brain.get_task_vector(enc_out)

        return task_vec.squeeze(0).cpu().numpy()

    def _generate(
        self,
        encoder_out: torch.Tensor,
        max_len: int = None,
        temperature: float = None,
        top_p: float = None,
    ) -> str:
        """
        Autoregressive generation with nucleus (top-p) sampling.

        Args:
            encoder_out: (1, src_len, d_model) encoder output
            max_len: Maximum generation length
            temperature: Sampling temperature
            top_p: Nucleus sampling threshold

        Returns:
            Decoded text string
        """
        if max_len is None:
            max_len = self.config.inference_max_len
        if temperature is None:
            temperature = self.config.inference_temperature
        if top_p is None:
            top_p = self.config.inference_top_p

        bos_id = self.tokenizer.bos_token_id
        eos_id = self.tokenizer.eos_token_id
        plan_id = SPECIAL_TOKENS["[PLAN]"]

        generated = [bos_id, plan_id]

        with torch.no_grad():
            for _ in range(max_len):
                tgt = torch.tensor(
                    [generated], dtype=torch.long, device=self.device
                )

                # Generate causal mask
                causal_mask = AutoLearnBrain._make_causal_mask(
                    tgt.shape[1], self.device
                )

                logits = self.brain.decode(tgt, encoder_out, causal_mask)

                # Get logits for last position
                next_logits = logits[0, -1, :] / max(temperature, 1e-8)

                # Top-p (nucleus) sampling
                next_token = self._nucleus_sample(next_logits, top_p)
                generated.append(next_token)

                if next_token == eos_id:
                    break

        return self.tokenizer.decode(generated)

    @staticmethod
    def _nucleus_sample(logits: torch.Tensor, top_p: float) -> int:
        """Nucleus (top-p) sampling from logit distribution."""
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(
            F.softmax(sorted_logits, dim=-1), dim=-1
        )

        # Remove tokens with cumulative probability above the threshold
        sorted_indices_to_remove = cumulative_probs - F.softmax(
            sorted_logits, dim=-1
        ) >= top_p
        sorted_logits[sorted_indices_to_remove] = float("-inf")

        # Sample from filtered distribution
        probs = F.softmax(sorted_logits, dim=-1)
        next_token_idx = torch.multinomial(probs, num_samples=1)
        return sorted_indices[next_token_idx].item()

    def get_status(self) -> Dict:
        """Get brain status information."""
        status = {
            "initialized": self._initialized,
            "device": str(self.device),
            "tokenizer_ready": self.tokenizer._initialized,
            "tokenizer_vocab_size": (
                self.tokenizer.current_vocab_size
                if self.tokenizer._initialized
                else 0
            ),
        }

        if self.brain is not None:
            status.update({
                "model_params": count_parameters(self.brain),
                "model_size_mb": round(model_size_mb(self.brain), 2),
                "encoder_layers": self.config.n_encoder_layers,
                "decoder_layers": self.config.n_decoder_layers,
                "d_model": self.config.d_model,
                "n_heads": self.config.n_heads,
            })

        status.update({
            "episodic_memory_size": self.memory.episodic.size(),
            "semantic_memory_concepts": self.memory.semantic.size(),
            "replay_buffer_size": self.trainer.buffer_size,
            "tasks_learned": self.trainer.task_count,
        })

        return status

    def shutdown(self):
        """Clean shutdown - save everything."""
        self.memory.close()
        if self.brain is not None:
            from .utils import save_checkpoint
            save_checkpoint(
                self.brain,
                None,
                self.config,
                step=self.trainer.task_count,
                metadata={"shutdown": True},
                path=self.config.checkpoint_dir / "latest.pt",
            )
        logger.info("Brain pipeline shut down cleanly")
