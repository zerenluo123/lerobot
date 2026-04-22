#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import logging
from pathlib import Path


class TensorBoardLogger:
    """A helper class to log metrics using TensorBoard.

    Provides an interface compatible with WandBLogger so it can be used as a drop-in replacement.
    """

    def __init__(self, log_dir: Path, job_name: str):
        from torch.utils.tensorboard import SummaryWriter

        tb_dir = log_dir / "tensorboard"
        tb_dir.mkdir(parents=True, exist_ok=True)
        self._writer = SummaryWriter(log_dir=str(tb_dir))
        logging.info(f"TensorBoard logs will be written to: {tb_dir}")
        logging.info(f"Run: tensorboard --logdir {tb_dir}  to view")

    def log_dict(
        self, d: dict, step: int | None = None, mode: str = "train", custom_step_key: str | None = None
    ):
        if mode not in {"train", "eval"}:
            raise ValueError(mode)

        # Determine the global step value
        global_step = step
        if custom_step_key is not None and custom_step_key in d:
            global_step = int(d[custom_step_key])

        if global_step is None:
            logging.warning("TensorBoardLogger.log_dict called without a valid step; skipping.")
            return

        for k, v in d.items():
            if not isinstance(v, (int, float)):
                continue
            # Skip the custom step key itself
            if k == custom_step_key:
                continue
            self._writer.add_scalar(f"{mode}/{k}", v, global_step=global_step)

    def log_video(self, video_path: str, step: int, mode: str = "train"):
        """TensorBoard video logging is not supported; silently skipped."""
        pass

    def log_policy(self, checkpoint_dir: Path):
        """Model artifact uploading is not supported by TensorBoard; silently skipped."""
        pass

    def finish(self):
        self._writer.flush()
        self._writer.close()
