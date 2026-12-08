# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Placeholder required by verl's reward interface during pure distillation.

Task rewards are disabled by the MOPD recipe; the teacher supplies the loss.
"""


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return 0.0
