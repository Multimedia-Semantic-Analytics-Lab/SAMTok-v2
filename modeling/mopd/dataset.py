# Copyright (c) 2026 SAMTok-v2 Authors
# SPDX-License-Identifier: Apache-2.0
"""Filter image prompts without forking an initialized Ray/torch actor."""

import multiprocess

from verl.utils.dataset.rl_dataset import RLHFDataset


class SpawnFilterDataset(RLHFDataset):
    def _build_messages(self, row_dict, key):
        import os
        import copy
        from modeling.mopd.split_prompt import convert_messages, SEG_DOMAINS
        protocol = os.environ.get('SAMTOK_MOPD_STUDENT_SEG_PROMPT')
        if protocol is None or row_dict.get('data_source') not in SEG_DOMAINS:
            return super()._build_messages(row_dict, key)
        row = copy.deepcopy(row_dict)
        row[key] = convert_messages(row[key], row['data_source'], protocol)
        messages = super()._build_messages(row, key)
        messages[0]['samtok_seg'] = True
        return messages

    def maybe_filter_out_long_prompts(self, dataframe=None):
        # datasets uses multiprocess (not torch.multiprocessing). Even a pool
        # of one worker forks in recent datasets releases unless set to spawn.
        previous = multiprocess.get_start_method()
        multiprocess.set_start_method("spawn", force=True)
        try:
            return super().maybe_filter_out_long_prompts(dataframe)
        finally:
            multiprocess.set_start_method(previous, force=True)
