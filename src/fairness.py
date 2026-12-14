"""Group fairness report for a ranked list."""
import numpy as np
import pandas as pd


def group_report(df, k=10, group_col="age_band", score_col="score",
                 qual_col="truly_qualified", search_col="search_id"):
    """Per age band:
    - equal_chance: share of truly qualified candidates who reach the top k
    - attention_share: share of total recruiter attention (position-discounted)
    - qualified_share: share of all truly qualified candidates
    - attention_ratio: attention_share / qualified_share (1.0 = fair)
    """
    raise NotImplementedError("written live")
