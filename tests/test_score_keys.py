"""micro_f_beta-family score keys read as the objective_f family — a fallback for display and aggregation."""

from agentic_configuration_search.core.io import upgrade_score_keys


def test_old_score_keys_read_as_objective_keys():
    old = {"micro_f_beta": 0.5, "champion": {"micro_f_beta": 0.6, "fit_dev_micro_f_beta": 0.7},
           "candidates": [{"fit_dev_micro_f_beta": 0.4}],
           "decision": {"evaluated": {"c": {"micro_f_beta": 0.61}}},
           "records": [{"micro_f_beta": "not touched"}]}
    new = upgrade_score_keys(old)
    assert new["objective_f"] == 0.5 and "micro_f_beta" not in new
    assert new["champion"] == {"objective_f": 0.6, "fit_dev_objective_f": 0.7}
    assert new["candidates"][0] == {"fit_dev_objective_f": 0.4}
    assert new["decision"]["evaluated"]["c"] == {"objective_f": 0.61}
    assert new["records"] == [{"micro_f_beta": "not touched"}]   # detection arrays are not walked


def test_new_keys_win_and_new_records_pass_through():
    both = {"objective_f": 0.9, "micro_f_beta": 0.1}
    assert upgrade_score_keys(both) == {"objective_f": 0.9}
    current = {"objective_f": 0.9, "champion": {"objective": "macro"}}
    assert upgrade_score_keys(current) == current
    assert upgrade_score_keys([1, "x", None]) == [1, "x", None]
