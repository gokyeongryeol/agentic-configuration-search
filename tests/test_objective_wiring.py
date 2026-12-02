"""The run's decision metric reaches every place that scores or names it — source pins
for hand-offs no behaviour test reaches without a GPU or an LLM (like
test_runner_gate_passes_the_objective)."""

import inspect
import re
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _call(src: str, name: str) -> str:
    """The text of the first `name(...)` call in src (balanced parentheses)."""
    i = src.index(name + "(") + len(name)
    depth = 0
    for j in range(i, len(src)):
        depth += {"(": 1, ")": -1}.get(src[j], 0)
        if depth == 0:
            return src[i:j + 1]
    raise AssertionError(f"unbalanced call {name}")


def test_loop_hands_the_objective_to_the_llm_planner():
    from agentic_configuration_search.loop import runner
    assert "objective=self.cfg.objective" in _call(
        inspect.getsource(runner.Loop._llm_planner), "LLMPlanner")


def test_scripts_check_the_runs_scoring_and_score_on_it():
    for name in ("predict.py", "ablate.py", "planner_replay.py"):
        src = (SCRIPTS / name).read_text()
        assert "check_run_scoring(run_dir, cfg.objective, cfg.beta)" in src, name
    ablate = (SCRIPTS / "ablate.py").read_text()
    assert "objective=cfg.objective" in _call(ablate[ablate.index("g = gate("):], "gate")
    replay = (SCRIPTS / "planner_replay.py").read_text()
    assert "objective=cfg.objective" in _call(replay, "LLMPlanner")
    predict = (SCRIPTS / "predict.py").read_text()
    assert re.search(r"records_objective_f\([^)]*objective=cfg\.objective", predict, re.S)


def test_scripts_read_old_score_keys():
    """predict and ablate read champion.json (and ablate champion_eval.json) through
    core.io.upgrade_score_keys, so a run with micro_f_beta keys still replays."""
    predict = (SCRIPTS / "predict.py").read_text()
    assert 'upgrade_score_keys(json.loads((run_dir / "champion.json").read_text()))' in predict
    ablate = (SCRIPTS / "ablate.py").read_text()
    assert 'upgrade_score_keys(json.loads((run_dir / "champion.json").read_text()))' in ablate
    assert re.search(r'upgrade_score_keys\(json\.loads\(\s*\(run_dir / "champion_eval\.json"\)', ablate)
