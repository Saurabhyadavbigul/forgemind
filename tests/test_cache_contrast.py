"""Cache safety: questions that need a different answer must never share a cache entry.

Each pair is tested in the worst case for the rules: semantic matching switched on and the
two questions given the *same* embedding (similarity 1.0), so only the safety rules in
`safe_to_reuse` stand between the user and a wrong answer. The first three pairs are the
ones the audit found with real bge-small embeddings (cosine 0.943 / 0.947 / 0.945).
"""
import numpy as np
import pytest

from forgemind.agent.cache import SemanticCache, safe_to_reuse

CONTRAST_PAIRS = [
    ("Can I open the motor terminal box while it is energized?",
     "Can I open the motor terminal box after it is de-energized?"),
    ("What is the maximum allowed voltage unbalance for a motor?",
     "What is the minimum allowed voltage unbalance for a motor?"),
    ("Should the compressor discharge valve be open before starting?",
     "Should the compressor discharge valve be closed before starting?"),
    ("Is it safe to work on the pump when the breaker is on?", "Is it safe to work on the pump when the breaker is off?"),
    ("Pump vibration at high flow", "Pump vibration at low flow"),
    ("Increase the air compressor pressure setpoint", "Decrease the air compressor pressure setpoint"),
    ("Check the inlet valve of the pump", "Check the outlet valve of the pump"),
    ("Cavitation noise near the suction side", "Cavitation noise near the discharge side"),
    ("Apply lockout before removing the guard", "Apply lockout after removing the guard"),
    ("Should the motor be started with the valve closed", "Should the motor be stopped with the valve closed"),
    ("The relay should trip at 110% current", "The relay should trip at 120% current"),
    ("Is the bearing loaded during the test", "Is the bearing unloaded during the test"),
    ("Can the pump run dry for a short time", "Can the pump not run dry for a short time"),
    ("Is this a return valve", "Is this a non-return valve"),
    ("Never restart the conveyor before the inspection", "Restart the conveyor before the inspection"),
    ("Replace the seal every 2000 hours", "Replace the seal every 4000 hours"),
    ("Motor bearing is overheating, what should I check?", "Pump bearing is overheating, what should I check?"),
]

PARAPHRASE_PAIRS = [
    ("How do I fix pump cavitation?", "How to fix pump cavitation"),
    ("Motor bearing overheating, what to check", "What to check: motor bearing overheating"),
    ("Conveyor belt slipping on the drive pulley", "conveyor belt is slipping on drive pulley"),
    ("Steps for lockout of a conveyor motor", "Lockout steps for a conveyor motor"),
    ("Compressed air leak in the dryer", "Compressed air leaking in dryer"),
]


def _vec():
    v = np.ones(8, dtype=np.float32)
    return v / np.linalg.norm(v)


@pytest.mark.parametrize("cached, new", CONTRAST_PAIRS)
def test_contrast_pairs_never_hit(cached, new):
    assert len(CONTRAST_PAIRS) >= 15
    for a, b in ((cached, new), (new, cached)):              # both directions
        c = SemanticCache(dim=8, threshold=0.5, semantic=True)
        c.put(a, _vec(), "answer for: " + a)
        assert c.get(b, _vec()) is None, f"wrong cache hit: {b!r} served the answer of {a!r}"
        assert not safe_to_reuse(b, a)


@pytest.mark.parametrize("cached, new", PARAPHRASE_PAIRS)
def test_true_paraphrases_may_hit(cached, new):
    c = SemanticCache(dim=8, threshold=0.5, semantic=True)
    c.put(cached, _vec(), "A")
    hit = c.get(new, _vec())
    assert hit is not None and hit.value == "A"


def test_semantic_matching_is_off_by_default():
    from forgemind.config import Settings

    assert Settings().semantic_cache is False
    c = SemanticCache(dim=8, threshold=0.5)
    c.put(PARAPHRASE_PAIRS[0][0], _vec(), "A")
    assert c.get(PARAPHRASE_PAIRS[0][1], _vec()) is None                  # paraphrase: no hit without opt-in
    assert c.get(PARAPHRASE_PAIRS[0][0] + "!!", _vec()).exact              # exact (normalised) still hits


def test_semantic_hit_skips_an_unsafe_best_match_for_a_safe_one():
    c = SemanticCache(dim=2, threshold=0.5, semantic=True)
    c.put("Open the valve before starting the pump", np.array([1.0, 0.0], np.float32), "OPEN")
    c.put("Close the valve before starting the pump", np.array([0.8, 0.6], np.float32), "CLOSE")
    hit = c.get("Close the valve before starting pump", np.array([1.0, 0.0], np.float32))
    assert hit and hit.value == "CLOSE"                                     # most similar was unsafe
