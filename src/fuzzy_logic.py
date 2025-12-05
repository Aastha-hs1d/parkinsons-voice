import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

# Universes
_jitter_univ = np.linspace(0, 0.02, 100)
_shimmer_univ = np.linspace(0, 0.2, 100)
_hnr_univ = np.linspace(0, 40, 100)
_risk_univ = np.linspace(0, 1, 100)

# Prototypes
_jitter = ctrl.Antecedent(_jitter_univ, 'jitter')
_shimmer = ctrl.Antecedent(_shimmer_univ, 'shimmer')
_hnr = ctrl.Antecedent(_hnr_univ, 'hnr')
_risk = ctrl.Consequent(_risk_univ, 'risk')

# MF definitions
_jitter['low'] = fuzz.trimf(_jitter.universe, [0, 0, 0.006])
_jitter['med'] = fuzz.trimf(_jitter.universe, [0.004, 0.01, 0.015])
_jitter['high'] = fuzz.trimf(_jitter.universe, [0.01, 0.02, 0.02])

_shimmer['low'] = fuzz.trimf(_shimmer.universe, [0, 0, 0.05])
_shimmer['med'] = fuzz.trimf(_shimmer.universe, [0.03, 0.08, 0.14])
_shimmer['high'] = fuzz.trimf(_shimmer.universe, [0.1, 0.2, 0.2])

_hnr['low'] = fuzz.trimf(_hnr.universe, [0, 0, 10])
_hnr['med'] = fuzz.trimf(_hnr.universe, [8, 15, 25])
_hnr['high'] = fuzz.trimf(_hnr.universe, [20, 40, 40])

_risk['low'] = fuzz.trimf(_risk.universe, [0, 0, 0.35])
_risk['med'] = fuzz.trimf(_risk.universe, [0.2, 0.5, 0.75])
_risk['high'] = fuzz.trimf(_risk.universe, [0.6, 1, 1])

# Rules
_r1 = ctrl.Rule(_jitter['high'] & _shimmer['high'] & _hnr['low'], _risk['high'])
_r2 = ctrl.Rule(_jitter['med'] | _shimmer['med'], _risk['med'])
_r3 = ctrl.Rule(_hnr['high'] & _jitter['low'], _risk['low'])

_control_system = ctrl.ControlSystem([_r1, _r2, _r3])

def fuzzy_score(jitter_v, shimmer_v, hnr_v):
    """
    Robust fuzzy score: fresh simulation each call.
    Falls back to heuristic if skfuzzy doesn't produce expected output keys.
    """
    sim = ctrl.ControlSystemSimulation(_control_system)
    sim.input['jitter'] = float(jitter_v)
    sim.input['shimmer'] = float(shimmer_v)
    sim.input['hnr'] = float(hnr_v)
    sim.compute()

    out = getattr(sim, "output", None)
    if out is None:
        j_norm = float(jitter_v) / 0.02
        s_norm = float(shimmer_v) / 0.2
        h_norm = 1.0 - (float(hnr_v) / 40.0)
        return float(np.clip((j_norm + s_norm + h_norm) / 3.0, 0.0, 1.0))

    try:
        # normal case
        if 'risk' in out:
            return float(out['risk'])
        # fallback: first value
        first_val = next(iter(out.values()))
        return float(first_val)
    except Exception:
        # last-resort heuristic
        j_norm = float(jitter_v) / 0.02
        s_norm = float(shimmer_v) / 0.2
        h_norm = 1.0 - (float(hnr_v) / 40.0)
        return float(np.clip((j_norm + s_norm + h_norm) / 3.0, 0.0, 1.0))

def fused_decision(dl_prob, jitter_v, shimmer_v, hnr_v, alpha=0.7):
    fscore = fuzzy_score(jitter_v, shimmer_v, hnr_v)
    return float(alpha * float(dl_prob) + (1.0 - float(alpha)) * fscore)
