"""dagger_fsc.py — counterexample (DAgger) rounds for distillers whose student is an EXTRACTED FSC
(QBN†, PSM†), matching QRC's rounds exactly: roll out the current controller, query the teacher at
every step along the STUDENT's trajectory (the teacher's memory is advanced on the student's
observations), aggregate the (obs, teacher action[, teacher hidden state]) episodes, re-distil, and
deploy the round with the best return on the same fixed validation episodes QRC uses.

Same budget as QRC+CE: n_episodes per round, seeds seed + 1000*(round+1), validation seed 987654321.
"""
import numpy as np

from hidden_state_cluster import _flat
from qrc import _act_to_env, _eval_fsc

EVAL_SEED = 987654321                       # = qrc.distill_qrc's eval_seed (same validation episodes)


def fsc_rollout_teacher_label(fsc, model, make_env, n_episodes, H, seed, need_hidden=False):
    """Roll out the FSC student; label every visited step with the teacher's action (and, if
    need_hidden, the teacher's LSTM memory that produced it — zeros at episode start, exactly as
    hidden_state_cluster.collect_rollouts records it).  Returns (OBS, ACT, HID, EP, n_steps, n_ce)
    with EP relative to the returned arrays; n_ce counts disagreements beyond QRC's tolerance
    (0.15 x action range), as QRC's ce_steps."""
    rng = np.random.default_rng(seed)
    aspace = make_env().action_space
    disc = not hasattr(aspace, "high")
    ce_tol = 0.5 if disc else 0.15 * float(np.mean(np.asarray(aspace.high, float) - np.asarray(aspace.low, float)))
    OBS, ACT, HID, EP = [], [], [], []
    n_steps = n_ce = 0
    for _ in range(n_episodes):
        e = make_env(); obs, _ = e.reset(seed=int(rng.integers(0, 1_000_000)))
        q = fsc.initial_state; lstm, es, prev, start = None, True, None, len(OBS)
        for _ in range(H):
            o = np.asarray(obs, float).flatten()
            a_t, lstm = model.predict(o.reshape(1, -1).astype(np.float32), state=lstm,
                                      episode_start=np.array([es]), deterministic=True)
            es = False
            HID.append(prev)
            OBS.append(o); ACT.append(np.asarray(a_t, float).flatten())
            prev = _flat(lstm) if need_hidden else None
            a_s = fsc._predict_action(q, o)
            q = fsc.id_to_label[fsc._predict_label(q, o)][0]
            n_steps += 1
            if (round(float(np.ravel(a_s)[0])) != round(float(ACT[-1][0]))) if disc else \
                    (float(np.linalg.norm(np.ravel(a_s) - ACT[-1])) > ce_tol):     # = QRC's CE count
                n_ce += 1
            obs, r, term, trunc, _ = e.step(_act_to_env(a_s, aspace))     # STEP with the student action
            if term or trunc:
                break
        EP.append((start, len(OBS)))
    return OBS, ACT, HID, EP, n_steps, n_ce


def validate(fsc, make_env, H, gamma, n_eval):
    """Mean discounted return on QRC's fixed validation episodes (keep-best criterion)."""
    return _eval_fsc(fsc, make_env, H, gamma, n_eval, EVAL_SEED)
