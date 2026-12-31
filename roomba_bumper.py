"""roomba_bumper.py — bumper-sensor Roomba variant module for the SPECS registry
(one *Env class per module, as pipeline_bench expects)."""
import roomba2d
from roomba2d import GAMMA, H_EP


class RoombaBumperEnv(roomba2d.Roomba2DEnv):
    def __init__(self, **kw):
        super().__init__(sensor="bumper", **kw)


def evaluate_random(n=200, gamma=GAMMA, max_steps=H_EP, seed=1):
    return roomba2d.evaluate_random(n=n, gamma=gamma, max_steps=max_steps, seed=seed,
                                    sensor="bumper")
