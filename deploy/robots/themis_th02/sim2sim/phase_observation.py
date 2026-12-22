"""490-value policy observation builder. No actuator, shared-memory or network I/O."""
from collections import deque
import numpy as np


def command_is_stand(command):
    return np.linalg.norm(command[:2]) < .02 and abs(command[2]) < .04


def root_local_rot_tan_norm(rotation):
    yaw=np.arctan2(rotation[1,0],rotation[0,0]);c,s=np.cos(-yaw),np.sin(-yaw)
    local=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])@rotation
    return np.r_[local[:,0],local[:,2]]


class ObservationBuilder:
    """Isaac term-major, oldest-first history; phase follows the same policy-step clock.

    After reset, the first observation has phase 0, as in Isaac. Each later policy
    observation advances one elapsed step only when its command is walk. Call
    once per policy step, never per physics step.
    """
    def __init__(self,dt=.02):
        self.dt=dt;self.reset()

    def reset(self):
        self.history=None;self.phase=0.;self.action=np.zeros(28)

    def __call__(self,gyro,rotation,command,q,dq):
        if self.history is not None and not command_is_stand(command):
            self.phase=(self.phase+self.dt/.8)%1.
        angle=2*np.pi*self.phase
        terms=[np.asarray(gyro),root_local_rot_tan_norm(rotation),np.asarray(command),np.asarray(q),np.asarray(dq),
               self.action.copy(),np.array([np.sin(angle),np.cos(angle)])]
        if [len(t) for t in terms] != [3,6,3,28,28,28,2]:raise ValueError('Policy observation shape mismatch')
        if not all(np.isfinite(t).all() for t in terms):raise ValueError('Nonfinite observation')
        if self.history is None:
            self.history=[deque([t.copy() for _ in range(5)],maxlen=5) for t in terms]
        else:
            for history,term in zip(self.history,terms):history.append(term.copy())
        result=np.concatenate([np.concatenate(tuple(h)) for h in self.history]).astype(np.float32)
        assert result.shape==(490,)
        return result
