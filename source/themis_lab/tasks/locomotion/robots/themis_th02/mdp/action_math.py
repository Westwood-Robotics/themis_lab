"""TH02 joint-target limits and rate/projection math shared by both simulators."""
import json
import torch
from . import ACTUATION_DIR

CONFIG = json.loads((ACTUATION_DIR / "joint_control.json").read_text(encoding="utf8"))
JOINTS = CONFIG["isaac_joints"]

class TargetTransform:
    """Exact deployment order, without claiming measured mechanical certification."""

    def __init__(self, names, device="cpu", dtype=torch.float32):
        if len(names) != 28 or set(names) != set(JOINTS):
            raise ValueError("Expected the complete 28-joint action contract")
        self.names = list(names)
        self.default = torch.tensor([CONFIG["default_q"][n] for n in names], device=device, dtype=dtype)
        self.lower = torch.tensor([CONFIG["lower"][n] for n in names], device=device, dtype=dtype)
        self.upper = torch.tensor([CONFIG["upper"][n] for n in names], device=device, dtype=dtype)
        (self.walk_lower, self.walk_upper) = (self.lower.clone(), self.upper.clone())
        self.knees = [names.index("KNEE_PITCH_" + s) for s in "LR"]
        self.upper[self.knees] = -0.15
        self.wrists = [names.index("WRIST_YAW_" + s) for s in "LR"]
        self.head = [names.index("HEAD_YAW"), names.index("HEAD_PITCH")]
        self.ankles = [[names.index("ANKLE_PITCH_" + s), names.index("ANKLE_ROLL_" + s)] for s in "LR"]
        self.penalty_ids = self.knees + [i for pair in self.ankles for i in pair]
        self.tables = []
        for side in "LR":
            data = json.loads((ACTUATION_DIR / f"ankle_workspace_{side}.json").read_text(encoding="utf8"))
            self.tables.append(
                (
                    torch.tensor(data["pitch"], device=device, dtype=dtype),
                    torch.tensor(data["roll_half"], device=device, dtype=dtype),
                )
            )

    def project(self, value):
        out = value.clone()
        for (pi, ri), (points, half) in zip(self.ankles, self.tables):
            p = out[..., pi].clamp(-0.945, 0.955)
            k = torch.searchsorted(points, p.contiguous()).clamp(1, len(points) - 1)
            alpha = (p - points[k - 1]) / (points[k] - points[k - 1])
            width = (half[k - 1] + alpha * (half[k] - half[k - 1]) - 0.03).clamp_min(0)
            out[..., pi] = p
            out[..., ri] = torch.maximum(torch.minimum(out[..., ri], width), -width)
        return out

    def admissible(self, raw):
        goal = torch.maximum(torch.minimum(raw, self.walk_upper), self.walk_lower).clone()
        return torch.maximum(torch.minimum(goal, self.upper), self.lower)

    def transition(self, raw, previous):
        goal = self.admissible(raw)
        result = self.project(previous + (goal - previous).clamp(-0.5, 0.5))
        result[..., self.head] = 0.0
        return result

    def overflow(self, raw):
        goal = self.project(self.admissible(raw))
        return (raw[..., self.penalty_ids] - goal[..., self.penalty_ids]).square().mean(-1)
