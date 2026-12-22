"""Configured ONNX loading. No numeric registry or model-ID environment variable."""
import hashlib
from pathlib import Path
import numpy as np
from .config import HERE, model_files


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load():
    import onnxruntime as ort
    path, metadata = model_files()
    actual = digest(path)
    if actual != metadata['sha256']:
        raise ValueError(f'{path.name}: SHA-256 differs from the model sidecar')
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
    inputs,outputs = session.get_inputs(),session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1 or inputs[0].shape[-1] != 490 or outputs[0].shape[-1] != 28:
        raise ValueError('Expected 490 observations and 28 actions')

    def infer(obs):
        obs = np.asarray(obs,dtype=np.float32)
        if obs.shape != (490,) or not np.isfinite(obs).all():
            raise ValueError('Invalid policy observation')
        result = np.asarray(session.run(None,{inputs[0].name:obs[None]})[0][0])
        if result.shape != (28,) or not np.isfinite(result).all():
            raise ValueError('Invalid policy action')
        return result

    infer(np.zeros(490,np.float32))
    return infer,dict(metadata,path=str(path.relative_to(HERE)),sha256=actual,
                      observation={'size':490,'history':5},action={'size':28,'scale':.5},policy_hz=50)
