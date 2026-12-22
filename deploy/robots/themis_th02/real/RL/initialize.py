"""Run the fingerprinted vendor body initialization with its finger-only moves removed.

This program commands real body actuators and must only be run by the reviewed launcher.
It never starts hand drivers. It does not modify the vendor file on disk.
"""
import ast
import hashlib
from pathlib import Path

VENDOR = Path(__file__).resolve().parent.parent / 'Play/Others/initialize_from_chair.py'
EXPECTED = '39abd13ae4a4e2b8d0c8adf63af4f6ebdf000edd8c02bcd35f84024ca2d374eb'

def body_only_tree(source):
    tree=ast.parse(source,filename=str(VENDOR))
    guards=[n for n in tree.body if isinstance(n,ast.If) and isinstance(n.test,ast.Compare)
            and isinstance(n.test.left,ast.Name) and n.test.left.id=='__name__']
    if len(guards)!=1: raise ValueError('vendor main guard changed')
    guard=guards[0]
    markers=[i for i,n in enumerate(guard.body) if isinstance(n,ast.Assign)
             and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)
             and n.targets[0].id=='steps' and isinstance(n.value,ast.Constant) and n.value.value==4]
    if len(markers)!=1 or markers[0]<2: raise ValueError('vendor keyframe marker changed')
    start=markers[0]
    first=guard.body[0]
    if not (isinstance(first,ast.Assign) and len(first.targets)==1 and isinstance(first.targets[0],ast.Name)
            and first.targets[0].id=='Themis'):
        raise ValueError('vendor robot initialization changed')
    finger_moves=[]
    for node in guard.body[1:start]:
        if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=='move_to_goal_joint_positions':
            names={kw.arg for kw in node.value.keywords}
            if not names or any('hand_' not in x for x in names): raise ValueError('unexpected body command before keyframes')
            finger_moves.append(node)
    if len(finger_moves)!=2: raise ValueError('expected two vendor finger-only moves')
    # Preserve the nominal 2 x 100 x 0.01 s finger-phase delay without writing hand commands.
    wait=ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Name(id='time',ctx=ast.Load()),attr='sleep',ctx=ast.Load()),args=[ast.Constant(value=2.0)],keywords=[]))
    guard.body=[first,wait]+guard.body[start:]
    return ast.fix_missing_locations(tree)

def main():
    source=VENDOR.read_bytes()
    if hashlib.sha256(source).hexdigest()!=EXPECTED: raise RuntimeError('vendor initialization fingerprint changed; refusing')
    print('NO FINGERS: skipping two finger-only moves; vendor body keyframes still move the robot.',flush=True)
    tree=body_only_tree(source.decode('utf8'))
    exec(compile(tree,str(VENDOR),'exec'),{'__name__':'__main__','__file__':str(VENDOR)})

if __name__=='__main__': main()
