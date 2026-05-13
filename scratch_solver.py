import sys
import os
sys.path.append(os.path.dirname(__file__))

import sympy as sp
import numpy as np
from app import solve_internal_forces

L = 10.0
supports = [
    {'x': 0.0, 'type': 'Appoggio'},
    {'x': 10.0, 'type': 'Appoggio'}
]
target_type = "Momento Flettente"
target_val = 5.0
target_pos = None

sol, nodes, V_funcs, x, EI = solve_internal_forces(L, supports, target_type, target_val, target_pos)

print("Nodes:", nodes)
print("Solution:", sol)
for i, vf in enumerate(V_funcs):
    print(f"Span {i}: {sp.simplify(vf['v'].subs(sol))}")
