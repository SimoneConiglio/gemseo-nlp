"""Probe: can unopy solve HS071 with gradients only (no Hessian, L-BFGS)?"""
import sys, numpy as np, unopy
f=lambda x: x[0]*x[3]*(x[0]+x[1]+x[2])+x[2]
def g(x,out): out[:]=[x[0]*x[3]+x[3]*(x[0]+x[1]+x[2]), x[0]*x[3], x[0]*x[3]+1, x[0]*(x[0]+x[1]+x[2])]
def c(x,out): out[:]=[np.prod(x), x@x]
rows=np.array([0,0,0,0,1,1,1,1]); cols=np.array([0,1,2,3,0,1,2,3])
def jac(x,out):
    out[:4]=[np.prod(x)/xi for xi in x]; out[4:]=2*x
for preset in sys.argv[1:]:
    m=unopy.Model(unopy.PROBLEM_NONLINEAR,4,[1]*4,[5]*4,unopy.ZERO_BASED_INDEXING)
    m.set_objective(unopy.MINIMIZE,f,g)
    m.set_constraints(2,c,[25,40],[1e20,40],8,rows,cols,jac)
    m.set_initial_primal_iterate([1,5,5,1])
    s=unopy.UnoSolver(); s.set_preset(preset); s.set_option("hessian_model","LBFGS"); s.set_option("print_solution",False) if False else None
    s.set_option("logger","SILENT")
    r=s.optimize(m)
    print(preset, r.optimization_status, r.solution_status, r.primal_solution, r.solution_objective, "evals", r.number_objective_evaluations if hasattr(r,'number_objective_evaluations') else [a for a in dir(r) if not a.startswith('_')])
