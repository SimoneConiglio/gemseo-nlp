"""Probe: do exceptions raised inside solver callbacks propagate (cyipopt, unopy)?"""
import numpy as np, cyipopt, unopy
class Stop(Exception): pass
n=[0]
def f(x):
    n[0]+=1
    if n[0]>3: raise Stop("stop")
    return float(x@x)
class P:
    def objective(self,x): return f(x)
    def gradient(self,x): return 2*x
    def constraints(self,x): return np.array([x.sum()])
    def jacobian(self,x): return np.ones(2)
nlp=cyipopt.Problem(n=2,m=1,problem_obj=P(),lb=[-5]*2,ub=[5]*2,cl=[1],cu=[1e19])
nlp.add_option("hessian_approximation","limited-memory"); nlp.add_option("print_level",0)
try: print("ipopt", nlp.solve(np.array([3.,2.]))[1]["status"])
except Stop as e: print("cyipopt propagated:", e)
n[0]=0
m=unopy.Model(unopy.PROBLEM_NONLINEAR,2,[-5]*2,[5]*2,unopy.ZERO_BASED_INDEXING)
def g(x,out): out[:]=2*x
m.set_objective(unopy.MINIMIZE,f,g)
def c(x,out): out[:]=[x.sum()]
def j(x,out): out[:]=[1,1]
m.set_constraints(1,c,[1],[1e20],2,np.array([0,0]),np.array([0,1]),j)
m.set_initial_primal_iterate([3.,2.])
s=unopy.UnoSolver(); s.set_preset("filtersqp"); s.set_option("hessian_model","LBFGS"); s.set_option("logger","SILENT")
try: r=s.optimize(m); print("uno returned", r.optimization_status, r.primal_solution)
except Stop as e: print("unopy propagated:", e)
except Exception as e: print("unopy other", type(e), e)
