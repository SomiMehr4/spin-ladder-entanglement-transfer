import numpy as np, time
from ladder import Ladder
from ladder_fast import FastLadder
for N,kw in [(3,dict(h=20)),(4,dict(h=10,field_rungs=[2,3])),(4,dict(h=10,g=0.6,d=0.4,Jl=0.8))]:
    ts=np.array([0.,37.3,500.,1069.])
    a=Ladder(N,**kw).reference_test(ts); b=FastLadder(N,**kw).reference_test(ts)
    print(N,kw,np.abs(a[0]-b[0]).max(),np.abs(a[1]-b[1]).max(), np.round(b[0],4))
t=time.time(); L=FastLadder(6,h=10,field_rungs=[2,5]); print("N6 build",time.time()-t)
t=time.time(); print(L.reference_test(np.array([1751.]))); print("eval",time.time()-t)
