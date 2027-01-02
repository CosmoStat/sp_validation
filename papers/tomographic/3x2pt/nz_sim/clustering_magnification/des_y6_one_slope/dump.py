from correlation import *
N=samples(40);m=N.mean(1);np.savez('fig.npz',ZD=ZD,GAL=GAL,Y=Y,E=E,n=np.array([m[b]@A.T for b in range(4)]),r=np.array([m[b]@R.T for b in range(4)]),T=T,lo=tracer_alpha(elg=-.3),hi=tracer_alpha(elg=.6))
