from numpy import*
from mujoco import*
G,K,O,R,U,k,j,y,z=exp(r_[*b'Jeua5(=1D']/7-9)
def f(M,d,v):
 t=d.time;c=d.subtree_com[1]*1;q=d.qvel;n=M.nv;e=q*0;H=eye(n);mj_fullM(M,d,H);m=H[0,0];H/=m;V=H[:3]@q;h=d.qfrc_bias/m;X=r_[v*tanh(t),0,0];Y=Z=[];B=d.xmat.reshape(-1,3,3);A=H[:0];o=d.xpos;D=d.contact
 if t==0:F=M.geom_bodyid[D.geom2];f.s=len({*F}),d.qpos*1,c,[(b,(p-o[b])@B[b],p-c)for b,p in zip(F,D.pos)]
 S,Q,C,P=f.s;mj_differentiatePos(M,e,1,d.qpos,Q);w=(C[2]/13)**.5
 for b,l,r in P:J=eye(3,n);p=o[b]+B[b]@l;mj_jac(M,d,J,J*0,p,b);u=-(t/w+arctan2(r[1],r[0])*S//6)%2;a=u<1<t+.5;J*=a or z*(any(abs(D.pos-p).max(1)<.04)+.3);g=c+r*[1,y*S,1]+w*(V*(u+1.5)-X);g[2]=U*C[2]*u;A=r_[A,J];Z=r_[Z,r_[2,2,1]*(j+99*a)];Y+=*a*(1-u)*O*(g-p)-R*J@q,
 W=k+1-A.any(0);W[:6]=r_[:6]//3;L=r_[H[:3],diag(W),A]
 for _ in X:x=linalg.lstsq(c_[r_[L,9*H[:6],A*0],r_[L@A.T*0,-9*A.T[:6],diag(Z)]],r_[9*(C+X*t-c)+G*(X-V),W*K*(e-.4*q),Y,-9*h[:6],Z*0])[0];Z[repeat(x[n+2::3]<0,3)]=99
 return(H@x[:n]+h-x[n:]@A)*m