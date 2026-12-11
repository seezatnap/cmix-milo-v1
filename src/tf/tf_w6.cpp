// tf_w6.cpp -- weight container "RFTFWV6A" (w242): the NP2 container recompressed by a learned
// model, decoded at load time.
//
// ADOPTED SOURCE. The model, the coder and the code below are the owner's own side project
// compression-test (a sibling checkout, ../compression-test) at commit 7e52cbe ("v6"), file work/w021/v6c.cpp
// (its v6 decoder/encoder; payload submission/p, side info work/w021/w_n3_8.bin, model weights
// work/w021/q.bin).  Taken over as is, except: wrapped in a namespace, the TUNE/DBG hooks
// removed, the bg() tables moved to the heap (freed after the load), main() replaced by the entry
// points at the end, np2_enc() removed (w310, below), and smaller code where marked
// "(reforge: ...)" (schema from canonical_inventory, table-driven groups, one merge sort, name
// lookups without std::map; same results, checked by tests/tf_w6_test.cpp).  Do not reformat: the decoder
// must reproduce the encoder's float arithmetic bit for bit (only + - * / and sqrt, fixed order;
// build with -ffp-contract=off and without fast-math, which src/tf already requires).
//
// Format: "RFTFWV6A", u64 FNV-1a of the decoded tensors' data (file order), u16 free (the converter
// sets it so that the 8-bit weights check of the file, integ::WeightsCheck, equals the NP2 file's:
// the archives do not change), u32 length of the side info w, w (52 bfloat16 model scales, then the stage-1 side info), then the payload p (u32 length
// of stream S_A, S_A, the tail of stream S_R; S_R's first 20,349 bytes ride on the order of the
// hidden units of set A, bits-back).  See work/w242/SPEC-ADDENDUM.md.
//
// The tensors go straight into the Container, in w6's stored order of the hidden units of the 92
// bits-back groups (the order that carries S_R's first 20,349 bytes); the program needs no NP2 reader.
// (w310: until then the decoder re-ran NP2's encoder (np2_enc) to recover NP2's stored unit order,
// so that the tensors equalled the NP2 file's bit for bit; ~11 KB of x86 code.  The model is the same
// up to those unit orders: tests/tf_w6_test.cpp re-packs the decoded tensors with NP2's recipe to the
// NP2 file byte for byte.  The stored hash is of the tensors in this order.)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <type_traits>
#include <vector>

#include "tf.h"
#include "tf_internal.h"

#ifdef W6_ENC
#define ENC_MODE
#endif
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

namespace tf {
namespace {
using namespace std;
using u8=uint8_t;using u16=uint16_t;using u32=uint32_t;using u64=uint64_t;
using i8=int8_t;using i32=int32_t;using i64=int64_t;
using F=float;using D=double;using S=string;
#ifdef ENC_MODE
template<class T>using V=vector<T>;
#else
// (reforge w322: in the decoder, vectors of trivial element types are PV: one non-template buffer (PB, two
// out-of-line helpers) under a thin typed wrapper instead of a full std::vector instantiation per element
// type.  Same element values (new elements zero, as value-initialised std::vector ones), so the same decode.)
struct PB{char*p=0;size_t n=0,c=0;};
__attribute__((noinline))void pbr(PB&b,size_t n,size_t es){
 if(n>b.c){size_t c=max(n,b.c*2);char*q=(char*)realloc(b.p,c*es);if(!q)abort();b.p=q;b.c=c;}
 if(n>b.n)memset(b.p+b.n*es,0,(n-b.n)*es);b.n=n;
}
__attribute__((noinline))void pbc(PB&b,const void*s,size_t n,size_t es){b.n=0;pbr(b,n,es);if(n)memcpy(b.p,s,n*es);}
template<class T>struct PV{
 PB b;
 PV(){}
 explicit PV(size_t n){pbr(b,n,sizeof(T));}
 PV(size_t n,T v){assign(n,v);}
 template<class I,class=enable_if_t<is_pointer<I>::value>>PV(I f,I l){assign(f,l);}
 PV(const PV&o){pbc(b,o.b.p,o.b.n,sizeof(T));}
 PV(PV&&o){b=o.b;o.b=PB();}
 PV&operator=(const PV&o){if(this!=&o)pbc(b,o.b.p,o.b.n,sizeof(T));return*this;}
 PV&operator=(PV&&o){swap(o);return*this;}
 ~PV(){free(b.p);}
 T*data()const{return(T*)b.p;}
 size_t size()const{return b.n;}
 bool empty()const{return!b.n;}
 T&operator[](size_t i)const{return data()[i];}
 T*begin()const{return data();}
 T*end()const{return data()+b.n;}
 T&back()const{return data()[b.n-1];}
 void resize(size_t n){pbr(b,n,sizeof(T));}
 void clear(){b.n=0;}
 void assign(size_t n,T v){b.n=0;pbr(b,n,sizeof(T));T*d=data();for(size_t i=0;i<n;i++)d[i]=v;}
 template<class I,class=enable_if_t<is_pointer<I>::value>>void assign(I f,I l){size_t n=size_t(l-f);b.n=0;pbr(b,n,sizeof(T));T*d=data();for(size_t i=0;i<n;i++)d[i]=T(f[i]);}
 void push_back(T v){pbr(b,b.n+1,sizeof(T));back()=v;}
 void erase(T*q){memmove(q,q+1,size_t(end()-q-1)*sizeof(T));b.n--;}
 void swap(PV&o){PB t=b;b=o.b;o.b=t;}
};
template<class T>using V=conditional_t<is_trivial<T>::value,PV<T>,vector<T>>;
#endif
#define R(i,n) for(int i=0;i<(n);i++)
#define pb push_back
#define mc memcpy
#define mz(p,n) memset(p,0,n)
#define cl clamp
#define B(v) (v).begin(),(v).end()
#define P(v) (v).data()
#define N(v) int((v).size())

int KC=20349,KM[16]={1,1,1,0,1,1,1,0,1,1,1,0,1,1,1,0},ML[4]={3,7,11,15},KL[12]={0,1,2,4,5,6,8,9,10,12,13,14},LG[5]={32,4,3,2,1};
// (reforge w310: tensor names are written into char buffers and compared with strcmp/strstr: no std::string
// temporaries; the same names, so the same lookups)
char nb_[96],nc_[96];
const char*B_(int l,const char*s,const char*m=""){snprintf(nb_,96,"blocks.%d.%s%s",l,m,s);return nb_;}
const char*A_(int l,const char*s){return B_(l,s,"attention.");}
const char*cat(const char*a,const char*b){snprintf(nc_,96,"%s%s",a,b);return nc_;}
bool isc(const S&n){return N(n)>13&&!n.compare(N(n)-13,13,".weight.scale");}

D b2(u16 u){u32 x=u32(u)<<16;F f;mc(&f,&x,4);return f;}
#ifdef ENC_MODE
u16 f2u(F f){u32 x;mc(&x,&f,4);return u16(x>>16);}
#endif
// Own math: only + - * / and sqrt on IEEE doubles, fixed evaluation order, no libm calls.
D Ex(D x){
 if(!(x>-700))return 0;
 if(x>700)x=700;
 D t=x*1.4426950408889634;int k=int(t<0?t-.5:t+.5);
 D r=(x-k*.693147180369123816-k*1.90821492927058770e-10)*.125,s=1+r*(1+r*(.5+r*(1./6+r*(1./24+r*(1./120+r*(1./720+r*(1./5040)))))));
 s*=s;s*=s;s*=s;
 u64 b=u64(k+1023)<<52;D p;mc(&p,&b,8);return s*p;
}
D Lg(D x){
 if(!(x>1e-300))return -690.77;
 u64 b;mc(&b,&x,8);int k=int(b>>52)-1023;b=(b&0xFFFFFFFFFFFFFull)|(u64(1023)<<52);D m;mc(&m,&b,8);
 if(m>1.4142135623730951){m*=.5;k++;}
 D c[12]={1,1./3,1./5,1./7,1./9,1./11,1./13,1./15,1./17,1./19,1./21,1./23};
 D z=(m-1)/(m+1),q=z*z,s=0;
 for(int n=12;n--;)s=s*q+c[n];
 return k*.693147180369123816+(2*z*s+k*1.90821492927058770e-10);
}
D Pw(D a,D b){return Ex(b*Lg(a));}
D Ec(D x){bool n=x<0;if(n)x=-x;D t=1/(1+.3275911*x),y=t*(.254829592+t*(-.284496736+t*(1.421413741+t*(-1.453152027+t*1.061405429))))*Ex(-x*x);return n?2-y:y;}
F Exf(F x){return F(Ex(x));}
F Lgf(F x){return F(Lg(x));}
F Pwf(F a,F b){return F(Pw(a,b));}
F Erf(F x){return F(1-Ec(x));}
template<class T>T Fa(T x){return x<0?-x:x;}
// explicit clamped float->int for every probability handed to the range coder: result in [1,65535], NaN -> 1
u32 pq(D v){return v>=1?(v<65535?u32(v+.5):65535u):1u;}
D sg_(int i,int g){return(g?.005:1.5)*Pw(g?1e3:300.,i/255.);}
void smw(D*a,int K,D*w){D m=a[0],s=0;R(i,K)m=max(m,a[i]);R(i,K)s+=w[i]=Ex(a[i]-m);D iv=1/s;R(i,K)w[i]*=iv;}
void s5(F*l,D*p){D t[15];R(k,15)t[k]=l[k];smw(t,15,p);}
F Rf(u64 x,D p,D d,D b,D s){return F(((x+24*p)/(d+24)-b)*s);}
void msd(V<F>v,F&md,F&mu,F&sd){
 int m=N(v);if(!m){md=mu=0;sd=1;return;}
 qsort(P(v),m,4,[](const void*a,const void*b){F x=*(const F*)a,y=*(const F*)b;return int(x>y)-int(x<y);});md=(m&1)?v[m/2]:.5f*(v[m/2-1]+v[m/2]);
 D a=0,b=0;for(F x:v)a+=x;a/=m;mu=F(a);for(F x:v){D t=x-a;b+=t*t;}sd=F(sqrt(b/m));
}
V<F>zn(F*x,int n){F md,mu,sd;msd(V<F>(x,x+n),md,mu,sd);V<F>o(n);R(i,n)o[i]=(x[i]-mu)/(sd+1e-6f);return o;}
void am2(i8*w,int R_,int C_,V<F>&r1,V<F>&c1,F s=1){
 r1.assign(R_,0);c1.assign(C_,0);R(r,R_)R(c,C_){F v=abs(w[r*C_+c]);r1[r]+=v;c1[c]+=v;}
 R(r,R_)r1[r]=r1[r]/C_*s;R(c,C_)c1[c]=c1[c]/R_*s;
}
void scf(u16*u,int n,V<u8>&nz,V<F>&ng,V<F>&zl,V<F>*ir=0,V<F>*lr=0){
 nz.resize(n);ng.resize(n);zl.assign(n,0);if(ir){ir->assign(n,0);lr->assign(n,0);}
 V<F>a(n,0),v,vl;
 R(i,n){nz[i]=u[i]!=0;ng[i]=u[i]&32768?1:0;a[i]=ir?Fa(F(b2(u[i]))):F(u[i]&32767)/128;if(nz[i]){v.pb(a[i]);if(ir)vl.pb(Lgf(max(a[i],1e-12f)));}}
 F md,mu,sd,t1;msd(v,md,mu,sd);if(ir){msd(vl,t1,mu,sd);sd=max(.05f,sd);}else sd=max(.1f,sd);
 R(i,n)if(nz[i]){if(ir){F ls=Lgf(max(a[i],1e-12f));zl[i]=cl((ls-mu)/sd,-4.f,4.f);(*ir)[i]=cl(md/max(a[i],1e-12f)-1.f,-.9f,5.f);(*lr)[i]=(ls+4.5f)/1.5f;}else zl[i]=cl((a[i]-md)/sd,-4.f,4.f);}
}

// Strict-IEEE-754 NN & Cholesky
void tr(F*W,int O,int K,F*Wt){R(o,O)R(k,K)Wt[k*O+o]=W[o*K+k];}
void mm(int M,int O,int K,F*X,F*Wt,F*b,F*Y){
 R(m,M){F*y=Y+m*O;if(b)mc(y,b,O*4);else mz(y,O*4);F*x=X+m*K;R(k,K){F v=x[k];F*w=Wt+k*O;R(o,O)y[o]+=v*w[o];}}
}
void lnf(int M,int D_,F*X,F*g,F*b,F*Xh,F*Y,F*iv){
 R(m,M){F*x=X+m*D_;F*xh=Xh+m*D_,*y=Y+m*D_,mu=0,va=0;R(i,D_)mu+=x[i];mu/=D_;R(i,D_){F t=x[i]-mu;va+=t*t;}
  F v=1/sqrtf(va/D_+1e-5f);iv[m]=v;R(i,D_){F h=(x[i]-mu)*v;xh[i]=h;y[i]=h*g[i]+b[i];}}
}
void chol(int n,D*A,D*L){
 mz(L,size_t(n)*n*8);
 R(i,n)R(j,i+1){D s=A[i*n+j];R(k,j)s-=L[i*n+k]*L[j*n+k];L[i*n+j]=(i==j)?sqrt(max(s,1e-12)):s/L[j*n+j];}
}
void csol(int n,D*L,D*b,D*x){
 V<D>y(n);R(i,n){D s=b[i];R(k,i)s-=L[i*n+k]*y[k];y[i]=s/L[i*n+i];}
 for(int i=n;i--;){D s=y[i];for(int k=i+1;k<n;k++)s-=L[k*n+i]*x[k];x[i]=s/L[i*n+i];}
}

// 16-bit Range Coder + Adaptive O0 Weight Coder
struct RC{
#ifdef ENC_MODE
 u64 lo=0,cs=1;u8 ca=0;V<u8>out;
 void sl(){if(lo<0xFF000000ull||lo>~0u){u8 c=lo>>32;out.pb(ca+c);for(;cs>1;cs--)out.pb(255+c);ca=(lo>>24)&255;cs=0;}cs++;lo=(lo<<8)&~0u;}
 void put(u32 a,u32 b){u32 r=rg>>16;lo+=u64(r)*a;rg=b==65536?rg-r*a:r*(b-a);while(rg<1u<<24){rg<<=8;sl();}}
 void pbt(int b,u32 p0){b?put(p0,65536):put(0,p0);}
 void fin(){R(i,5)sl();}
#endif
 u8*p=0,*e=0;u32 rg=~0u,cd=0;
 void id(u8*d,int l){p=d;e=d+l;rg=~0u;cd=0;if(p<e)p++;R(i,4)cd=(cd<<8)|(p<e?*p++:0);}
 u32 get(u32*c,u32 n){
  u32 r=rg>>16,t=min(65535u,cd/r),a=0,b=n;while(a+1<b){u32 m=(a+b)>>1;(c[m]<=t?a:b)=m;}
  u32 c0=c[a],c1=c[a+1];cd-=r*c0;rg=c1==65536?rg-r*c0:r*(c1-c0);
  while(rg<1u<<24){cd=(cd<<8)|(p<e?*p++:0);rg<<=8;}return a;
 }
 int gb(u32 p0){u32 r=rg>>16,bd=r*p0;int b=cd>=bd;if(!b)rg=bd;else{cd-=bd;rg-=bd;}while(rg<1u<<24){cd=(cd<<8)|(p<e?*p++:0);rg<<=8;}return b;}
}rc;
#ifdef ENC_MODE
void mk(const char*s){static size_t l=0;static clock_t t0=clock();size_t c=rc.out.size()+rc.cs;if(c<l)l=0;clock_t t=clock();fprintf(stderr,"MK %s %zu %.2f\n",s,c-l,D(t-t0)/CLOCKS_PER_SEC);l=c;t0=t;}
#define MK(s) mk(s);
int cb(int b,u32 p0){rc.pbt(b,p0);return b;}
u32 cs_(u32 s,u32*c,u32){rc.put(c[s],c[s+1]);return s;}
#else
int cb(int,u32 p0){return rc.gb(p0);}
u32 cs_(u32,u32*c,u32 K){return rc.get(c,K);}
#ifdef DBG
#define MK(s) fprintf(stderr,"MK %s %u %u %ld\n",s,rc.cd,rc.rg,long(rc.e-rc.p));
#else
#define MK(s)
#endif
#endif
void pc(D*p,int K,u32*c){
 u32 q[64],sm=0;int im=0;D pm=-1;
 R(i,K){if(p[i]>pm){pm=p[i];im=i;}sm+=q[i]=pq(p[i]*(65536-K)-.5);}
 if(sm<65536)q[im]+=65536-sm;else if(sm>65536){u32 ex=sm-65536;if(q[im]>ex+1)q[im]-=ex;else for(int i=0;i<K&&ex;i++){u32 t=min(ex,q[i]-1);q[i]-=t;ex-=t;}}
 c[0]=0;R(i,K)c[i+1]=c[i]+q[i];
}
void aw(i8*q,int n,int qm){
 int K=2*qm+1;u32 ct[64],cd[65],t=K;R(k,K)ct[k]=1;
 R(i,n){D p[64];R(k,K)p[k]=D(ct[k])/t;pc(p,K,cd);u32 s=cs_(q[i]+qm,cd,K);q[i]=i8(int(s)-qm);
  ct[s]+=2;t+=2;if(t>32768){t=0;R(k,K)t+=ct[k]=max(1u,(ct[k]+1)>>1);}}
}
D ec(D t,int dm){
 if(dm==1)return .5*Ec(-t*.7071067811865475244);if(dm==2)return .5+.5*t/sqrt(t*t+2);
 D u=t/sqrt(t*t+4);return .5+.75*u-.25*u*u*u;
}
template<class Fn>u32 bs_(u32 sy,u32 M,Fn&&f){
 u32 a=0,b=M;D fa=f(a),fb=f(b);
 while(b-a>1){u32 m=(a+b)>>1;D fm=f(m),fr=fb>fa?(fm-fa)/(fb-fa):.5;if(!cb(sy>=m,pq(fr*65536))){b=m;fb=fm;}else{a=m;fa=fm;}}return a;
}
u32 cu(u32 s,u32 M){return M<=1?0:bs_(s,M,[&](u32 i){return D(i)/M;});}
void cf(u8*fl,int n,u32 c0,u32 c1){
 R(i,n){int b=cb(fl[i],cl(u32(u64(c0)*65536/(c0+c1)),1u,65535u));fl[i]=u8(b);(b?c1:c0)++;if(c0+c1>4096){c0=(c0+1)>>1;c1=(c1+1)>>1;}}
}
void bu(u16*u,int n,D mu,D s,int dm){auto f=[&](u32 i)->D{return !i?0:i>=32640?1:(1-1e-6)*ec((D(i)-.5-mu)/s,dm)+1e-6*i/32640;};R(i,n)u[i]=u16(bs_(u[i],32640,f));}
// (reforge: the tables live on the heap and are freed after the decode)
// (reforge w309: the grid of mode byte dm = mode | sh << 4 is the bf16 values with sh low mantissa bits 0, in
// value order: point k < h = M/2 is -((h-1-k) << sh), k >= h is +((k-h) << sh) (bit patterns); sh = 0 is the
// original's grid of all 65,280 finite bf16 values, the same points, boundaries and CDF)
V<u16>gU;V<D>gM;int gS=-1;
void bg(u16*ua,D*mu,int n,D s,int dm){
 int sh=dm>>4,M=65280>>sh,h=M/2;dm&=15;
 if(gS!=sh){gS=sh;gU.resize(M);gM.resize(M+1);R(k,M)gU[k]=u16(k<h?0x8000|(h-1-k)<<sh:(k-h)<<sh);
  gM[0]=-1e300;gM[M]=1e300;for(int i=1;i<M;i++)gM[i]=.5*(b2(gU[i-1])+b2(gU[i]));}
 R(i,n){D m=mu[i];auto f=[&](u32 k)->D{return !k?0:k>=u32(M)?1:(1-1e-6)*ec((gM[k]-m)/s,dm)+1e-6*k/M;};
#ifdef ENC_MODE
  u32 u=ua[i],g=u&32767;if(g&((1<<sh)-1)||g>=0x7F80)exit(9);g>>=sh;bs_(u>>15?h-1-g:h+g,M,f);
#else
  ua[i]=gU[bs_(0,M,f)];
#endif
 }
}

// Specialized nl=1 Tiny Transformer
struct TF{
 int d,nh,hd,ff,nf,np,cs,P_,o[16],szs[18];V<F>W,Tw;
 TF(int d_,int nh_,int ff_,int nf_,int np_,int cs_):d(d_),nh(nh_),hd(d_/nh_),ff(ff_),nf(nf_),np(np_),cs(cs_){
  int t[18]={16*d,np*d,d*nf,d,d,d,3*d*d,d*d,d,d,ff*d,ff,d*ff,d,d,d,15*d,15},p=0;
  mc(szs,t,72);R(i,16){p+=t[i];o[i]=p;}P_=p+15*d+15;W.assign(P_,0);Tw=W;
 }
 void stw(){
  int idx[6]={1,5,6,9,11,15},nr[6]={d,3*d,d,ff,d,15},nc[6]={nf,d,d,d,ff,d};
  R(i,6)tr(&W[o[idx[i]]],nr[i],nc[i],&Tw[o[idx[i]]]);
 }
 void run(int Bn,int Li,i32*tk,F*ft,int off,F*lo){
  int L=cs?Li:6,D_=d,FF=ff,CB=128,hb=o[15]+15*D_;F sc=1/sqrtf(hd);F*p=P(W),*tw=P(Tw);
  V<F>x(CB*L*D_),x1(CB*L*D_),v1(CB*L),h1(CB*L*D_),qkv(CB*L*3*D_),at(CB*nh*L),ct(CB*D_),xm(CB*D_),
   x2(CB*D_),v2(CB),h2(CB*D_),fp(CB*FF),fa(CB*FF),xl(CB*D_),xf(CB*D_),yf(CB*D_),vf(CB);
  for(int s0=0;s0<Bn;s0+=CB){
   int nb=min(CB,Bn-s0),ls=nb*L;
   if(cs){mm(ls,D_,nf,ft+s0*L*nf,tw+o[1],p+o[2],P(x));R(b,nb)R(t,L)R(k,D_)x[(b*L+t)*D_+k]+=p[tk[(s0+b)*L+t]*D_+k]+p[o[0]+(t+off)*D_+k];}
   else{mm(nb,D_,nf,ft+s0*nf,tw+o[1],p+o[2],P(xl));R(b,nb){R(t,5)R(k,D_)x[(b*6+t)*D_+k]=p[tk[(s0+b)*5+t]*D_+k]+p[o[0]+t*D_+k];R(k,D_)x[(b*6+5)*D_+k]=xl[b*D_+k]+p[o[0]+5*D_+k];}}
   lnf(ls,D_,P(x),p+o[3],p+o[4],P(x1),P(h1),P(v1));
   mm(ls,3*D_,D_,P(h1),tw+o[5],0,P(qkv));fill(B(ct),0.f);
   R(b,nb)R(h,nh){int ho=h*hd;F*ah=&at[(b*nh+h)*L],mx=-1e30f,es_=0;F*qi=&qkv[(b*L+L-1)*3*D_+ho];
    R(j,L){F*kj=&qkv[(b*L+j)*3*D_+D_+ho];F s=0;R(k,hd)s+=qi[k]*kj[k];mx=max(mx,ah[j]=s*sc);}
    R(j,L)es_+=ah[j]=Exf(ah[j]-mx);F*ci=&ct[b*D_+ho];
    R(j,L){F a=ah[j]/=es_;F*vj=&qkv[(b*L+j)*3*D_+2*D_+ho];R(k,hd)ci[k]+=a*vj[k];}}
   mm(nb,D_,D_,P(ct),tw+o[6],0,P(xm));R(b,nb)R(k,D_)xm[b*D_+k]+=x[(b*L+L-1)*D_+k];
   lnf(nb,D_,P(xm),p+o[7],p+o[8],P(x2),P(h2),P(v2));
   mm(nb,FF,D_,P(h2),tw+o[9],p+o[10],P(fp));R(i,nb*FF)fa[i]=.5f*fp[i]*(1+Erf(fp[i]*.7071067811865475f));
   mm(nb,D_,FF,P(fa),tw+o[11],p+o[12],P(xl));R(i,nb*D_)xl[i]+=xm[i];
   lnf(nb,D_,P(xl),p+o[13],p+o[14],P(xf),P(yf),P(vf));
   mm(nb,15,D_,P(yf),tw+o[15],p+hb,lo+s0*15);
  }
 }
};

// Bulk ResMLP (H=40, B1, SiLU, BC=4)
struct BMLP{
 V<F>W;F*ds,*ef,*et,*ec_,*w0,*b0,*bw,*gf,*bf,*wh,*bh;
 BMLP():W(7632,0){}
 void iw(){F*p=P(W);ds=p;p+=11;ef=p;p+=66;et=p;p+=528;ec_=p;p+=772;w0=p;p+=2160;b0=p;p+=40;bw=p;p+=3360;gf=p;p+=40;bf=p;p+=40;wh=p;p+=600;bh=p;}
 void fwd(F*xt,F*dl)const{
  auto lin=[](F*x,F*w,F*b,F*o,int I_,int O_){R(j,O_){F*oj=o+j*4;R(i,4)oj[i]=b[j];F*wj=w+j*I_;R(k,I_){F v=wj[k];R(i,4)oj[i]+=v*x[k*4+i];}}};
  auto ln=[](F*x,F*g,F*b,F*o){F mn[4]={},va[4]={};R(h,40)R(i,4)mn[i]+=x[h*4+i];R(i,4)mn[i]/=40;R(h,40)R(i,4){F d=x[h*4+i]-mn[i];va[i]+=d*d;}R(i,4)va[i]=1/sqrtf(va[i]/40+1e-5f);R(h,40)R(i,4)o[h*4+i]=(x[h*4+i]-mn[i])*va[i]*g[h]+b[h];};
  auto sl=[](F*x){R(i,160)x[i]/=1+Exf(-x[i]);};
  F h[160],u[160],v[160];lin(xt,w0,b0,h,54,40);sl(h);
  F*p=bw;ln(h,p,p+40,u);p+=80;lin(u,p,p+1600,v,40,40);p+=1640;sl(v);lin(v,p,p+1600,u,40,40);R(i,160)h[i]+=u[i];
  ln(h,gf,bf,u);lin(u,wh,bh,dl,40,15);
 }
};

// Schema, Groups, Bits-Back (perm_enc/ap: encoder only)
int dsz(u8 dt){return !dt?1:dt==1?2:4;}
struct E{
 S nm;u8 dt=0;vector<u32>sh;vector<u8>da;  // (std::vector: handed to the Container as they are)
 int num()const{int n=1;for(auto s:sh)n*=s;return n;}
 int R_()const{return N(sh)>1?int(sh[0]):1;}
 int C_()const{return R_()?num()/R_():0;}
 i8*i8p(){return(i8*)P(da);}u16*u16p(){return(u16*)P(da);}F*f32p(){return(F*)P(da);}
 void al(){if(nm=="rope.sin"||nm=="rope.cos")da.clear();else da.assign(num()*dsz(dt),0);}
};
V<E>es;
// (reforge: names are looked up by a linear search instead of a map)
int I_(const char*k){int i=0;while(strcmp(es[i].nm.c_str(),k))i++;return i;}
E&T(const char*k){return es[I_(k)];}
E&TA(int l,const char*s){return T(A_(l,s));}
E&TB(int l,const char*s){return T(B_(l,s));}
struct Gr{int ky,r0,n;u8 fl;V<pair<int,int>>ra,ea,ca;};
struct Bi{
 V<u32>l;
 void ma(u32 m,u32 a){u64 c=a;for(auto&x:l){u64 t=u64(x)*m+c;x=u32(t);c=t>>32;}if(c)l.pb(u32(c));}
#ifdef ENC_MODE
 u32 dm(u32 d){u64 r=0;for(int i=N(l);i--;){u64 t=(r<<32)|l[i];l[i]=u32(t/d);r=t%d;}while(!l.empty()&&!l.back())l.pop_back();return u32(r);}
#endif
};
#ifdef ENC_MODE
void ap(Gr&g,V<int>&pm){
 auto mv=[&](V<pair<int,int>>&v,bool rw){for(auto[i,o0]:v){E&e=es[i];int s=(rw?e.C_():1)*dsz(e.dt);V<u8>o(e.da.begin()+o0*s,e.da.begin()+(o0+g.n)*s);R(k,g.n)mc(&e.da[(o0+k)*s],&o[pm[k]*s],s);}};
 mv(g.ra,1);mv(g.ea,0);
 for(auto[i,o0]:g.ca){E&e=es[i];int R_=e.R_(),C_=e.C_(),s=dsz(e.dt);V<u8>o(g.n*s);R(r,R_){u8*w=&e.da[r*C_*s];mc(P(o),w+o0*s,g.n*s);R(k,g.n)mc(w+(o0+k)*s,&o[pm[k]*s],s);}}
}
#endif
// (reforge: one stable merge sort of the row indices by row bytes for perm_enc and perm_dec instead of two
// std::stable_sort instances; a stable sort's result is unique, so the order is the same)
void ss(V<int>&ix,const u8*d,int kb){
 int n=N(ix);V<int>t(n);
 for(int w=1;w<n;w*=2){for(int lo=0;lo<n;lo+=2*w){int m=min(lo+w,n),hi=min(lo+2*w,n),a=lo,c=m,o=lo;
  while(a<m||c<hi)t[o++]=c>=hi||(a<m&&memcmp(d+ix[c]*kb,d+ix[a]*kb,kb)>=0)?ix[a++]:ix[c++];}ix.swap(t);}
}
#ifdef ENC_MODE
void perm_enc(V<Gr>&gs,u8*xb){
 Bi X;for(int j=KC;j--;)X.ma(256,xb[j]);V<V<u32>>dg(N(gs));
 for(int g=N(gs);g--;){dg[g].resize(gs[g].n);for(int j=gs[g].n;j--;)dg[g][j]=X.dm(gs[g].n-j);}
 R(gi,N(gs)){auto&g=gs[gi];auto&ke=es[g.ky];int kb=ke.C_()*dsz(ke.dt);V<int>ix(g.n),pm(g.n);R(j,g.n)ix[j]=j;
  ss(ix,&ke.da[g.r0*kb],kb);
  R(j,g.n){int d=dg[gi][j];pm[j]=ix[d];ix.erase(ix.begin()+d);}ap(g,pm);}
}
#endif
V<u8>perm_dec(V<Gr>&gs){
 Bi X;for(auto&g:gs){E&ke=es[g.ky];int kb=ke.C_()*dsz(ke.dt);V<int>ix(g.n);R(j,g.n)ix[j]=j;
  ss(ix,&ke.da[g.r0*kb],kb);
  R(j,g.n){int d=0;while(memcmp(&ke.da[(g.r0+ix[d])*kb],&ke.da[(g.r0+j)*kb],kb))d++;ix.erase(ix.begin()+d);X.ma(g.n-j,d);}}
 V<u8>o(KC,0);R(i,N(X.l))R(k,4)if(i*4+k<KC)o[i*4+k]=u8(X.l[i]>>(8*k));return o;
}
// (reforge: a group from a spec "ra|ea|ca", names comma separated, relative to block l's attention (mlp: to the
// block); "*name": the three heads, offsets 0, 64, 128, else offset r0; the key is the first ra entry.  Entry
// order inside a list does not matter: each entry is one tensor permuted on its own)
void gq(V<Gr>&gs,int l,int r0,int n,u8 fl,const char*sp,bool mlp=0){
 Gr g{0,r0,n,fl,{},{},{}};V<pair<int,int>>*L[3]={&g.ra,&g.ea,&g.ca};int li=0,tn=0;char t[64];
 for(const char*c=sp;;c++){
  if(*c==','||*c=='|'||!*c){if(tn){t[tn]=0;bool st=t[0]=='*';const char*nm=t+st;int i=I_(mlp?B_(l,nm):A_(l,nm));R(h,st?3:1)L[li]->pb({i,st?64*h:r0});tn=0;}
   if(*c=='|')li++;if(!*c)break;}
  else t[tn++]=*c;}
 g.ky=g.ra[0].first;gs.pb(g);
}
V<Gr>init_sg(){
 // (reforge: the tensor list is the program's own inventory of the shipped geometry: same names, dtypes,
 // shapes and file order as the original's schema)
 for(auto&t:canonical_inventory(Geometry::shipped())){es.pb({t.name,u8(t.dtype),t.shape,{}});}
 // (reforge: the same groups, tensor indices looked up from literal names)
 V<Gr>gs;
 R(l,16){
  if(KM[l]){
   gq(gs,l,0,64,64,"forget_gate_projection.up.weight.q|forget_gate_projection.up.weight.scale|forget_gate_projection.down.weight.q");
   gq(gs,l,0,64,64,"output_gate_projection.up.weight.q|output_gate_projection.up.weight.scale|output_gate_projection.down.weight.q");
   R(h,3)gq(gs,l,64*h,64,32,"query_convolution.weight,key_convolution.weight,query_projection.weight.q,key_projection.weight.q,forget_gate_projection.down.weight.q|"
    "query_projection.weight.scale,key_projection.weight.scale,forget_gate_projection.down.weight.scale,dt_bias|");
   gq(gs,l,0,64,96,"*value_projection.weight.q,*value_convolution.weight,*output_gate_projection.down.weight.q|"
    "*value_projection.weight.scale,*output_gate_projection.down.weight.scale,output_fused_norm_gate.weight|*output_projection.weight.q");
  }else{gq(gs,l,0,64,64,"value_projection.weight.q|value_projection.weight.scale|*output_projection.weight.q");char vb[48];snprintf(vb,48,"value_embeddings.%d.inner.weight.q",l/4);gs.back().ca.pb({I_(vb),0});}
  gq(gs,l,0,1024,64,"mlp.up.weight.q|mlp.up.weight.scale|mlp.down.weight.q",1);
 }
 // (reforge: insertion sort instead of std::sort, the keys (ky, r0) are distinct: same order)
 for(int i=1;i<N(gs);i++)for(int j=i;j>0&&(gs[j].ky!=gs[j-1].ky?gs[j].ky<gs[j-1].ky:gs[j].r0<gs[j-1].r0);j--)swap(gs[j],gs[j-1]);
 return gs;
}

// Stage-1 Reader & Coding
struct S1R{
 u8*dm,*si,*lo,*hi,*rb;int id=0,if_=0,ir=0;
 void init(u8*b,int i0=0,int f0=0){u16 nd,nf;mc(&nd,b,2);mc(&nf,b+2,2);int o=4;dm=b+o;o+=nd;si=b+o;o+=nd;lo=b+o;o+=nf;hi=b+o;o+=nf;rb=b+o;id=i0;if_=f0;ir=0;}
 pair<u8,u8>ds_(){int i=id++;return{dm[i],si[i]};}
#ifdef ENC_MODE
 // (w309, encoder: the mode byte of a bg-coded call of group g gets the group's grid shift, W6_SH = "conv,beta,q,dt,ng")
 pair<u8,u8>dg(int g){static int sh[5]={-1};if(sh[0]<0){R(j,5)sh[j]=0;if(const char*e=getenv("W6_SH"))sscanf(e,"%d,%d,%d,%d,%d",sh,sh+1,sh+2,sh+3,sh+4);}
  if(dm[id]>>4)exit(10);dm[id]=u8(dm[id]|sh[g]<<4);return ds_();}
#else
 pair<u8,u8>dg(int){return ds_();}
#endif
 u16 u16_(){int i=if_++;return u16(lo[i]|(hi[i]<<8));}
 D f16_(){return b2(u16_());}
 u8 rb_(){return rb[ir++];}
}sr;
void cbf16(V<int>&inds){
 V<int>ts;for(int i:inds)if(es[i].dt==1&&isc(es[i].nm))ts.pb(i);
 V<u16>mus(N(ts));R(k,N(ts))mus[k]=sr.u16_();
 R(k,N(ts)){
  E&e=es[ts[k]];int M=e.num();auto[fl,si]=sr.ds_();
#ifndef ENC_MODE
  e.al();
#endif
  u16*u=e.u16p();V<u8>zf(M,0);
#ifdef ENC_MODE
  R(i,M)zf[i]=!u[i];
#endif
  if(fl&1)cf(P(zf),M,1,1);
  V<int>ni;R(i,M)if(!zf[i])ni.pb(i);int nn=N(ni);V<u8>nf(nn,0);V<u16>u15(nn,0);
#ifdef ENC_MODE
  R(i,nn){nf[i]=(u[ni[i]]&32768)!=0;u15[i]=u[ni[i]]&32767;}
#endif
  if(fl&2)cf(P(nf),nn,1,1);
  bu(P(u15),nn,mus[k],sg_(si,0),(fl>>2)&3);
#ifndef ENC_MODE
  mz(u,M*2);R(i,nn)u[ni[i]]=u16((nf[i]<<15)|u15[i]);
#endif
 }
}
void cg(F*a,D*mu,int n,int si,int dm){
 V<u16>u(n,0);
#ifdef ENC_MODE
 R(i,n)u[i]=f2u(a[i]);
#endif
 bg(P(u),mu,n,sg_(si,1),dm);
#ifndef ENC_MODE
 R(i,n){u32 x=u32(u[i])<<16;mc(&a[i],&x,4);}
#endif
}
void cf32A(){
 u8 dk[12][192]={};
 R(li,12){auto*sq=TA(KL[li],"query_projection.weight.scale").u16p(),*sk=TA(KL[li],"key_projection.weight.scale").u16p(),*sf=TA(KL[li],"forget_gate_projection.down.weight.scale").u16p();R(r,192)dk[li][r]=!sq[r]&&!sk[r]&&!sf[r];}
 auto dmk=[](int k,u32 o[4]){mz(o,16);if(k>0){int j=k-1;o[j%4]=u32(1+j/4)<<16;}};
 V<D>qa;const char*cn[3]={"query","key","value"};
 R(ci,3){
  bool ud=ci!=2;char suf[40];snprintf(suf,40,"%s_convolution.weight",cn[ci]);
#ifndef ENC_MODE
  R(li,12)T(A_(KL[li],suf)).al();
#endif
  if(!ci)R(li,12){
   u32*qcu=(u32*)P(T(A_(KL[li],suf)).da);
   R(h,3){V<int>dr;R(r,64)if(dk[li][64*h+r])dr.pb(64*h+r);int d=N(dr);if(!d)continue;V<int>av(d);R(k,d)av[k]=k;
    for(int r:dr){u32 mk[4];
#ifdef ENC_MODE
     int pos=0;R(ai,N(av)){dmk(av[ai],mk);if(!memcmp(mk,qcu+r*4,16)){pos=ai;break;}}cu(pos,N(av));av.erase(av.begin()+pos);
#else
     int pos=cu(0,N(av));dmk(av[pos],mk);mc(qcu+r*4,mk,16);av.erase(av.begin()+pos);
#endif
    }}
  }
  int a0[12],a1[12],tot=0;R(li,12){a0[li]=tot;R(r,192)if(!ud||!dk[li][r])tot++;a1[li]=tot;}
  V<D>Xf(tot*4,0);V<u16>Ua(tot*4,0);
#ifdef ENC_MODE
  R(li,12){F*p=T(A_(KL[li],suf)).f32p();int o=a0[li];R(r,192)if(!ud||!dk[li][r]){R(c,4)Ua[o*4+c]=f2u(p[r*4+c]);o++;}}
#endif
  R(c,4){
   int nw=1+c+(ci==1?4:0);V<D>wf(nw),mu(tot,0);R(j,nw)wf[j]=sr.f16_();
   R(i,tot){D m=wf[0];R(j,c)m+=Xf[i*4+j]*wf[1+j];if(ci==1)R(j,4)m+=qa[i*4+j]*wf[1+c+j];mu[i]=m;}
   V<u16>cu_(tot);R(i,tot)cu_[i]=Ua[i*4+c];
   R(li,12){auto[dm,si]=sr.dg(0);int n_=a1[li]-a0[li];if(n_>0)bg(&cu_[a0[li]],&mu[a0[li]],n_,sg_(si,1),dm);}
   R(i,tot){Ua[i*4+c]=cu_[i];Xf[i*4+c]=b2(cu_[i]);}
  }
  if(!ci)qa=Xf;
#ifndef ENC_MODE
  R(li,12){F*p=T(A_(KL[li],suf)).f32p();int o=a0[li];R(r,192)if(!ud||!dk[li][r]){R(c,4){u32 x=u32(Ua[o*4+c])<<16;mc(&p[r*4+c],&x,4);}o++;}}
#endif
 }
 R(li,12)R(k,2){
  E&e=TA(KL[li],k?"output_fused_norm_gate.weight":"dt_bias");auto[dm,si]=sr.dg(k?4:3);D ms=sr.f16_();
#ifndef ENC_MODE
  e.al();
#endif
  V<int>mi;R(r,e.num())if(k||!dk[li][r])mi.pb(r);V<F>tmp(N(mi),0);V<D>mu(N(mi),ms);
#ifdef ENC_MODE
  R(j,N(mi))tmp[j]=e.f32p()[mi[j]];
#endif
  cg(P(tmp),P(mu),N(mi),si,dm);
#ifndef ENC_MODE
  R(j,N(mi))e.f32p()[mi[j]]=tmp[j];
#endif
 }
}
void cniR(V<int>&sRs){
 cbf16(sRs);
 auto[dmb,sib]=sr.dg(1);V<D>Bf(36*192,0);
 R(li,12){E&e=TA(KL[li],"beta_projection.weight");
#ifndef ENC_MODE
  e.al();
#endif
  R(h,3){int r=3*li+h;V<D>mu(192,0);if(r)R(c,192){D s=0;R(j,r)s+=Bf[j*192+c];mu[c]=D(r)/(r+4.)*(s/r);}cg(e.f32p()+h*192,P(mu),192,sib,dmb);R(c,192)Bf[r*192+c]=e.f32p()[h*192+c];}}
 V<D>qm(15*192,0),qp(16*192,0);
 R(ci,2){
  int l0=ci?0:1,nl_=ci?16:15;V<D>&Mf=ci?qp:qm;D mu0=sr.f16_();
#ifndef ENC_MODE
  if(!ci)T("blocks.0.q_mix.w").al();
#endif
  R(ri,nl_){E&e=TB(l0+ri,ci?"q_mlp.w":"q_mix.w");auto[dm,si]=sr.dg(2);
#ifndef ENC_MODE
   e.al();
#endif
   V<D>mu(192,mu0);
   if(ri)R(c,192){D s=0;R(j,ri)s+=Mf[j*192+c];D mp=D(ri)/(ri+3.)*(s/ri);mu[c]=ci?.5*mp+.25*Mf[(ri-1)*192+c]+.25*qm[(ri-1)*192+c]:.7*mp+.3*Mf[(ri-1)*192+c];}
   cg(e.f32p(),P(mu),192,si,dm);R(c,192)Mf[ri*192+c]=e.f32p()[c];}
 }
 {auto[dmq,siq]=sr.dg(2);E&e=T("blocks.15.q_final.w");
#ifndef ENC_MODE
  e.al();
#endif
  V<D>mu(192);R(c,192){D s=0;R(j,16)s+=qp[j*192+c];mu[c]=.4*(s/16)+.6*qp[15*192+c];}cg(e.f32p(),P(mu),192,siq,dmq);}
 for(int i:sRs){
  E&e=es[i];const char*nm=e.nm.c_str();
  if(e.dt==2&&!strstr(nm,"rope.")&&!strstr(nm,"q_")&&!strstr(nm,"beta_projection")&&!strstr(nm,"value_emb")){
   auto[dm,si]=sr.ds_();D ms=sr.f16_();
#ifndef ENC_MODE
   e.al();
#endif
   V<D>mu(e.num(),ms);cg(e.f32p(),P(mu),e.num(),si,dm);}
 }
#ifndef ENC_MODE
 T("rope.inv_freq").al();
#endif
 {u32*up=(u32*)P(T("rope.inv_freq").da);R(k,32){F v=1/Pwf(1e4f,k/31.f);u32 b;mc(&b,&v,4);
#ifdef ENC_MODE
   u32 d=up[k]-b+8;if(d>16)exit(8);cu(d,17);
#else
   up[k]=b+cu(0,17)-8;
#endif
 }}
#ifndef ENC_MODE
 for(int i:sRs){E&e=es[i];
  if(e.dt==1&&!isc(e.nm)){e.al();R(k,e.num())e.u16p()[k]=sr.u16_();}
  else if(strstr(e.nm.c_str(),"value_emb")){e.al();R(k,N(e.da))e.da[k]=sr.rb_();}}
 T("rope.sin").da.clear();T("rope.cos").da.clear();
 E&ci=T("config.ints");ci.al();i32 CI[11]={208,192,16,64,3,1024,2048,64,3,4,10000};mc(P(ci.da),CI,44);
 E&ck=T("config.kimi");ck.al();mc(P(ck.da),KM,64);
#endif
}

// w018 online tilt, 0 stored weights: rank-1 Cholesky trackers (covariance and inverse covariance) + ONS mixing
void r1u(D*L,D*v,int n){
 R(k,n){D l=L[k*n+k],vk=v[k];if(vk<1e-15&&vk>-1e-15)continue;D r=sqrt(l*l+vk*vk),c=r/l,s=vk/l,ic=1/c;L[k*n+k]=r;
  for(int i=k+1;i<n;i++){D&a=L[i*n+k],vi=v[i];a=(a+s*vi)*ic;v[i]=c*vi-s*a;}}
}
struct CT{
 int Dt,Dx,Dy,sr,no=0;D rx,ry,ne=0,vs=0;bool st,ok=0;V<D>mu,sd,L,tv;
 void init(int dx,int dy,D rx_,D ry_,bool st_,D*gp,D pn){
  Dx=dx;Dy=dy;Dt=dx+dy;rx=rx_;ry=ry_;st=st_;sr=4;
  mu.assign(Dt,0);sd=tv=mu;L.assign(Dt*Dt,0);ne=pn>1e-9?pn:0;
  if(gp&&ne>0){
   V<D>A(Dt*Dt);
   R(i,Dt){sd[i]=pn*gp[i*Dt+i];R(j,Dt){int a=st?Dt-1-i:i,b=st?Dt-1-j:j;A[i*Dt+j]=pn*gp[a*Dt+b];}}
   R(i,Dt)A[i*Dt+i]+=(st?Dt-1-i:i)<Dx?rx:ry;
   chol(Dt,P(A),P(L));sr=0;ok=1;
  }else R(i,Dt)L[i*Dt+i]=sqrt((st?Dt-1-i:i)<Dx?rx:ry);
 }
 void upd(D*z){
  D e2=0,w=1;for(int i=Dx;i<Dt;i++)e2+=z[i]*z[i];vs+=e2/Dy;
  if(!st){D nn=ne+1;w=ne>1e-12?ne/nn:0;R(i,Dt){D d=z[i]-mu[i];tv[i]=d;mu[i]+=d/nn;}ne=nn;}
  else{R(i,Dt)tv[i]=z[i];ne+=1;}
  no++;
  if(w>1e-12){D sw=sqrt(w);V<D>v(Dt);R(i,Dt){sd[i]+=w*tv[i]*tv[i];v[st?Dt-1-i:i]=sw*tv[i];}r1u(P(L),P(v),Dt);}
  if(no>=sr&&(no>=2||ne>no+1e-9))ok=1;
 }
 void cov(D*G)const{
  D in=ne>1e-9?1/ne:0;
  R(i,Dy){int ii=st?Dt-1-(Dx+i):Dx+i;const D*Li=&L[ii*Dt];
   R(j,i+1){int jj=st?Dt-1-(Dx+j):Dx+j;const D*Lj=&L[jj*Dt];
    D s=0;R(k,min(ii,jj)+1)s+=Li[k]*Lj[k];if(i==j)s=max(0.,s-ry);G[i*Dy+j]=G[j*Dy+i]=s*in;}}
 }
 void ctx(D*xc,D*e)const{
  if(st){mc(e,xc,8*Dx);return;}
  R(i,Dx){const D*Li=&L[i*Dt];D h=mu[i];R(j,i)h+=Li[j]*e[j];e[i]=(xc[i]-h)/Li[i];}
 }
 void prd(int c,D*e,D&hr,D&ve,D&v0,D&lc)const{
  int x=Dx+c;
  if(st){
   int r=Dt-1-x;lc=L[r*Dt+r];D d=0;R(j,x)d+=L[(Dt-1-j)*Dt+r]*e[j];
   hr=-d/lc;D vb=max(vs/max(D(no),1.),1e-4);ve=max(ry*vb/(lc*lc),1e-4);v0=max(vb,ve);return;
  }
  const D*Li=&L[x*Dt];hr=mu[x];R(j,x)hr+=Li[j]*e[j];lc=Li[x];
  D dn=max(ne,1.);ve=max(lc*lc/dn,1e-4);v0=max((sd[x]+ry)/dn,ve);
 }
};
// ch: 0 = cov on residual q, 1 = cov on |q|, 10 = inverse cov on residual q, 11 = on raw q, 12 = on rwt*q
struct CH{
 int M=0,K=0,Dx=0,Dy=0,Dt=0,ch[4],nt=0;D fv[4][15],w[8],H[64],gr[8],Hr[64],rwt=1,*eb=0,*zr=0;
 V<CT>tr;V<D>be,bz,zq;bool aa=0,a1=0;D Eb[4],hr[4],ve[4],v0[4],lc[4],ph[8][15],Ep[8];
 void init(int M_,int*ch_,D*ry,int Dy_,int Dx_=0,D*rx=0,D*Gp=0,D*pn=0,int ns=1){
  M=M_;K=2*M;Dx=Dx_;Dy=Dy_;Dt=Dx+Dy;nt=0;
  R(m,M){ch[m]=ch_[m];R(k,15){int q=k-7;fv[m][k]=(ch[m]==1?abs(q):q)/7.;}}
  tr.assign(M,CT());
  R(m,M)tr[m].init(Dx,Dy,rx?rx[m]:ry[m],ry[m],ch[m]>9,Gp&&pn&&pn[m]>0?Gp+m*Dt*Dt:0,pn?pn[m]:0);
  R(i,8)w[i]=gr[i]=0;R(i,64)H[i]=Hr[i]=0;R(i,K)H[i*K+i]=20;
  be.assign(ns*M*Dt,0);bz=be;zq.clear();aa=0;sl(0);
 }
 void sl(int s){eb=&be[s*M*Dt];zr=&bz[s*M*Dt];}
 D*x(int m){return zr+m*Dt;}
 void row(D rw=1){rwt=rw;if(Dx)R(m,M)if(tr[m].ok)tr[m].ctx(zr+m*Dt,eb+m*Dt);}
 void skip(int c){R(m,M)zr[m*Dt+Dx+c]=eb[m*Dt+Dx+c]=0;}
 void tilt(int c,D*pb,bool sa,D*pc){
  R(m,M){D s=0;R(k,15)s+=pb[k]*fv[m][k];Eb[m]=s;}
  mz(ph,sizeof(ph));a1=0;
  R(m,M)if(tr[m].ok&&!sa){
   a1=1;tr[m].prd(c,eb+m*Dt,hr[m],ve[m],v0[m],lc[m]);
   if(ch[m]==12&&rwt>1e-9){hr[m]/=rwt;ve[m]/=rwt*rwt;v0[m]/=rwt*rwt;}
   D id=max(0.,1/ve[m]-1/v0[m]),l_=cl(hr[m]/ve[m],-20.,20.),q_=cl(-.5*id,-20.,0.);
   bool raw=ch[m]>10;
   R(k,15){D d=raw?fv[m][k]:fv[m][k]-Eb[m];ph[2*m][k]=cl(l_*d,-10.,10.);ph[2*m+1][k]=cl(q_*d*d,-10.,10.);}
  }
  if(!a1){mc(pc,pb,120);return;}
  aa=1;D ex[15],em=-1e30,ps=0;
  R(k,15){D s=0;R(j,K)s+=w[j]*ph[j][k];ex[k]=cl(s,-12.,12.);em=max(em,ex[k]);}
  R(k,15){pc[k]=pb[k]*Ex(ex[k]-em);ps+=pc[k];}D ip=1/max(ps,1e-30);R(k,15)pc[k]*=ip;
  R(j,K){D s=0;R(k,15)s+=pc[k]*ph[j][k];Ep[j]=s;}
  R(i,K)R(j,i+1){D cv=0;R(k,15)cv+=pc[k]*(ph[i][k]-Ep[i])*(ph[j][k]-Ep[j]);Hr[i*K+j]+=cv;}
 }
 void obs(int c,int sy,bool sa){
  if(a1)R(j,K)gr[j]+=Ep[j]-ph[j][sy];
  R(m,M){
   D o=ch[m]==12?rwt*fv[m][sy]:ch[m]==11?fv[m][sy]:fv[m][sy]-Eb[m];
   zr[m*Dt+Dx+c]=o;
   if(tr[m].ok){
    if(tr[m].st)eb[m*Dt+Dx+c]=o;
    else if(sa){D h2,v2,v3,l2;tr[m].prd(c,eb+m*Dt,h2,v2,v3,l2);eb[m*Dt+Dx+c]=(o-h2)/l2;}
    else eb[m*Dt+Dx+c]=(o-hr[m])/lc[m];
   }
  }
 }
 // tilt + code + observe one element; returns the symbol
 int cd(int c,D*pb,int sy){D pt[15];u32 cf_[16];tilt(c,pb,0,pt);pc(pt,15,cf_);sy=int(cs_(sy,cf_,15));
  obs(c,sy,0);return sy;}
 void end(bool fl=1){
  size_t zo=zq.size();zq.resize(zo+M*Dt);mc(P(zq)+zo,zr,M*Dt*8);nt++;if(!fl)return;
  if(aa){
   D rh[8],sw[8],Hg[64],Lg_[64];R(i,K)R(j,i+1)H[i*K+j]=H[j*K+i]=H[i*K+j]+Hr[i*K+j];mc(Hg,H,K*K*8);
   R(i,K){Hg[i*K+i]+=.5;rh[i]=gr[i]+.5*w[i]/nt;}
   chol(K,Hg,Lg_);csol(K,Lg_,rh,sw);R(i,K)w[i]=cl(w[i]-sw[i],-.5,2.5);
  }
  for(size_t q=0;q<zq.size();q+=M*Dt)R(m,M)tr[m].upd(&zq[q+m*Dt]);
  zq.clear();aa=0;R(i,8)gr[i]=0;R(i,64)Hr[i]=0;
 }
};

// MQA O (set_A) & MQA KQ (set_rest)
void gth(V<i32>&tok,V<F>&ft,int S_,int R_,int C_,int r0,int rs,int c0,int nc,int L,V<i32>&tkb,V<F>&ftb){
 int nr=R_/rs;tkb.resize(nr*nc*L);ftb.resize(nr*nc*L*24);
 R(e,nr)R(dc,nc){int bi=e*nc+dc,si=(e*rs+r0)*C_+c0+dc;R(t,L){tkb[bi*L+t]=tok[si*S_+t];mc(&ftb[(bi*L+t)*24],&ft[(si*S_+t)*24],96);}}
}
void cmqaO(TF&mqa){
 V<F>pr_;
 R(li,4){
  E&ev_=TA(ML[li],"value_projection.weight.q"),&eo=TA(ML[li],"output_projection.weight.q");
#ifndef ENC_MODE
  eo.al();
#endif
  V<u8>vnz,onz;V<F>vsn,vsl,osn,osl,vr1,vc1;scf(TA(ML[li],"value_projection.weight.scale").u16p(),64,vnz,vsn,vsl);scf(TA(ML[li],"output_projection.weight.scale").u16p(),192,onz,osn,osl);
  V<i8>VT(192*64);R(r,64)R(c,192)VT[c*64+r]=ev_.i8p()[r*192+c];am2(P(VT),192,64,vr1,vc1,1.f/3);
  V<V<i8>>Oh(3,V<i8>(192*64,0));
#ifdef ENC_MODE
  R(s,3)R(r,192)mc(&Oh[s][r*64],eo.i8p()+r*192+64*s,64);
#endif
  V<i32>tok(192*64*3,0);V<F>ft(192*64*3*24,0);
  R(r,192)R(c,64){int id_=r*64+c;tok[id_*3]=VT[id_]+7;
   R(s,3){F*f=&ft[(id_*3+s)*24];f[li]=1;f[5]=osl[r];f[6]=vsl[c];f[7]=vr1[r];f[8]=vc1[c];f[9]=s;if(!pr_.empty())f[21]=pr_[r];}
   ft[id_*72+14]=VT[id_]/7.f;}
  R(s,3){
   if(s){V<F>r1,c1;am2(P(Oh[s-1]),192,64,r1,c1,1.f/3);
    R(r,192)R(c,64){int id_=r*64+c;tok[id_*3+s]=Oh[s-1][id_]+7;F*f=&ft[(id_*3+s)*24];f[10]=r1[r];f[11]=c1[c];F o0=Oh[0][id_]/7.f;f[15]=o0;
     if(s==1)f[14]=-o0;else{F o1=Oh[1][id_]/7.f;f[14]=-o0-o1;f[16]=o1;}}}
   int L=s+1;int oc[3]={0,10,11};D oy[3];R(m,3)oy[m]=s<2?16:4;
   CH h;h.init(3,oc,oy,192);
   for(int c0=0;c0<64;c0+=8){
    V<i32>tkb;V<F>ftb,lo(192*8*15);
    gth(tok,ft,3,192,64,0,1,c0,8,L,tkb,ftb);
mqa.run(192*8,L,P(tkb),P(ftb),0,P(lo));
    R(dc,8){int c=c0+dc;h.row();
     R(r,192){if(!onz[r]){Oh[s][r*64+c]=0;h.skip(r);continue;}
      D pb[15];s5(&lo[(r*8+dc)*15],pb);Oh[s][r*64+c]=i8(h.cd(r,pb,Oh[s][r*64+c]+7)-7);}
     h.end();}
   }
  }
  pr_.assign(192,0);R(r,192){F sm=0;R(s,3){
#ifndef ENC_MODE
   mc(eo.i8p()+r*192+64*s,&Oh[s][r*64],64);
#endif
   R(c,64)sm+=abs(Oh[s][r*64+c]);}pr_[r]=sm/576;}
 }
}
void cmqaKQ(TF&mqa){
 V<u8>sf(1024,0);
#ifdef ENC_MODE
 R(li,4){i8*K=TA(ML[li],"key_projection.weight.q").i8p(),*Q=TA(ML[li],"query_projection.weight.q").i8p();
  R(s,4){i8*H=s?Q+(s-1)*64*192:K;R(r,64){u8 ok=1;R(c,192)if(abs(H[r*192+c])!=7){ok=0;break;}sf[(li*4+s)*64+r]=ok;}}}
#endif
 cf(P(sf),1024,24,1);
 V<i8>pK,pQ;V<D>pl,ph_,ob(9*192*64);
 R(li,4){
  E&eK=TA(ML[li],"key_projection.weight.q"),&eQ=TA(ML[li],"query_projection.weight.q");
#ifndef ENC_MODE
  eK.al();eQ.al();
#endif
  V<u8>snz,qnz;V<F>scn,scl,qsn,qsl;scf(TA(ML[li],"key_projection.weight.scale").u16p(),64,snz,scn,scl);scf(TA(ML[li],"query_projection.weight.scale").u16p(),192,qnz,qsn,qsl);
  auto cv=[](auto&a,auto&b){size_t o=a.size();a.resize(o+b.size());mc(P(a)+o,P(b),b.size()*sizeof(b[0]));};cv(snz,qnz);cv(scn,qsn);cv(scl,qsl);
  F sg[256];R(i,256)sg[i]=scn[i]>.5f?-1:1;
  V<V<i8>>hs(4,V<i8>(64*192,0));
#ifdef ENC_MODE
  mc(P(hs[0]),eK.i8p(),64*192);R(s,3)mc(P(hs[s+1]),eQ.i8p()+s*64*192,64*192);
#endif
  V<i32>tok(64*192*4,15);V<F>ft(64*192*4*24,0);
  R(r,64)R(c,192)R(s,4){int sr_=s*64+r;F*f=&ft[((r*192+c)*4+s)*24];f[li]=1;f[4]=1;f[5]=scl[sr_];f[6]=(F(r)/63-.5f)*2;f[7]=scl[r];f[8]=scn[r];f[9]=s;f[12]=scn[sr_];f[13]=sf[li*256+sr_];f[17]=r&1;}
  if(!pK.empty())R(s,4){i8*rp=s?&pQ[(s-1)*64*192]:P(pK);V<F>r1,c1;am2(rp,64,192,r1,c1,1.f/3);
   R(r,64)R(c,192){F*f=&ft[((r*192+c)*4+s)*24];f[21]=r1[r];f[22]=c1[c];f[23]=abs(rp[r*192+c])/7.f;}}
  R(s,4){
   if(s){V<F>r1,c1;am2(P(hs[s-1]),64,192,r1,c1,1.f/3);
    R(r,64)R(c,192){int id_=r*192+c,sr_=s*64+r;tok[id_*4+s]=hs[s-1][id_]+7;F*f=&ft[(id_*4+s)*24];f[10]=r1[r];f[11]=c1[c];
     R(pi,s)f[14+pi]=sg[sr_]*sg[pi*64+r]*hs[pi][id_]/7;
     if(!(r&1)){F rv=sg[sr_]*sg[(s-1)*64+r+1]*hs[s-1][(r+1)*192+c]/7;f[18]=rv;f[19]=Fa(rv);f[20]=r1[r+1];}}}
   int L=s+1,kx=64*s,kt=kx+64;int kc[3]={0,10,1};D ky[3]={3,16,1.5},kxr[3]={128,64,64};
   D kp[3]={};V<D>Gp;
   if(s?N(ph_):N(pl)){V<D>&g=s?ph_:pl;Gp.assign(3*kt*kt,0);R(m,3)R(i,64)R(j,64)Gp[m*kt*kt+(kx+i)*kt+kx+j]=g[m*4096+i*64+j];
    kp[0]=kp[2]=s?48:9.6;}
   CH h;h.init(3,kc,ky,64,kx,kxr,P(Gp),kp,4);
   {
    for(int sb=0;sb<192;sb+=4){
     R(dc,4){h.sl(dc);R(m,3)R(j,kx)h.x(m)[j]=ob[((m*3+j/64)*192+sb+dc)*64+j%64];h.row();}
     R(par,2){
      if(par){F er1[32]={},ec1[4]={};R(e,32)R(dc,4){F v=abs(hs[s][2*e*192+sb+dc]);er1[e]+=v;ec1[dc]+=v;}
       R(e,32)R(dc,4){int r=2*e+1,c=sb+dc;F*f=&ft[((r*192+c)*4+s)*24];F rv=sg[s*64+r]*sg[s*64+r-1]*hs[s][(r-1)*192+c]/7;
        f[18]=rv;f[19]=Fa(rv);f[20]=er1[e]/12;if(!s)f[11]=ec1[dc]/96;}}
      V<i32>tkb;V<F>ftb,lo(128*15);gth(tok,ft,4,64,192,par,2,sb,4,L,tkb,ftb);
mqa.run(128,L,P(tkb),P(ftb),4,P(lo));
      R(dc,4){int c=sb+dc;h.sl(dc);
       R(e,32){int k=par*32+e,r=2*e+par,si=r*192+c,sr_=s*64+r;F*lp_=&lo[(e*4+dc)*15];
        if(!snz[sr_]){hs[s][si]=0;h.skip(k);continue;}
        int sy=hs[s][si]+7;
        if(sf[li*256+sr_]){D a0=lp_[0],b0=lp_[14],mx=max(a0,b0),ea=Ex(a0-mx),eb=Ex(b0-mx),pb[15]={},pt[15];pb[0]=ea/(ea+eb);pb[14]=1-pb[0];
         sy=cb(sy==14,pq(65536*pb[0]))?14:0;hs[s][si]=i8(sy-7);h.tilt(k,pb,1,pt);h.obs(k,sy,1);continue;}
        D pb[15];s5(lp_,pb);hs[s][si]=i8(h.cd(k,pb,sy)-7);}}
     }
     R(dc,4){h.sl(dc);if(s<3)R(m,3)R(j,64)ob[((m*3+s)*192+sb+dc)*64+j]=h.x(m)[kx+j];h.end(dc==3);}
    }
   }
   V<D>g(3*4096);R(m,3)h.tr[m].cov(&g[m*4096]);if(!s)pl=ph_=g;else R(i,N(g))ph_[i]=.5*ph_[i]+.5*g[i];
  }
  pK=hs[0];pQ.resize(192*192);R(s,3)mc(&pQ[s*64*192],P(hs[s+1]),64*192);
#ifndef ENC_MODE
  mc(eK.i8p(),P(pK),64*192);mc(eQ.i8p(),P(pQ),192*192);
#endif
 }
}

// Embeddings & Tables
const char*ENM[11]={"value_embeddings.0.inner","value_embeddings.1.inner","value_embeddings.2.inner","value_embeddings.3.inner",
 "embedding","unembedding","prior_embedding","embedding.last_table","embedding.match_table","embedding.match_projection","embedding.last_projection"};
V<F>cgram(i8*W,int T_,int C_){
 V<i64>W0(T_*C_),cs(C_,0),Dt(T_*T_,0);R(t,T_)R(c,C_)cs[c]+=W[t*C_+c];R(t,T_)R(c,C_)W0[t*C_+c]=i64(W[t*C_+c])*T_-cs[c];
 V<D>Dg(T_);R(i,T_){R(j,i+1){i64 s=0;R(c,C_)s+=W0[i*C_+c]*W0[j*C_+c];Dt[i*T_+j]=Dt[j*T_+i]=s;}Dg[i]=sqrt(max(D(Dt[i*T_+i]),1.));}
 V<F>G_(T_*T_);R(i,T_)R(j,T_)G_[i*T_+j]=F(Dt[i*T_+j]/(Dg[i]*Dg[j]));return G_;
}
static inline int z31_hi(int v){
 int a=v<0?-v:v;if(a<=1)return 0;int q=(a+2)>>2;if(q>7)q=7;return v<0?-q:q;
}
void cemb(int tid,TF&emb,V<V<F>>&gr,bool z31=false){
 E&e=T(cat(ENM[tid],".weight.q"));int tr_=tid==6;
#ifndef ENC_MODE
 e.al();
#endif
 int R_=e.R_(),C_=e.C_(),Tn=tr_?C_:R_,Cl=tr_?R_:C_;
 V<u8>nz;V<F>sn,scl;scf(T(cat(ENM[tid],".weight.scale")).u16p(),R_,nz,sn,scl);
 V<i8>W(Tn*Cl,0),Q(Tn*Cl,0);
#ifdef ENC_MODE
 if(tr_)R(r,R_)R(c,C_)W[c*R_+r]=e.i8p()[r*C_+c];else mc(P(W),e.i8p(),Tn*Cl);
#endif
 bool hG=tid>0&&tid<7;V<F>Gm;V<D>Ka;D kl=tid==5?.3:tid==6?1:6;
 if(hG){Gm.assign(43264,0);Ka.resize(43264);
  R(i,43264){
   if(tid<5){R(k,tid)Gm[i]+=gr[k][i]/tid;Ka[i]=Gm[i];continue;}
   F a=.25f*(gr[0][i]+gr[1][i]+gr[2][i]+gr[3][i]);
   if(tid==5){Gm[i]=.75f*gr[4][i]+.25f*a;Ka[i]=Ex(Gm[i]/.4);}
   else{Gm[i]=.45f*gr[4][i]+.35f*gr[5][i]+.2f*a;Ka[i]=Gm[i];}}}
 i8*Up=tid==6?T("unembedding.weight.q").i8p():0;
 V<F>acs(Cl,0),vcs(Cl,0),v2c(Cl,0),ema(Cl,0),ftt(Cl*22,0),lo(Cl*15);V<i32>tkt(Cl*5,15);
 R(c,Cl){ftt[c*22+tid]=1;if(hG)ftt[c*22+21]=1;}
 D EA[11]={4,8,4,16,4,16,4,16,2,4,16},EB_[11]={32,32,16,32,32,16,32,32,8,32,32};
 int ech[4]={0,10,11,1};D ery[4]={EA[tid],EB_[tid],EB_[tid],max(1.,EA[tid]/2)};
 CH h;h.init(4,ech,ery,Cl);V<D>Wh(Tn*Cl,0);
 u32 zc[8][6];R(i,8)R(k,6)zc[i][k]=1;
 R(t,Tn){
  R(c,Cl){R(li,5)tkt[c*5+li]=t>=LG[li]?Q[(t-LG[li])*Cl+c]+7:15;
   F*f=&ftt[c*22];f[11]=scl[tr_?c:t];
   if(!t){f[12]=2.8f/3;f[13]=0;f[14]=.5f;}else{F den=t+8.f,pm=vcs[c]/den;f[12]=(acs[c]+22.4f)/den/3;f[13]=pm;f[14]=sqrtf(max(.01f,(v2c[c]+2)/den-pm*pm));}
   f[15]=ema[c];f[16]=t/256.f;if(hG)f[17]=f[18]=f[19]=0;if(Up)f[20]=Up[t*192+c]/(z31?28.f:7.f);}
  if(hG&&t>0&&t<208){
   F ts_[2]={.07f,.2f};R(ti_,2){F mx=-1e30f;R(j,t)mx=max(mx,Gm[t*208+j]/ts_[ti_]);V<D>w(t);D ws=0;R(j,t)ws+=w[j]=Ex(Gm[t*208+j]/ts_[ti_]-mx);R(c,Cl){D s=0;R(j,t)s+=w[j]*Wh[j*Cl+c];ftt[c*22+17+ti_]=F(s/(ws+1e-12));}}
   if(t>=4){V<D>A(t*t),L_(t*t),rh(t),al(t);R(i,t){R(j,t)A[i*t+j]=Ka[i*208+j]+(i==j?kl:0);rh[i]=Ka[t*208+i];}chol(t,P(A),P(L_));csol(t,P(L_),P(rh),P(al));R(c,Cl){D s=0;R(j,t)s+=al[j]*Wh[j*Cl+c];ftt[c*22+19]=F(s);}}
  }
  emb.run(Cl,5,P(tkt),P(ftt),0,P(lo));
  bool rok=0;R(c,Cl)if(nz[tr_?c:t]){rok=1;break;}
  h.row();
  R(c,Cl){if(!nz[tr_?c:t]){W[t*Cl+c]=0;Q[t*Cl+c]=0;h.skip(c);continue;}
   D pb[15];s5(&lo[c*15],pb);
   int qh=z31?z31_hi(W[t*Cl+c]):W[t*Cl+c];
   qh=h.cd(c,pb,qh+7)-7;Q[t*Cl+c]=i8(qh);
   if(!z31){W[t*Cl+c]=i8(qh);}else{
    int aq=qh<0?-qh:qh,K=aq==0?3:(aq==7?6:4);
    u32*cn=zc[aq],zt=0,cf_[7];R(k,K)zt+=cn[k];
    D pr[6];R(k,K)pr[k]=D(cn[k])/zt;pc(pr,K,cf_);
    int sy=0;
#ifdef ENC_MODE
    int v=W[t*Cl+c];sy=aq?((qh>0?v:-v)-(4*aq-2)):(v+1);
#endif
    sy=int(cs_(u32(sy),cf_,u32(K)));
    cn[sy]++;if(zt+1>2048){R(k,K)cn[k]=(cn[k]+1)>>1;}
    W[t*Cl+c]=i8(aq?(qh>0?(4*aq-2+sy):-(4*aq-2+sy)):(sy-1));
   }}
  if(rok)h.end();
  R(c,Cl){F wt_=z31?W[t*Cl+c]*.25f:F(W[t*Cl+c]),w7=wt_/7;Wh[t*Cl+c]=w7;acs[c]+=Fa(wt_);vcs[c]+=w7;v2c[c]+=w7*w7;ema[c]=.85f*ema[c]+.15f*w7;}
 }
#ifndef ENC_MODE
 if(tr_)R(r,R_)R(c,C_)e.i8p()[r*C_+c]=W[c*R_+r];else mc(e.i8p(),P(W),Tn*Cl);
#endif
 if(tid<6)gr[tid]=cgram(P(W),208,Cl);
}

// Unified Bulk INT4W: w015 8-bin H=40 B1 SiLU bc=4 + w012 Tilt + w016/w017 Zero-Mean LW Cholesky
struct MC{u32 c[8],t;MC(){R(i,8)c[i]=1;t=8;}void up(int a,u32 lm){c[a]++;if(++t>lm){t=0;R(i,8)t+=c[i]=(c[i]+1)>>1;}}};
struct BCtx{MC gl[32];V<MC>fm[11];V<D>fa[11],fs[11],f2[11],G0,Gd,ur,qr;D fn[11]={},nd=0;V<F>us,dr;int un=0;BCtx():us(192,0),dr(192,0){R(i,11)fm[i].resize(32);}};
int BCH[11][4]={{0,10,12},{0,10,11},{0,10,11},{0,10,11},{0,10,11},{0,10,12,1},{0,10,12},{0,10,12},{0,10,12},{0,10,12},{0,10,11}};
D BRY[11][4]={{32,128,512},{16,512,1024},{6,96,96},{8,128,128},{8,128,128},{16,64,16,32},{2,128,128},{2,64,8},{4,32,32},{4,64,8},{6,64,32}};
void bulk1(BCtx&ctx,BMLP&bm,int tord,int ti,int fid,int l){
 E&e=es[ti];
#ifndef ENC_MODE
 e.al();
#endif
 int R_=e.R_(),C_=e.C_();bool tr_=(0x41E>>fid)&1;int Rt=tr_?C_:R_,Ct=tr_?R_:C_;
 char sb[96];snprintf(sb,96,"%.*s.scale",N(e.nm)-2,e.nm.c_str());u16*sc=T(sb).u16p();
 V<u8>nz,t1;V<F>neg,lz,ir,lr_,t2,t3,t4,t5,tc;scf(sc,R_,nz,neg,lz,&ir,&lr_);
 V<F>fr(R_*6,0),fc(C_*4,0);R(r,R_){fr[r*6]=lz[r];fr[r*6+1]=ir[r];fr[r*6+2]=lr_[r];fr[r*6+3]=neg[r];}
 int xl=(0x15D>>fid)&1,md=0;V<i8>am;V<D>hi;
 auto bsz=[&](E&k,int n){scf(k.u16p(),n,t1,t2,t3,&t4,&t5);return t3;};
 auto al=[&](E&k,int r_,int c_){V<F>o;am2(k.i8p(),r_,c_,o,tc);for(F&v:o)v-=2.6f;return o;};
 if(!fid){auto v=bsz(TB(l,"mlp.down.weight.scale"),192);R(c,192){fc[c*4]=v[c];if(ctx.un){fc[c*4+1]=ctx.us[c]/ctx.un;fc[c*4+2]=ctx.dr[c];}}}
 else if(fid==1){
  i8*Up=TB(l,"mlp.up.weight.q").i8p();am.assign(Up,Up+1024*192);md=2;
  auto v=bsz(TB(l,"mlp.up.weight.scale"),1024);V<F>cm(192,0);
  R(r,1024){F s1=0,s7=0,so=0;R(c,192){int x=Up[r*192+c],a=abs(x);cm[c]+=x;s1+=a;s7+=a==7;so+=a==1||a==3||a==5;}
   fc[r*4]=v[r];fc[r*4+1]=s1/192-2.6f;fc[r*4+2]=(s7/192-.1f)*10;fc[r*4+3]=(so/192-.14f)*10;}
  R(r,192){fr[r*6+4]=cm[r]/1024;fr[r*6+5]=ctx.dr[r];}
 }else if(fid==2||fid==3||fid==7){
  auto v=bsz(TA(l,fid!=7?"forget_gate_projection.down.weight.scale":"query_projection.weight.scale"),192),dz=zn(TA(l,"dt_bias").f32p(),192);R(r,192){fr[r*6+4]=v[r];fr[r*6+5]=dz[r];}
  if(fid==3){i8*Qp=TA(l,"query_projection.weight.q").i8p();am.resize(192*192);R(r,192)R(c,192)am[c*192+r]=Qp[r*192+c];md=3;
   F*qc=TA(l,"query_convolution.weight").f32p(),*kc=TA(l,"key_convolution.weight").f32p();u16*sq=TA(l,"query_projection.weight.scale").u16p(),*sk=TA(l,"key_projection.weight.scale").u16p();hi.resize(192);
   R(r,192){F sq_=0,sk_=0,nq=0,nk=0;R(j,4){F qv=qc[r*4+j],kv=kc[r*4+j];sq_+=qv;sk_+=kv;nq+=qv*qv;nk+=kv*kv;}
    hi[r]=(((sq[r]^sk[r])&32768)?-1:1)*D(sq_)*sk_/((sqrtf(nq)+1e-8f)*(sqrtf(nk)+1e-8f));}}
 }else if(fid==4||fid==5||fid==9){
  auto ng=zn(TA(l,"output_fused_norm_gate.weight").f32p(),64);
  if(fid==5){i8*Vp=TA(l,"value_projection.weight.q").i8p();am.resize(192*192);R(r,192)R(c,192)am[c*192+r]=Vp[r*192+c];md=3;
   F*vc=TA(l,"value_convolution.weight").f32p();hi.resize(192);auto v0=bsz(TA(l,"value_projection.weight.scale"),192),v1=al(TA(l,"value_projection.weight.q"),192,192),v2=al(TA(l,"output_gate_projection.down.weight.q"),192,64);
   R(c,192){F sv=0,nv=0;R(j,4){F vv=vc[c*4+j];sv+=vv;nv+=vv*vv;}F dv=sv/(sqrtf(nv)+1e-8f);hi[c]=dv;fc[c*4]=v0[c];fc[c*4+1]=v1[c];fc[c*4+2]=v2[c];fc[c*4+3]=dv;}}
  else{auto v=bsz(TA(l,fid==4?"output_gate_projection.down.weight.scale":"value_projection.weight.scale"),192);R(r,192){fr[r*6+4]=v[r];fr[r*6+5]=ng[r%64];}}
 }
 int hrc=C_==192&&fid!=5,hrr=R_==192&&(fid==1||fid==5),xd=tr_?Rt:Ct;
 auto&fm=ctx.fm[fid];V<D>sf(R_,0),x1v(R_,1),vs;R(i,R_){u16 u=sc[i]&32767;if(u)vs.pb(sf[i]=b2(u));}
 D ms=1;if(!vs.empty()){qsort(P(vs),N(vs),8,[](const void*a,const void*b){D x=*(const D*)a,y=*(const D*)b;return int(x>y)-int(x<y);});ms=vs[N(vs)/2];}R(i,R_)if(sc[i]&32767)x1v[i]=cl(ms/max(sf[i],1e-12),.1,6.);
 bool ux=xl&&xd==192,ua=!am.empty()&&md>0,uh=ux&&ctx.fn[fid]>0;
 D S1=16,Sx=16,Sy=44,S2=20,Sxy=48;V<D>xa(xd,2.9),xs(xd,0),x2(xd,0);if(uh){xa=ctx.fa[fid];xs=ctx.fs[fid];x2=ctx.f2[fid];}
 D ca[5]={1e9,128,32,12,4},ra[2]={1e9,20},gb[6]={.5,1,1.5,2,2.5,3},PR[8]={.25,.003,.32,.07,.14,.06,.05,.1};
 i8 TI[7]={0,1,1,2,2,3,4},TS[7]={12,11,16,12,17,15,14};
 D lw[16]={},lt[8]={},tz=0,tn=0,m1=64,mx=179.2,my=179.2,m2=640,mxy=501.76;u64 n=0,T_=0,N_=0;
 V<u64>cc(Ct,0),ch_(Ct*8,0);V<D>cw(Ct,0),c2(Ct,0),cx(Ct,0),cy(Ct,0),cz(Ct,0),rl1(Rt,0),rsw_(Rt,0),rs2_(Rt,0);V<u32>cp(Ct,0),cn(Ct,0);
 int nch=fid>1&&fid<5?3:1,chD=Ct/nch,jn=fid==1||fid==3,cDx=jn?chD:0,cDt=cDx+chD;
 D crx[4]={1e6,fid==1?4096.:64,fid==1?4096.:32},cpn[4]={};V<D>Gp;
 if(!fid&&N(ctx.G0)){Gp=ctx.G0;cpn[0]=768;}
 if(fid==1&&N(ctx.Gd)){Gp.assign(cDt*cDt,0);R(i,192)R(j,192)Gp[(cDx+i)*cDt+cDx+j]=ctx.Gd[i*192+j]/ctx.nd;cpn[0]=512;}
 V<CH>hs(nch);R(h,nch)hs[h].init(fid==5?4:3,BCH[fid],BRY[fid],chD,cDx,crx,P(Gp),cpn);
 if(!fid)ctx.ur.assign(1024*192,0);if(fid==2)ctx.qr.assign(192*192,0);
 i8*W=e.i8p();F xt[216],dl[60];

 R(r,Rt){
  if(!tr_&&!nz[r]){mz(W+r*C_,C_);continue;}
  D rp=2.75;
  if(!tr_){D dt=S1*S2-Sx*Sx;rp=cl(dt>1e-6?((S2*Sy-Sx*Sxy)+(S1*Sxy-Sx*Sy)*x1v[r])/dt:2.75,.3,6.5);}
  else{D M0=(T_+185.6)/(N_+64);rp=uh?.65*M0+.35*xa[r]:M0;}
  D ml=0,mm_=mx/m1;if(ua){D d=m1*m2-mx*mx;if(d>1e-6)ml=cl((m1*mxy-mx*my)/d,-.5,.5);}
  R(h,nch){if(jn)R(j,chD){D v=fid==1?ctx.ur[r*192+j]:ctx.qr[r*192+h*64+j];hs[h].x(0)[j]=hs[h].x(1)[j]=v;hs[h].x(2)[j]=am[r*192+h*64+j]/7.;}hs[h].row(tr_?1:sf[r]/ms);}
  bool hany[3]={};u64 rs=0,rh_[8]={},ks=0;u32 r0=0,rn=0;
  D rsw=0,rsw2=0,rx=0,ry=0,rz=0,rh=md==2&&!hi.empty()?hi[r]:0,Mr=(T_+185.6)/(N_+64);

  for(int k0=0;k0<Ct;k0+=4){
   D rk=D(ks),rmn=rsw/(rk+16),rnd=D(n);F rf[12];R(a,8)rf[a]=Rf(rh_[a],PR[a],rk,PR[a],a==1?40:10);
   rf[8]=Rf(rs,rp,rk,2.6,3);rf[9]=F(sqrt(max((rsw2+144)/(rk+16)-rmn*rmn,.01))-3);rf[10]=F(rmn*3);rf[11]=F(Lg(1+rk)/7);
   R(i,4){
    int k=k0+i,ro=tr_?k:r,co=tr_?r:k;D cmn=cw[k]/(rnd+16);
    R(j,12)xt[j*4+i]=rf[j];
    R(a,8)xt[(12+a)*4+i]=Rf(ch_[k*8+a],PR[a],rnd,PR[a],a==1?40:10);
    xt[80+i]=Rf(cc[k],Mr,rnd,2.6,3);xt[84+i]=F(sqrt(max((c2[k]+144)/(rnd+16)-cmn*cmn,.01))-3);xt[88+i]=F(cmn*3);xt[92+i]=F(Lg(1+rnd)/7);
    F amv=ua?am[r*Ct+k]/7.f:0,hm=ua?(md==3?F(hi[k]):!hi.empty()?F(hi[r]):1):0;xt[96+i]=amv*hm;xt[100+i]=Fa(amv);
    R(j,6)xt[(26+j)*4+i]=fr[ro*6+j];R(j,4)xt[(32+j)*4+i]=fc[co*4+j];
    R(j,6)xt[(36+j)*4+i]=bm.ef[fid*6+j];R(j,4)xt[(42+j)*4+i]=bm.et[tord*4+j];
    int ci_=hrc?co:192,ri_=hrr?ro:192;R(j,4)xt[(46+j)*4+i]=bm.ec_[ci_*4+j];R(j,4)xt[(50+j)*4+i]=bm.ec_[ri_*4+j];
   }
   bm.fwd(xt,dl);
   R(i,4){
    int k=k0+i,ro=tr_?k:r,co=tr_?r:k,h=k/chD;if(tr_&&!nz[k]){W[ro*C_+co]=0;hs[h].skip(k%chD);continue;}
    D M=(T_+185.6)/(N_+64),rr=(rs+160*rp)/(ks+160),cr=tr_?2.75:uh?.65*M+.35*xa[k]:M,cl_=(cc[k]+96*cr)/(n+96),we=rr*cl_/max(M,.1);
    if(ua)we=cl(we+ml*(abs(am[r*Ct+k])-mm_),.3,6.5);
    int b=cl(int(10*we)-8,0,31);D pb[8],ps=0,fw=fm[b].t-8;R(j,8)ps+=pb[j]=(fm[b].c[j]-1+128.*ctx.gl[b].c[j]/ctx.gl[b].t)/(fw+128);R(j,8)pb[j]/=ps;
    D ws[16],p0[10],pm0=0;smw(lw,16,ws);
    R(ci,5){D pc_=ca[ci]>1e8?.5:(cp[k]+ca[ci])/(cn[k]+2*ca[ci]),lc=Lg(pc_/(1-pc_));R(ri,2){int ix=ci*2+ri;D pr=ra[ri]>1e8?.5:(r0+ra[ri])/(rn+2*ra[ri]),p=1/(1+Ex(-(lc+Lg(pr/(1-pr)))));pm0+=ws[ix]*(p0[ix]=p);}}
    D sw=cw[k]+(!tr_&&uh?.15*xs[k]:0),s2=c2[k]+(!tr_&&uh?.15*x2[k]:0),rt=sw/(s2+200),q0[15],pg[8][6];q0[7]=pb[0];
    for(int aa=1;aa<=7;aa++){D pm=pm0;R(gi,6){D p=1/(1+Ex(-cl(gb[gi]*aa*rt,-10.,10.)));pm+=ws[10+gi]*(pg[aa][gi]=p);}pm=cl(pm,1e-4,1-1e-4);q0[7+aa]=pb[aa]*pm;q0[7-aa]=pb[aa]*(1-pm);}
    D pf_[15]={},pet[8][15];
    if(!ua)mc(pf_,q0,120);
    else{
     D ax=am[r*Ct+k],vv=max(4.,(tz+768)/(tn+64)),rh2[5],vu;
     if(md==2){vu=max(2.5,(rz+24*vv)/(ks+24));rh2[0]=.2*rh;rh2[1]=(rx+15*rh)/(ry+60);rh2[2]=(rx+30*rh)/(ry+120);rh2[3]=(rx+48*rh)/(ry+240);rh2[4]=rx/(ry+150);}
     else{D ch2=!hi.empty()?hi[k]:0;vu=max(2.5,(cz[k]+24*vv)/(n+24));rh2[0]=.25*ch2;rh2[1]=(cx[k]+14*ch2)/(cy[k]+50);rh2[2]=(cx[k]+28*ch2)/(cy[k]+100);rh2[3]=(cx[k]+50*ch2)/(cy[k]+200);rh2[4]=cx[k]/(cy[k]+120);}
     D wt[8];smw(lt,8,wt);
     R(e_,8){if(!e_)mc(pet[0],q0,120);else{int j_=e_-1;D r0_=rh2[TI[j_]],r2=min(.75,r0_*r0_),ve=max(1.5,vu*(1-r2)),l0=F(TS[j_]+(!j_&&md>2))/20.f*r0_*ax/ve,q_=j_?-.5*(F(TS[j_])/20.f)*r2/ve:0,em=-1e30,ex[15],ps_=0;
       R(j,15){D vj=j-7;em=max(em,ex[j]=cl(l0*vj+q_*vj*vj,-12.,12.));}R(j,15)ps_+=pet[e_][j]=q0[j]*Ex(ex[j]-em);D ip=1/max(ps_,1e-30);R(j,15)pet[e_][j]*=ip;}
      R(j,15)pf_[j]+=wt[e_]*pet[e_][j];}
    }
    D lg[15],pbm[15],ds_=bm.ds[fid];R(j,15)lg[j]=ds_*Lg(max(pf_[j],1e-9))+dl[j*4+i];smw(lg,15,pbm);
    hany[h]=1;int sy=hs[h].cd(k%chD,pbm,W[ro*C_+co]+7);
    int v=int(sy)-7,a=abs(v),s=v>0;W[ro*C_+co]=i8(v);
    if(ua){R(e_,8)lt[e_]+=Lg(max(pet[e_][sy],1e-9));D ax=am[r*Ct+k],va=v*ax,a2=ax*ax,v2=v*v,aa=Fa(ax);tz+=v2;tn++;cx[k]+=va;cy[k]+=a2;cz[k]+=v2;rx+=va;ry+=a2;rz+=v2;m1++;mx+=aa;my+=a;m2+=aa*aa;mxy+=aa*a;}
    if(a){R(j,10)lw[j]+=Lg(cl(s?p0[j]:1-p0[j],1e-6,1-1e-6));R(gi,6)lw[10+gi]+=Lg(cl(s?pg[a][gi]:1-pg[a][gi],1e-6,1-1e-6));cp[k]+=s;cn[k]++;r0+=s;rn++;}
    rh_[a]++;ch_[k*8+a]++;ctx.gl[b].up(a,16384);fm[b].up(a,8192);rs+=a;cc[k]+=a;T_+=a;N_++;rsw+=v;rsw2+=v*v;cw[k]+=v;c2[k]+=v*v;rsw_[r]+=v;rs2_[r]+=v*v;ks++;
   }
  }
  R(h,nch){if(!fid||fid==2)R(j,chD)(fid?ctx.qr:ctx.ur)[r*192+h*chD+j]=hs[h].x(0)[cDx+j];if(hany[h])hs[h].end();}
  if(ks){rl1[r]=D(rs)/ks;if(!tr_){S1++;Sx+=x1v[r];Sy+=rl1[r];S2+=x1v[r]*x1v[r];Sxy+=x1v[r]*rl1[r];}n++;}
 }
 if(ux&&n){
  auto&fa_=ctx.fa[fid],&fs_=ctx.fs[fid],&f2_=ctx.f2[fid];bool em=fa_.empty();if(em){fa_.resize(xd);fs_.resize(xd);f2_.resize(xd);}
  R(k,xd){D a_=tr_?rl1[k]:D(cc[k])/n,s_=tr_?rsw_[k]:cw[k],s2_=tr_?rs2_[k]:c2[k];fa_[k]=em?a_:.6*fa_[k]+.4*a_;fs_[k]=em?s_:.6*fs_[k]+.4*s_;f2_[k]=em?s2_:.6*f2_[k]+.4*s2_;}ctx.fn[fid]+=n;
 }
 if(fid<2){V<D>G(192*192);hs[0].tr[0].cov(P(G));if(!fid)ctx.G0=G;else{if(ctx.nd>0)R(i,192*192)G[i]+=.5*ctx.Gd[i];ctx.Gd=G;ctx.nd=.5*ctx.nd+1;}}
 if(!fid){V<F>s_(192,0);int Rnz=0;R(r,R_)if(nz[r]){Rnz++;R(c,192)s_[c]+=W[r*192+c];}if(Rnz){R(c,192)ctx.us[c]+=s_[c]/Rnz;ctx.un++;}}
 else if(fid==1){R(r,192){F sm=0;R(c,1024)sm+=W[r*1024+c];ctx.dr[r]=sm/1024;}}
}

// Adaptive Order-0 Weight Coding for ALL 3 Models
void code_w(u8*scb_,BMLP&bm,TF&mqa,TF&emb
#ifdef ENC_MODE
 ,V<i8>&q2b,V<i8>&q2m,V<i8>&q2e,V<i8>&q1a
#endif
){
 F scs[52];R(i,52){u16 h;mc(&h,scb_+i*2,2);scs[i]=F(b2(h));}
#ifndef ENC_MODE
 V<i8>q2b(7337,0),q2m(1908,0),q2e(984,0),q1a(525,0);
#endif
 aw(P(q2b),7337,15);aw(P(q2m),1908,15);aw(P(q2e),984,15);aw(P(q1a),525,31);
 int bsz[16]={11,66,528,772,2160,40,40,40,1600,40,1600,40,40,40,600,15};
 int si=0,i1=0;
 auto ld=[&](V<F>&W,int*szs,int nt,u32 m2,V<i8>&q2){
  int p=0,i2=0;R(t,nt){F s=scs[si++];R(i,szs[t])W[p++]=(((m2>>t)&1)?q2[i2++]:q1a[i1++])*s;}
 };
 ld(bm.W,bsz,16,0x451F,q2b);ld(mqa.W,mqa.szs,18,0x114C7,q2m);ld(emb.W,emb.szs,18,0x114C7,q2e);bm.iw();mqa.stw();emb.stw();
}

void cstrA(V<int>&sAs,BMLP&bm,TF&mqa,TF&emb,V<V<F>>&gr,bool z31=false){
 MK("pre")cbf16(sAs);MK("bf16A")cf32A();MK("f32A")BCtx ctx;int bi=0;V<u8>sk(N(es),0);
 R(li,4){int ti=I_(A_(ML[li],"value_projection.weight.q"));sk[ti]=1;bulk1(ctx,bm,bi++,ti,10,ML[li]);}MK("bulk10")
 R(li,4)sk[I_(A_(ML[li],"output_projection.weight.q"))]=1;
 cmqaO(mqa);MK("mqaO")
 R(tid,4){sk[I_(cat(ENM[tid],".weight.q"))]=1;cemb(tid,emb,gr,z31);MK(ENM[tid])}
 const char*sfs[10]={"mlp.up.weight.q","mlp.down.weight.q","attention.query_projection.weight.q","attention.key_projection.weight.q",
  "attention.value_projection.weight.q","attention.output_projection.weight.q","attention.forget_gate_projection.up.weight.q",
  "attention.forget_gate_projection.down.weight.q","attention.output_gate_projection.up.weight.q","attention.output_gate_projection.down.weight.q"};
 for(int ti:sAs){if(es[ti].dt||sk[ti])continue;const char*nm=es[ti].nm.c_str(),*sf=strchr(nm+7,'.')+1;int l=atoi(nm+7),fid=0;
  while(fid<10&&strcmp(sfs[fid],sf))fid++;bulk1(ctx,bm,bi++,ti,fid,l);MK(sf)}
}
void cstrR(V<int>&sRs,TF&mqa,TF&emb,V<V<F>>&gr,bool z31=false){MK("pre")cniR(sRs);MK("niR")cmqaKQ(mqa);MK("mqaKQ")for(int t=4;t<11;t++){cemb(t,emb,gr,z31);MK(ENM[t])}}
// ------------------------------------------------------------------ reforge entry points (were main())
struct Setup{V<Gr>gs;V<int>sAs,sRs;};
Setup setup(){
 es.clear();Setup s;s.gs=init_sg();auto&gs=s.gs;int ne=N(es);V<u8>isA(ne,0);
 for(auto&g:gs){isA[g.ky]=1;for(auto x:g.ra)isA[x.first]=1;for(auto x:g.ea)isA[x.first]=1;for(auto x:g.ca)isA[x.first]=1;}
 R(i,ne){S&n=es[i].nm;if(isA[i]&&N(n)>2&&!n.compare(N(n)-2,2,".q")){char sb[96];snprintf(sb,96,"%.*s.scale",N(n)-2,n.c_str());isA[I_(sb)]=1;}}
 R(i,ne)(isA[i]?s.sAs:s.sRs).pb(i);
 return s;
}
void release(){V<E>().swap(es);V<u16>().swap(gU);V<D>().swap(gM);gS=-1;rc=RC();}
const char W6M[8]={'R','F','T','F','W','V','6','A'};
}  // namespace

uint64_t w6_tensor_hash(const Container& c) {
  uint64_t h = 14695981039346656037ull;
  for (const Tensor& t : c.tensors)
    for (uint8_t b : t.data) {
      h ^= b;
      h *= 1099511628211ull;
    }
  return h;
}

#ifndef ENC_MODE
TF_COLD bool decode_w6(const uint8_t* src, size_t n, Container* out, std::string* err) {
  auto fail = [&](const char* m) {
    if (err) *err = m;
    return false;
  };
  if (n < 26 || memcmp(src, W6M, 7) || (src[7] != 'A' && src[7] != 'Z')) return fail("E206");
  bool z31 = (src[7] == 'Z');
  uint64_t h;
  u32 wl, nSA;
  mc(&h, src + 8, 8);
  mc(&wl, src + 18, 4);
  if (wl < 112 || 26ull + wl > n) return fail("E206");
  V<u8> wb(src + 22, src + 22 + wl);
  u8 *pp = (u8*)src + 22 + wl, *wp = P(wb);
  size_t pl = n - 22 - wl;
  mc(&nSA, pp, 4);
  if (4ull + nSA > pl) return fail("E206");
  bool ok = true;
  {
    Setup s = setup();
    TF mqa(12,4,24,24,8,1),emb(8,4,16,22,6,0);BMLP bm;
    rc.id(pp+4,int(nSA));code_w(wp,bm,mqa,emb);
    sr.init(wp+104,0,0);V<V<F>>gr(6);cstrA(s.sAs,bm,mqa,emb,gr,z31);
    auto SR=perm_dec(s.gs);size_t so=SR.size();SR.resize(so+(pl-4-nSA));mc(P(SR)+so,pp+4+nSA,pl-4-nSA);rc.id(P(SR),N(SR));cstrR(s.sRs,mqa,emb,gr,z31);
    out->tensors.assign(es.size(), Tensor());
    R(i, N(es)) {
      Tensor& t = out->tensors[i];
      t.name = es[i].nm;
      t.dtype = DType(es[i].dt);
      t.shape = es[i].sh;
      t.data = std::move(es[i].da);
    }
    release();
  }
  if (ok && w6_tensor_hash(*out) != h) return fail("E207");  // the decoded tensors are not the stored ones (float arithmetic differs?)
  return ok;
}
#else
bool decode_w6(const uint8_t*, size_t, Container*, std::string* err) {
  if (err) *err = "E206";  // (an encoder-only build)
  return false;
}
// Encoder (tools only: build this file with -DW6_ENC).  c: the tensors to store, in the file order
// of the shipped container; wb: side info w; qb: the 10,754 model bytes (q.bin); ndA/nfA: where the
// set-R part of w's stage-1 side info starts.  Returns 0 or the original's error code.
int encode_w6(const Container& c, const std::vector<uint8_t>& wb_, const std::vector<uint8_t>& qb, int ndA, int nfA,
              std::vector<uint8_t>* out) {
  Setup s=setup();auto&gs=s.gs;
  if (c.tensors.size() != es.size() || qb.size() != 10754 || wb_.size() < 112) return 2;
  R(i, N(es)) {
    const Tensor& t = c.tensors[i];
    int nb = (es[i].nm == "rope.sin" || es[i].nm == "rope.cos") ? 0 : es[i].num() * dsz(es[i].dt);
    if (t.name != es[i].nm || int(t.data.size()) != nb) return 3;
    es[i].da = t.data;
  }
  bool z31 = false;
  R(tid, 11) { E& e = T(cat(ENM[tid], ".weight.q")); i8* qp = e.i8p(); R(i, e.num()) if (qp[i] < -7 || qp[i] > 7) z31 = true; }
  V<u8> wb = wb_;
  TF mqa(12,4,24,24,8,1),emb(8,4,16,22,6,0);BMLP bm;
  V<i8>q2b(qb.begin(),qb.begin()+7337),q2m(qb.begin()+7337,qb.begin()+9245),q2e(qb.begin()+9245,qb.begin()+10229),q1a(qb.begin()+10229,qb.begin()+10754);
  u8*s1p=P(wb)+104;
  rc=RC();code_w(P(wb),bm,mqa,emb,q2b,q2m,q2e,q1a);
  V<V<F>>gr(6);R(t,4)gr[t]=cgram(T(cat(ENM[t],".weight.q")).i8p(),208,64);
  V<u8>SR,Xo;
  {rc=RC();sr.init(s1p,ndA,nfA);cstrR(s.sRs,mqa,emb,gr,z31);rc.fin();SR=rc.out;Xo.assign(SR.begin(),SR.begin()+KC);}
  perm_enc(gs,P(Xo));if(perm_dec(gs)!=Xo){release();return 6;}
  rc=RC();code_w(P(wb),bm,mqa,emb,q2b,q2m,q2e,q1a);
  sr.init(s1p,0,0);V<V<F>>gA(6);cstrA(s.sAs,bm,mqa,emb,gA,z31);rc.fin();
  if(sr.id!=ndA||sr.if_!=nfA){release();return 7;}
  // (w310: the hash of the tensors as the decoder hands them over: in the stored unit order, which carries S_R)
  u32 nSA=u32(N(rc.out)),wl=u32(N(wb));uint64_t h=14695981039346656037ull;for(auto&e:es)for(u8 b:e.da){h^=b;h*=1099511628211ull;}
  V<u8>&o=*out;o.assign(W6M,W6M+8);if(z31)o[7]='Z';
  o.insert(o.end(),(u8*)&h,(u8*)&h+8);o.pb(0);o.pb(0);o.insert(o.end(),(u8*)&wl,(u8*)&wl+4);o.insert(o.end(),B(wb));
  o.insert(o.end(),(u8*)&nSA,(u8*)&nSA+4);o.insert(o.end(),B(rc.out));o.insert(o.end(),SR.begin()+KC,SR.end());
  fprintf(stderr,"w6: S_A %u B, S_R %d B (tail %d B), p %u B, container %zu B\n",nSA,N(SR),N(SR)-KC,4+nSA+N(SR)-KC,o.size());
  release();
  return 0;
}
#endif

}  // namespace tf
