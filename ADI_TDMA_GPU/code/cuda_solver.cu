// CUDA Toolkit NVRTC translation unit. No host compiler or third-party GPU package.
// One thread owns one Thomas line. Cooperative launch provides safe grid barriers.
// MULTI=0 retains the original single-block backend for matched measurements.
#if MULTI
#include <cooperative_groups.h>
__device__ double blockReduction[GRID_BLOCKS + 1];
#endif
// NVRTC supplies CUDA math builtins without the host CRT headers.
#define INFINITY (__longlong_as_double(0x7ff0000000000000LL))
#define CELLS ((NX + 2) * (NY + 2))
#define STRIDE (NX + 2)
// Mesh geometry lives in one device buffer: row a (a = G_*) of length GL, built
// on the host by run_cuda.py (same stretching law as cavity_mesh.hpp on the CPU).
#define GEO(a,idx) geom[(a)*GL+(idx)]
enum { U, V, P, US, VS, PP, DU, DV, HALF, UBASE = 9, VBASE = 20, PBASE = 31 };
// STAGE_EVENT: set when gamma advances; the batch then stops so the host can
// reset Anderson history at the same iteration as the CPU version.
// EVAL_MOM/EVAL_CONT: steady residuals of the current fields (evaluate kernel).
enum { ITER, STAGE, GAMMA, MOM, CONT, PRED, PREL, PSW, ERROR, DONE,
       SHIFTU, SHIFTV, SHIFTP, PCYCLES, MLINES, PLINES, RESIDUAL_GAMMA, STAGE_EVENT,
       EVAL_MOM, EVAL_CONT, NSTATS };
struct Box { int i0, i1, j0, j1; };
struct Eq {
    double *xl, *xd, *xu, *xi, *xr, *yl, *yd, *yu, *yi, *yr, *rhs;
    Box b;
};
struct A { double e, w, n, s, diagonal, source; };
__device__ int cellThread() { return blockIdx.x*blockDim.x+threadIdx.x; }
__device__ int cellStride() { return gridDim.x*blockDim.x; }
__device__ int lineThread() {
#if MULTI
    return threadIdx.x<LINE_LANES ? blockIdx.x*LINE_LANES+threadIdx.x : NX+NY+2;
#else
    return threadIdx.x;
#endif
}
__device__ int lineStride() {
#if MULTI
    return gridDim.x*LINE_LANES;
#else
    return blockDim.x;
#endif
}
__device__ void syncGrid() {
#if MULTI
    cooperative_groups::this_grid().sync();
#else
    __syncthreads();
#endif
}
__device__ double* field(double* a, int n) { return a + (long long)n * CELLS; }
__device__ Eq equation(double* a, int base, Box b) {
    return {field(a,base),field(a,base+1),field(a,base+2),field(a,base+3),
            field(a,base+4),field(a,base+5),field(a,base+6),field(a,base+7),
            field(a,base+8),field(a,base+9),field(a,base+10),b};
}
__device__ void fail(double* s) {
    atomicExch((unsigned long long*)(s + ERROR), __double_as_longlong(1.0));
}
__device__ double checkedAbs(double x) { return isfinite(x) ? fabs(x) : INFINITY; }
__device__ double reduceMax(double x, double* scratch) {
#if MULTI
    // Warp -> block -> grid. All blocks are resident under cooperative launch.
    int lane=threadIdx.x&31, warp=threadIdx.x/32;
    for (int d=16;d;d/=2) x=fmax(x,__shfl_down_sync(0xffffffff,x,d));
    if (lane==0) scratch[warp]=x;
    __syncthreads();
    if (warp==0) {
        x=lane<blockDim.x/32 ? scratch[lane] : -INFINITY;
        for (int d=16;d;d/=2) x=fmax(x,__shfl_down_sync(0xffffffff,x,d));
        if (lane==0) blockReduction[blockIdx.x]=x;
    }
    syncGrid();
    if (cellThread()==0) {
        double maximum=-INFINITY;
        for (int b=0;b<GRID_BLOCKS;++b) maximum=fmax(maximum,blockReduction[b]);
        blockReduction[GRID_BLOCKS]=maximum;
    }
    syncGrid();
    // The next result cannot be published until every thread enters its barrier.
    return ((volatile double*)blockReduction)[GRID_BLOCKS];
#else
    scratch[threadIdx.x] = x;
    __syncthreads();
    for (int d = blockDim.x / 2; d; d /= 2) {
        if (threadIdx.x < d) scratch[threadIdx.x] = fmax(scratch[threadIdx.x], scratch[threadIdx.x+d]);
        __syncthreads();
    }
    double result = scratch[0];
    __syncthreads(); // Every reader must finish before the next reduction.
    return result;
#endif
}
__device__ double reduceMin(double x, double* scratch) {
    return -reduceMax(-x, scratch);
}
// Nonuniform-mesh deferred correction, identical to the CPU deferredFace:
// node/face are the node and face coordinates along this face's axis.
__device__ double deferred(const double* q, int j, int i, int dj, int di,
                          double f, int lastJ, int lastI,
                          const double* node, const double* face) {
    if (f == 0.0) return 0.0;
    int sign = f > 0.0 ? 1 : -1;
    int uj = f > 0.0 ? j : j+dj, ui = f > 0.0 ? i : i+di;
#if CDS
    // Linear interpolation between the two adjacent nodes, written as a deferred
    // correction to upwind; no second upstream node, so no boundary fallback.
    {
        int k0 = dj != 0 ? j : i, k1 = dj != 0 ? j+dj : i+di;
        int ku = f > 0.0 ? k0 : k1;
        double fraction = fabs(face[k0 < k1 ? k0 : k1]-node[ku])/fabs(node[k1]-node[k0]);
        double down = f > 0.0 ? q[(j+dj)*STRIDE+i+di]-q[j*STRIDE+i]
                              : q[j*STRIDE+i]-q[(j+dj)*STRIDE+i+di];
        return -f*fraction*down;
    }
#endif
    int jj = uj-sign*dj, ii = ui-sign*di;
    if (jj < 1 || jj > lastJ || ii < 1 || ii > lastI) return 0.0;
    double upwind = q[uj*STRIDE+ui];
    double up = upwind-q[jj*STRIDE+ii];
    double down = q[(uj+sign*dj)*STRIDE+ui+sign*di]-upwind;
    int step = dj != 0 ? dj : di;
    int pU = dj != 0 ? uj : ui;
    int pLow = dj != 0 ? (j < j+dj ? j : j+dj) : (i < i+di ? i : i+di);
    double d1 = fabs(node[pU]-node[pU-sign*step]);
    double d2 = fabs(node[pU+sign*step]-node[pU]);
    double df = fabs(face[pLow]-node[pU]);
#if QUICK
    double wDown = df/d2 + df*(df-d2)/(d2*(d1+d2));
    double wUp = -df*(df-d2)/(d1*(d1+d2));
    return -f*(wDown*down+wUp*up);
#else
    if ((up <= 0.0 && down >= 0.0) || (up >= 0.0 && down <= 0.0)) return 0.0;
    double sl = up/d1, sr = down/d2;
    return -f*df*copysign(fmin(fabs(sl),fabs(sr)),sl);
#endif
}
// Mirrors assembleMomentum on the CPU: dyp/dxp are cell widths, spanX/spanY the
// distances between neighboring centers, and the face fluxes use the same
// half-sum rules as the CPU (v-fluxes across the u-CV are width-weighted).
__device__ A coefficients(const double* u, const double* v, const double* geom, int c,
                          int j, int i, double gamma) {
    int k=j*STRIDE+i;
    const double dxi=GEO(G_DXP,i), dxw=GEO(G_DXP,i-1);
    const double dyj=GEO(G_DYP,j), dys=GEO(G_DYP,j-1);
    double fe,fw,fn,fs,De,Dw,Dn,Ds;
    const double *nodeX,*faceX,*nodeY,*faceY;
    if (c == 0) {
        fe=0.5*(u[k]+u[k+1])*dyj; fw=0.5*(u[k-1]+u[k])*dyj;
        fn=0.5*(v[k+STRIDE-1]*dxw+v[k+STRIDE]*dxi);
        fs=0.5*(v[k-1]*dxw+v[k]*dxi);
        De=dyj/dxi; Dw=dyj/dxw;
        Dn=GEO(G_SPANX,i-1)/GEO(G_SPANY,j); Ds=GEO(G_SPANX,i-1)/GEO(G_SPANY,j-1);
        nodeX=geom+G_UXN*GL; faceX=geom+G_UXF*GL; nodeY=geom+G_UYN*GL; faceY=geom+G_UYF*GL;
    } else {
        fe=0.5*(u[k-STRIDE+1]*dys+u[k+1]*dyj);
        fw=0.5*(u[k-STRIDE]*dys+u[k]*dyj);
        fn=0.5*(v[k]+v[k+STRIDE])*dxi; fs=0.5*(v[k-STRIDE]+v[k])*dxi;
        De=GEO(G_SPANY,j-1)/GEO(G_SPANX,i); Dw=GEO(G_SPANY,j-1)/GEO(G_SPANX,i-1);
        Dn=dxi/dyj; Ds=dxi/dys;
        nodeX=geom+G_VXN*GL; faceX=geom+G_VXF*GL; nodeY=geom+G_VYN*GL; faceY=geom+G_VYF*GL;
    }
    A a;
    a.e=De+fmax(-fe,0.0); a.w=Dw+fmax(fw,0.0);
    a.n=Dn+fmax(-fn,0.0); a.s=Ds+fmax(fs,0.0);
    a.diagonal=a.e+a.w+a.n+a.s+(fe-fw+fn-fs);
    const double* q=c == 0 ? u : v;
    a.source=gamma == 0.0 ? 0.0 : gamma*(
        deferred(q,j,i,0,1,fe,NY+c,NX+1-c,nodeX,faceX)+deferred(q,j,i,0,-1,-fw,NY+c,NX+1-c,nodeX,faceX)
       +deferred(q,j,i,1,0,fn,NY+c,NX+1-c,nodeY,faceY)+deferred(q,j,i,-1,0,-fs,NY+c,NX+1-c,nodeY,faceY));
    return a;
}
__device__ void boundary(double* u, double* v) {
    for (int j=1+cellThread();j<=NY;j+=cellStride()) {
        u[j*STRIDE+1]=u[j*STRIDE+NX+1]=0.0;
        v[j*STRIDE]=-v[j*STRIDE+1]; v[j*STRIDE+NX+1]=-v[j*STRIDE+NX];
    }
    syncGrid();
    for (int i=1+cellThread();i<=NX;i+=cellStride()) {
        v[STRIDE+i]=v[(NY+1)*STRIDE+i]=0.0;
        u[i]=-u[STRIDE+i]; u[(NY+1)*STRIDE+i]=2.0*LID-u[NY*STRIDE+i];
    }
    syncGrid();
}
__device__ void factor(Eq e, double shift, double* stats) {
    if (!(shift>0.0) || !isfinite(shift)) fail(stats);
    for (int j=e.b.j0+lineThread();j<=e.b.j1;j+=lineStride()) {
        double previous=0.0;
        for (int i=e.b.i0;i<=e.b.i1;++i) {
            int k=j*STRIDE+i;
            double pivot=e.xd[k]+shift-e.xl[k]*previous;
            if (!(pivot>0.0) || !isfinite(pivot)) { fail(stats); pivot=1.0; }
            e.xi[k]=1.0/pivot; e.xr[k]=i<e.b.i1 ? e.xu[k]*e.xi[k] : 0.0;
            previous=e.xr[k];
        }
    }
    for (int i=e.b.i0+lineThread();i<=e.b.i1;i+=lineStride()) {
        double previous=0.0;
        for (int j=e.b.j0;j<=e.b.j1;++j) {
            int k=j*STRIDE+i;
            double pivot=e.yd[k]+shift-e.yl[k]*previous;
            if (!(pivot>0.0) || !isfinite(pivot)) { fail(stats); pivot=1.0; }
            e.yi[k]=1.0/pivot; e.yr[k]=j<e.b.j1 ? e.yu[k]*e.yi[k] : 0.0;
            previous=e.yr[k];
        }
    }
    syncGrid();
}
__device__ void cycle(Eq e, double* q, double* half, double shift) {
    for (int j=e.b.j0+lineThread();j<=e.b.j1;j+=lineStride()) {
        double previous=0.0;
        for (int i=e.b.i0;i<=e.b.i1;++i) {
            int k=j*STRIDE+i;
            double rhs=e.rhs[k]+(shift-e.yd[k])*q[k]+e.yl[k]*q[k-STRIDE]+e.yu[k]*q[k+STRIDE];
            half[k]=(rhs+e.xl[k]*previous)*e.xi[k]; previous=half[k];
        }
        double next=0.0;
        for (int i=e.b.i1;i>=e.b.i0;--i) {
            int k=j*STRIDE+i; half[k]+=e.xr[k]*next; next=half[k];
        }
    }
    syncGrid();
    for (int i=e.b.i0+lineThread();i<=e.b.i1;i+=lineStride()) {
        double previous=0.0;
        for (int j=e.b.j0;j<=e.b.j1;++j) {
            int k=j*STRIDE+i;
            double rhs=e.rhs[k]+(shift-e.xd[k])*half[k]+e.xl[k]*half[k-1]+e.xu[k]*half[k+1];
            q[k]=(rhs+e.yl[k]*previous)*e.yi[k]; previous=q[k];
        }
        double next=0.0;
        for (int j=e.b.j1;j>=e.b.j0;--j) {
            int k=j*STRIDE+i; q[k]+=e.yr[k]*next; next=q[k];
        }
    }
    syncGrid();
}
// Steady residuals of the original (unsplit, unrelaxed) equations for the
// current fields and current gamma. Shared by iterate's check and evaluate.
__device__ void residualPass(const double* u, const double* v, const double* p, const double* geom,
                             double gamma, double* scratch, double& momentum, double& continuity) {
    continuity=0.0; momentum=0.0;
    for (int t=cellThread();t<NX*NY;t+=cellStride()) {
        int j=1+t/NX,i=1+t%NX,k=j*STRIDE+i;
        continuity=fmax(continuity,checkedAbs((u[k+1]-u[k])*GEO(G_DYP,j)+(v[k+STRIDE]-v[k])*GEO(G_DXP,i)));
        for (int c=0;c<2;++c) {
            if ((c==0 && i<2)||(c==1 && j<2)) continue;
            A a=coefficients(u,v,geom,c,j,i,gamma);
            const double* q=c==0 ? u : v;
            double area=c==0 ? GEO(G_DYP,j) : GEO(G_DXP,i);
            double source=-(p[k]-p[k-(c==0 ? 1 : STRIDE)])*area+a.source;
            double r=a.e*q[k+1]+a.w*q[k-1]+a.n*q[k+STRIDE]+a.s*q[k-STRIDE]+source-a.diagonal*q[k];
            momentum=fmax(momentum,checkedAbs(r));
        }
    }
    momentum=reduceMax(momentum,scratch); continuity=reduceMax(continuity,scratch);
}
extern "C" __global__ void initialize(double* arena, double* stats) {
    if (cellThread()==0) stats[GAMMA]=CONTINUATION ? 0.0 : FIXED_GAMMA;
    boundary(field(arena,U),field(arena,V));
}
// Re-apply wall/ghost conditions after the host has written a new state.
extern "C" __global__ void applyBoundary(double* arena) {
    boundary(field(arena,U),field(arena,V));
}
// Residuals of the current u, v, p at the current gamma; no state is modified.
extern "C" __global__ void evaluate(double* arena, double* stats, const double* geom) {
    __shared__ double scratch[BLOCK_THREADS];
    double m=0.0,c=0.0;
    residualPass(field(arena,U),field(arena,V),field(arena,P),geom,stats[GAMMA],scratch,m,c);
    if (cellThread()==0) { stats[EVAL_MOM]=m; stats[EVAL_CONT]=c; }
}
extern "C" __global__ void iterate(double* arena, double* stats, const double* geom, int count) {
    __shared__ double scratch[BLOCK_THREADS];
    __shared__ double gauge;
    double *u=field(arena,U),*v=field(arena,V),*p=field(arena,P);
    double *us=field(arena,US),*vs=field(arena,VS),*pp=field(arena,PP);
    double *du=field(arena,DU),*dv=field(arena,DV),*half=field(arena,HALF);
    Eq ue=equation(arena,UBASE,{2,NX,1,NY});
    Eq ve=equation(arena,VBASE,{1,NX,2,NY});
    Eq pe=equation(arena,PBASE,{1,NX,1,NY});
    if (threadIdx.x==0) {
        unsigned sm;
        asm("mov.u32 %0, %%smid;" : "=r"(sm));
        stats[NSTATS+blockIdx.x]=sm;
    }
    if (cellThread()==0) stats[STAGE_EVENT]=0.0;
    for (int outer=0;outer<count;++outer) {
        if (stats[DONE] || stats[ERROR] || stats[ITER]>=MAX_ITERATIONS) break;
        for (int k=cellThread();k<CELLS;k+=cellStride()) { us[k]=u[k]; vs[k]=v[k]; pp[k]=0.0; }
        syncGrid();
        for (int c=0;c<2;++c) {
            Eq e=c==0 ? ue : ve;
            double* d=c==0 ? du : dv;
            const double* q=c==0 ? u : v;
            double bound=0.0;
            int width=e.b.i1-e.b.i0+1, n=width*(e.b.j1-e.b.j0+1);
            for (int t=cellThread();t<n;t+=cellStride()) {
                int j=e.b.j0+t/width,i=e.b.i0+t%width,k=j*STRIDE+i;
                double area=c==0 ? GEO(G_DYP,j) : GEO(G_DXP,i);
                A a=coefficients(u,v,geom,c,j,i,stats[GAMMA]);
                double relaxed=a.diagonal/ALPHA_U;
                if (!(relaxed>0.0) || !isfinite(relaxed)) fail(stats);
                d[k]=area/relaxed;
                double source=-(p[k]-p[k-(c==0 ? 1 : STRIDE)])*area+a.source;
                e.rhs[k]=source+(1.0-ALPHA_U)*relaxed*q[k];
                double extra=0.5*(relaxed-(a.w+a.e+a.s+a.n));
                e.xd[k]=a.w+a.e+extra; e.yd[k]=a.s+a.n+extra;
                e.xl[k]=i>e.b.i0 ? a.w : 0.0; e.xu[k]=i<e.b.i1 ? a.e : 0.0;
                e.yl[k]=j>e.b.j0 ? a.s : 0.0; e.yu[k]=j<e.b.j1 ? a.n : 0.0;
                if (c==0) {
                    if (j==e.b.j0) e.yd[k]+=a.s;
                    if (j==e.b.j1) { e.yd[k]+=a.n; e.rhs[k]+=2.0*LID*a.n; }
                } else {
                    if (i==e.b.i0) e.xd[k]+=a.w;
                    if (i==e.b.i1) e.xd[k]+=a.e;
                }
                bound=fmax(bound,fmax(checkedAbs(e.xd[k])+e.xl[k]+e.xu[k],
                                     checkedAbs(e.yd[k])+e.yl[k]+e.yu[k]));
            }
            double shift=0.5*reduceMax(bound,scratch);
            if (cellThread()==0) stats[SHIFTU+c]=shift;
            factor(e,shift,stats);
        }
        for (int sweep=0;sweep<MOMENTUM_SWEEPS;++sweep) {
            cycle(ue,us,half,stats[SHIFTU]); cycle(ve,vs,half,stats[SHIFTV]);
        }
        double predicted=0.0,minX=INFINITY,minY=INFINITY,bound=0.0;
        for (int t=cellThread();t<NX*NY;t+=cellStride()) {
            int j=1+t/NX,i=1+t%NX,k=j*STRIDE+i;
            const double dyj=GEO(G_DYP,j), dxi=GEO(G_DXP,i);
            pe.rhs[k]=-((us[k+1]-us[k])*dyj+(vs[k+STRIDE]-vs[k])*dxi);
            predicted=fmax(predicted,checkedAbs(pe.rhs[k]));
            double w=du[k]*dyj,e=du[k+1]*dyj,s=dv[k]*dxi,n=dv[k+STRIDE]*dxi;
            pe.xl[k]=w;pe.xu[k]=e;pe.xd[k]=w+e;
            pe.yl[k]=s;pe.yu[k]=n;pe.yd[k]=s+n;
            if (i<NX) minX=fmin(minX,e);
            if (j<NY) minY=fmin(minY,n);
            bound=fmax(bound,fmax(2.0*(w+e),2.0*(s+n)));
        }
        predicted=reduceMax(predicted,scratch);
        minX=reduceMin(minX,scratch);minY=reduceMin(minY,scratch);bound=reduceMax(bound,scratch);
        if (cellThread()==0) {
            stats[PRED]=predicted;stats[PREL]=0.0;stats[PSW]=0.0;
            if (!isfinite(predicted)) fail(stats);
        }
        syncGrid();
        if (predicted>0.0 && isfinite(predicted)) {
            double sx=sin(0.5*3.14159265358979323846/NX),sy=sin(0.5*3.14159265358979323846/NY);
            double shift=sqrt(4.0*fmin(minX*sx*sx,minY*sy*sy))*sqrt(bound);
            if (cellThread()==0) stats[SHIFTP]=shift;
            factor(pe,shift,stats);
            for (int sweep=0;sweep<PRESSURE_SWEEPS;++sweep) {
                cycle(pe,pp,half,shift);
#if MULTI
                // Evaluate the projected residual without first overwriting pp.
                // The reduction barrier protects every neighbor read, then the
                // projection and scalar updates share a single grid barrier.
                double offset=pp[STRIDE+1],maximum=0.0;
                for (int t=cellThread();t<NX*NY;t+=cellStride()) {
                    int k=(1+t/NX)*STRIDE+1+t%NX;
                    double center=pp[k]-offset;
                    double r=pe.xl[k]*(center-(pp[k-1]-offset))+pe.xu[k]*(center-(pp[k+1]-offset))
                            +pe.yl[k]*(center-(pp[k-STRIDE]-offset))+pe.yu[k]*(center-(pp[k+STRIDE]-offset))-pe.rhs[k];
                    maximum=fmax(maximum,checkedAbs(r));
                }
                double relative=reduceMax(maximum,scratch)/predicted;
                for (int t=cellThread();t<NX*NY;t+=cellStride()) {
                    int k=(1+t/NX)*STRIDE+1+t%NX;pp[k]-=offset;
                }
#else
                if (threadIdx.x==0) gauge=pp[STRIDE+1];
                syncGrid();
                for (int t=cellThread();t<NX*NY;t+=cellStride()) {
                    int k=(1+t/NX)*STRIDE+1+t%NX;pp[k]-=gauge;
                }
                syncGrid();
                double maximum=0.0;
                for (int t=cellThread();t<NX*NY;t+=cellStride()) {
                    int k=(1+t/NX)*STRIDE+1+t%NX;
                    double r=pe.xl[k]*(pp[k]-pp[k-1])+pe.xu[k]*(pp[k]-pp[k+1])
                            +pe.yl[k]*(pp[k]-pp[k-STRIDE])+pe.yu[k]*(pp[k]-pp[k+STRIDE])-pe.rhs[k];
                    maximum=fmax(maximum,checkedAbs(r));
                }
                double relative=reduceMax(maximum,scratch)/predicted;
#endif
                if (cellThread()==0) { stats[PSW]=sweep+1;stats[PREL]=relative; }
                syncGrid();
                if (relative<0.005) break;
            }
        }
        for (int t=cellThread();t<NX*NY;t+=cellStride()) {
            int j=1+t/NX,i=1+t%NX,k=j*STRIDE+i;
            p[k]+=ALPHA_P*pp[k];
            if (i>=2) u[k]=us[k]-du[k]*(pp[k]-pp[k-1]);
            if (j>=2) v[k]=vs[k]-dv[k]*(pp[k]-pp[k-STRIDE]);
        }
        syncGrid();
        boundary(u,v);
        double continuity=0.0,momentum=0.0;
        residualPass(u,v,p,geom,stats[GAMMA],scratch,momentum,continuity);
        if (cellThread()==0) {
            stats[ITER]+=1.0;stats[MOM]=momentum;stats[CONT]=continuity;
            stats[RESIDUAL_GAMMA]=stats[GAMMA];
            stats[PCYCLES]+=stats[PSW];stats[PLINES]+=stats[PSW]*(NX+NY);
            stats[MLINES]+=MOMENTUM_SWEEPS*(2*NX+2*NY-2);
            if (!isfinite(momentum)||!isfinite(continuity)||!isfinite(stats[PREL])) fail(stats);
            bool finalStage=!CONTINUATION || stats[STAGE]>=4;
            double tolerance=finalStage ? TOLERANCE : STAGE_TOLERANCE;
            if (momentum<tolerance && continuity<tolerance && !stats[ERROR]) {
                if (finalStage) stats[DONE]=1.0;
                else { stats[STAGE]+=1.0;stats[GAMMA]=0.25*stats[STAGE];stats[STAGE_EVENT]=1.0; }
            }
        }
        syncGrid();
        if (stats[STAGE_EVENT]) break; // Return to the host at the stage change.
    }
}
