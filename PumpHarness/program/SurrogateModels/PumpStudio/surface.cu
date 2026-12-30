// CUDA double precision geometry for the 3 mm band, cylindrical tensor product grid.
struct V { double x,y,z; };
__device__ V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
__device__ V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
__device__ V operator*(V a,double s){return {a.x*s,a.y*s,a.z*s};}
__device__ double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ double norm2(V a){return dot(a,a);}
__device__ V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
__device__ double edge(V p,V a,V b){
 V e=b-a; double f=fmin(1.,fmax(0.,dot(p-a,e)/fmax(norm2(e),1e-30)));
 return norm2(p-(a+e*f));
}
__device__ double dist2(V p,V a,V b,V c){
 V x=b-a,y=c-a,n=cross(x,y);double n2=norm2(n),s=dot(p-a,n);
 V q=p-n*(s/fmax(n2,1e-30))-a;
 double xx=dot(x,x),xy=dot(x,y),yy=dot(y,y),u=dot(q,x),v=dot(q,y),det=fmax(1.e-30,xx*yy-xy*xy);
 double l=(yy*u-xy*v)/det,r=(xx*v-xy*u)/det;
 double plane=(l>=0. && r>=0. && l+r<=1. && n2>1.e-30)?s*s/n2:1.e10;
 return fmin(plane,fmin(edge(p,a,b),fmin(edge(p,b,c),edge(p,c,a))));
}
// A triangle's circumscribing ball expanded by d bounds every point within d.
// Full periodic copies are supplied, so no angular wrap occurs in this sector.
extern "C" __global__ void band(const V* tri,const V* grid,double *out,const double *info){
 int i=blockIdx.x;
 V a=tri[3*i],b=tri[3*i+1],c=tri[3*i+2],m=(a+b+c)*(1./3.);
 double radius=info[0]+sqrt(fmax(norm2(a-m),fmax(norm2(b-m),norm2(c-m))))+1e-12;
 double r=hypot(m.x,m.y),t=atan2(m.y,m.x),dt=asin(fmin(radius/r,1.));
 int nr=(int)info[1],nt=(int)info[2],nz=(int)info[3];
 int l=max(0,(int)ceil((r-radius-info[4])/info[5])),h=min(nr-1,(int)floor((r+radius-info[4])/info[5]));
 int j0=max(0,(int)ceil((t-dt)/info[6])),j1=min(nt-1,(int)floor((t+dt)/info[6]));
 int k0=max(0,(int)ceil((m.z-radius-info[7])/info[8])),k1=min(nz-1,(int)floor((m.z+radius-info[7])/info[8]));
 if(j0>j1||l>h||k0>k1)return;
 int nt1=j1-j0+1,nz1=k1-k0+1;
 for(int j=threadIdx.x;j<nt1*nz1*(h-l+1);j+=blockDim.x){
  int idx=((l+j/(nt1*nz1))*nt+j0+j/nz1%nt1)*nz+k0+j%nz1;
  V p=grid[idx];if(norm2(p-m)>radius*radius)continue;
  double val=dist2(p,a,b,c);
  if(val<=info[0]*info[0])atomicMin((unsigned long long*)(out+idx),(unsigned long long)__double_as_longlong(val));
 }
}
__device__ double interp(const double* f,int j,int n,double a,double b){
 return (1-a)*((1-b)*f[j]+b*f[j+1])+a*((1-b)*f[j+n]+b*f[j+n+1]);
}
extern "C" __global__ void sides(const V* p,const V* dx,const V* normal,const double* params,
 const double *le,const double* lo,const double* hi,unsigned char *valid){
 int z=blockIdx.x*blockDim.x+threadIdx.x;if(z>=(int)params[0])return;
 int i=z/64;V d=dx[z];valid[z]=0;if(dot(normal[i],d)<-1e-10)return;
 int nr=(int)params[1],nt=(int)params[2];
 for(int j=1;j<=3;j++){
  V q=p[i]+d*(.25*j);double r=hypot(q.x,q.y),u=(r-params[3])*params[4];
  if(u<0.||u>nr-1)continue;
  int l=min(nr-2,(int)u);double a=u-l;
  double theta=atan2(q.y,q.x)-(le[l]+a*(le[l+1]-le[l]));
  double v=(theta-floor(theta/params[5])*params[5])/params[6]*(nt-1);
  if(v<0.||v>nt-1)continue;
  int k=min(nt-2,(int)v),idx=l*nt+k;double b=v-k;
  if(q.z>interp(lo,idx,nt,a,b)+1e-10 && q.z<interp(hi,idx,nt,a,b)-1e-10)return;
 }
 valid[z]=1;
}

