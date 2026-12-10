#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
extern "C" int balance(int n, int m, const double* c, const double* a,
                        const double* b, double eps, int limit, double tol,
                        double* p, double* f, double* g, double* residual) {
    if(n<1 || m<1 || !std::isfinite(eps) || eps<=0 || limit<1 || tol<=0) return -1;
    double sa=0,sb=0;
    for(int i=0;i<n;++i){if(!std::isfinite(a[i]) || a[i]<=0)return -1;sa+=a[i];}
    for(int j=0;j<m;++j){if(!std::isfinite(b[j]) || b[j]<=0)return -1;sb+=b[j];}
    if(!std::isfinite(sa) || !std::isfinite(sb) || std::abs(sa-sb)>1e-12*std::max(sa,sb))return -1;
    for(int k=0;k<n*m;++k)if(!std::isfinite(c[k]))return -1;
    std::fill(f,f+n,0);std::fill(g,g+m,0);
    auto lse=[&](bool row,int index) {
        double peak=-std::numeric_limits<double>::infinity();
        int count=row?m:n;
        for(int k=0;k<count;++k) {
            double v=row?(g[k]-c[index*m+k])/eps:(f[k]-c[k*m+index])/eps;
            peak=std::max(peak,v);
        }
        double mass=0;
        for(int k=0;k<count;++k) {
            double v=row?(g[k]-c[index*m+k])/eps:(f[k]-c[k*m+index])/eps;
            mass+=std::exp(v-peak);
        }
        return peak+std::log(mass);
    };
    for(int it=1;it<=limit;++it) {
        for(int i=0;i<n;++i)f[i]=eps*(std::log(a[i])-lse(true,i));
        for(int j=0;j<m;++j)g[j]=eps*(std::log(b[j])-lse(false,j));
        for(int i=0;i<n;++i)if(!std::isfinite(f[i]))return -2;
        for(int j=0;j<m;++j)if(!std::isfinite(g[j]))return -2;
        double shift=f[0];
        for(int i=0;i<n;++i)f[i]-=shift;
        for(int j=0;j<m;++j)g[j]+=shift;
        std::vector<double> rows(n),cols(m);
        for(int i=0;i<n;++i)for(int j=0;j<m;++j){
            double v=std::exp((f[i]+g[j]-c[i*m+j])/eps);
            if(!std::isfinite(v))return -2;
            p[i*m+j]=v;rows[i]+=v;cols[j]+=v;
        }
        *residual=0;
        for(int i=0;i<n;++i)*residual=std::max(*residual,std::abs(rows[i]-a[i]));
        for(int j=0;j<m;++j)*residual=std::max(*residual,std::abs(cols[j]-b[j]));
        if(!std::isfinite(*residual))return -2;
        if(*residual<=tol)return it;
    }
    return 0;
}
