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

// Cross-holder global coupling: one source shard's local side of a single
// global Sinkhorn sweep.  d is the UNSCALED squared-distance matrix for the
// local sources (nh rows) against the shared m targets; the scaled cost is
// scale*d, matching masslab.evaluate's cost scale exp(theta).
//
// Phase A+B-local, mirroring balance() lines 30-31 for this shard only:
//   f[i]      = eps*(log a[i] - LSE_j((g[j]-c[i,j])/eps))
//   lse_col[j] = LSE_{i in shard}((f[i]-c[i,j])/eps)
// The coordinator combines the per-shard lse_col vectors into the global
// target update and owns the gauge anchor f[global source 0].
extern "C" int holder_phase(int nh, int m, const double* d, const double* a,
                           const double* g, double eps, double scale,
                           double* f, double* lse_col,
                           double* anchor_f, int anchor_pos) {
    if(nh<0 || m<1 || !std::isfinite(eps) || eps<=0 || !std::isfinite(scale)) return -1;
    for(int i=0;i<nh;++i) if(!std::isfinite(a[i]) || a[i]<=0) return -1;
    for(int j=0;j<m;++j) if(!std::isfinite(g[j])) return -1;
    for(int k=0;k<nh*m;++k) if(!std::isfinite(d[k])) return -1;
    auto cost=[&](int i,int j){ return scale*d[i*m+j]; };
    auto lse_row=[&](int i) {
        double peak=-std::numeric_limits<double>::infinity();
        for(int j=0;j<m;++j){
            double v=(g[j]-cost(i,j))/eps;
            peak=std::max(peak,v);
        }
        double mass=0;
        for(int j=0;j<m;++j){
            double v=(g[j]-cost(i,j))/eps;
            mass+=std::exp(v-peak);
        }
        return peak+std::log(mass);
    };
    for(int i=0;i<nh;++i){
        f[i]=eps*(std::log(a[i])-lse_row(i));
        if(!std::isfinite(f[i])) return -2;
    }
    for(int j=0;j<m;++j){
        if(nh==0){ lse_col[j]=-std::numeric_limits<double>::infinity(); continue; }
        double peak=-std::numeric_limits<double>::infinity();
        for(int i=0;i<nh;++i){
            double v=(f[i]-cost(i,j))/eps;
            peak=std::max(peak,v);
        }
        double mass=0;
        for(int i=0;i<nh;++i){
            double v=(f[i]-cost(i,j))/eps;
            mass+=std::exp(v-peak);
        }
        double value=peak+std::log(mass);
        if(!std::isfinite(value)) return -2;
        lse_col[j]=value;
    }
    if(anchor_f){
        if(anchor_pos<0 || anchor_pos>=nh) return -1;
        *anchor_f=f[anchor_pos];
    }
    return 0;
}

// Build this shard's coupling rows with the gauge-normalised potentials,
// exactly as balance() lines 34-45: fs=f_raw-shift, gs=g_shift
// (= g_raw+shift), p=exp((fs+gs-c)/eps).  Reports the local row residual,
// the local target column masses and the scale-weighted gradient
// contribution sum(scale*d*p).  Optionally writes the local plan rows.
extern "C" int holder_assess(int nh, int m, const double* d, const double* a,
                             const double* f_raw, const double* g_shift,
                             double shift, double eps, double scale,
                             int want_plan, double* p_out,
                             double* cols, double* row_res, double* grad) {
    if(nh<0 || m<1 || !std::isfinite(eps) || eps<=0 || !std::isfinite(scale)
       || !std::isfinite(shift)) return -1;
    for(int j=0;j<m;++j) if(!std::isfinite(g_shift[j])) return -1;
    for(int i=0;i<nh;++i) if(!std::isfinite(a[i]) || a[i]<=0) return -1;
    for(int k=0;k<nh*m;++k) if(!std::isfinite(d[k])) return -1;
    std::vector<double> local_cols(m,0.0);
    double rr=0.0, gr=0.0;
    for(int i=0;i<nh;++i){
        double fs=f_raw[i]-shift;
        double row_sum=0.0;
        for(int j=0;j<m;++j){
            double c=scale*d[i*m+j];
            double v=(fs+g_shift[j]-c)/eps;
            double pv=std::exp(v);
            if(!std::isfinite(pv)) return -2;
            if(want_plan && p_out) p_out[i*m+j]=pv;
            row_sum+=pv;
            local_cols[j]+=pv;
            gr+=c*pv;
        }
        double err=std::abs(row_sum-a[i]);
        if(err>rr) rr=err;
    }
    for(int j=0;j<m;++j) cols[j]=local_cols[j];
    *row_res=rr;
    *grad=gr;
    if(!std::isfinite(rr) || !std::isfinite(gr)) return -2;
    return 0;
}
