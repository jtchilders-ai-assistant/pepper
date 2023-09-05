#ifndef PEPPER_T_CHANNEL_KERNEL_H
#define PEPPER_T_CHANNEL_KERNEL_H

#include "cuda_utilities.h"
#include "device_event_data.cuh"
#include "event_data.h"
#include "kernel_macros.h"
#include "math.h"
#include "vec3.h"
#include "vec4.h"
#include <random>

CUDA_CALLABLE
double save_pow(double base, double power) {
  // this is certainly not ideal
  if(base<1e-7)
    return 0.;
  else
    return pow(base,power);
}

CUDA_CALLABLE
double PeakedDist(double a,double cn,double cxm,double cxp,int k,double ran)
{
  double ce(1.-cn);
  double ret;
  if (ce!=0.)
    ret = k*(save_pow(ran*save_pow(a+k*cxp,ce)+(1.-ran)*save_pow(a+k*cxm,ce),1/ce)-a);
  else
    ret = k*((a+k*cxm)*save_pow((a+k*cxp)/(a+k*cxm),ran)-a);
  return ret;
}

CUDA_CALLABLE
double PeakedWeight(double a,double cn,double cxm,double cxp,double res,int k)
{
  double ce(1.-cn), w;
  if (ce!=0.) {
    double amin=save_pow(a+k*cxm,ce);
    w=save_pow(a+k*cxp,ce)-amin;
    w/=k*ce;
  }
  else {
    double amin=a+k*cxm;
    w=log((a+k*cxp)/amin);

    w/=k;
  }
  return w;
}


CUDA_CALLABLE
inline void t_channel_fill_momenta_kernel(KERNEL_EVT_DATA_T& evt, int ii,
					  double e_cms, const double *etmin,
                                          const double* ms)
{

  const int nin = 2;
  const int nout = evt.n_ptcl() - nin;
  int m_type {1};
  int irn(0);
  double S = e_cms*e_cms;
  double rtS(sqrt(S)), pt2max(S/4), nnoj{m_type};;
  double weight {2*M_PI/S};
  Vec4 psum {0.,0.,0.,0.};
  for (size_t j{0}; j<2; ++j) {
    Vec4 psum2 {0., psum[1] / nnoj, psum[2]/nnoj, 0};
  const double m_alpha = 2.0;
  for(int i(nin+m_type);i<nin+nout;++i) {
    double pt2min(etmin[i]*etmin[i]-ms[i]), pt2;
    if (pt2min > 1e-9) {
      if(j==1) continue;
      pt2=PeakedDist
	(0.,m_alpha,pt2min,pt2max,1,evt.r(ii,irn++));
      weight*=save_pow(pt2,m_alpha)*
	PeakedWeight(0.,m_alpha,pt2min,pt2max,pt2,1);
    } else {
      if(j==0) {
	++nnoj;
	continue;
      }
      double xr(evt.r(ii,irn++));
      double ptmin(sqrt(ms[i])), ptmax(sqrt(pt2max));
      double pt(2.*ptmin*ptmax*xr/(2.*ptmin+ptmax*(1.-xr)));
      pt2=pt*pt;
      weight*=2.*pt*ptmax/2./ptmin/(2.*ptmin+ptmax)*(2.*ptmin+pt)*(2.*ptmin+pt);
    }
    weight/=32.*pow(M_PI,3);
    double yb(log(sqrt(S/4/pt2)+sqrt(S/4/pt2-1.)));
    double ymax(yb), ymin(-yb);

    double y(ymin+(evt.r(ii,irn++))*(ymax-ymin));
    weight*=ymax-ymin;
    double phi(2*M_PI*(evt.r(ii,irn++)));
    weight*=2.*M_PI;

    double sinhy(sinh(y)), coshy(sqrt(1+sinhy*sinhy));
    /* double _pt(sqrt(pt2)), mt(sqrt(pt2+ms[i])); */
    double _pt(sqrt(pt2));
    //Vec4 tmp 
    pt2 = (Vec4 {0.,_pt*cos(phi),_pt*sin(phi),0.} - psum2 ).p_perp2();
    double mt(sqrt(pt2+ms[i]));
    Vec4 p_i {mt*coshy,_pt*cos(phi),_pt*sin(phi),mt*sinhy};
    p_i -= psum2;
    psum += p_i;
    evt.e(ii, i)  = p_i[0];
    evt.px(ii, i) = p_i[1];
    evt.py(ii, i) = p_i[2];
    evt.pz(ii, i) = p_i[3];
  }
  }
  double m2(ms[nin]);
  double mj2(psum.abs2()), ptj2(psum.p_perp2());

  double yj(nout>m_type?psum.Y():0);

  double Qt(sqrt(m2+ptj2)), mt(sqrt(mj2+ptj2));
  double ymin(-log(rtS/Qt*(1.-mt/rtS*exp(-yj))));
  double ymax(log(rtS/Qt*(1.-mt/rtS*exp(yj))));

  double yv(ymin+(evt.r(ii,irn++)) *(ymax-ymin));

  weight*=ymax-ymin;
  double sinhy(sinh(yv)), coshy(sqrt(1+sinhy*sinhy));

  Vec4 p_nin = {Qt*coshy,-psum[1],-psum[2],Qt*sinhy};
  evt.e(ii, nin)  = p_nin[0];
  evt.px(ii, nin) = p_nin[1];
  evt.py(ii, nin) = p_nin[2];
  evt.pz(ii, nin) = p_nin[3];

  double pp((p_nin+psum).p_plus());
  double pm((p_nin+psum).p_minus());

  evt.e(ii,  0) = -pp/2;
  evt.px(ii, 0) = 0.;
  evt.py(ii, 0) = 0.;
  evt.pz(ii, 0) = -pp/2;

  evt.e(ii,  1) = -pm/2;
  evt.px(ii, 1) = 0.;
  evt.py(ii, 1) = 0.;
  evt.pz(ii, 1) = pm/2;

  evt.x1(ii) = std::abs(-pp/2 / (e_cms / 2));
  evt.x2(ii) = std::abs(-pm/2 / (e_cms / 2));

  evt.w(ii) = weight;
}

DEFINE_CUDA_KERNEL_NARGS_3(t_channel_fill_momenta_kernel, double, e_cms,
                           const double *, etmin, const double*, ms)
# endif
