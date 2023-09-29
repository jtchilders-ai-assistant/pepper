#include "vegas.h"
#include "vegas_kernel.h"

#include <iostream>
#include <fstream>
#include <cmath>

Vegas::Vegas(int dim, int ndx, double alpha)
    : m_nd {ndx},
      m_dim {dim},
      m_alpha {alpha}
{
   p_xi.resize(m_dim, std::vector<double>(m_nd, 1.));
   p_d.resize(m_dim, std::vector<double>(m_nd, 0.));
   p_di.resize(m_dim, std::vector<double>(m_nd, 0.));
   p_hit.resize(m_dim, std::vector<double>(m_nd, 0.));
   std::vector<double> r(m_nd, 1.0);
   for (int i = 0; i < m_dim; i++)
      Rebin(1. / double(m_nd), p_xi[i], r);
   m_nc = pow(double(m_nd), double(m_dim));

#if CUDA_FOUND
   const int n_entries = m_nd * m_dim;
   cudaMalloc((void**)&d_p_xi, n_entries * sizeof(double));
   cudaMalloc((void**)&d_d,    n_entries * sizeof(double));
   cudaMalloc((void**)&d_di,   n_entries * sizeof(double));
   cudaMalloc((void**)&d_hit,  n_entries * sizeof(double));
#endif

   Reset();
}

void Vegas::Rebin(const double rc, std::vector<double>& xi,
                  const std::vector<double>& p_r)
{
  int i, k=-1;
  double dr=0., xn=0., xo=0.;
  std::vector<double> xin(m_nd,1.);
  for (i=0;i<m_nd-1;++i) {
    while (rc > dr) {
      dr+=p_r[++k];
      xo=xn;
      xn=xi[k];
    }
    dr-=rc;
    xin[i]=xn-(xn-xo)*dr/p_r[k];
  }
  for (i=0;i<m_nd;i++) xi[i]=xin[i];
}

void Vegas::GeneratePoint(Event_data& evt)
{
#if CUDA_FOUND
  RUN_KERNEL(map_random_numbers, evt, d_p_xi, m_nd, m_dim);
  CUDA_CALL(cudaDeviceSynchronize());
#else
  for(int e{0}; e<evt.batch_size(); ++e) {
    for (int i=0;i<m_dim;++i) {
      double xx = evt.r(e,i)*(double)m_nd;
      int ia = (int)xx;
      if (ia>=m_nd) ia=m_nd-1;
      if (ia==0) evt.set_r(e,i,xx*p_xi[i][0]);
      else evt.set_r(e,i,p_xi[i][ia-1]
                     +(xx-ia)*(p_xi[i][ia]-p_xi[i][ia-1]));
    }
  }
#endif
}

void Vegas::GenerateWeight
(Event_data& evt) const
{
#if CUDA_FOUND
  RUN_KERNEL(generate_weight, evt, d_p_xi, m_nd, m_dim, m_nc);
#else
  for(int e{0}; e<evt.batch_size(); ++e) {
    evt.w(e) *= m_nc;
    for (int i=0;i<m_dim;++i) {
      size_t l(0), r(m_nd-1), c((l+r)/2);
      double a(p_xi[i][c]);
      while (r-l>1) {
        if (evt.r(e,i)<a) r=c;
        else l=c;
        c=(l+r)/2;
        a=p_xi[i][c];
      }
      if (evt.r(e,i)<p_xi[i][l]) r=l;
      int k(r);
      if (k==0) evt.w(e)*=p_xi[i][k];
      else evt.w(e)*=p_xi[i][k]-p_xi[i][k-1];
    }
  }
#endif
}

void Vegas::AddPoint
(Event_data& evt)
{
#if CUDA_FOUND

  RUN_KERNEL(fill_grids_kernel, evt, d_p_xi, d_d, d_di, d_hit, m_nd, m_dim);

#else
  for(int e{0}; e<evt.batch_size(); ++e) {
    const double w = evt.me2(e)*evt.w(e);
    double v2=w*w;
    for (int i=0;i<m_dim;i++) {
      size_t l(0), r(m_nd-1), c((l+r)/2);
      double a(p_xi[i][c]);
      while (r-l>1) {
	if (evt.r(e,i)<a) r=c;
	else l=c;
	c=(l+r)/2;
	a=p_xi[i][c];
      }
      if (evt.r(e,i)<p_xi[i][l]) r=l;
      int k(r);
      p_d[i][k]+=v2;
      p_di[i][k]+=v2*v2;
      p_hit[i][k]++;
    }
  }
#endif
}

void Vegas::Push_everything_to_device() {
#if CUDA_FOUND
  for (int i=0;i<m_dim;i++) {
    size_t size = p_xi[i].size();

    double *src = &(p_xi[i][0]);
    double *dst = d_p_xi + i*size;
    cudaMemcpy(dst, src, size*sizeof(double), cudaMemcpyHostToDevice);

    double *src_d = &(p_d[i][0]);
    double *dst_d = d_d + i*size;
    cudaMemcpy(dst_d, src_d, size*sizeof(double), cudaMemcpyHostToDevice);

    double *src_di = &(p_di[i][0]);
    double *dst_di = d_di + i*size;
    cudaMemcpy(dst_di, src_di, size*sizeof(double), cudaMemcpyHostToDevice);

    double *src_hit = &(p_hit[i][0]);
    double *dst_hit = d_hit + i*size;
    cudaMemcpy(dst_hit, src_hit, size*sizeof(double), cudaMemcpyHostToDevice);
  }
  CUDA_CALL(cudaDeviceSynchronize());
#endif
}


void Vegas::Pull_everything_from_device() {
#if CUDA_FOUND
  for (int i=0;i<m_dim;i++) {
    size_t size = p_xi[i].size();

    double *dst = &(p_xi[i][0]);
    double *src = d_p_xi + i*size;
    cudaMemcpy(dst, src, size*sizeof(double), cudaMemcpyDeviceToHost);

    double *dst_d = &(p_d[i][0]);
    double *src_d = d_d + i*size;
    cudaMemcpy(dst_d, src_d, size*sizeof(double), cudaMemcpyDeviceToHost);

    double *dst_di = &(p_di[i][0]);
    double *src_di = d_di + i*size;
    cudaMemcpy(dst_di, src_di, size*sizeof(double), cudaMemcpyDeviceToHost);

    double *dst_hit = &(p_hit[i][0]);
    double *src_hit = d_hit + i*size;
    cudaMemcpy(dst_hit, src_hit, size*sizeof(double), cudaMemcpyDeviceToHost);
  }
  CUDA_CALL(cudaDeviceSynchronize());
#endif
}


void Vegas::Reset()
{
  for (int i=0;i<m_dim;++i) {
    for (int j=0;j<m_nd;++j) {
      p_d[i][j]=p_di[i][j]=0.;
      p_hit[i][j]=0;
    }
  }

#if CUDA_FOUND
  // if this is too slow, we also just rest on device
  Push_everything_to_device();
#endif
}

void Vegas::Optimize()
{
#if CUDA_FOUND
  // pull everything required from device
  Pull_everything_from_device();

  // TODO:
  // mpi gather and all that
#endif

#if MPI_FOUND

  auto vec {Serialize()};
  Mpi::sum_d(vec);
  
#endif
  
  if(Mpi::is_main_rank()){
    
    DeSerialize(vec);
    // Check if the vegas has been filled properly
    int total_hits {0};
    for (int j=0;j<m_dim;++j) {
      for (int i=0;i<m_nd;++i) {
	total_hits += p_hit[j][i];
      }
    }

    // If there are not enough points in the grids, we
    // wait with the training for another round
    // TODO: should we maybe print a warning? In case we the user
    // sees loads of warning, this would indicate that the number
    // of training points should be increased
    if(total_hits < 200) {
      WARN("Skipping Vegas optimisation: too few points");
      return;
    }

    for (int j=0;j<m_dim;++j) {
      for (int i=0;i<m_nd;++i) {
	if (p_hit[j][i]) p_d[j][i]/=p_hit[j][i];
	if (p_hit[j][i]<2) p_hit[j][i]=2;
      }
    }
    double xo,xn,rc;
    std::vector<double> p_dt(m_dim,0.);
    for (int j=0;j<m_dim;j++) {
      xo=p_d[j][0];
      xn=p_d[j][1];
      p_d[j][0]=(xo+xn)/2.0;
      p_dt[j]=p_d[j][0];
      for (int i=1;i<m_nd-1;i++) {
	rc=xo+xn;
	xo=xn;
	xn=p_d[j][i+1];
	p_d[j][i] = (rc+xn)/3.0;
	p_dt[j] += p_d[j][i];
      }
      p_d[j][m_nd-1]=(xo+xn)/2.0;
      p_dt[j] += p_d[j][m_nd-1];
    }
    std::vector<double> p_r(m_nd);
    for (int j=0;j<m_dim;j++) {
      rc=0.0;
      for (int i=0;i<m_nd;i++) {
	if (p_d[j][i] < p_dt[j]*1.e-10) p_d[j][i]=p_dt[j]*1.e-10;
	p_r[i]=pow((1.0-p_d[j][i]/p_dt[j])/
		   (log(p_dt[j])-log(p_d[j][i])),m_alpha);
	rc += p_r[i];
      }
      Rebin(rc/double(m_nd),p_xi[j],p_r);
    }
    Reset();
  }
  Sync_grids();
  
}

void Vegas::Sync_grids() {
#if MPI_FOUND
  std::vector<double> x(m_dim*m_nd);
  for (size_t j=0;j<m_dim;++j)
    for (size_t i=0;i<m_nd;++i)
      x[j*m_nd+i]=p_xi[j][i];

  Mpi::cast_d(x);
  for (size_t j=0;j<m_dim;++j)
    for (size_t i=0;i<m_nd;++i)
      p_xi[j][i]=x[j*m_nd+i];
#endif
}

void Vegas::WriteOut(const std::string &pid)
{
  std::ofstream ofile(pid);
  ofile<<m_dim<<" "<<m_nd<<std::endl;
  ofile.precision(12);
  for (int i=0;i<m_dim;i++) {
    ofile<<"(";
    for (int j=0;j<m_nd;j++) {
      if (j!=0) ofile<<",";
      ofile<<p_xi[i][j];
    }
    ofile<<")"<<std::endl;
  }
}

void Vegas::ReadIn(const std::string &pid)
{
  std::ifstream ifile(pid);
  int dim, nd;
  ifile>>dim>>nd;
  if (dim!=m_dim || nd!=m_nd) return;
  std::string buffer;
  getline(ifile,buffer);
  for (int i=0;i<m_dim;++i) {
    getline(ifile,buffer);
    size_t  a=buffer.find("(")+1;
    size_t  b=buffer.find(")");
    char * err;
    buffer=buffer.substr(a,b-a);
    for (int j=0;j<m_nd;++j) {
      size_t c=buffer.find(",");
      p_xi[i][j]=strtod(buffer.substr(0,c).c_str(),&err);
      buffer=buffer.substr(c+1);
    }
  }
  Reset();
  Push_grid_to_device();
}

void Vegas::Push_grid_to_device() {
  // TODO: I'm sure this could be done nicely using thrust::vectors
  // but I failed
#if CUDA_FOUND
  for (int i=0;i<m_dim;i++) {
    double *src = &(p_xi[i][0]);
    size_t size = p_xi[i].size();
    double *dst = d_p_xi + i*size;
    cudaMemcpy(dst, src, size*sizeof(double), cudaMemcpyHostToDevice);
  }
#endif
}

std::vector<double> Vegas::Serialize() const
{
  std::vector<double> x(3*m_dim*m_nd);
  for (size_t j=0;j<m_dim;++j)
    for (size_t i=0;i<m_nd;++i) {
      x[j*m_nd+i]=p_d[j][i];
      x[(m_dim+j)*m_nd+i]=p_di[j][i];
      x[(2*m_dim+j)*m_nd+i]=p_hit[j][i];
    }
  return x;
}

void Vegas::DeSerialize(std::vector<double> &x)
{
  for (size_t j=0;j<m_dim;++j)
    for (size_t i=0;i<m_nd;++i) {
      p_d[j][i]=x[j*m_nd+i];
      p_di[j][i]=x[(m_dim+j)*m_nd+i];
      p_hit[j][i]=x[(2*m_dim+j)*m_nd+i];
    }
}

