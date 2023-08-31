#pragma once
#if CUDA_FOUND
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#endif
#include <string>
#include <vector>
#include "event_data.h"
#include "timing.h"

#include "paths.h"
#include "settings.h"
#include <filesystem>

namespace fs = std::filesystem;

class Vegas {
private:
  int m_nd, m_dim;
  double m_alpha, m_nc;

#if CUDA_FOUND
  double *d_p_xi;
#endif
  std::vector<std::vector<double> > p_xi;
  std::vector<std::vector<double>> p_d, p_di, p_hit;

  void Rebin(const double rc,
	     std::vector<double> &xi,
	     const std::vector<double> &r);
public:
  Vegas(int dim,int ndx,double alpha);
  Vegas() {
  }
  void GeneratePoint(Event_data& evt);
  void GenerateWeight(Event_data& evt) const;
  void AddPoint(Event_data& evt);
  void Push_grid_to_device();
  void Optimize();
  void Reset();
  void WriteOut(const std::string &pid);
  void ReadIn(const std::string &pid);
};// end of namespace Vegas
