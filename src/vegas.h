// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_VEGAS
#define PEPPER_VEGAS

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
  bool should_bias_phase_space;

#if CUDA_FOUND
  double *d_p_xi, *d_d, *d_di, *d_hit;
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

  void DeSerialize(std::vector<double> &x);
  std::vector<double> Serialize() const;

  void Sync_grids();

  void Pull_everything_from_device();
  void Push_everything_to_device();
};// end of namespace Vegas

#endif
