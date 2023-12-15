// This file is part of the portable parton-level event generator Pepper.
// Copyright (C) 2023 The Pepper Collaboration
// Pepper is licenced under version 3 of the GPL, see COPYING for details.
// Please respect the MCnet academic usage guidelines, see GUIDELINES.

#ifndef PEPPER_T_CHANNEL_INTEGRATOR
#define PEPPER_T_CHANNEL_INTEGRATOR

#include "config.h"
#include "phase_space.h"
#include "vegas.h"

class Event_data;
class Flavour_process;
class Phase_space_manipulator;

namespace detail {
  struct Cuts_data;
}

class T_channel : public Phase_space_generator {
public:
  T_channel(const Flavour_process&, const Settings&);
  ~T_channel() override;

  void init_cuts(const detail::Cuts_data&);

  void fill_momenta_and_weights(Event_data&) const override;
  void update_weights(Event_data&) const override;

  int n_random_numbers() const override { return 3 * (n_ptcl - 2) - 4 + 2; }

  void add_training_data(Event_data&) override;
  void optimise() override;
  void stop_optimisation() override;

  bool is_host_only() const override { return false; }

  void write_to_cache(const std::string& procname) override
  {
    fs::path out_path {Paths::cache + "/t_channel/"};
    fs::create_directories({out_path});
    vegas.WriteOut(out_path.string() + procname + ".vegas");
  }

  void read_from_cache(const std::string& procname) override
  {
    fs::path out_path {Paths::cache + "/t_channel/"};
    fs::create_directories({out_path});
    vegas.ReadIn(out_path.string() + procname + ".vegas");
  }

private:
  int n_ptcl;
  int type;
  mutable Vegas vegas;
  bool should_bias_phase_space {false};
#if CUDA_FOUND
  detail::Cuts_data* data;
  double *d_etmin;
  double *d_ms;
#else
  std::unique_ptr<detail::Cuts_data> data;
#endif
  std::unique_ptr<Phase_space_manipulator> biaser;
  std::vector<double> etmin;
  std::vector<double> ms;
};

#endif
