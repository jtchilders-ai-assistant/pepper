#ifndef BG2_APES_INTERFACE_H
#define BG2_APES_INTERFACE_H

#include "event_data.h"
#include "phase_space.h"
#include "process.h"

// Apes includes
#include "compiler_warning_macros.h"
BG2_SUPPRESS_COMMON_WARNINGS_PUSH
#include "Channel/Channel.hh"
#include "Channel/ChannelNode.hh"
#include "Channel/Integrand.hh"
#include "Channel/MultiChannel.hh"
#include "Model/Model.hh"
#include "Tools/Cuts.hh"
BG2_SUPPRESS_COMMON_WARNINGS_POP

namespace detail {
struct Apes_cuts {
  double dR;
  double smin;
  double ptmin;
  double etamax;
};
struct Apes_settings {
  int num_s_channels {99};
  int num_vegas_bins {20};
};
}; // namespace detail

class Apes : public Phase_space_generator {
public:
  Apes(const Process&, const Settings&);

  // methods used in the point generation phase
  double flux_factor() const override { return _flux_factor; };
  void fill_momenta(Event_data&) const override;
  void update_weights(Event_data&) const override;

  // helper functions to create necessary apes objects
  void set_model_masses(apes::Model&);
  apes::Cuts init_cuts(detail::Apes_cuts&, std::vector<int>&, apes::Model);

  // methods to train the integrator, i.e. optimise vegas grids and channel
  // weights
  void optimise() override;
  void add_training_data(Event_data& evt) override;

  // methods to handle apes Multichannel
  size_t n_channels() const { return integrator.NChannels(); }
  size_t n_dimensions() const { return integrator.Dimensions(); }

private:
  // mutable int n_errors {0};
  double _flux_factor;
  apes::MultiChannel integrator;
  // TODO: Can we use our Vec4 class instead?
  apes::Integrand<apes::FourVector> integrand;

  // apes internal variables necessary for the training
  // some of these are probably not necessary as member variables, but for now
  // convenient
  int nchannels;
  int ndims;
  bool need_init {true};
  bool should_optimize {false};

  // 'working' vector
  mutable std::vector<double> train_data;

  // need to remember this per point
  mutable std::vector<int> ichannel;
  mutable std::vector<double> ps_weight;
  mutable std::vector<std::vector<double>> rans;
  mutable std::vector<std::vector<double>> densities;
};

#endif
