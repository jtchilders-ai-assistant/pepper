#ifndef PEPPER_APES_INTERFACE_H
#define PEPPER_APES_INTERFACE_H

#include "event_data.h"
#include "phase_space.h"
#include "flavour_process.h"

// Apes includes
#include "compiler_warning_macros.h"
PEPPER_SUPPRESS_COMMON_WARNINGS_PUSH
#include "Channel/Channel.hh"
#include "Channel/ChannelNode.hh"
#include "Channel/Integrand.hh"
#include "Channel/MultiChannel.hh"
#include "Model/Model.hh"
#include "Tools/Cuts.hh"
PEPPER_SUPPRESS_COMMON_WARNINGS_POP

namespace detail {
struct Cuts_data;
}

class Apes : public Phase_space_generator {
public:
  Apes(const Flavour_process&, const Settings&);

  // methods used in the point generation phase
  double flux_factor() const override { return _flux_factor; };
  void fill_momenta(Event_data&) const override;
  void update_weights(Event_data&) const override;

  // helper functions to create necessary apes objects
  void set_model_masses(apes::Model&);
  apes::Cuts init_cuts(const detail::Cuts_data&, const std::vector<int>&,
                       const apes::Model&);

  // methods to train the integrator, i.e. optimise vegas grids and channel
  // weights
  void add_training_data(Event_data&) override;
  void optimise() override;
  void stop_optimisation() override;

  // methods to handle apes Multichannel
  size_t n_channels() const { return integrator.NChannels(); }
  size_t n_dimensions() const { return integrator.Dimensions(); }

private:
  // mutable int n_errors {0};
  double _flux_factor;
  apes::MultiChannel integrator;
  // TODO: Can we use our Vec4 class instead?
  apes::Integrand<apes::FourVector> integrand;

  // Apes-internal variables necessary for the training; some of these are
  // probably not necessary as member variables, but for now this is convenient
  int nchannels;
  int ndims;
  bool need_init {true};

  // 'working' vector
  mutable std::vector<double> train_data;

  // need to remember this per point
  mutable std::vector<int> ichannel;
  mutable std::vector<double> ps_weight;
  mutable std::vector<std::vector<double>> rans;
  mutable std::vector<std::vector<double>> densities;
};

#endif
